import argparse
import time
import datetime
import random
from pathlib import Path
import json
import os

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler

from datasets import build_dataset
from engine import train_one_epoch_spatial, train_one_epoch_temporal, evaluate
from models import build_model

from torch.utils.tensorboard import SummaryWriter


def get_args_parser():
    parser = argparse.ArgumentParser('Set transformer detector', add_help=False)

    parser.add_argument('--stage', required=True, type=str, choices=['spatial', 'temporal'])

    parser.add_argument('--contrastive_loss_coef', default=0.1, type=float,
                        help="Coefficient for query-query contrastive loss")
    parser.add_argument('--contrastive_temp', default=0.1, type=float,
                        help="Temperature for contrastive loss")

    parser.add_argument('--lr', default=1e-4, type=float)
    parser.add_argument('--lr_drop', default=[60], type=int, nargs='+',
                        help='epochs at which to drop learning rate (e.g., --lr_drop 25 30)')
    parser.add_argument('--weight_decay', default=1e-4, type=float)
    parser.add_argument('--epochs', default=90, type=int)
    parser.add_argument('--clip_max_norm', default=0.1, type=float,
                        help='gradient clipping max norm')
    parser.add_argument('--batch_size', default=2, type=int)
    parser.add_argument('--lr_base_batch', default=64, type=int,
                        help='reference effective batch size for lr scaling')
    parser.add_argument('--scale_lr', action='store_true', default=False,
                        help='enable linear lr scaling by effective batch')
    parser.add_argument('--warmup_ratio', default=0.05, type=float,
                        help='warmup steps ratio over total optimizer steps')
    parser.add_argument('--step_gamma', default=0.1, type=float,
                        help='lr decay factor at each lr_drop epoch')

    parser.add_argument('--backbone', default='vit_base_patch14_dinov2', type=str,
                        choices=['vit_small_patch14_dinov2', 'vit_base_patch14_dinov2', 'vit_large_patch14_dinov2'],
                        help="Name of the DINOv2 backbone (timm)")
    parser.add_argument('--backbone_weights', default='', type=str,
                        help="Local DINOv2 weight file in timm format; empty downloads it via timm")

    parser.add_argument('--enc_layers', default=6, type=int,
                        help="Number of encoding layers in the transformer")
    parser.add_argument('--dec_layers_hopd', default=3, type=int,
                        help="Number of hopd decoding layers in the transformer")
    parser.add_argument('--dec_layers_interaction', default=3, type=int,
                        help="Number of interaction decoding layers in the transformer")
    parser.add_argument('--dim_feedforward', default=2048, type=int,
                        help="Intermediate size of the feedforward layers in the transformer blocks")
    parser.add_argument('--hidden_dim', default=256, type=int,
                        help="Size of the embeddings (dimension of the transformer)")
    parser.add_argument('--dropout', default=0.1, type=float,
                        help="Dropout applied in the transformer")
    parser.add_argument('--nheads', default=8, type=int,
                        help="Number of attention heads inside the transformer's attentions")
    parser.add_argument('--num_queries', default=100, type=int,
                        help="Number of query slots")

    parser.add_argument('--pretrained', type=str, default='',
                        help='Pretrained model path')

    parser.add_argument('--set_cost_bbox', default=2.5, type=float,
                        help="L1 box coefficient in the matching cost")
    parser.add_argument('--set_cost_giou', default=1, type=float,
                        help="giou box coefficient in the matching cost")
    parser.add_argument('--set_cost_obj_class', default=1, type=float,
                        help="Object class coefficient in the matching cost")
    parser.add_argument('--set_cost_rel_class', default=1, type=float)

    parser.add_argument('--bbox_loss_coef', default=2.5, type=float)
    parser.add_argument('--giou_loss_coef', default=1, type=float)
    parser.add_argument('--obj_loss_coef', default=1, type=float)
    parser.add_argument('--rel_loss_coef', default=2, type=float)
    parser.add_argument('--alpha', default=0.5, type=float, help='focal loss alpha')
    parser.add_argument('--eos_coef', default=0.1, type=float,
                        help="Relative classification weight of the no-object class")

    parser.add_argument('--ag_path', type=str)
    parser.add_argument('--output_dir', default='',
                        help='path where to save, empty for no saving')
    parser.add_argument('--device', default='cuda',
                        help='device to use for training / testing')
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--resume', default='', help='resume from checkpoint')
    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='start epoch')
    parser.add_argument('--eval', action='store_true')
    parser.add_argument('--num_workers', default=4, type=int)

    parser.add_argument('--use_nms_filter', action='store_true', help='Use pair nms filter, default not use')

    parser.add_argument('--num_attn_classes', default=3, type=int)
    parser.add_argument('--num_spatial_classes', default=6, type=int)
    parser.add_argument('--num_contacting_classes', default=17, type=int)
    parser.add_argument('--num_ref_frames', default=4, type=int, choices=[2, 4, 6, 8])

    return parser


def load_state_dict_safely(model, checkpoint_state_dict, verbose=True):
    model_state = model.state_dict()
    filtered = {}
    skipped = []
    for k, v in checkpoint_state_dict.items():
        if k in model_state and model_state[k].shape == v.shape:
            filtered[k] = v
        else:
            skipped.append(k)
    msg = model.load_state_dict(filtered, strict=False)
    if verbose:
        print("[StateDict] loaded keys:", len(filtered), "; skipped keys:", len(skipped))
        if skipped:
            print("  skipped (shape mismatch or missing in model):")
            for kk in skipped[:20]:
                print("   -", kk, "ckpt:", checkpoint_state_dict[kk].shape,
                      "| model:", model_state.get(kk, torch.empty(0)).shape if kk in model_state else "N/A")
            if len(skipped) > 20:
                print("   ... ({} more)".format(len(skipped)-20))
    return msg


def main(args):
    if args.stage == 'spatial':
        import util.misc as utils
    else:
        import util.misc_multi as utils

    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ and 'LOCAL_RANK' in os.environ and int(os.environ['WORLD_SIZE'])>1:
        args.rank = int(os.environ['RANK'])
        args.world_size = int(os.environ['WORLD_SIZE'])
        args.gpu = int(os.environ['LOCAL_RANK'])
        args.distributed = True
    else:
        args.rank = 0
        args.world_size = 1
        args.gpu = 0
        args.distributed = False

    assert not (args.eval and args.distributed), \
        'Evaluation must run in a single process (WORLD_SIZE=1); results are not gathered across processes.'

    if args.distributed:
        torch.cuda.set_device(args.gpu)

    if args.distributed:
        local_world = os.environ.get('LOCAL_WORLD_SIZE')
        if local_world is None:
            local_world = str(torch.cuda.device_count())
        os.environ.setdefault('LOCAL_SIZE', local_world)
        dist.init_process_group(
            backend='nccl',
            init_method='env://',
            world_size=args.world_size,
            rank=args.rank
        )
        utils.setup_for_distributed(args.rank == 0)
        _ = torch.tensor(0, device=f'cuda:{args.gpu}')
        dist.barrier(device_ids=[args.gpu])
        print(f'| distributed init (rank {args.rank} / world {args.world_size})', flush=True)

    print(args)
    device = torch.device(f'cuda:{args.gpu}' if args.distributed else args.device)

    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    dataset_train = build_dataset(image_set='train', args=args)
    dataset_val = build_dataset(image_set='val', args=args)

    if args.distributed:
        sampler_train = DistributedSampler(dataset_train)
        sampler_val = DistributedSampler(dataset_val, shuffle=False)
    else:
        sampler_train = torch.utils.data.RandomSampler(dataset_train)
        sampler_val = torch.utils.data.SequentialSampler(dataset_val)

    batch_sampler_train = torch.utils.data.BatchSampler(
        sampler_train, args.batch_size, drop_last=True)

    data_loader_train = DataLoader(
        dataset_train,
        batch_sampler=batch_sampler_train,
        collate_fn=utils.collate_fn,
        num_workers=args.num_workers,
        persistent_workers=True if args.num_workers > 0 else False,
        pin_memory=True
        )

    data_loader_val = DataLoader(
        dataset_val,
        args.batch_size,
        sampler=sampler_val,
        drop_last=False,
        collate_fn=utils.collate_fn,
        num_workers=args.num_workers,
        persistent_workers=True if args.num_workers > 0 else False,
        pin_memory=True
        )


    iters_per_epoch = len(data_loader_train)
    updates_per_epoch = iters_per_epoch
    total_updates = args.epochs * updates_per_epoch
    warmup_steps = int(args.warmup_ratio * total_updates)

    effective_batch = args.batch_size * args.world_size

    if args.scale_lr:
        lr_scale = effective_batch / float(args.lr_base_batch)
    else:
        lr_scale = 1.0

    scaled_lr = args.lr * lr_scale

    model, criterion, postprocessors = build_model(args)
    model.to(device)

    model_without_ddp = model

    if args.stage == 'temporal':
        for name, p in model_without_ddp.named_parameters():
            p.requires_grad = 'temporal' in name

    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[args.gpu],
            output_device=args.gpu,
            find_unused_parameters=True
            )

    if device.type == 'cuda':
        print(f"[rank {args.rank}] device={device}, gpu={torch.cuda.get_device_name(device)}, "
              f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")
    else:
        print(f"[Warning] Running on {device.type.upper()}. No GPU is used.")

    param_dicts = [
        {"params": [p for n, p in model_without_ddp.named_parameters() if p.requires_grad],
         "lr": scaled_lr},
    ]
    optimizer = torch.optim.AdamW(param_dicts, weight_decay=args.weight_decay)

    milestones = args.lr_drop if isinstance(args.lr_drop, list) else [args.lr_drop]

    def lr_lambda(step):
        u = step + 1

        if warmup_steps > 0 and u <= warmup_steps:
            return float(u) / float(max(1, warmup_steps))

        curr_epoch = step // max(1, updates_per_epoch)
        exp = sum(curr_epoch >= m for m in milestones)
        return args.step_gamma ** exp

    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    if args.resume:
        checkpoint = torch.load(args.resume, map_location='cpu', weights_only=True)
        load_state_dict_safely(model_without_ddp, checkpoint['model'], verbose=True)
        if not args.eval and 'epoch' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer'])
            lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
            args.start_epoch = checkpoint['epoch'] + 1
            print(f"[Resume] Weights, optimizer and lr scheduler loaded. Starting from epoch {args.start_epoch}")

    elif args.pretrained:
        checkpoint = torch.load(args.pretrained, map_location='cpu', weights_only=True)
        if not args.eval and args.stage == 'temporal':
            temp_dict = {}
            for name in checkpoint['model'].keys():
                if ('class_embed' in name or 'bbox_embed' in name) and not name.startswith('temporal_'):
                    temp_dict['temporal_' + name] = checkpoint['model'][name]
            checkpoint['model'].update(temp_dict)
        load_state_dict_safely(model_without_ddp, checkpoint['model'], verbose=True)

    if args.eval:
        evaluate(model, postprocessors, data_loader_val, device, args)
        return

    train_one_epoch = train_one_epoch_spatial if args.stage == 'spatial' else train_one_epoch_temporal

    output_dir = Path(args.output_dir)

    if (not args.distributed) or (args.rank == 0):
        print(f"[LR] iters/epoch={iters_per_epoch}, updates/epoch={updates_per_epoch}, total_updates={total_updates}")
        print(f"[LR] warmup_steps={warmup_steps}, effective_batch={effective_batch}, lr_scale={lr_scale}")
        print(f"[LR] base_lr={args.lr}, scaled_lr={scaled_lr}")

        if args.output_dir:
            log_path = Path(args.output_dir) / "log.txt"
            with log_path.open("a") as f:
                f.write(f"=== Training Started at {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ===\n")
                f.write("=== Hyperparameters ===\n")
                f.write(json.dumps(vars(args), indent=4))
                f.write("\n=======================\n")
                f.write(json.dumps({
                    "effective_batch": effective_batch,
                    "scaled_lr": scaled_lr,
                    "warmup_steps": warmup_steps
                }) + "\n")

    print("Start training")
    start_time = time.time()
    writer = SummaryWriter(args.output_dir + 'curve') if utils.is_main_process() else None

    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            sampler_train.set_epoch(epoch)
        train_stats = train_one_epoch(
            model, criterion, data_loader_train, optimizer, device, epoch,
            args.clip_max_norm, writer, lr_scheduler=lr_scheduler)

        if epoch == args.epochs - 1:
            checkpoint_path = os.path.join(output_dir, 'checkpoint_last.pth')
            utils.save_on_master({
                'model': model_without_ddp.state_dict(),
                'optimizer': optimizer.state_dict(),
                'lr_scheduler': lr_scheduler.state_dict(),
                'epoch': epoch,
                'args': vars(args),
            }, checkpoint_path)

        checkpoint_path = os.path.join(output_dir, 'checkpoint_{}.pth'.format(epoch))
        utils.save_on_master({
            'model': model_without_ddp.state_dict(),
            'optimizer': optimizer.state_dict(),
            'lr_scheduler': lr_scheduler.state_dict(),
            'epoch': epoch,
            'args': vars(args),
        }, checkpoint_path)

        log_stats = {'epoch': epoch,
                     **{f'train_{k}': v for k, v in train_stats.items()},
                     "effective_batch": effective_batch,
                     "batch_size_per_gpu": args.batch_size,
                     "world_size": args.world_size,
                     "scaled_lr_init": scaled_lr,
                     'n_parameters': n_parameters}

        if args.output_dir and utils.is_main_process():
            with (output_dir / "log.txt").open("a") as f:
                f.write(json.dumps(log_stats) + "\n")

    if writer is not None:
        writer.close()
    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))


if __name__ == '__main__':
    parser = argparse.ArgumentParser('RTAformer training and evaluation script', parents=[get_args_parser()])
    args = parser.parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
