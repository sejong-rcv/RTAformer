import math
import os
import sys
import time
from pathlib import Path
from typing import Iterable

import torch
from torch.cuda.amp import autocast

import util.misc as utils
from models.evaluate_recall import BasicSceneGraphEvaluator


def _move_target_dict_to_device(t: dict, device):
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in t.items()}


def train_one_epoch_spatial(model: torch.nn.Module, criterion: torch.nn.Module,
                            data_loader: Iterable, optimizer: torch.optim.Optimizer,
                            device: torch.device, epoch: int, max_norm: float = 0,
                            writer=None, lr_scheduler=None):
    model.train()
    criterion.train()
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    if 'obj_labels' in criterion.losses:
        metric_logger.add_meter('obj_class_error', utils.SmoothedValue(window_size=1, fmt='{value:.2f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 50

    cur_iter = epoch * len(data_loader)

    optimizer.zero_grad(set_to_none=True)

    for i, (samples, targets) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        samples = samples.to(device)
        B, C_6, H, W = samples.tensors.shape

        tensors_t = samples.tensors[:, :3, :, :]
        tensors_prev = samples.tensors[:, 3:, :, :]

        masks_t = samples.mask
        masks_prev = samples.mask

        tensors_combined = torch.cat([tensors_t, tensors_prev], dim=0)
        masks_combined = torch.cat([masks_t, masks_prev], dim=0)
        samples_combined = utils.NestedTensor(tensors_combined, masks_combined)

        targets = [[_move_target_dict_to_device(t_dict, device) for t_dict in batch_item] for batch_item in targets]
        cur_targets = [t[0] for t in targets]
        prev_targets = [t[1] for t in targets]

        with autocast(dtype=torch.bfloat16):
            outputs_combined = model(samples_combined)

            outputs_t = {}
            outputs_prev = {}

            for k, v in outputs_combined.items():
                if isinstance(v, torch.Tensor) and v.shape[0] == 2 * B:
                    outputs_t[k] = v[:B]
                    outputs_prev[k] = v[B:]
                elif k == 'aux_outputs':
                    outputs_t[k] = []
                    outputs_prev[k] = []
                    for aux_dict in v:
                        aux_t, aux_p = {}, {}
                        for k2, v2 in aux_dict.items():
                            if isinstance(v2, torch.Tensor) and v2.shape[0] == 2 * B:
                                aux_t[k2] = v2[:B]
                                aux_p[k2] = v2[B:]
                            else:
                                aux_t[k2] = v2
                                aux_p[k2] = v2
                        outputs_t[k].append(aux_t)
                        outputs_prev[k].append(aux_p)
                else:
                    outputs_t[k] = v
                    outputs_prev[k] = v

            outputs_t['proj_features_prev'] = outputs_prev['proj_features']
            outputs_prev['proj_features_prev'] = outputs_t['proj_features']

            outputs_t['pred_obj_boxes_prev'] = outputs_prev['pred_obj_boxes']
            outputs_prev['pred_obj_boxes_prev'] = outputs_t['pred_obj_boxes']

            outputs_t['prev_targets'] = prev_targets
            outputs_prev['prev_targets'] = cur_targets

            loss_dict_t = criterion(outputs_t, cur_targets)
            loss_dict_prev = criterion(outputs_prev, prev_targets)

            loss_dict = {}
            for k in loss_dict_t.keys():
                loss_dict[k] = (loss_dict_t[k] + loss_dict_prev[k]) / 2.0

            weight_dict = criterion.weight_dict
            losses = sum((loss_dict[k] * weight_dict[k]).float()
                         for k in loss_dict.keys() if k in weight_dict)

        loss_dict_reduced = utils.reduce_dict(loss_dict)
        loss_dict_reduced_scaled = {k: v * weight_dict[k]
                                    for k, v in loss_dict_reduced.items() if k in weight_dict}
        losses_reduced_scaled = sum(loss_dict_reduced_scaled.values())

        loss_value = losses_reduced_scaled.item()

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            print(loss_dict_reduced)
            sys.exit(1)

        losses.backward()

        if max_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)

        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        if lr_scheduler is not None:
            lr_scheduler.step()

        if 'obj_class_error' in loss_dict_reduced.keys():
            metric_logger.update(obj_class_error=loss_dict_reduced['obj_class_error'])
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])
        metric_logger.update(
            loss=loss_value,
            obj_ce=loss_dict_reduced.get('loss_obj_ce', 0),
            bbox=loss_dict_reduced.get('loss_sub_bbox', 0) + loss_dict_reduced.get('loss_obj_bbox', 0),
            giou=loss_dict_reduced.get('loss_sub_giou', 0) + loss_dict_reduced.get('loss_obj_giou', 0),
            attn=loss_dict_reduced.get('loss_attn_ce', 0),
            spatial=loss_dict_reduced.get('loss_spatial_ce', 0),
            contact=loss_dict_reduced.get('loss_contacting_ce', 0),
            contrastive=loss_dict_reduced.get('loss_contrastive', 0)
        )

        if writer is not None:
            writer.add_scalar('loss/total_loss', loss_value, cur_iter)
            for k, v in loss_dict_reduced.items():
                writer.add_scalar('loss/{}'.format(k), v, cur_iter)
        cur_iter += 1

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


def train_one_epoch_temporal(model: torch.nn.Module, criterion: torch.nn.Module,
                             data_loader: Iterable, optimizer: torch.optim.Optimizer,
                             device: torch.device, epoch: int, max_norm: float = 0,
                             writer=None, lr_scheduler=None):
    model.train()
    criterion.train()

    base_model = model.module if hasattr(model, "module") else model
    base_model.set_frozen_spatial_eval()

    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    if 'obj_labels' in criterion.losses:
        metric_logger.add_meter('obj_class_error', utils.SmoothedValue(window_size=1, fmt='{value:.2f}'))

    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 50

    optimizer.zero_grad(set_to_none=True)

    for i, (samples, targets) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        samples = samples.to(device)
        targets = [_move_target_dict_to_device(t, device) for t in targets]

        with autocast(dtype=torch.bfloat16):
            outputs = model(samples)
            loss_dict = criterion(outputs, targets)

            weight_dict = criterion.weight_dict
            losses = sum((loss_dict[k] * weight_dict[k]).float()
                         for k in loss_dict.keys() if k in weight_dict)

        loss_value = losses.item()
        if not math.isfinite(loss_value):
            print(f"Loss is {loss_value}, stopping training")
            print({k: v.item() for k, v in loss_dict.items()})
            sys.exit(1)

        losses.backward()

        if max_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)

        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        if lr_scheduler is not None:
            lr_scheduler.step()

        loss_dict_reduced = utils.reduce_dict(loss_dict)
        loss_dict_reduced_scaled = {k: v * weight_dict[k]
                                    for k, v in loss_dict_reduced.items() if k in weight_dict}

        if 'obj_class_error' in loss_dict_reduced.keys():
            metric_logger.update(obj_class_error=loss_dict_reduced['obj_class_error'])

        metric_logger.update(lr=optimizer.param_groups[0]["lr"])

        log_dict = {
            'loss': sum(loss_dict_reduced_scaled.values()).item(),
            'attn': loss_dict_reduced.get('loss_attn_ce', 0),
            'spatial': loss_dict_reduced.get('loss_spatial_ce', 0),
            'contact': loss_dict_reduced.get('loss_contacting_ce', 0)
        }
        if 'loss_obj_ce' in loss_dict_reduced:
            log_dict['obj_ce'] = loss_dict_reduced.get('loss_obj_ce', 0)
        if 'loss_sub_bbox' in loss_dict_reduced:
            log_dict['bbox'] = loss_dict_reduced.get('loss_sub_bbox', 0) + loss_dict_reduced.get('loss_obj_bbox', 0)
            log_dict['giou'] = loss_dict_reduced.get('loss_sub_giou', 0) + loss_dict_reduced.get('loss_obj_giou', 0)

        metric_logger.update(**log_dict)

        if writer is not None and utils.is_main_process():
            cur_iter = epoch * len(data_loader) + i
            writer.add_scalar('loss/total_loss', log_dict['loss'], cur_iter)
            for k, v in loss_dict_reduced.items():
                writer.add_scalar(f'loss/{k}', v, cur_iter)

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluate(model, postprocessors, data_loader, device, args):
    model.eval()
    print('  checkpoint :', args.pretrained)

    evaluator1 = BasicSceneGraphEvaluator(constraint='with', iou_threshold=0.5, nms_filter=args.use_nms_filter)
    evaluator2 = BasicSceneGraphEvaluator(constraint='no', iou_threshold=0.5, nms_filter=args.use_nms_filter)

    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Test:'

    for samples, targets in metric_logger.log_every(data_loader, 100, header):
        samples = samples.to(device)

        with autocast(dtype=torch.bfloat16):
            outputs = model(samples)

        for k, v in outputs.items():
            if isinstance(v, torch.Tensor) and v.dtype in (torch.float16, torch.bfloat16):
                outputs[k] = v.float()

        orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)
        results = postprocessors['dsgg'](outputs, orig_target_sizes)

        evaluator1.evaluate_scene_graph(targets, results)
        evaluator2.evaluate_scene_graph(targets, results)

    metric_logger.synchronize_between_processes()

    print('  checkpoint :', args.pretrained)
    stats = {}
    print('-------------------------with constraint-------------------------------')
    stats['with'] = evaluator1.print_stats()
    print('-------------------------no constraint-------------------------------')
    stats['no'] = evaluator2.print_stats()

    if args.output_dir and utils.is_main_process():
        ckpt_tag = Path(args.pretrained).stem
        run_id = f"pid{os.getpid()}_{time.time_ns()}"
        save_path = os.path.join(args.output_dir, f"inference_result_{ckpt_tag}_{run_id}.txt")

        with open(save_path, "w") as f:
            f.write("=== RTAformer Video SGG Evaluation Results ===\n")
            f.write(f"Checkpoint: {args.pretrained}\n")
            f.write(f"Task: sgdet | Stage: {args.stage} | Backbone: {args.backbone}\n")
            f.write(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")

            K_list = [10, 20, 50, 100]

            for mode in ['with', 'no']:
                f.write(f"[{mode.upper()} CONSTRAINT]\n")
                current_mode_stats = stats.get(mode, {})
                for k in K_list:
                    r_val = current_mode_stats.get(f'R@{k}', 0.0)
                    f.write(f"  R@{k:<3}: {r_val:.4f}\n")
                for k in K_list:
                    mr_val = current_mode_stats.get(f'mR@{k}', 0.0)
                    f.write(f"  mR@{k:<2}: {mr_val:.4f}\n")
                f.write("\n")

            f.write("=" * 40 + "\n\n")
            f.write(f"args : {args}\n")
        print(f"Full stats saved to: {save_path}")

    return stats
