import copy

import torch
from torch import nn
import torch.nn.functional as F

from util.box_ops import box_cxcywh_to_xyxy, generalized_box_iou
from util.misc_multi import (NestedTensor, nested_tensor_from_tensor_list,
                             accuracy, get_world_size, is_dist_avail_and_initialized)

from .backbone import build_backbone
from .matcher import build_matcher
from .cdn_multi_sgdet import build_cdn


class CDNDSGG(nn.Module):
    def __init__(self, backbone, transformer, num_obj_classes, num_queries, args=None):
        super().__init__()
        self.num_queries = num_queries
        self.transformer = transformer
        hidden_dim = transformer.d_model

        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        self.obj_class_embed = nn.Linear(hidden_dim, num_obj_classes + 1)
        self.attn_class_embed = nn.Linear(hidden_dim, args.num_attn_classes + 1)
        self.spatial_class_embed = nn.Linear(hidden_dim, args.num_spatial_classes)
        self.contacting_class_embed = nn.Linear(hidden_dim, args.num_contacting_classes)
        self.sub_bbox_embed = MLP(hidden_dim, hidden_dim, 4, 3)
        self.obj_bbox_embed = MLP(hidden_dim, hidden_dim, 4, 3)

        self.backbone = backbone
        self.input_proj = nn.Conv2d(backbone.num_channels, hidden_dim, kernel_size=1)

        self.temporal_obj_class_embed = copy.deepcopy(self.obj_class_embed)
        self.temporal_sub_bbox_embed = copy.deepcopy(self.sub_bbox_embed)
        self.temporal_obj_bbox_embed = copy.deepcopy(self.obj_bbox_embed)
        self.temporal_attn_class_embed = copy.deepcopy(self.attn_class_embed)
        self.temporal_spatial_class_embed = copy.deepcopy(self.spatial_class_embed)
        self.temporal_contacting_class_embed = copy.deepcopy(self.contacting_class_embed)

    def forward(self, samples: NestedTensor):
        if not isinstance(samples, NestedTensor):
            samples = nested_tensor_from_tensor_list(samples)

        B, C_total, H, W = samples.tensors.shape
        num_frames = C_total // 3

        mask = samples.mask.unsqueeze(1).repeat(1, num_frames, 1, 1).contiguous().view(B * num_frames, H, W)
        sample = samples.tensors.contiguous().view(B, num_frames, 3, H, W).reshape(B * num_frames, 3, H, W)
        samples = NestedTensor(sample, mask)

        features, pos = self.backbone(samples)
        src, mask = features[-1].decompose()
        src = self.input_proj(src)
        assert mask is not None

        _, C_f, H_f, W_f = src.shape
        transformer_input = src.view(B, num_frames, C_f, H_f, W_f).permute(1, 0, 2, 3, 4)

        embed_dict = {'obj_class_embed': self.obj_class_embed, 'attn_class_embed': self.attn_class_embed,
                      'spatial_class_embed': self.spatial_class_embed, 'contacting_class_embed': self.contacting_class_embed,
                      'sub_bbox_embed': self.sub_bbox_embed, 'obj_bbox_embed': self.obj_bbox_embed}

        hopd_out, interaction_decoder_out, ins_attn_weights, rel_attn_weights, _, temporal_weights = self.transformer(
            transformer_input, mask, self.query_embed.weight, pos[-1], embed_dict)

        outputs_sub_coord = self.temporal_sub_bbox_embed(hopd_out).sigmoid()
        outputs_obj_coord = self.temporal_obj_bbox_embed(hopd_out).sigmoid()
        outputs_obj_class = self.temporal_obj_class_embed(hopd_out)

        outputs_attn_class = self.temporal_attn_class_embed(interaction_decoder_out)
        outputs_spatial_class = self.temporal_spatial_class_embed(interaction_decoder_out)
        outputs_contacting_class = self.temporal_contacting_class_embed(interaction_decoder_out)

        out = {'pred_obj_logits': outputs_obj_class, 'pred_sub_boxes': outputs_sub_coord,
               'pred_obj_boxes': outputs_obj_coord, 'pred_attn_logits': outputs_attn_class,
               'pred_spatial_logits': outputs_spatial_class, 'pred_contacting_logits': outputs_contacting_class,
               'ins_attn_weight': ins_attn_weights, 'rel_attn_weight': rel_attn_weights,
               'temporal_weights': temporal_weights
               }

        return out

    def set_frozen_spatial_eval(self):
        self.backbone.eval()
        self.input_proj.eval()
        self.transformer.encoder.eval()
        self.transformer.decoder.eval()
        self.transformer.interaction_decoder.eval()

        spatial_head_modules = [
            self.obj_class_embed,
            self.attn_class_embed,
            self.spatial_class_embed,
            self.contacting_class_embed,
            self.sub_bbox_embed,
            self.obj_bbox_embed,
        ]
        for m in spatial_head_modules:
            has_trainable_param = any(p.requires_grad for p in m.parameters())
            if not has_trainable_param:
                m.eval()


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


class SetCriterionDSGG(nn.Module):

    def __init__(self, num_obj_classes, num_queries, matcher, weight_dict, eos_coef, losses, args):
        super().__init__()

        self.num_obj_classes = num_obj_classes
        self.num_queries = num_queries
        self.num_attn_classes = args.num_attn_classes
        self.num_spatial_classes = args.num_spatial_classes
        self.num_contacting_classes = args.num_contacting_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.eos_coef = eos_coef
        self.losses = losses
        empty_weight = torch.ones(self.num_obj_classes + 1)
        empty_weight[-1] = self.eos_coef
        self.register_buffer('empty_weight', empty_weight)

        self.alpha = args.alpha


    def loss_obj_labels(self, outputs, targets, indices, num_interactions, log=True):
        assert 'pred_obj_logits' in outputs
        src_logits = outputs['pred_obj_logits']

        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat([t['obj_labels'][J] for t, (_, J) in zip(targets, indices)])
        target_classes = torch.full(src_logits.shape[:2], self.num_obj_classes,
                                    dtype=torch.int64, device=src_logits.device)
        target_classes[idx] = target_classes_o

        obj_weights = self.empty_weight
        loss_obj_ce = F.cross_entropy(src_logits.transpose(1, 2), target_classes, obj_weights)
        losses = {'loss_obj_ce': loss_obj_ce}

        if log:
            losses['obj_class_error'] = 100 - accuracy(src_logits[idx], target_classes_o)[0]
        return losses


    def loss_relation_labels(self, outputs, targets, indices, num_interactions):
        num_attn_rel, num_spatial_rel, num_contacting_rel = 3, 6, 17
        attn_logits = outputs['pred_attn_logits'].reshape(-1, num_attn_rel + 1)
        spatial_logits = outputs['pred_spatial_logits'].reshape(-1, num_spatial_rel)
        contacting_logits = outputs['pred_contacting_logits'].reshape(-1, num_contacting_rel)
        spatial_probs = spatial_logits.sigmoid()
        contacting_probs = contacting_logits.sigmoid()
        
        idx = self._get_src_permutation_idx(indices)
        idx = (idx[0].to(attn_logits.device), idx[1].to(attn_logits.device))
        target_attn_classes_o = torch.cat([t['attn_labels'][J] for t, (_, J) in zip(targets, indices)])
        target_spatial_classes_o = torch.cat([t['spatial_labels'][J] for t, (_, J) in zip(targets, indices)])
        target_contacting_classes_o = torch.cat([t['contacting_labels'][J] for t, (_, J) in zip(targets, indices)])

        sel_idx = idx[0] * outputs['pred_attn_logits'].shape[1] + idx[1]
        attn_logits = attn_logits[sel_idx]
        spatial_probs = spatial_probs[sel_idx]
        contacting_probs = contacting_probs[sel_idx]
        target_attn_classes = target_attn_classes_o
        target_spatial_classes = target_spatial_classes_o
        target_contacting_classes = target_contacting_classes_o

        target_attn_labels = torch.where(target_attn_classes)[1]
        loss_attn_ce = F.cross_entropy(attn_logits, target_attn_labels)
        loss_spatial_ce = self._neg_loss(spatial_probs, target_spatial_classes, alpha=self.alpha)
        loss_contacting_ce = self._neg_loss(contacting_probs, target_contacting_classes, alpha=self.alpha)
        
        losses = {'loss_attn_ce': loss_attn_ce, 'loss_spatial_ce': loss_spatial_ce, 'loss_contacting_ce': loss_contacting_ce}

        return losses


    def loss_sub_obj_boxes(self, outputs, targets, indices, num_interactions):
        assert 'pred_sub_boxes' in outputs and 'pred_obj_boxes' in outputs
        idx = self._get_src_permutation_idx(indices)
        src_sub_boxes = outputs['pred_sub_boxes'][idx]
        src_obj_boxes = outputs['pred_obj_boxes'][idx]
        target_sub_boxes = torch.cat([t['sub_boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)
        target_obj_boxes = torch.cat([t['obj_boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)

        exist_obj_boxes = (target_obj_boxes != 0).any(dim=1)

        losses = {}
        if src_sub_boxes.shape[0] == 0:
            losses['loss_sub_bbox'] = src_sub_boxes.sum()
            losses['loss_obj_bbox'] = src_obj_boxes.sum()
            losses['loss_sub_giou'] = src_sub_boxes.sum()
            losses['loss_obj_giou'] = src_obj_boxes.sum()
        else:
            loss_sub_bbox = F.l1_loss(src_sub_boxes, target_sub_boxes, reduction='none')
            loss_obj_bbox = F.l1_loss(src_obj_boxes, target_obj_boxes, reduction='none')
            losses['loss_sub_bbox'] = loss_sub_bbox.sum() / num_interactions
            losses['loss_obj_bbox'] = (loss_obj_bbox * exist_obj_boxes.unsqueeze(1)).sum() / (exist_obj_boxes.sum() + 1e-4)
            loss_sub_giou = 1 - torch.diag(generalized_box_iou(box_cxcywh_to_xyxy(src_sub_boxes),
                                                               box_cxcywh_to_xyxy(target_sub_boxes)))
            loss_obj_giou = 1 - torch.diag(generalized_box_iou(box_cxcywh_to_xyxy(src_obj_boxes),
                                                               box_cxcywh_to_xyxy(target_obj_boxes)))
            losses['loss_sub_giou'] = loss_sub_giou.sum() / num_interactions
            losses['loss_obj_giou'] = (loss_obj_giou * exist_obj_boxes).sum() / (exist_obj_boxes.sum() + 1e-4)
        return losses

    def _neg_loss(self, pred, gt, weights=None, alpha=0.25):
        pos_inds = gt.eq(1).float()
        neg_inds = gt.lt(1).float()

        loss = 0

        pos_loss = alpha * torch.log(pred) * torch.pow(1 - pred, 2) * pos_inds
        if weights is not None:
            pos_loss = pos_loss * weights[:-1]

        neg_loss = (1 - alpha) * torch.log(1 - pred) * torch.pow(pred, 2) * neg_inds

        num_pos  = pos_inds.float().sum()
        pos_loss = pos_loss.sum()
        neg_loss = neg_loss.sum()

        if num_pos == 0:
            loss = loss - neg_loss
        else:
            loss = loss - (pos_loss + neg_loss) / num_pos
        return loss

    def _get_src_permutation_idx(self, indices):
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def get_loss(self, loss, outputs, targets, indices, num, **kwargs):
        loss_map = {
            'obj_labels': self.loss_obj_labels,
            'relation_labels': self.loss_relation_labels,
            'sub_obj_boxes': self.loss_sub_obj_boxes,
        }
        assert loss in loss_map, f'do you really want to compute {loss} loss?'
        return loss_map[loss](outputs, targets, indices, num, **kwargs)

    def forward(self, outputs, targets):
        outputs_without_aux = {k: v for k, v in outputs.items() if k != 'aux_outputs'}

        indices = self.matcher(outputs_without_aux, targets)

        num_interactions = sum(len(t['obj_labels']) for t in targets)
        num_interactions = torch.as_tensor([num_interactions], dtype=torch.float, device=next(iter(outputs.values())).device)
        if is_dist_avail_and_initialized():
            torch.distributed.all_reduce(num_interactions)
        num_interactions = torch.clamp(num_interactions / get_world_size(), min=1).item()

        losses = {}
        for loss in self.losses:
            losses.update(self.get_loss(loss, outputs, targets, indices, num_interactions))

        return losses


class PostProcessDSGG(nn.Module):
    def __init__(self):
        super().__init__()

    @torch.no_grad()
    def forward(self, outputs, target_sizes):
        out_obj_logits = outputs['pred_obj_logits']
        out_sub_boxes = outputs['pred_sub_boxes']
        out_obj_boxes = outputs['pred_obj_boxes']
        out_attn_logits = outputs['pred_attn_logits']
        out_spatial_logits = outputs['pred_spatial_logits']
        out_contacting_logits = outputs['pred_contacting_logits']

        assert len(out_obj_logits) == len(target_sizes)
        assert target_sizes.shape[1] == 2

        obj_prob = F.softmax(out_obj_logits, -1)
        obj_scores, obj_labels = obj_prob[:, :, :-1].max(-1)

        attn_probs = out_attn_logits[:, :, :-1].softmax(-1)
        spatial_probs = out_spatial_logits.sigmoid()
        contacting_probs = out_contacting_logits.sigmoid()
        out_boxes = torch.cat([out_sub_boxes, out_obj_boxes], dim=1)

        results = []
        for index in range(len(target_sizes)):
            frame_pred = {}
            frame_pred['pred_scores'] = torch.cat([
                torch.ones(out_sub_boxes.shape[1]),
                obj_scores[index].cpu()
            ]).numpy()
            frame_pred['pred_labels'] = torch.cat([
                torch.ones(out_sub_boxes.shape[1]),
                obj_labels[index].cpu()
            ]).numpy()
            frame_pred['pred_boxes'] = out_boxes[index].cpu().numpy()
            frame_pred['pair_idx'] = torch.cat([
                torch.arange(out_sub_boxes.shape[1])[:, None],
                torch.arange(out_sub_boxes.shape[1], 2 * out_sub_boxes.shape[1])[:, None]
            ], dim=1).cpu().numpy()
            frame_pred['attention_distribution'] = attn_probs[index].cpu().numpy()
            frame_pred['spatial_distribution'] = spatial_probs[index].cpu().numpy()
            frame_pred['contacting_distribution'] = contacting_probs[index].cpu().numpy()

            results.append(frame_pred)
        return results


def build(args):
    num_classes = 36 + 1
    device = torch.device(args.device)

    matcher = build_matcher(args)
    backbone = build_backbone(args)
    cdn = build_cdn(args)

    model = CDNDSGG(
        backbone=backbone,
        transformer=cdn,
        num_obj_classes=num_classes,
        num_queries=args.num_queries,
        args=args
    )

    weight_dict = {}
    weight_dict['loss_obj_ce'] = args.obj_loss_coef
    weight_dict['loss_attn_ce'] = args.rel_loss_coef
    weight_dict['loss_spatial_ce'] = args.rel_loss_coef
    weight_dict['loss_contacting_ce'] = args.rel_loss_coef
    weight_dict['loss_sub_bbox'] = args.bbox_loss_coef
    weight_dict['loss_obj_bbox'] = args.bbox_loss_coef
    weight_dict['loss_sub_giou'] = args.giou_loss_coef
    weight_dict['loss_obj_giou'] = args.giou_loss_coef

    losses = ['obj_labels', 'relation_labels', 'sub_obj_boxes']

    criterion = SetCriterionDSGG(num_classes, args.num_queries, matcher=matcher, weight_dict=weight_dict,
                                 eos_coef=args.eos_coef, losses=losses, args=args)
    criterion.to(device)
    postprocessors = {'dsgg': PostProcessDSGG()}

    return model, criterion, postprocessors
