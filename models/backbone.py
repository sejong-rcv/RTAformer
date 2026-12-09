from collections import OrderedDict
from typing import Dict, List

import timm
import torch
import torch.nn.functional as F
from torch import nn

from util.misc import NestedTensor
from .position_encoding import build_position_encoding


class VitBackboneDINO(nn.Module):
    def __init__(self, model_name: str = "vit_base_patch14_dinov2", weights: str = ''):
        super().__init__()
        overlay = dict(file=weights) if weights else None
        self.model = timm.create_model(model_name, pretrained=True, num_classes=0, global_pool='',
                                       pretrained_cfg_overlay=overlay)

        embed_dim = getattr(self.model, 'embed_dim', None)
        assert embed_dim is not None, f"timm {model_name}: failed to extract embed_dim"
        self.num_channels = embed_dim

        for name, p in self.model.named_parameters():
            p.requires_grad_(False)

        pe = getattr(self.model, 'patch_embed', None)
        assert pe is not None, "need ViT patch_embed."
        self.patch_size = pe.patch_size if isinstance(pe.patch_size, int) else pe.patch_size[0]

        if hasattr(self.model, "set_grad_checkpointing"):
            self.model.set_grad_checkpointing(True)

    def forward(self, tensor_list: NestedTensor) -> Dict[str, NestedTensor]:
        self.model.train(False)

        x, in_mask = tensor_list.tensors, tensor_list.mask
        B, _, H, W = x.shape

        with torch.no_grad():
            patches = self.model.forward_features(x)

        patches = patches[:, 1:, :]

        B, N, C = patches.shape
        Hp = H // self.patch_size
        Wp = W // self.patch_size
        feat = patches.permute(0, 2, 1).contiguous().view(B, C, Hp, Wp)

        assert in_mask is not None
        mask = F.interpolate(
            in_mask.unsqueeze(1).float(),
            size=(Hp, Wp),
            mode='nearest'
        ).squeeze(1).to(torch.bool)

        return OrderedDict([("0", NestedTensor(feat, mask))])


class Joiner(nn.Sequential):
    def __init__(self, backbone, position_embedding):
        super().__init__(backbone, position_embedding)

    def forward(self, tensor_list: NestedTensor):
        xs = self[0](tensor_list)
        out: List[NestedTensor] = []
        pos = []
        for name, x in xs.items():
            out.append(x)
            pos.append(self[1](x).to(x.tensors.dtype))
        return out, pos


def build_backbone(args):
    position_embedding = build_position_encoding(args)
    vit = VitBackboneDINO(model_name=args.backbone, weights=args.backbone_weights)
    model = Joiner(vit, position_embedding)
    model.num_channels = vit.num_channels
    return model
