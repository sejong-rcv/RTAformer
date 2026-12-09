import copy
import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn, Tensor


class RMSNormNoAffine(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        rms = torch.sqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        y = x_fp32 / rms
        return y.to(dtype=x.dtype)


class DeltaScaleGate(nn.Module):
    def __init__(self, hidden: int = 64, beta: float = 1.0):
        super().__init__()
        self.beta = beta
        self.mlp = nn.Sequential(
            nn.Linear(1, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        z = torch.log1p(r.float())
        a = self.mlp(z)
        g = 1.0 + self.beta * torch.tanh(a)
        return g


class DeltaProjector(nn.Module):
    def __init__(self, d_model: int, init_eps: float = 1e-3):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_model, bias=False)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_model, d_model, bias=False)

        self.init_eps = init_eps
        self._init_weights()

    def _init_weights(self):
        nn.init.kaiming_uniform_(self.fc1.weight, a=math.sqrt(5))
        nn.init.zeros_(self.fc2.weight)
        with torch.no_grad():
            eye = torch.eye(self.fc2.weight.shape[0], dtype=self.fc2.weight.dtype, device=self.fc2.weight.device)
            self.fc2.weight.add_(self.init_eps * eye)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class CDN(nn.Module):
    def __init__(self, d_model=512, nhead=8, num_encoder_layers=6,
                 num_dec_layers_hopd=6, num_dec_layers_interaction=6,
                 num_ref_frames=4, dim_feedforward=2048, dropout=0.1,
                 activation="relu", return_intermediate_dec=False, args=None):
        super().__init__()
        encoder_layer = TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout, activation)
        self.encoder = TransformerEncoder(encoder_layer, num_encoder_layers, None)

        decoder_layer = TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout, activation)
        decoder_norm = nn.LayerNorm(d_model)
        self.decoder = TransformerDecoder(decoder_layer, num_dec_layers_hopd, decoder_norm,
                                          return_intermediate=return_intermediate_dec)

        interaction_decoder_layer = TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout, activation)
        interaction_decoder_norm = nn.LayerNorm(d_model)
        self.interaction_decoder = TransformerDecoder(interaction_decoder_layer, num_dec_layers_interaction,
                                                      interaction_decoder_norm,
                                                      return_intermediate=return_intermediate_dec)

        self.ins_temporal_layers = nn.ModuleList([
            TemporalQueryEncoderLayer(d_model, dim_feedforward, dropout, activation, nhead)
            for _ in range(3)
        ])
        self.rel_temporal_layers = nn.ModuleList([
            TemporalQueryEncoderLayer(d_model, dim_feedforward, dropout, activation, nhead)
            for _ in range(3)
        ])

        self.delta_eps = 1e-6
        self.delta_g_clip = 2.0
        self.temporal_rel_delta_dir_norm = RMSNormNoAffine(d_model, eps=self.delta_eps)
        self.temporal_rel_delta_scale_gate = DeltaScaleGate(hidden=64, beta=1.0)

        self.temporal_rel_delta_gamma_max = 0.2
        gamma0 = 0.1
        self.temporal_rel_delta_gamma_logit = nn.Parameter(
            torch.tensor(math.log(gamma0 / (self.temporal_rel_delta_gamma_max - gamma0)), dtype=torch.float32)
        )
        self.temporal_rel_delta_projector = DeltaProjector(d_model, init_eps=1e-3)

        self.temporal_rel_prm_delta_eta = 0.05
        self.temporal_rel_prm_delta_clip = 5.0

        self._reset_parameters()

        self.d_model = d_model
        self.nhead = nhead
        self.num_ref_frames = num_ref_frames
        self.num_queries = args.num_queries

    def _reset_parameters(self):
        for name, p in self.named_parameters():
            if ('temporal_rel_delta_projector' in name) or ('temporal_rel_delta_scale_gate' in name):
                continue
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, src, mask, query_embed, pos_embed, class_embed_dict=None):
        obj_class_embed = class_embed_dict['obj_class_embed']
        attn_class_embed = class_embed_dict['attn_class_embed']
        spatial_class_embed = class_embed_dict['spatial_class_embed']
        contacting_class_embed = class_embed_dict['contacting_class_embed']

        assert src.dim() == 5, f"Expected 5D input [N, B, C, H, W], got {src.shape}"
        num_frames, bs, c, h, w = src.shape
        assert num_frames == self.num_ref_frames + 1, f"Expected {self.num_ref_frames+1} frames, got {num_frames}"

        src_flat = src.reshape(num_frames * bs, c, h, w)
        mask_flat = mask.reshape(num_frames * bs, h, w)
        pos_flat = pos_embed.reshape(num_frames * bs, c, h, w)

        src_input = src_flat.flatten(2).permute(2, 0, 1)
        pos_input = pos_flat.flatten(2).permute(2, 0, 1)
        mask_input = mask_flat.flatten(1)

        query_embed_input = query_embed.unsqueeze(1).repeat(1, num_frames * bs, 1)
        tgt = torch.zeros_like(query_embed_input)

        memory = self.encoder(src_input, src_key_padding_mask=mask_input, pos=pos_input)

        hopd_out, ins_attn_weight = self.decoder(
            tgt, memory,
            memory_key_padding_mask=mask_input,
            pos=pos_input,
            query_pos=query_embed_input
        )

        last_ins_hs = hopd_out[-1].transpose(0, 1)
        last_ins_hs = last_ins_hs.view(num_frames, bs, self.num_queries, self.d_model).transpose(0, 1)

        cur_ins_hs = last_ins_hs[:, 0, :, :]
        ref_ids = list(range(1, num_frames))
        ref_ins_hs = last_ins_hs[:, ref_ids, :, :]
        ref_concat_hs = ref_ins_hs.flatten(1, 2)

        interaction_query_embed = hopd_out[-1]
        interaction_tgt = torch.zeros_like(interaction_query_embed)

        interaction_decoder_out, rel_attn_weight = self.interaction_decoder(
            interaction_tgt, memory,
            memory_key_padding_mask=mask_input,
            pos=pos_input,
            query_pos=interaction_query_embed
        )

        last_rel_hs = interaction_decoder_out[-1].transpose(0, 1)
        last_rel_hs = last_rel_hs.view(num_frames, bs, self.num_queries, self.d_model).transpose(0, 1)

        cur_rel_hs = last_rel_hs[:, 0, :, :]
        ref_rel_hs = last_rel_hs[:, ref_ids, :, :]
        ref_concat_rel_hs = ref_rel_hs.flatten(1, 2)

        prev_slot = self.num_ref_frames // 2 - 1

        prev_rel_hs = ref_rel_hs[:, prev_slot, :, :]
        raw_delta = cur_rel_hs - prev_rel_hs

        delta_dir = self.temporal_rel_delta_dir_norm(raw_delta)
        delta_dir_proj = self.temporal_rel_delta_projector(delta_dir)

        raw_delta_fp32 = raw_delta.float()
        r = torch.sqrt(raw_delta_fp32.pow(2).mean(dim=-1, keepdim=True) + self.delta_eps)

        g = self.temporal_rel_delta_scale_gate(r)
        g = torch.clamp(g, min=0.0, max=self.delta_g_clip)

        scale = r * g

        gamma = self.temporal_rel_delta_gamma_max * torch.sigmoid(self.temporal_rel_delta_gamma_logit)

        prev_ins_hs = ref_ins_hs[:, prev_slot, :, :]

        cur_prob = obj_class_embed(cur_ins_hs).float().softmax(-1)[..., :-1].max(-1)[0].unsqueeze(-1)
        prev_prob = obj_class_embed(prev_ins_hs).float().softmax(-1)[..., :-1].max(-1)[0].unsqueeze(-1)

        soft_gate = torch.sqrt(cur_prob * prev_prob + 1e-9)

        alpha = 0.05
        conf_gate = ( (1.0 - alpha) * soft_gate + alpha ).detach()

        inj_scale = (gamma * conf_gate * scale)
        inj = inj_scale.to(dtype=cur_rel_hs.dtype) * delta_dir_proj
        cur_rel_hs = cur_rel_hs + inj

        temporal_weights_dict = {}

        eps = 1e-6

        with torch.no_grad():
            ref_obj_logits_fp32 = obj_class_embed(ref_concat_hs).float()
            ref_obj_prob = ref_obj_logits_fp32.softmax(-1)[..., :-1].max(-1)[0]

            ref_attn_logits_fp32 = attn_class_embed(ref_concat_rel_hs).float()
            ref_attn_prob = ref_attn_logits_fp32.softmax(-1)[..., :-1].max(-1)[0]

            ref_spatial_logits_fp32 = spatial_class_embed(ref_concat_rel_hs).float()
            ref_spatial_prob = ref_spatial_logits_fp32.sigmoid().max(-1)[0]

            ref_contacting_logits_fp32 = contacting_class_embed(ref_concat_rel_hs).float()
            ref_contacting_prob = ref_contacting_logits_fp32.sigmoid().max(-1)[0]

            score_ins = torch.log(ref_obj_prob.clamp_min(eps))

            score_rel = (
                torch.log(ref_obj_prob.clamp_min(eps))
                + torch.log(ref_attn_prob.clamp_min(eps))
                + torch.log(ref_spatial_prob.clamp_min(eps))
                + torch.log(ref_contacting_prob.clamp_min(eps))
            )

            scale_q = scale.squeeze(-1).float()
            cur_obj_prob = obj_class_embed(cur_ins_hs).float().softmax(-1)[..., :-1].max(-1)[0]
            scale_q = scale_q * cur_obj_prob
            scale_q = scale_q / (scale_q.mean(dim=1, keepdim=True) + 1e-6)
            scale_q = torch.clamp(scale_q, min=0.0, max=self.temporal_rel_prm_delta_clip)
            scale_cand = scale_q.unsqueeze(1).repeat(1, self.num_ref_frames, 1).reshape(scale_q.shape[0], -1)
            score_rel = score_rel + torch.log1p(self.temporal_rel_prm_delta_eta * scale_cand)

        score_ins = score_ins.detach()
        score_rel = score_rel.detach()

        topk_per_ref = [80, 50, 30]

        num_cands = score_ins.shape[1]

        for i, per_ref in enumerate(topk_per_ref):
            k = int(per_ref * self.num_ref_frames)
            k = max(1, min(k, num_cands))

            _, topk_idx_ins = torch.topk(score_ins, k=k, dim=1)
            gather_idx_ins = topk_idx_ins.unsqueeze(-1).repeat(1, 1, self.d_model)
            ref_input_ins = torch.gather(ref_concat_hs, 1, gather_idx_ins)

            cur_ins_hs, weights_ins = self.ins_temporal_layers[i](
                cur_ins_hs.transpose(0, 1),
                ref_input_ins.transpose(0, 1)
            )
            cur_ins_hs = cur_ins_hs.transpose(0, 1)
            temporal_weights_dict[f'ins_layer{i+1}'] = weights_ins

            _, topk_idx_rel = torch.topk(score_rel, k=k, dim=1)
            gather_idx_rel = topk_idx_rel.unsqueeze(-1).repeat(1, 1, self.d_model)
            ref_input_rel = torch.gather(ref_concat_rel_hs, 1, gather_idx_rel)

            cur_rel_hs, weights_rel = self.rel_temporal_layers[i](
                cur_rel_hs.transpose(0, 1),
                ref_input_rel.transpose(0, 1)
            )
            cur_rel_hs = cur_rel_hs.transpose(0, 1)
            temporal_weights_dict[f'rel_layer{i+1}'] = weights_rel

        final_ins_hs = cur_ins_hs
        final_rel_hs = cur_rel_hs

        target_batch_indices = torch.arange(bs, device=src.device)

        target_ins_attn = ins_attn_weight[target_batch_indices].view(bs, self.num_queries, h, w)
        target_rel_attn = rel_attn_weight[target_batch_indices].view(bs, self.num_queries, h, w)

        target_memory = memory[:, target_batch_indices, :].permute(1, 2, 0).view(bs, c, h, w)

        return final_ins_hs, final_rel_hs, target_ins_attn, target_rel_attn, target_memory, temporal_weights_dict


class TransformerEncoder(nn.Module):
    def __init__(self, encoder_layer, num_layers, norm=None):
        super().__init__()
        self.layers = _get_clones(encoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm

    def forward(self, src,
                mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None):
        output = src

        for layer in self.layers:
            output = layer(output, src_mask=mask,
                           src_key_padding_mask=src_key_padding_mask, pos=pos)

        if self.norm is not None:
            output = self.norm(output)

        return output


class TransformerDecoder(nn.Module):

    def __init__(self, decoder_layer, num_layers, norm=None, return_intermediate=False):
        super().__init__()
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm
        self.return_intermediate = return_intermediate

    def forward(self, tgt, memory,
                tgt_mask: Optional[Tensor] = None,
                memory_mask: Optional[Tensor] = None,
                tgt_key_padding_mask: Optional[Tensor] = None,
                memory_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None,
                query_pos: Optional[Tensor] = None):
        output = tgt
        intermediate = []
        last_attn_weight = None

        for layer in self.layers:
            output, attn_weight = layer(output, memory, tgt_mask=tgt_mask,
                                        memory_mask=memory_mask,
                                        tgt_key_padding_mask=tgt_key_padding_mask,
                                        memory_key_padding_mask=memory_key_padding_mask,
                                        pos=pos, query_pos=query_pos)
            last_attn_weight = attn_weight
            if self.return_intermediate:
                intermediate.append(self.norm(output))

        if self.norm is not None:
            output = self.norm(output)
            if self.return_intermediate:
                intermediate.pop()
                intermediate.append(output)

        if self.return_intermediate:
            return torch.stack(intermediate), last_attn_weight

        return output, last_attn_weight


class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1, activation="relu"):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward(self, src,
                src_mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None):
        q = k = self.with_pos_embed(src, pos)
        src2 = self.self_attn(q, k, value=src, attn_mask=src_mask,
                              key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        return src


class TransformerDecoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1, activation="relu"):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward(self, tgt, memory,
                tgt_mask: Optional[Tensor] = None,
                memory_mask: Optional[Tensor] = None,
                tgt_key_padding_mask: Optional[Tensor] = None,
                memory_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None,
                query_pos: Optional[Tensor] = None):
        q = k = self.with_pos_embed(tgt, query_pos)
        tgt2 = self.self_attn(q, k, value=tgt, attn_mask=tgt_mask,
                              key_padding_mask=tgt_key_padding_mask)[0]
        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)
        tgt2, attn_weight = self.multihead_attn(query=self.with_pos_embed(tgt, query_pos),
                                                key=self.with_pos_embed(memory, pos),
                                                value=memory, attn_mask=memory_mask,
                                                key_padding_mask=memory_key_padding_mask)
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm3(tgt)
        return tgt, attn_weight


class TemporalQueryEncoderLayer(nn.Module):
    def __init__(self, d_model=256, d_ffn=1024, dropout=0.1, activation="relu", n_heads=8):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        self.linear1 = nn.Linear(d_model, d_ffn)
        self.activation = _get_activation_fn(activation)
        self.dropout3 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ffn, d_model)
        self.dropout4 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d_model)

    def forward_ffn(self, tgt):
        tgt2 = self.linear2(self.dropout3(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout4(tgt2)
        tgt = self.norm3(tgt)
        return tgt

    def forward(self, query, ref_query):
        tgt2 = self.self_attn(query, query, query)[0]
        tgt = query + self.dropout2(tgt2)
        tgt = self.norm2(tgt)

        tgt2, attn_weights = self.cross_attn(tgt, ref_query, ref_query, need_weights=True)

        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)

        tgt = self.forward_ffn(tgt)

        return tgt, attn_weights


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


def build_cdn(args):
    return CDN(
        d_model=args.hidden_dim,
        dropout=args.dropout,
        nhead=args.nheads,
        dim_feedforward=args.dim_feedforward,
        num_encoder_layers=args.enc_layers,
        num_dec_layers_hopd=args.dec_layers_hopd,
        num_dec_layers_interaction=args.dec_layers_interaction,
        num_ref_frames=args.num_ref_frames,
        return_intermediate_dec=True,
        args=args
    )


def _get_activation_fn(activation):
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise RuntimeError(F"activation should be relu/gelu, not {activation}.")
