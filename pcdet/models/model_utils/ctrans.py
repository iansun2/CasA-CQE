import torch.nn as nn
import pdb
import torch
import numpy as np
from numpy import *
import torch.nn.functional as F
from typing import Optional, List
from torch import Tensor
import copy
from copy import deepcopy
from ...utils import common_utils, spconv_utils

class PositionalEmbedding(nn.Module):
    def __init__(self, demb=256):
        super(PositionalEmbedding, self).__init__()

        self.demb = demb

        inv_freq = 1 / (10000 ** (torch.arange(0.0, demb, 2.0) / demb))
        self.register_buffer('inv_freq', inv_freq)

    # pos_seq =  pos_seq = torch.arange(seq_len-1, -1, -1.0)
    def forward(self, pos_seq, batch_size=2):
        sinusoid_inp = torch.ger(pos_seq, self.inv_freq)
        pos_emb = torch.cat([sinusoid_inp.sin(), sinusoid_inp.cos()], dim=-1)

        if batch_size is not None:
            return pos_emb[:, None, :].expand(-1, batch_size, -1)
        else:
            return pos_emb[:, None, :]



class AdvancedDeformableCrossAttention(nn.Module):
    def __init__(self, hidden_dim, num_heads=4, max_samples=3, max_rel_pos=2, use_rel_pos_bias=True):
        """
        hidden_dim: 特征维度
        num_heads: 注意力头数 M
        max_samples: “最大的采样点数”（因为 seq_len ≤ 3，就设为 3）
        max_rel_pos: 用于初始化 bias_table，可以设为 max_samples−1
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.max_samples = max_samples          # 比如 3
        self.max_rel_pos = max_rel_pos          # 比如 2
        self.use_rel_pos_bias = use_rel_pos_bias  # False reproduces the old code (bias identically 0)
        self.pos_dim = 8

        # --- 模块定义 ---
        self.pos_en = PositionalEmbedding(self.pos_dim)
        self.Q_linear = nn.Linear(hidden_dim + self.pos_dim, hidden_dim)
        self.K_linear = nn.Linear(hidden_dim + self.pos_dim, hidden_dim)
        self.V_linear = nn.Linear(hidden_dim + self.pos_dim, hidden_dim)

        # 让 offset_linear 输出形状 [B, num_heads * max_samples]
        self.offset_linear = nn.Linear(hidden_dim, num_heads * max_samples)

        self.out_linear = nn.Linear(hidden_dim, hidden_dim)
        # bias_table 大小为 2 * max_rel_pos + 1
        self.bias_table = nn.Parameter(torch.zeros(2 * max_rel_pos + 1))

        # 缓存 pos_embedding 和 batch_indices
        self.register_buffer('cached_seq_len', torch.tensor(-1, dtype=torch.long))
        self.cached_pos_base = None      # 形如 [seq_len, 1, pos_dim]
        self.register_buffer('cached_batch_size', torch.tensor(-1, dtype=torch.long))
        self.cached_batch_idx = None     # 形如 [batch_size, K]

    def forward(self, inputs, Q_in, part_scores=None):
        """
        inputs: [seq_len, batch_size, hidden_dim]
        Q_in:   [1,       batch_size, hidden_dim]
        """
        seq_len, batch_size, _ = inputs.size()
        device = inputs.device

        # ---------------------------------------
        # 1) 计算 Positional Embedding，并做缓存
        # ---------------------------------------
        if self.cached_pos_base is None or self.cached_seq_len.item() != seq_len:
            # pos_idx = [0,1,...,seq_len−1]
            pos_idx = torch.arange(seq_len, device=device)
            # 得到形状 [seq_len, 1, pos_dim]
            self.cached_pos_base = self.pos_en(pos_idx, batch_size=1)
            self.cached_seq_len = torch.tensor(seq_len, dtype=torch.long, device=device)

        # expand → [seq_len, batch_size, pos_dim]
        pos_input = self.cached_pos_base.expand(-1, batch_size, -1)

        # Q_in 对应 pos index = seq_len（当作“第 seq_len 个位置”）
        if (not hasattr(self, 'cached_pos_Q_base')) or self.cached_pos_Q_base_seq_len != seq_len:
            pos_Q_idx = torch.tensor([seq_len], device=device)  # 单元素
            self.cached_pos_Q_base = self.pos_en(pos_Q_idx, batch_size=1)  # [1,1,pos_dim]
            self.cached_pos_Q_base_seq_len = seq_len

        # expand → [1, batch_size, pos_dim]
        pos_Q = self.cached_pos_Q_base.expand(-1, batch_size, -1)

        # 拼接到原始 inputs
        # inputs_pos: [seq_len, batch_size, hidden_dim+pos_dim]
        inputs_pos = torch.cat([inputs, pos_input], dim=-1)
        # Q_in_pos: [1, batch_size, hidden_dim+pos_dim]
        Q_in_pos   = torch.cat([Q_in, pos_Q], dim=-1)

        # ---------------------------------------
        # 2) 计算 Q、K、V
        # ---------------------------------------
        # Q_in_pos → z_q:  [batch_size, hidden_dim]
        z_q = self.Q_linear(Q_in_pos).squeeze(0)

        # inputs_pos → K,V (暂不拆多头)
        # k: [B, seq_len, hidden_dim], v: [B, seq_len, hidden_dim]
        k = self.K_linear(inputs_pos).permute(1, 0, 2)
        v = self.V_linear(inputs_pos).permute(1, 0, 2)

        # 每个 head 的维度
        C_per_head = self.hidden_dim // self.num_heads

        # reshape k, v → [B, M, seq_len, C_per_head]
        k = k.view(batch_size, seq_len, self.num_heads, C_per_head).permute(0, 2, 1, 3)
        v = v.view(batch_size, seq_len, self.num_heads, C_per_head).permute(0, 2, 1, 3)

        # z_q → q: [B, M, 1, C_per_head]
        q = z_q.view(batch_size, self.num_heads, C_per_head).unsqueeze(2)

        # ---------------------------------------
        # 3) 计算 raw_offsets，然后根据 seq_len 决定要用多少个插值点 K
        # ---------------------------------------
        # raw_offsets 先做一次线性变换，形状 [B, num_heads * max_samples]
        raw_offsets = self.offset_linear(z_q) \
                          .view(batch_size, self.num_heads, self.max_samples)  # [B, M, max_samples]

        # 令 K = max(seq_len−1, 1)
        K = seq_len - 1 if seq_len > 1 else 1

        # 只取前 K 个偏移值
        raw_offsets = raw_offsets[:, :, :K]  # [B, M, K]

        # 把 raw_offsets 通过 tanh 映射到 (−1, +1)，再转到 [0,1]
        # 当 seq_len=1 时，后面会强制把 offset_mapped=0
        tanh_off = torch.tanh(raw_offsets)  # [B, M, K], 范围 (−1,+1)
        # 先映射到 [0,1]
        offset_mapped = (tanh_off + 1.0) * 0.5  # [B, M, K], ∈(0,1)

        # 如果 seq_len=1，要让所有 offset_mapped=0
        if seq_len == 1:
            offset_mapped = offset_mapped * 0.0  # 直接置 0

        # base_indices 代表要插值的“左侧整数”：
        # 当 seq_len=1 时，K=1，i=0
        # 当 seq_len=2 时，K=1，i=0   （只插第 0↔1）
        # 当 seq_len=3 时，K=2，i∈{0,1}   （插 0↔1 和 1↔2）
        base_i = torch.arange(K, device=device, dtype=torch.float32).view(1, 1, K)  # [1,1,K]

        # 实际浮点采样位置 s = base_i + offset_mapped ∈ [i, i+1]
        # 例如 seq_len=2→K=1→base_i=[0]→s ∈ [0,1]
        #      seq_len=3→K=2→base_i=[0,1]→s0∈[0,1], s1∈[1,2]
        s = base_i + offset_mapped  # [B, M, K]

        # ---------------------------------------
        # 4) floor/ceil + clamp + 插值
        # ---------------------------------------
        floor_s = torch.floor(s).long()  # [B, M, K]
        ceil_s  = torch.ceil(s).long()   # [B, M, K]
        # clamp 到合法的 [0, seq_len−1] 范围
        floor_s_clamped = torch.clamp(floor_s, 0, seq_len - 1)  # [B, M, K]
        ceil_s_clamped  = torch.clamp(ceil_s,  0, seq_len - 1)  # [B, M, K]

        # 计算线性插值权重 alpha, beta
        alpha = (ceil_s.to(s.dtype) - s).clamp(min=0.0, max=1.0)  # [B, M, K]
        beta  = (s - floor_s.to(s.dtype)).clamp(min=0.0, max=1.0)  # [B, M, K]

        # 如果 floor_s == ceil_s，就说明 s 正好是整数
        is_int = (floor_s == ceil_s)  # [B, M, K]
        alpha = torch.where(is_int, torch.ones_like(alpha), alpha)
        beta  = torch.where(is_int, torch.zeros_like(beta),  beta)

        weight_floor = alpha.unsqueeze(-1)  # [B, M, K, 1]
        weight_ceil  = beta.unsqueeze(-1)   # [B, M, K, 1]

        # ---------------------------------------
        # 5) 计算 batch_indices，只要是 [0..B−1] 重复 K 次
        # ---------------------------------------
        if self.cached_batch_idx is None or self.cached_batch_size.item() != batch_size:
            base_idx = torch.arange(batch_size, device=device).view(-1, 1)  # [B,1]
            self.cached_batch_idx = base_idx.expand(-1, K)                 # [B,K]
            self.cached_batch_size = torch.tensor(batch_size, dtype=torch.long, device=device)

        batch_indices = self.cached_batch_idx  # [B, K]

        # ---------------------------------------
        # 6) 根据 floor_s_clamped, ceil_s_clamped 做 gather，得到 sampled_k, sampled_v
        # ---------------------------------------
        # floor_s_clamped: [B, M, K] → expand 到 [B, M, K, C_per_head]
        floor_idx_expanded = floor_s_clamped.unsqueeze(-1).expand(-1, -1, -1, C_per_head)  # [B, M, K, C//M]
        ceil_idx_expanded  = ceil_s_clamped.unsqueeze(-1).expand(-1, -1, -1, C_per_head)   # [B, M, K, C//M]

        # 从 k, v（[B, M, seq_len, C_per_head]）里采样
        sampled_k_floor = torch.gather(k, 2, floor_idx_expanded)  # [B, M, K, C//M]
        sampled_k_ceil  = torch.gather(k, 2, ceil_idx_expanded)   # [B, M, K, C//M]
        sampled_v_floor = torch.gather(v, 2, floor_idx_expanded)  # [B, M, K, C//M]
        sampled_v_ceil  = torch.gather(v, 2, ceil_idx_expanded)   # [B, M, K, C//M]

        # 插值得到 final sampled_k, sampled_v
        sampled_k = weight_floor * sampled_k_floor + weight_ceil * sampled_k_ceil  # [B, M, K, C//M]
        sampled_v = weight_floor * sampled_v_floor + weight_ceil * sampled_v_ceil  # [B, M, K, C//M]

        # ---------------------------------------
        # 7) 计算 attention logits：把 B×M 作为一个大 batch
        # ---------------------------------------
        bmm_batch = batch_size * self.num_heads
        q_flat         = q.view(bmm_batch, 1, C_per_head)            # [B*M, 1, C//M]
        sampled_k_flat = sampled_k.view(bmm_batch, K, C_per_head)     # [B*M, K, C//M]
        att_logits     = torch.bmm(q_flat, sampled_k_flat.transpose(1, 2))  # [B*M, 1, K]
        att_logits     = att_logits / (C_per_head ** 0.5)
        att_logits     = att_logits.view(batch_size, self.num_heads, 1, K)   # [B, M, 1, K]

        # ---------------------------------------
        # 8) 相对位置 bias（范围最大 ±(seq_len−1)），clamp 到 [-max_rel_pos, +max_rel_pos]
        # ---------------------------------------
        # rel_pos = s - base_i
        rel_pos = s - base_i  # [B, M, K]
        # 先 clamp 到 [−max_rel_pos, +max_rel_pos]
        rel_pos_clamped = torch.clamp(rel_pos, -self.max_rel_pos, self.max_rel_pos)
        # keep the index fractional: truncating it with .long() made floor == ceil, so both interpolation
        # weights were 0, the bias was always 0 and bias_table never received a gradient
        index = rel_pos_clamped + self.max_rel_pos  # shift→[0, 2*max_rel_pos], float
        floor_f = torch.floor(index)
        floor_index_clamped = torch.clamp(floor_f.long(), 0, 2 * self.max_rel_pos)
        ceil_index_clamped = torch.clamp(floor_f.long() + 1, 0, 2 * self.max_rel_pos)

        bias_floor = self.bias_table[floor_index_clamped]  # [B, M, K]
        bias_ceil  = self.bias_table[ceil_index_clamped]   # [B, M, K]
        weight_c_rb = index - floor_f                      # [B, M, K], weight of the upper entry
        bias = (1.0 - weight_c_rb) * bias_floor + weight_c_rb * bias_ceil  # [B, M, K]
        if not self.use_rel_pos_bias:
            bias = bias * 0.0  # keep bias_table in the graph (zero grad) as in the old code, so DDP sees no unused params

        att_logits = att_logits + bias.unsqueeze(2)  # [B, M, 1, K]

        # ---------------------------------------
        # 9) Softmax + weighted sum 得到输出
        # ---------------------------------------
        att_weights = F.softmax(att_logits, dim=-1)  # [B, M, 1, K]
        att_weights_flat = att_weights.view(bmm_batch, 1, K)                # [B*M, 1, K]
        sampled_v_flat   = sampled_v.view(bmm_batch, K, C_per_head)         # [B*M, K, C//M]
        output_flat      = torch.bmm(att_weights_flat, sampled_v_flat)      # [B*M, 1, C//M]

        output = output_flat.view(batch_size, self.num_heads, 1, C_per_head)    # [B, M, 1, C//M]
        output = output.squeeze(2)                                              # [B, M, C//M]
        output = output.permute(0, 2, 1).contiguous().view(batch_size, self.hidden_dim)  # [B, hidden_dim]

        # 最后再做一层线性映射
        out = self.out_linear(output)  # [B, hidden_dim]
        return out.unsqueeze(0)        # [1, B, hidden_dim]

class CrossAttention(nn.Module):

    def __init__(self, hidden_dim):
        super(CrossAttention, self).__init__()

        self.hidden_dim = hidden_dim
        self.pos_dim = 8

        self.pos_en = PositionalEmbedding(self.pos_dim)

        self.Q_linear = nn.Linear(hidden_dim+self.pos_dim, hidden_dim, bias=False)
        self.K_linear = nn.Linear(hidden_dim+self.pos_dim, hidden_dim, bias=False)
        self.V_linear = nn.Linear(hidden_dim+self.pos_dim, hidden_dim, bias=False)

        self.att = nn.MultiheadAttention(hidden_dim, 4)


    def forward(self, inputs, Q_in): # N,B,C

        batch_size = inputs.shape[1]
        seq_len = inputs.shape[0]

        pos_input = torch.from_numpy(np.arange(seq_len)+1).cuda()
        pos_input = self.pos_en(pos_input, batch_size)
        inputs_pos = torch.cat([inputs, pos_input], -1)

        pos_Q = torch.from_numpy(np.array([seq_len])).cuda()
        pos_Q = self.pos_en(pos_Q, batch_size)

        Q_in_pos = torch.cat([Q_in, pos_Q], -1)

        Q = self.Q_linear(Q_in_pos)
        K = self.K_linear(inputs_pos)
        V = self.V_linear(inputs_pos)

        out = self.att(Q, K, V)

        return out[0]

class Attention_Layer(nn.Module):

    def __init__(self, hidden_dim):
        super(Attention_Layer, self).__init__()

        self.hidden_dim = hidden_dim

        self.Q_linear = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.K_linear = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.V_linear = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(self, inputs):


        Q = self.Q_linear(inputs)
        K = self.K_linear(inputs).permute(0, 2, 1)
        V = self.V_linear(inputs)

        alpha = torch.matmul(Q, K)

        alpha = F.softmax(alpha, dim=2)

        out = torch.matmul(alpha, V)

        out = torch.mean(out, -2)

        return out


def gen_sample_grid(rois, grid_size=7, grid_offsets=(0, 0), spatial_scale=1.):
    faked_features = rois.new_ones((grid_size, grid_size))
    N = rois.shape[0]
    dense_idx = faked_features.nonzero()  # (N, 2) [x_idx, y_idx]
    dense_idx = dense_idx.repeat(N, 1, 1).float()  # (B, 7 * 7, 2)

    local_roi_size = rois.view(N, -1)[:, 3:5]
    local_roi_grid_points = (dense_idx ) / (grid_size-1) * local_roi_size.unsqueeze(dim=1) \
                      - (local_roi_size.unsqueeze(dim=1) / 2)  # (B, 7 * 7, 2)

    ones = torch.ones_like(local_roi_grid_points[..., 0:1])
    local_roi_grid_points = torch.cat([local_roi_grid_points, ones], -1)

    global_roi_grid_points = common_utils.rotate_points_along_z(
        local_roi_grid_points.clone(), rois[:, 6]
    ).squeeze(dim=1)
    global_center = rois[:, 0:3].clone()
    global_roi_grid_points += global_center.unsqueeze(dim=1)

    x = global_roi_grid_points[..., 0:1]
    y = global_roi_grid_points[..., 1:2]

    x = (x.permute(1, 2, 0).contiguous() + grid_offsets[0]) * spatial_scale
    y = (y.permute(1, 2, 0).contiguous() + grid_offsets[1]) * spatial_scale

    return x.view(grid_size**2, -1), y.view(grid_size**2, -1)

def bilinear_interpolate_torch_gridsample(image, samples_x, samples_y):
    C, H, W = image.shape
    image = image.unsqueeze(1)  # change to:  C x 1 x H x W        C,K,1,2   C,K,1,1

    samples_x = samples_x.unsqueeze(2)
    samples_x = samples_x.unsqueeze(3)# 49,K,1,1
    samples_y = samples_y.unsqueeze(2)
    samples_y = samples_y.unsqueeze(3)

    samples = torch.cat([samples_x, samples_y], 3)
    samples[:, :, :, 0] = (samples[:, :, :, 0] / W)  # normalize to between  0 and 1

    samples[:, :, :, 1] = (samples[:, :, :, 1] / H)  # normalize to between  0 and 1
    samples = samples * 2 - 1  # normalize to between -1 and 1  # 49,K,1,2

    return torch.nn.functional.grid_sample(image, samples, align_corners=False)



class MLP(nn.Module):
    """ Very simple multi-layer perceptron (also called FFN)"""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))
        self.init_weights()


    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x

    def init_weights(self):
        init_func = nn.init.xavier_normal_
        for module_list in [self.layers]:
            for m in module_list.modules():
                if isinstance(m, nn.Linear):
                    init_func(m.weight)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)

def MLP_v2(channels: list, do_bn=True):
    """ Multi-layer perceptron """
    n = len(channels)
    layers = []
    for i in range(1, n):
        layers.append(
            nn.Conv1d(channels[i - 1], channels[i], kernel_size=1, bias=True))
        if i < (n-1):
            if do_bn:
                layers.append(nn.BatchNorm1d(channels[i]))
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)

class Transformer(nn.Module):

    def __init__(self, d_model=512, nhead=8, num_encoder_layers=6,
                 num_decoder_layers=6, dim_feedforward=2048, dropout=0.1,
                 activation="relu", normalize_before=False,
                 return_intermediate_dec=False):
        super().__init__()

        encoder_layer = TransformerEncoderLayer(d_model, nhead, dim_feedforward,
                                                dropout, activation, normalize_before)
        encoder_norm = nn.LayerNorm(d_model) if normalize_before else None
        self.encoder = TransformerEncoder(encoder_layer, num_encoder_layers, encoder_norm)

        decoder_layer = TransformerDecoderLayer(d_model, nhead, dim_feedforward,
                                                dropout, activation, normalize_before)
        decoder_norm = nn.LayerNorm(d_model)
        self.decoder = TransformerDecoder(decoder_layer, num_decoder_layers, decoder_norm,
                                          return_intermediate=return_intermediate_dec)

        self._reset_parameters()

        self.d_model = d_model
        self.nhead = nhead

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, src, query_embed, pos_embed):
        bs, n, c = src.shape
        src = src.permute(1, 0, 2)
        pos_embed = pos_embed.permute(1, 0, 2)
        query_embed = query_embed.unsqueeze(1).repeat(1, bs, 1)
        tgt = torch.zeros_like(query_embed)
        memory = self.encoder(src, src_key_padding_mask=None, pos=pos_embed)
        hs = self.decoder(tgt, memory, memory_key_padding_mask=None,
                          pos=pos_embed, query_pos=query_embed)
        return hs.transpose(1, 2), memory.permute(1, 2, 0).view(bs, c, n)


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

        for layer in self.layers:
            output = layer(output, memory, tgt_mask=tgt_mask,
                           memory_mask=memory_mask,
                           tgt_key_padding_mask=tgt_key_padding_mask,
                           memory_key_padding_mask=memory_key_padding_mask,
                           pos=pos, query_pos=query_pos)
            if self.return_intermediate:
                intermediate.append(self.norm(output))

        if self.norm is not None:
            output = self.norm(output)
            if self.return_intermediate:
                intermediate.pop()
                intermediate.append(output)

        if self.return_intermediate:
            return torch.stack(intermediate)

        return output.unsqueeze(0)


class TransformerEncoderLayer(nn.Module):

    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1,
                 activation="relu", normalize_before=False):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward_post(self,
                     src,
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

    def forward_pre(self, src,
                    src_mask: Optional[Tensor] = None,
                    src_key_padding_mask: Optional[Tensor] = None,
                    pos: Optional[Tensor] = None):
        src2 = self.norm1(src)
        q = k = self.with_pos_embed(src2, pos)
        src2 = self.self_attn(q, k, value=src2, attn_mask=src_mask,
                              key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(src2)
        src2 = self.norm2(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src2))))
        src = src + self.dropout2(src2)
        return src

    def forward(self, src,
                src_mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None):
        if self.normalize_before:
            return self.forward_pre(src, src_mask, src_key_padding_mask, pos)
        return self.forward_post(src, src_mask, src_key_padding_mask, pos)


def attention(query, key,  value):
    dim = query.shape[1]
    scores_1 = torch.einsum('bdhn,bdhm->bhnm', query, key) / dim**.5
    scores_2 = torch.einsum('abcd, aced->abcd', key, scores_1)
    prob = torch.nn.functional.softmax(scores_2, dim=-1)
    output = torch.einsum('bnhm,bdhm->bdhn', prob, value)
    return output, prob

class MultiHeadedAttention(nn.Module):
    """ Multi-head attention to increase model expressivitiy """
    def __init__(self, num_heads: int, d_model: int):
        super().__init__()
        assert d_model % num_heads == 0
        self.dim = d_model // num_heads
        self.num_heads = num_heads
        merge = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.proj = nn.ModuleList([deepcopy(merge) for _ in range(3)])
        self.down_mlp = MLP(input_dim = self.dim, hidden_dim = 32, output_dim = 1, num_layers = 1)


    def forward(self, query, key, value):
        batch_dim = query.size(0)
        # pdb.set_trace()
        query, key, value = [l(x).view(batch_dim, self.dim, self.num_heads, -1)
                             for l, x in zip(self.proj, (query, key, value))]
        x, prob = attention(query, key, value)
        x = self.down_mlp(x)
        return x.contiguous().view(batch_dim, self.dim*self.num_heads, -1)


class TransformerDecoderLayer(nn.Module):

    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1,
                 activation="relu", normalize_before=False):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.multihead_attn = MultiHeadedAttention(nhead, d_model)

        # Implementation of Feedforward model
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
        self.normalize_before = normalize_before


    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward_post(self, tgt, memory,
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
        tgt2 = self.multihead_attn(query=self.with_pos_embed(tgt, query_pos).permute(1,2,0),
                                key=self.with_pos_embed(memory, pos).permute(1,2,0),
                                value=memory.permute(1,2,0))
        tgt2 = tgt2.permute(2,0,1)
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm3(tgt)
        return tgt

    def forward_pre(self, tgt, memory,
                    tgt_mask: Optional[Tensor] = None,
                    memory_mask: Optional[Tensor] = None,
                    tgt_key_padding_mask: Optional[Tensor] = None,
                    memory_key_padding_mask: Optional[Tensor] = None,
                    pos: Optional[Tensor] = None,
                    query_pos: Optional[Tensor] = None):
        tgt2 = self.norm1(tgt)
        q = k = self.with_pos_embed(tgt2, query_pos)
        tgt2 = self.self_attn(q, k, value=tgt2, attn_mask=tgt_mask,
                              key_padding_mask=tgt_key_padding_mask)[0]
        tgt = tgt + self.dropout1(tgt2)
        tgt2 = self.norm2(tgt)
        tgt2 = self.multihead_attn(query=self.with_pos_embed(tgt2, query_pos),
                                   key=self.with_pos_embed(memory, pos),
                                   value=memory, attn_mask=memory_mask,
                                   key_padding_mask=memory_key_padding_mask)[0]
        tgt = tgt + self.dropout2(tgt2)
        tgt2 = self.norm3(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt2))))
        tgt = tgt + self.dropout3(tgt2)
        return tgt

    def forward(self, tgt, memory,
                tgt_mask: Optional[Tensor] = None,
                memory_mask: Optional[Tensor] = None,
                tgt_key_padding_mask: Optional[Tensor] = None,
                memory_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None,
                query_pos: Optional[Tensor] = None):
        if self.normalize_before:
            return self.forward_pre(tgt, memory, tgt_mask, memory_mask,
                                    tgt_key_padding_mask, memory_key_padding_mask, pos, query_pos)
        return self.forward_post(tgt, memory, tgt_mask, memory_mask,
                                 tgt_key_padding_mask, memory_key_padding_mask, pos, query_pos)


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


def build_transformer(args):
    return Transformer(
        d_model=args.hidden_dim,
        dropout=args.dropout,
        nhead=args.nheads,
        dim_feedforward=args.dim_feedforward,
        num_encoder_layers=args.enc_layers,
        num_decoder_layers=args.dec_layers,
        normalize_before=args.pre_norm,
        return_intermediate_dec=True,
    )


def _get_activation_fn(activation):
    """Return an activation function given a string"""
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise RuntimeError(F"activation should be relu/gelu, not {activation}.")
