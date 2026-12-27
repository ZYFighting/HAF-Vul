# -*- coding: utf-8 -*-
"""HAF-Vul 模型组件（Step 5/7/8/9 第一版配置，2026-12-20 冻结，protocol_step579.json）：
- 序列：缓存冻结 GCB 隐藏 [L,768] → Linear(768,128)+LN → H_c
- 图：x=[code 768 ‖ type 19]=787 → Linear(787,128)+GELU+LN → H_g0 → 边类型 GGNN×4（GRU 更新）→ H_g
- SSCA：4 头×32，Q=H_c，K/V=H_g，节点掩码 M_g；拼接 W_O、残差+Dropout+LN → H_c'
  掩码池化 mean‖max ×2 路 → 拼接 512 → FC 256+GELU → v_con
- CNN：Conv2d(3,100,(3,128))→Conv2d(100,100,(3,1))→squeeze→Conv1d(100,300,3)×2 → 有效行 mean → Linear(300,256)+LN → v_i
- SAGF：LN×2 → concat 512 → FC 128 GELU Dropout → FC 2 → softmax → [α,β] → v_f=αz_con+βz_i
- 分类：FC 256→128 GELU → FC 128→1 → logit
"""
import math

import torch
from torch import nn
import torch.nn.functional as F


class SeqEncoder(nn.Module):
    def __init__(self, d_in=768, d=128):
        super().__init__()
        self.proj = nn.Linear(d_in, d)
        self.ln = nn.LayerNorm(d)

    def forward(self, e_c):
        return self.ln(self.proj(e_c))  # [B,L,128]


class GraphEncoder(nn.Module):
    """节点投影 + 边类型 GGNN（GRU 更新，逐类型消息聚合）。"""

    def __init__(self, d_in=787, d=128, n_edge=14, steps=4):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(d_in, d), nn.LayerNorm(d), nn.GELU())
        self.steps = steps
        self.n_edge = n_edge
        self.W = nn.Parameter(torch.empty(n_edge, d, d))
        self.b = nn.Parameter(torch.empty(n_edge, d))
        nn.init.xavier_uniform_(self.W)
        nn.init.zeros_(self.b)
        self.gru = nn.GRUCell(d, d)

    def forward(self, x, edge_index, edge_type):
        h = self.proj(x)
        for _ in range(self.steps):
            m = torch.zeros_like(h)
            for r in range(self.n_edge):
                mask = edge_type == r
                if mask.any():
                    src, dst = edge_index[:, mask]
                    m.index_add_(0, dst, h[src] @ self.W[r] + self.b[r])
            h = self.gru(m, h)
        return h


class SSCA(nn.Module):
    """语义—结构交叉注意力：词元查询图节点，4 头×32，节点掩码，残差+LN。"""

    def __init__(self, d=128, heads=4, dropout=0.2):
        super().__init__()
        assert d % heads == 0
        self.heads = heads
        self.dk = d // heads
        self.Wq = nn.Linear(d, d)
        self.Wk = nn.Linear(d, d)
        self.Wv = nn.Linear(d, d)
        self.Wo = nn.Linear(d, d)
        self.ln = nn.LayerNorm(d)
        self.dropout = nn.Dropout(dropout)

    def forward(self, Hc, Hg, node_mask):
        """Hc [B,L,d], Hg [B,N,d], node_mask [B,N] bool → Hc' [B,L,d]"""
        B, L, _ = Hc.shape
        N = Hg.shape[1]
        Q = self.Wq(Hc).view(B, L, self.heads, self.dk).transpose(1, 2)   # [B,h,L,dk]
        K = self.Wk(Hg).view(B, N, self.heads, self.dk).transpose(1, 2)
        V = self.Wv(Hg).view(B, N, self.heads, self.dk).transpose(1, 2)
        scores = Q @ K.transpose(-1, -2) / math.sqrt(self.dk)             # [B,h,L,N]
        scores = scores.masked_fill(~node_mask[:, None, None, :], float('-inf'))
        att = torch.softmax(scores, dim=-1)
        att = torch.where(torch.isnan(att), torch.zeros_like(att), att)  # 全掩码防护
        O = att @ V                                                       # [B,h,L,dk]
        O = O.transpose(1, 2).reshape(B, L, self.heads * self.dk)
        return self.ln(Hc + self.dropout(self.Wo(O)))


def masked_pool(x, mask, dim=1, mode='meanmax'):
    """有效位置池化。mask [B,T] bool；无有效位置→0 向量。
    mode='meanmax'（默认，用于 v_c/v_g）或 'mean'（用于 CNN 汇总，协议冻结）。"""
    m = mask.float().unsqueeze(-1)
    cnt = m.sum(dim).clamp(min=1)          # [B,1]（keepdim=False）
    mean = (x * m).sum(dim) / cnt          # [B,d]
    if mode == 'mean':
        return mean
    xm = x.masked_fill(~mask.unsqueeze(-1), float('-inf'))
    mx = xm.max(dim).values                # [B,d]
    mx = torch.where(torch.isfinite(mx), mx, torch.zeros_like(mx))
    return torch.cat([mean, mx], dim=-1)


class CNNImage(nn.Module):
    """三通道张量 [B,3,150,128] → 有效行 mean → 300 → 256+LN（VDMFF 卷积结构）。"""

    def __init__(self, d_out=256):
        super().__init__()
        self.conv2d1 = nn.Conv2d(3, 100, (3, 128), stride=1)
        self.conv2d2 = nn.Conv2d(100, 100, (3, 1), stride=1)
        self.conv1d1 = nn.Conv1d(100, 300, 3)
        self.conv1d2 = nn.Conv1d(300, 300, 3)
        self.proj = nn.Linear(300, d_out)
        self.ln = nn.LayerNorm(d_out)

    def forward(self, I, row_mask):
        """I [B,3,150,128] fp32；row_mask [B,150] bool → v_i [B,256]"""
        x = F.relu(self.conv2d1(I))            # [B,100,148,1]
        x = F.relu(self.conv2d2(x))            # [B,100,146,1]
        x = x.squeeze(3)                       # [B,100,146]
        x = F.relu(self.conv1d1(x))            # [B,300,144]
        x = F.relu(self.conv1d2(x))            # [B,300,142]
        x = x.transpose(1, 2)                  # [B,142,300]
        return self.ln(self.proj(masked_pool(x, row_mask[:, :x.shape[1]], dim=1, mode='mean')))


class SAGF(nn.Module):
    def __init__(self, d=256, hidden=128, dropout=0.2):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(2 * d, hidden)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, 2)

    def forward(self, v_con, v_i):
        z1 = self.ln1(v_con)
        z2 = self.ln2(v_i)
        h = F.gelu(self.fc1(torch.cat([z1, z2], dim=-1)))
        w = torch.softmax(self.fc2(self.dropout(h)), dim=-1)
        return z1, z2, w


class Classifier(nn.Module):
    def __init__(self, d=256, hidden=128):
        super().__init__()
        self.fc1 = nn.Linear(d, hidden)
        self.fc2 = nn.Linear(hidden, 1)

    def forward(self, vf):
        return self.fc2(F.gelu(self.fc1(vf))).squeeze(-1)


class HAFVul(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.seq = SeqEncoder(768, cfg['d'])
        self.graph = GraphEncoder(787, cfg['d'], cfg['n_edge'], cfg['ggnn_steps'])
        self.ssca = SSCA(cfg['d'], cfg['heads'], cfg['dropout'])
        self.fuse = nn.Linear(512, 256)
        self.cnn = CNNImage(256)
        self.sagf = SAGF(256, 128, cfg['dropout'])
        self.cls = Classifier(256, 128)

    def forward(self, batch):
        """batch: e_c [B,L,768], tok_mask [B,L], x [totN,787], edge_index [2,E],
        edge_type [E], batch_idx [totN], n_max, image [B,3,150,128], row_mask [B,150]
        → dict(logit, v_con, v_i, alpha, beta, Hc, Hg_pad, vc, vg)"""
        B = batch['e_c'].shape[0]
        Hc = self.seq(batch['e_c'].float())                                  # [B,L,128]
        Hg = self.graph(batch['x'].float(), batch['edge_index'],
                        batch['edge_type'].long())                           # [totN,128]
        Hg_pad = torch.zeros(B, batch['n_max'], Hg.shape[-1], device=Hg.device)
        node_mask = torch.zeros(B, batch['n_max'], dtype=torch.bool, device=Hg.device)
        for b in range(B):
            m = batch['batch_idx'] == b
            n = int(m.sum())
            Hg_pad[b, :n] = Hg[m]
            node_mask[b, :n] = True
        Hc2 = self.ssca(Hc, Hg_pad, node_mask)                                # [B,L,128]
        vc = masked_pool(Hc2, batch['tok_mask'], dim=1)                       # [B,256]
        vg = masked_pool(Hg_pad, node_mask, dim=1)                            # [B,256]
        v_con = F.gelu(self.fuse(torch.cat([vc, vg], dim=-1)))                # [B,256]
        v_i = self.cnn(batch['image'], batch['row_mask'])                     # [B,256]
        z1, z2, w = self.sagf(v_con, v_i)
        v_f = w[:, 0:1] * z1 + w[:, 1:2] * z2                                 # [B,256]
        logit = self.cls(v_f)                                                 # [B]
        return dict(logit=logit, v_con=v_con, v_i=v_i, alpha=w[:, 0], beta=w[:, 1],
                    Hc=Hc, Hg=Hg_pad, vc=vc, vg=vg)
