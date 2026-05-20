"""HGNN encoder for the dual-stage PPO scheduler.

设计参考:
- HGT-Scheduler (Soykan, 2026, arxiv 2603.06777): JSSP 上用 HGT + PPO,
  通过 edge-type-dependent attention 区分 precedence 与 contention 关系
- HGNNR4FJSP (Tang & Dong, MDPI Machines 2024): FJSP 上 relation-specific GCN +
  multi-head cross-relation fusion + PPO

本仓库的图建模 (per decision step):
  节点类型 (固定数量,便于 batch):
    task  : 焦点任务 + 它的依赖前驱 + 当前还在 pending 的其它任务  (T=16, 不足补零)
    center: 6 个固定计算中心                                       (C=6)
  边类型 (4 种,体现异构):
    tt: 任务->任务  (前驱依赖)
    tc: 任务->中心  (该任务有可能落到该中心)
    ct: 中心->任务  (该中心目前对该任务的资源可用情况)
    cc: 中心->中心  (网络拓扑 + 带宽链路)
  每层 MaskedHGAT:
    - 对每个 target 类型,候选源 = 所有 task + 所有 center 节点,但仅 mask 中 =1 的位置参与注意力
    - K/V 矩阵按 (target_type, source_type) 元组类型化,共 4 套 K + 4 套 V
    - Q 仅按 target_type 类型化 (2 套)
    - 注意力后做残差 + LayerNorm
"""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn


def _layer_init(layer, gain=1.0, bias_const=0.0):
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class MaskedHGATLayer(nn.Module):
    """Multi-head masked attention layer over heterogeneous node set {task, center}.

    输入:
      h_task  : (B, T, d)
      h_center: (B, C, d)
      masks   : dict, 4 个键 'tt','tc','ct','cc',shape (B, target, source)
      valid_t : (B, T) -- 哪些 task 节点是真实节点(非 padding)
    输出: 更新后的 h_task, h_center  (同 shape)
    """

    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0, "d_model 必须能被 n_heads 整除"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        gain = 1.0 / math.sqrt(2)

        # Q: 按 target 类型化  (2 套)
        self.q_task = _layer_init(nn.Linear(d_model, d_model), gain=gain)
        self.q_center = _layer_init(nn.Linear(d_model, d_model), gain=gain)
        # K/V: 按 (target_type, source_type) 元组类型化  (4 套)
        # 命名:k_{target}_{source}
        self.k_t_t = _layer_init(nn.Linear(d_model, d_model), gain=gain)  # task <- task
        self.k_t_c = _layer_init(nn.Linear(d_model, d_model), gain=gain)  # task <- center
        self.k_c_t = _layer_init(nn.Linear(d_model, d_model), gain=gain)  # center <- task
        self.k_c_c = _layer_init(nn.Linear(d_model, d_model), gain=gain)  # center <- center
        self.v_t_t = _layer_init(nn.Linear(d_model, d_model), gain=gain)
        self.v_t_c = _layer_init(nn.Linear(d_model, d_model), gain=gain)
        self.v_c_t = _layer_init(nn.Linear(d_model, d_model), gain=gain)
        self.v_c_c = _layer_init(nn.Linear(d_model, d_model), gain=gain)

        # 输出投影
        self.out_task = _layer_init(nn.Linear(d_model, d_model))
        self.out_center = _layer_init(nn.Linear(d_model, d_model))

        # LayerNorm + FFN (Transformer 经典残差结构)
        self.ln_t1 = nn.LayerNorm(d_model)
        self.ln_t2 = nn.LayerNorm(d_model)
        self.ln_c1 = nn.LayerNorm(d_model)
        self.ln_c2 = nn.LayerNorm(d_model)
        self.ffn_t = nn.Sequential(
            _layer_init(nn.Linear(d_model, 4 * d_model)),
            nn.GELU(),
            _layer_init(nn.Linear(4 * d_model, d_model)),
        )
        self.ffn_c = nn.Sequential(
            _layer_init(nn.Linear(d_model, 4 * d_model)),
            nn.GELU(),
            _layer_init(nn.Linear(4 * d_model, d_model)),
        )
        self.dropout = nn.Dropout(dropout)

    def _attend(self, Q, K, V, mask):
        """多头掩码注意力.
        Q: (B, N_tgt, n_heads, d_head)
        K: (B, N_src, n_heads, d_head)
        V: (B, N_src, n_heads, d_head)
        mask: (B, N_tgt, N_src)  binary  (1=可见)
        return: (B, N_tgt, d_model)
        """
        # (B, n_heads, N_tgt, d_head) x (B, n_heads, d_head, N_src) -> (B, n_heads, N_tgt, N_src)
        Q = Q.permute(0, 2, 1, 3)
        K = K.permute(0, 2, 1, 3)
        V = V.permute(0, 2, 1, 3)
        scores = torch.matmul(Q, K.transpose(-1, -2)) / math.sqrt(self.d_head)
        # mask 扩到所有 head
        mask_h = mask.unsqueeze(1)  # (B, 1, N_tgt, N_src)
        # 若某行全部 mask 为 0(没有任何源),会引发 nan, 这里加一个安全自环:把全行为 0 的行设成 1 全可见
        row_all_zero = (mask_h.sum(dim=-1, keepdim=True) == 0)
        scores = scores.masked_fill(mask_h == 0, -1e9)
        # 处理"无源"行: 让 softmax 输出 0 向量 (其实是均匀; 但 V 后再乘 row_mask 处理)
        scores = torch.where(row_all_zero.expand_as(scores), torch.zeros_like(scores), scores)
        attn = torch.softmax(scores, dim=-1)
        # 全 0 行: attn 变成均匀; 用 row_mask 把这些行的 output 置零
        attn = torch.where(row_all_zero.expand_as(attn), torch.zeros_like(attn), attn)
        out = torch.matmul(attn, V)  # (B, n_heads, N_tgt, d_head)
        out = out.permute(0, 2, 1, 3).contiguous().view(out.size(0), out.size(2), -1)
        return out

    def forward(self, h_task, h_center, masks, valid_t=None):
        B, T, d = h_task.shape
        C = h_center.size(1)
        n_h = self.n_heads
        d_h = self.d_head

        def proj(layer, x):
            return layer(x).view(x.size(0), x.size(1), n_h, d_h)

        # ----- 更新 task 节点 -----
        Q_t = proj(self.q_task, h_task)                        # (B, T, n_h, d_h)
        K_from_t = proj(self.k_t_t, h_task)                    # task as source for task target
        K_from_c = proj(self.k_t_c, h_center)                  # center as source for task target
        V_from_t = proj(self.v_t_t, h_task)
        V_from_c = proj(self.v_t_c, h_center)
        # 拼接源 (维度 1 是源节点)
        K_t = torch.cat([K_from_t, K_from_c], dim=1)           # (B, T+C, n_h, d_h)
        V_t = torch.cat([V_from_t, V_from_c], dim=1)
        # 拼接 mask: 目标=task, 源=[task, center]
        mask_task_tgt = torch.cat([masks['tt'], masks['tc']], dim=2)  # (B, T, T+C)
        msg_t = self._attend(Q_t, K_t, V_t, mask_task_tgt)     # (B, T, d_model)
        msg_t = self.out_task(self.dropout(msg_t))
        h_task = self.ln_t1(h_task + msg_t)
        h_task = self.ln_t2(h_task + self.ffn_t(h_task))

        # ----- 更新 center 节点 -----
        Q_c = proj(self.q_center, h_center)
        K_from_t2 = proj(self.k_c_t, h_task)                   # task as source for center target
        K_from_c2 = proj(self.k_c_c, h_center)
        V_from_t2 = proj(self.v_c_t, h_task)
        V_from_c2 = proj(self.v_c_c, h_center)
        K_c = torch.cat([K_from_t2, K_from_c2], dim=1)         # (B, T+C, n_h, d_h)
        V_c = torch.cat([V_from_t2, V_from_c2], dim=1)
        mask_center_tgt = torch.cat([masks['ct'], masks['cc']], dim=2)  # (B, C, T+C)
        msg_c = self._attend(Q_c, K_c, V_c, mask_center_tgt)
        msg_c = self.out_center(self.dropout(msg_c))
        h_center = self.ln_c1(h_center + msg_c)
        h_center = self.ln_c2(h_center + self.ffn_c(h_center))

        # 对 padding task 行做硬置零
        if valid_t is not None:
            h_task = h_task * valid_t.unsqueeze(-1)
        return h_task, h_center


class HGNNEncoder(nn.Module):
    """Stack of MaskedHGATLayer + per-type input projection.

    输入: dict 状态 ({task_feat, center_feat, masks, valid_task})
    输出:
      focal_emb : (B, d_model)  焦点任务节点的最终嵌入,作为 actor/critic 的输入
      h_center  : (B, C, d_model) 每个中心的最终嵌入,actor 可以用它做 pointer-style 打分
    """

    def __init__(self, task_feat_dim: int, center_feat_dim: int,
                 d_model: int = 64, n_layers: int = 2, n_heads: int = 4):
        super().__init__()
        self.d_model = d_model
        self.task_in = _layer_init(nn.Linear(task_feat_dim, d_model))
        self.center_in = _layer_init(nn.Linear(center_feat_dim, d_model))
        self.layers = nn.ModuleList([
            MaskedHGATLayer(d_model, n_heads=n_heads) for _ in range(n_layers)
        ])

    def forward(self, task_feat, center_feat, masks, valid_task=None):
        # task_feat: (B, T, F_t), center_feat: (B, C, F_c)
        h_task = self.task_in(task_feat)
        h_center = self.center_in(center_feat)
        if valid_task is not None:
            h_task = h_task * valid_task.unsqueeze(-1)
        for layer in self.layers:
            h_task, h_center = layer(h_task, h_center, masks, valid_t=valid_task)
        # focal 任务恒为 index 0
        focal_emb = h_task[:, 0, :]
        return focal_emb, h_center


class HGNNActorCritic(nn.Module):
    """异构图版本的 ActorCritic.

    设计考量:
    - HGNN encoder 只负责状态表示, actor/critic 头用 MLP 映射到 logits/value
      (上一版用 pointer-style + gain=0.01 初始化发现策略完全老是 uniform,
       原因是内积后 logit 量级 ~1e-3, softmax 几乎不动、熟比奇高)
    - Actor / Critic 编码器独立, 避免 critic 梯度污染 actor 特征
    - Pre/Sch 共享 actor encoder, 但各一个独立 head
    """

    def __init__(self, task_feat_dim: int, center_feat_dim: int, num_centers: int = 6,
                 d_model: int = 32, n_layers: int = 2, n_heads: int = 4,
                 head_hidden: int = 64, share_encoder: bool = True):
        super().__init__()
        self.num_centers = num_centers
        self.d_model = d_model
        self.share_encoder = share_encoder

        # 默认共享 encoder —— 该调度问题 reward 信号很小, 双 encoder 参数量太大,
        # 梯度被广泛稀释后学习极慢。共享 + value_clip 已足以防 critic 质染。
        self.encoder = HGNNEncoder(
            task_feat_dim, center_feat_dim,
            d_model=d_model, n_layers=n_layers, n_heads=n_heads,
        )
        if not share_encoder:
            self.critic_encoder = HGNNEncoder(
                task_feat_dim, center_feat_dim,
                d_model=d_model, n_layers=n_layers, n_heads=n_heads,
            )

        # actor / critic head 输入 = focal_emb (d) + 中心平均池化 (d) = 2d
        in_dim = d_model * 2
        self.pre_actor = nn.Sequential(
            _layer_init(nn.Linear(in_dim, head_hidden), gain=math.sqrt(2)),
            nn.Tanh(),
            _layer_init(nn.Linear(head_hidden, num_centers), gain=0.01),
        )
        self.sch_actor = nn.Sequential(
            _layer_init(nn.Linear(in_dim, head_hidden), gain=math.sqrt(2)),
            nn.Tanh(),
            _layer_init(nn.Linear(head_hidden, num_centers), gain=0.01),
        )
        self.critic_head = nn.Sequential(
            _layer_init(nn.Linear(in_dim, head_hidden), gain=math.sqrt(2)),
            nn.Tanh(),
            _layer_init(nn.Linear(head_hidden, 1), gain=1.0),
        )

    def forward(self, batch):
        """batch: dict of tensors
          task_feat   : (B, T, F_t)
          center_feat : (B, C, F_c)
          masks       : dict of (B, *, *) binary tensors
          valid_task  : (B, T) binary
        return: pre_logits (B, C), sch_logits (B, C), value (B, 1)
        """
        focal, centers = self.encoder(
            batch['task_feat'], batch['center_feat'], batch['masks'],
            valid_task=batch.get('valid_task'),
        )
        actor_in = torch.cat([focal, centers.mean(dim=1)], dim=-1)
        if self.share_encoder:
            critic_in = actor_in
        else:
            c_focal, c_centers = self.critic_encoder(
                batch['task_feat'], batch['center_feat'], batch['masks'],
                valid_task=batch.get('valid_task'),
            )
            critic_in = torch.cat([c_focal, c_centers.mean(dim=1)], dim=-1)
        pre_logits = self.pre_actor(actor_in)
        sch_logits = self.sch_actor(actor_in)
        value = self.critic_head(critic_in)
        return pre_logits, sch_logits, value


def graph_batch_to_tensors(graph_list, device='cpu'):
    """把一个 list[dict[ndarray]] 形式的状态 list 堆叠成一个大 batch 的 dict[Tensor].

    用于 PPO update 时把 memory 里收集的 graph_state 列表批量化喂入网络.
    """
    keys_top = ['task_feat', 'center_feat', 'valid_task']
    mask_keys = ['tt', 'tc', 'ct', 'cc']
    batch = {}
    for k in keys_top:
        arr = np.stack([g[k] for g in graph_list], axis=0)
        batch[k] = torch.as_tensor(arr, dtype=torch.float32, device=device)
    masks = {}
    for k in mask_keys:
        arr = np.stack([g['masks'][k] for g in graph_list], axis=0)
        masks[k] = torch.as_tensor(arr, dtype=torch.float32, device=device)
    batch['masks'] = masks
    return batch


def single_graph_to_tensors(graph, device='cpu'):
    """把单个 step 的 graph_state (dict[ndarray]) 转成 batch=1 的 Tensor batch."""
    batch = {}
    for k in ['task_feat', 'center_feat', 'valid_task']:
        batch[k] = torch.as_tensor(graph[k], dtype=torch.float32, device=device).unsqueeze(0)
    masks = {}
    for k in ['tt', 'tc', 'ct', 'cc']:
        masks[k] = torch.as_tensor(graph['masks'][k], dtype=torch.float32, device=device).unsqueeze(0)
    batch['masks'] = masks
    return batch
