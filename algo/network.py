# -*- coding: utf-8 -*-
"""FCQN 三分支 Dueling 网络（rl_algorithm_design.md §4 定稿实现）。

架构（§4.1）：
    输入 (B, C, 16, 16) uint8 → float 逐通道归一化（类别小整数 0/1/2 → [0,1]；
    2026-11-22 起距离通道（若启用）序数值 /64，见 FCQNet docstring）
    共享卷积主干：3 层 3×3 conv，s1 p1，通道 (w,2w,2w)（trunk_width，默认 w=16
    → 16/32/32；2026-11-24 转正，原架构 w=32 须显式），ReLU（空间恒 16×16）
    ├──【Explore 分支】1×1 conv → A_explore (1,16,16)：逐格优势（论文 score map 分支）
    ├──【池化分支】GAP → 向量 → 线性头 A_pick(2) / A_deliver(1) / V(s)(1)
    │                 （论文 terminal action 池化分支，1 输出推广为 3）
            BCE 只在输入 unknown 槽位计算；GT 仅训练期监督（测试时头丢弃）

合并与选择（§4.2）：259 个优势值拼成联合向量，dueling 组合
    Q(s,o) = V(s) + A(s,o) − mean_legal(A)
mean_legal 只对合法动作取均值（非法位置若先进均值会被 −∞ 污染）；选择
ε-greedy / argmax 在合法动作上进行（agent.py）。

开关（§4.4/§4.5）：
    in_channels=14：use_traj=False 消融（裁剪轨迹双通道，belief.tensor 同步裁剪）。
"""
from typing import Dict, Optional

import torch
import torch.nn as nn


class FCQNet(nn.Module):
    """三分支 FCN：主干 + Explore score map + Pick/Deliver/Value 池化头。

    2026-11-22 感受野批评修复（均门控，默认关 = 旧行为）：
    - dist_channel：末通道 = BFS 距离场（序数量，账本派生）→ 逐通道输入归一
      （距离 /64，类别通道 /2），距离量级与类别通道同族，避免 init 方差失衡；
    - dilated_backbone：主干 dilation 1→2→4（padding=dilation，空间恒 16×16），
      感受野 7→15（每层 k_eff = 3+2(d−1)，r ← r + (k_eff−1)·j），参数量不变；
    - dir_channel：方向对齐度场（序数量，边界历史派生）→ 归一 /255。连续尾部
      通道布局恒 dist 在前、align 末位，chan_scale 按门控组合定位（类别通道
      保持 /2，旧组合逐位不变）。
    """

    def __init__(self, in_channels: int = 16,
                 dist_channel: bool = False, dilated: bool = False,
                 dir_channel: bool = False,
                 trunk_width: int = 16):
        super().__init__()
        # trunk_width（剪枝 2026-11-24 立项；同日转正默认 16，用户确认）：主干三层
        # 的通道数 (w, 2w, 2w)。w=16 → 14.5k 参数（−74%）：nearest 配方下与 w32
        # 评估行为逐位等价（100/100 seeds）+ 官方图同数，自由排序对照无劣势；
        # 复现原架构须显式 trunk_width: 32。宽度是最后一档模型大小杠杆——
        # 3 通道栈下骨干占参数量 99%（w32 时 56k/60.9k）。
        self.trunk_width = int(trunk_width)
        w, w2 = self.trunk_width, 2 * self.trunk_width
        self.in_channels = int(in_channels)
        dilations = (1, 2, 4) if dilated else (1, 1, 1)
        self.backbone = nn.Sequential(
            nn.Conv2d(in_channels, w, kernel_size=3, stride=1, padding=1, dilation=dilations[0]),
            nn.ReLU(inplace=True),
            nn.Conv2d(w, w2, kernel_size=3, stride=1, padding=dilations[1], dilation=dilations[1]),
            nn.ReLU(inplace=True),
            nn.Conv2d(w2, w2, kernel_size=3, stride=1, padding=dilations[2], dilation=dilations[2]),
            nn.ReLU(inplace=True),
        )
        # 逐通道输入归一（persistent=False：不进 state_dict，旧 checkpoint 严格加载兼容；
        # 随 .to(device) 迁移）。类别通道 /2（旧路径 x/2.0 与 x·0.5 逐元素 IEEE 恒等 →
        # 默认路径逐位不变）；距离通道为序数量（0..DIST_CAP=64），/64 归一到 [0,1]。
        chan_scale = torch.full((1, self.in_channels, 1, 1), 0.5)
        # 连续尾部通道（布局：…[dist?][align?]，align 恒居末位）：距离 /64、对齐度
        # /255 归一到 [0,1]；类别通道维持 /2。旧组合（无 dir）定位不变 → 逐位兼容。
        if dist_channel:
            chan_scale[0, -1 - int(dir_channel), 0, 0] = 1.0 / 64.0
        if dir_channel:
            chan_scale[0, -1, 0, 0] = 1.0 / 255.0
        self.register_buffer("_chan_scale", chan_scale, persistent=False)
        self.explore_head = nn.Conv2d(w2, 1, kernel_size=1)
        self.pick_head = nn.Linear(w2, 2)                            # A_pick (2)
        self.deliver_head = nn.Linear(w2, 1)                         # A_deliver (1)
        self.value_head = nn.Linear(w2, 1)                           # V(s) (1)

    def forward(self, x_uint8: torch.Tensor) -> Dict[str, torch.Tensor]:
        """前向。x_uint8: (B, C, 16, 16) uint8/float；返回 advantage (B,259|4) 等。

        advantage 布局 = [explore 256 (格序 y*16+x，与
        actions.explore_index 同构), pick 2 (quyuan, zhaojun), deliver 1]；
        """
        x = x_uint8.float() * self._chan_scale
        feat = self.backbone(x)                                     # (B,64,16,16)
        pooled = feat.mean(dim=(2, 3))                              # GAP → (B,64)
        a_pick = self.pick_head(pooled)                             # (B,2)
        a_deliver = self.deliver_head(pooled)                       # (B,1)
        a_explore = self.explore_head(feat).flatten(1)
        advantage = torch.cat([a_explore, a_pick, a_deliver], dim=1)
        value = self.value_head(pooled)                             # (B,1)
        out = {"advantage": advantage, "value": value, "features": feat}
        return out


def dueling_q(advantage: torch.Tensor, value: torch.Tensor,
              mask: torch.Tensor) -> torch.Tensor:
    """Dueling 组合 + 动态合法掩码（§4.2）。

    advantage/value/mask 使用 259 维动作空间。
    mean_legal = 只对合法动作取均值（先在合法集合上算均值 → 再算各合法 Q →
    非法动作不参加比较）；非法位置 Q 置 −inf（不参加 argmax / 损失）。
    """
    adv = advantage.masked_fill(~mask, 0.0)
    mean_legal = adv.sum(dim=1) / mask.sum(dim=1).clamp_min(1)
    q = value + advantage - mean_legal.unsqueeze(1)
    return q.masked_fill(~mask, float("-inf"))
