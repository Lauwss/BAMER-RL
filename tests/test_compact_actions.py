# -*- coding: utf-8 -*-
"""D6 compact4 单测（2026-11-23 动作空间 259→4）：折叠/翻译/网络形状/端到端
agent 循环/默认关逐位不变。设计：agent 边界双向翻译，trainer/executor 契约不变。"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch

from algo.actions import (N_EXPLORE, N_OPTIONS, IDX_DELIVER, IDX_PICK,
                          explore_index)
from algo.agent import SMDPDQNAgent
from algo.network import FCQNet, dueling_q


def full_mask(explore_cell=None, quyuan=False, zhaojun=False, deliver=False, n=16):
    m = np.zeros(N_OPTIONS, dtype=bool)
    if explore_cell is not None:
        m[explore_index(explore_cell, n)] = True
    m[IDX_PICK["quyuan"]] = quyuan
    m[IDX_PICK["zhaojun"]] = zhaojun
    m[IDX_DELIVER] = deliver
    return m


def tiny_agent(compact, seed=0):
    return SMDPDQNAgent(in_channels=16, gamma=0.99, lr=1e-4, batch_size=8,
                        target_sync_options=15, warmup_options=10,
                        eps_start=0.25, eps_end=0.05, eps_anneal_options=60,
                        capacity=200, n=16, aux_head=True, device="cpu",
                        seed=seed, compact=compact)


def test_network_compact_shapes():
    """compact=True：advantage (B,4)；dueling_q 在 4 维掩码上正确。"""
    net = FCQNet(in_channels=16, aux_head=True, compact=True)
    out = net(torch.zeros(2, 16, 16, 16, dtype=torch.uint8))
    assert tuple(out["advantage"].shape) == (2, 4)
    mask = torch.tensor([[True, False, True, False],
                         [False, True, True, True]])
    q = dueling_q(out["advantage"], out["value"], mask)
    assert tuple(q.shape) == (2, 4)
    assert torch.isinf(q[0, 1]) and q[0, 1] < 0, "非法位应为 −inf"
    assert not torch.isinf(q[0, 2])
    net259 = FCQNet(in_channels=16, aux_head=True, compact=False)
    out2 = net259(torch.zeros(2, 16, 16, 16, dtype=torch.uint8))
    assert tuple(out2["advantage"].shape) == (2, N_OPTIONS)
    print("[网络形状] OK")


def test_compact_mask_and_designated():
    """折叠：explore-any / pick / deliver 三位；slot0 绑定唯一合法格；多合法位报错。"""
    a = SMDPDQNAgent(in_channels=16, device="cpu", seed=0, compact=True)
    cell = (3, 4)
    mc = a._compact_mask(full_mask(explore_cell=cell, quyuan=True))
    assert mc.tolist() == [True, True, False, False]
    assert a._designated_cell(full_mask(explore_cell=cell)) == cell
    assert a._designated_cell(full_mask()) is None
    try:
        a._designated_cell(full_mask(explore_cell=(0, 0)))
        a._designated_cell(full_mask(explore_cell=(1, 1)))  # 逐个调用各 1 位，不报错
        m2 = full_mask(explore_cell=(0, 0))
        m2[explore_index((1, 1), 16)] = True
        a._designated_cell(m2)
        raise AssertionError("多合法 Explore 位未报错")
    except RuntimeError:
        pass
    print("[折叠/绑定] OK")


def test_act_roundtrip():
    """act 返回全空间索引；greedy 与 ε 路径均在全空间合法集内；slot0 绑定正确。"""
    a = tiny_agent(compact=True, seed=3)
    cell = (3, 4)
    mask = full_mask(explore_cell=cell, quyuan=True, deliver=False)
    s = np.zeros((16, 16, 16), dtype=np.uint8)
    legal_full = {explore_index(cell, 16), IDX_PICK["quyuan"]}
    for greedy in (True, False):
        for _ in range(20):
            act = a.act(s, mask, greedy=greedy)
            assert act in legal_full, f"act 越出全空间合法集: {act}"
            if act == explore_index(cell, 16):
                assert a._slot0_cell == cell
    # 无 explore 位（识别完成阶段）：只能选 Pick
    a2 = tiny_agent(compact=True, seed=4)
    mask2 = full_mask(quyuan=True)
    for _ in range(10):
        assert a2.act(s, mask2, greedy=False) == IDX_PICK["quyuan"]
    print("[act 往返] OK")


def test_observe_and_learn():
    """observe 全空间入参折叠入池（掩码宽 4）；warmup 后 maybe_learn 正常。"""
    a = tiny_agent(compact=True, seed=5)
    s = np.zeros((16, 16, 16), dtype=np.uint8)
    mask = full_mask(explore_cell=(3, 4), quyuan=True)
    for k in range(30):
        act = a.act(s, mask, greedy=False)
        a.observe(s, act, -1.0, s, 2, False, mask, mask,
                  np.zeros((16, 16), dtype=np.uint8), np.zeros((16, 16), dtype=np.uint8))
        a.maybe_learn()
    assert a.buffer.mask_b.shape[1] == 4, "buffer 掩码应为 4 维"
    assert a.learn_steps > 0
    print("[observe/learn] OK")


def test_default_off():
    """默认关：compact=False 全空间行为不变（掩码 259、act 恒全空间）。"""
    a = tiny_agent(compact=False)
    assert a.n_opt == N_OPTIONS and not a.compact
    assert a.buffer.mask_b.shape[1] == N_OPTIONS
    cell = (2, 5)
    mask = full_mask(explore_cell=cell, zhaojun=True)
    s = np.zeros((16, 16, 16), dtype=np.uint8)
    legal_full = {explore_index(cell, 16), IDX_PICK["zhaojun"]}
    for _ in range(20):
        assert a.act(s, mask, greedy=False) in legal_full
    print("[默认关] OK")


if __name__ == "__main__":
    test_network_compact_shapes()
    test_compact_mask_and_designated()
    test_act_roundtrip()
    test_observe_and_learn()
    test_default_off()
    print("\ncompact_actions 单测全部通过 [PASS]")
