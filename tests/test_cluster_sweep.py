# -*- coding: utf-8 -*-
"""D6.1 扫簇执行语义单测（2026-11-23）：簇耗尽终止 / 点语义默认逐位不变 /
τ 上限保险丝 / Pick-Deliver 不受扫簇影响。设计判据见 docs（D6 立项）。"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from bamer_env import BamerEnv
from bamer_mouse.lidar import LidarSpec

from algo.actions import (N_EXPLORE, IDX_PICK, cluster_anchors, explore_index,
                          frontier_cells, legal_mask)
from algo.belief import BeliefState
from algo.executor import Executor, bfs_path


def make_env(seed):
    env = BamerEnv(maze=None, randomize=True, max_steps=1500, maze_braiding=0.8,
                   maze_loops_range=(25, 50),
                   lidar=LidarSpec(n_beams=180, max_range=2.0, noise_sigma=0.0))
    obs, info = env.reset(seed=seed)
    belief = BeliefState(n=16, max_range=2.0)
    belief.observe(obs, info)
    return env, belief


def drive_to_big_cluster(seed, want=3, max_opts=150):
    """推进信念直到出现 ≥want 格的 8-连通前沿簇；返回 (env, belief, snapshot, anchor)。"""
    env, belief = make_env(seed)
    ex = Executor(belief, max_option_steps=1500)          # 点语义驱动
    rng = np.random.default_rng(seed)
    for _ in range(max_opts):
        fron = frontier_cells(belief) - {belief.cell}
        anchors = cluster_anchors(belief, fron)
        big = max(anchors.items(), key=lambda kv: len(kv[1]), default=None)
        if big is not None and len(big[1]) >= want:
            return env, belief, set(big[1]), big[0]
        mask = legal_mask(belief, frontier_only=True, fallback_unvisited=True)
        idxs = [i for i in range(N_EXPLORE) if mask[i]]
        if not idxs:
            break
        res = ex.run(env, int(rng.choice(idxs)))
        belief.commit_option(res.path, res.start_cell)
        if res.terminated or res.truncated or res.steps == 0:
            break
    env.close()
    return None


def test_sweep_consumes_cluster():
    """扫簇：长簇（≥8 格，远端超出雷达消耗半径）一个 option 内吃掉整簇快照。

    到达锚点（最近成员）后远端成员仍在前沿 → 执行器必须续扫（steps > 直达
    距离），直至簇耗尽（成员全部脱离前沿）。
    """
    got = None
    for seed in (5, 13, 55, 37):            # 探针实测这些 seed 存在 ≥8 格簇
        got = drive_to_big_cluster(seed=seed, want=8)
        if got is not None:
            break
    assert got is not None, "未构造出 ≥8 格前沿簇"
    env, belief, snapshot, anchor = got
    assert len(snapshot) >= 8
    anchor_idx = explore_index(anchor, 16)
    d_anchor = len(bfs_path(16, belief.cell, belief.heading, anchor, belief.open_boundary))

    ex_on = Executor(belief, max_option_steps=1500, cluster_sweep=True)
    res = ex_on.run(env, anchor_idx)
    belief.commit_option(res.path, res.start_cell)

    assert res.success and not res.aborted, f"扫簇 option 异常终止: aborted={res.aborted}"
    assert res.steps > d_anchor, \
        f"远端成员超出雷达半径必存活，执行器必须续扫: steps={res.steps} == 直达 {d_anchor}"
    fron_after = frontier_cells(belief)
    remaining = {c for c in snapshot if c in fron_after and c != belief.cell}
    assert not remaining, f"簇快照仍有前沿残留: {remaining}"
    env.close()
    print(f"[簇耗尽] OK（快照 {len(snapshot)} 格，option {res.steps} 步 > 直达 {d_anchor} 步）")


def test_sweep_off_point_parity():
    """默认关（点语义）：同一状态同一锚点，option 到达即终止，步数 == 直达距离。"""
    got = drive_to_big_cluster(seed=29)
    assert got is not None
    env, belief, snapshot, anchor = got
    anchor_idx = explore_index(anchor, 16)
    d_anchor = len(bfs_path(16, belief.cell, belief.heading, anchor, belief.open_boundary))

    ex_off = Executor(belief, max_option_steps=1500, cluster_sweep=False)
    res = ex_off.run(env, anchor_idx)
    assert res.success and not res.aborted
    assert res.steps == d_anchor, f"点语义应直达即止: {res.steps} != {d_anchor}"
    env.close()
    print("[点语义默认] OK")


def test_tau_cap():
    """τ 上限保险丝：小 max_option_steps 下扫簇被截断并置 aborted。"""
    got = drive_to_big_cluster(seed=47)
    assert got is not None
    env, belief, snapshot, anchor = got
    anchor_idx = explore_index(anchor, 16)
    ex_cap = Executor(belief, max_option_steps=6, cluster_sweep=True)
    res = ex_cap.run(env, anchor_idx)
    assert res.steps <= 6
    assert res.aborted, "τ 上限应触发步数保险丝（aborted）"
    env.close()
    print("[τ 保险丝] OK")


def test_pick_option_ignores_sweep():
    """Pick 选项不受扫簇门控影响（option_idx ≥ N_EXPLORE 时快照恒空）。"""
    got = drive_to_big_cluster(seed=73)
    assert got is not None
    env, belief, snapshot, anchor = got
    # 找一台已识别且未携带的机器 → Pick 合法
    target = None
    for name in ("quyuan", "zhaojun"):
        if name in belief.machine_known and belief.carrying is None:
            target = IDX_PICK[name]
            break
    if target is None:
        env.close()
        print("[Pick 不受扫簇] SKIP（未识别到机器）")
        return
    ex_on = Executor(belief, max_option_steps=1500, cluster_sweep=True)
    res = ex_on.run(env, target)
    assert res.success and not res.aborted
    assert res.steps <= 1500
    env.close()
    print("[Pick 不受扫簇] OK")


if __name__ == "__main__":
    test_sweep_consumes_cluster()
    test_sweep_off_point_parity()
    test_tau_cap()
    test_pick_option_ignores_sweep()
    print("\ncluster_sweep 单测全部通过 [PASS]")
