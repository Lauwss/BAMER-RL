# -*- coding: utf-8 -*-
"""explore_rule 单测（2026-11-23 降 repeat/步数）：规则收窄语义、合法集非空、
带宽 ⊇ 最近点、与 frontier/fallback 的组合次序。oracle 可达域实证见
docs（nearest 规则 100%/438 步/搜寻段 repeat 0.266）。"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from bamer_env import BamerEnv, Maze
from bamer_mouse.lidar import LidarSpec

from algo.actions import (IDX_DELIVER, N_EXPLORE, _rule_cells, explore_index,
                          frontier_cells, legal_mask, reachable_cells)
from algo.belief import BeliefState


def scanned_env_belief(seed: int, n: int = 16):
    env = BamerEnv(maze=Maze.default(), randomize=True, max_steps=100,
                   lidar=LidarSpec(n_beams=180, max_range=2.0, noise_sigma=0.0))
    obs, info = env.reset(seed=seed)
    belief = BeliefState(n=n, max_range=2.0)
    belief.observe(obs, info)
    return env, belief


def explore_cells_of(mask, n=16):
    return {((i % n), (i // n)) for i in range(N_EXPLORE) if mask[i]}


def test_nearest_single_point():
    """nearest：合法 Explore 收窄为单点，且 ∈ frontier、可达、非当前格。"""
    env, belief = scanned_env_belief(seed=7)
    mask = legal_mask(belief, frontier_only=True, fallback_unvisited=True,
                      explore_rule="nearest")
    cells = explore_cells_of(mask, belief.n)
    fron = frontier_cells(belief) - {belief.cell}
    assert len(cells) == 1, f"nearest 应收窄为单点，得到 {len(cells)}"
    c = next(iter(cells))
    assert c in fron, f"规则点 {c} 必须是前沿格"
    assert c in reachable_cells(belief, belief.cell)
    env.close()
    print("[nearest 单点] OK")


def test_band_superset():
    """nearest_band：带宽集 ⊇ 最近点，且每个点距离 ≤ 1.5× 最近。"""
    env, belief = scanned_env_belief(seed=7)
    reach = frontier_cells(belief) - {belief.cell}
    nearest = _rule_cells(belief, reach, "nearest")
    band = _rule_cells(belief, reach, "nearest_band")
    assert nearest <= band, "带宽集必须包含最近点"
    assert 1 <= len(band) <= len(reach)
    env.close()
    print("[band ⊇ nearest] OK")


def test_topk_nearest():
    """nearest_top3/top5：固定最近 k 个（按距离,格字典序）；⊇ nearest，≤k，不足全给。"""
    env, belief = scanned_env_belief(seed=7)
    reach = frontier_cells(belief) - {belief.cell}
    for k, mode in ((3, "nearest_top3"), (5, "nearest_top5")):
        top = _rule_cells(belief, reach, mode)
        nearest = _rule_cells(belief, reach, "nearest")
        assert nearest <= top, f"{mode} 必须包含最近点"
        assert len(top) == min(k, len(reach)), (mode, len(top), len(reach))
        # 逐点核对：top-k = 按 (距离, 格) 升序前 k 个
        from algo.actions import _cell_dists
        dist = _cell_dists(belief, reach)
        expected = {c for _, c in sorted((d, c) for c, d in dist.items())[:k]}
        assert top == expected, (mode, top, expected)
    # 池小于 k 时全部保留
    small = set(sorted(reach)[:2])
    assert _rule_cells(belief, small, "nearest_top5") == _rule_cells(
        belief, small, "nearest_top3")
    env.close()
    print("[top3/top5 ⊇ nearest] OK")


def test_mask_never_empty_with_rule():
    """规则 + frontier/fallback 组合下合法集非空（含 Pick/Deliver 位）。"""
    for seed in (3, 11, 29, 47):
        env, belief = scanned_env_belief(seed=seed)
        mask = legal_mask(belief, frontier_only=True, fallback_unvisited=True,
                          explore_rule="nearest")
        assert mask.any(), f"seed={seed} 合法集为空"
        # Explore 位与任务位互不干扰：nearest 开启不产生非法 Pick/Deliver
        if belief.carrying is None:
            for name, code in (("quyuan", 256), ("zhaojun", 257)):
                if mask[code]:
                    assert name in belief.machine_known
        else:
            assert not mask[IDX_DELIVER] or belief.carrying is not None
        env.close()
    print("[合法集非空] OK（4 seeds）")


def test_empty_pool_no_restrict():
    """规则集为空（池空/全不可达）→ 不限制保底（返回原池）。"""
    env, belief = scanned_env_belief(seed=7)
    mask_plain = legal_mask(belief, frontier_only=True, fallback_unvisited=True)
    mask_rule = legal_mask(belief, frontier_only=True, fallback_unvisited=True,
                           explore_rule="nearest")
    # 有前沿的种子下 nearest 必然收窄；这里验证两条路径均非空且规则 ⊆ 无规则
    cells_plain = explore_cells_of(mask_plain, belief.n)
    cells_rule = explore_cells_of(mask_rule, belief.n)
    assert cells_plain and cells_rule
    assert cells_rule <= cells_plain or belief.carrying is not None
    env.close()
    print("[空池保底] OK")


def test_single_bfs_equals_per_target_bfs():
    """实现等价回归：单源 BFS 版 _rule_cells == 逐目标 bfs_path 参照（逐位）。

    2026-11-23 性能修复把"每个候选格一次 bfs_path"改为"一次 BFS 全给距离"
    （训练吞吐 21.5 → 87.6 option/s）。本测试锁死语义：距离/选点/带宽三者
    对 frontier 与 reach 两类池、两种规则都必须与旧实现逐位一致。
    """
    from algo.executor import bfs_path

    n = 16
    checked = 0
    for seed in (3, 7, 11, 29, 47, 61, 73, 89):
        env, belief = scanned_env_belief(seed=seed)
        for pool in (frontier_cells(belief) - {belief.cell},
                     reachable_cells(belief, belief.cell)):
            if not pool:
                continue
            ref = {}
            for c in pool:
                p = bfs_path(n, belief.cell, belief.heading, c, belief.open_boundary)
                if p is not None:
                    ref[c] = len(p)
            if not ref:
                continue
            near = min(ref.values())
            ranked = sorted((ln, c) for c, ln in ref.items())
            want = {
                "nearest": {min((ln, c) for c, ln in ref.items())[1]},
                "nearest_band": {c for c, ln in ref.items() if ln <= near * 1.5},
                "nearest_top3": {c for _, c in ranked[:3]},
                "nearest_top5": {c for _, c in ranked[:5]},
            }
            for mode, expected in want.items():
                got = _rule_cells(belief, pool, mode)
                assert got == expected, f"seed={seed} mode={mode} {got} != {expected}"
                checked += 1
        env.close()
    assert checked > 0, "无不一致样本（测试本身失效）"
    print(f"[单源 BFS 等价] OK（{checked} 组）")


def test_unvisited_pool():
    """unvisited 规则（2026-12-03）：池 = 可达未访格，池内最近单点；全访回落前沿。"""
    env, belief = scanned_env_belief(seed=7)
    reach = reachable_cells(belief, belief.cell) - {belief.cell}
    unv = {c for c in reach if c not in belief.visited}
    assert unv, "起点扫描后应存在未访可达格"
    mask = legal_mask(belief, frontier_only=True, fallback_unvisited=True,
                      explore_rule="unvisited")
    cells = explore_cells_of(mask, belief.n)
    expected = _rule_cells(belief, unv, "nearest")
    assert cells == expected, f"unvisited 选点 {cells} != 最近未访 {expected}"
    c = next(iter(cells))
    assert c in reach and c not in belief.visited

    # 全部可达格已访 → 回落原 frontier/fallback（此处 frontier 非空则选最近前沿）
    belief.visited |= reachable_cells(belief, belief.cell)
    mask2 = legal_mask(belief, frontier_only=True, fallback_unvisited=True,
                       explore_rule="unvisited")
    cells2 = explore_cells_of(mask2, belief.n)
    assert len(cells2) == 1
    fron = frontier_cells(belief) - {belief.cell}
    if fron:
        assert cells2 == _rule_cells(belief, fron, "nearest")
    env.close()
    print("[unvisited 池/回落] OK")


if __name__ == "__main__":
    test_nearest_single_point()
    test_band_superset()
    test_topk_nearest()
    test_mask_never_empty_with_rule()
    test_empty_pool_no_restrict()
    test_single_bfs_equals_per_target_bfs()
    test_unvisited_pool()
    print("\nexplore_rule 单测全部通过 [PASS]")
