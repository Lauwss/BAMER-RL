# -*- coding: utf-8 -*-
"""D6.0 簇粒度单测（2026-11-23 探索对象点→簇）：锚点/簇划分/退化等价/
nearest 簇 ≡ nearest 点 不变量/合法集非空。设计判据见 docs（D6 立项）。"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from bamer_env import BamerEnv, Maze
from bamer_mouse.lidar import LidarSpec

from algo.actions import (N_EXPLORE, _cell_dists, cluster_anchors, explore_index,
                          frontier_cells, legal_mask, reachable_cells, _clusters)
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


def test_anchors_partition_frontier():
    """锚点 ∈ 其簇；簇 = 前沿池的 8-连通划分；锚点 = 簇内 BFS 最近成员。"""
    for seed in (3, 7, 29):
        env, belief = scanned_env_belief(seed=seed)
        fron = frontier_cells(belief) - {belief.cell}
        anchors = cluster_anchors(belief, fron)
        comps = _clusters(fron)
        # 划分完备性
        union = set().union(*comps) if comps else set()
        assert union == fron, "簇划分必须覆盖全部前沿格"
        assert sum(len(c) for c in comps) == len(fron)
        # 锚点性质
        assert set(anchors) <= fron, "锚点必须是前沿格"
        dists = _cell_dists(belief, fron)
        for a, members in anchors.items():
            assert a in members, "锚点必须属于自己的簇"
            da = dists[a]
            for c in members:
                if c in dists:
                    assert (dists[c], c) >= (da, a), \
                        f"锚点 {a} 不是簇内最近成员（{c} 更近）"
        # 锚点数 = 有可达成员的簇数
        n_reach_comps = sum(1 for comp in comps if any(c in dists for c in comp))
        assert len(anchors) == n_reach_comps
        env.close()
    print("[锚点/划分] OK")


def test_degenerate_singletons():
    """全体单格簇（池内格两两 8-分离）→ 簇锚点表 ≡ 池自身，锚点集逐位一致。"""
    import numpy as np
    from algo.executor import Executor
    pool = set()
    env = None
    for seed in (7, 11, 29, 47):            # 推进信念直到凑够 8-分离的可达格
        env = BamerEnv(maze=Maze.default(), randomize=True, max_steps=1500,
                       lidar=LidarSpec(n_beams=180, max_range=2.0, noise_sigma=0.0))
        obs, info = env.reset(seed=seed)
        belief = BeliefState(n=16, max_range=2.0)
        belief.observe(obs, info)
        ex = Executor(belief, max_option_steps=1500)
        rng = np.random.default_rng(seed)
        for _ in range(60):
            reach = reachable_cells(belief, belief.cell) - {belief.cell}
            even = {c for c in reach if c[0] % 2 == 0 and c[1] % 2 == 0}
            if len(even) >= 6:
                pool = even
                break
            mask = legal_mask(belief, frontier_only=True, fallback_unvisited=True)
            idxs = [i for i in range(N_EXPLORE) if mask[i]]
            if not idxs:
                break
            res = ex.run(env, int(rng.choice(idxs)))
            belief.commit_option(res.path, res.start_cell)
            if res.terminated or res.truncated or res.steps == 0:
                break
        if pool:
            break
        env.close()
    assert pool, "构造 8-分离可达池失败"
    anchors = cluster_anchors(belief, pool)
    assert set(anchors) == pool, "单格簇的锚点表必须 ≡ 池自身"
    assert all(anchors[a] == {a} for a in anchors)
    m_clu_explore = {explore_index(a, belief.n) for a in anchors}
    m_pt_explore = {explore_index(c, belief.n) for c in pool}
    assert m_clu_explore == m_pt_explore
    env.close()
    print(f"[退化等价] OK（池 {len(pool)} 格，seed 推进后）")


def test_nearest_cluster_equals_nearest_point():
    """不变量：nearest 簇锚点 ≡ nearest 点（全局最近前沿格必为其簇锚点）。"""
    for seed in (3, 7, 11, 29, 47, 61):
        env, belief = scanned_env_belief(seed=seed)
        fron = frontier_cells(belief) - {belief.cell}
        if not fron:
            env.close(); continue
        m_clu = legal_mask(belief, frontier_only=True, fallback_unvisited=True,
                           explore_rule="nearest", explore_granularity="cluster")
        m_pt = legal_mask(belief, frontier_only=True, fallback_unvisited=True,
                          explore_rule="nearest", explore_granularity="point")
        cells_clu = explore_cells_of(m_clu, belief.n)
        cells_pt = explore_cells_of(m_pt, belief.n)
        assert len(cells_clu) == 1 and len(cells_pt) == 1
        assert cells_clu == cells_pt, \
            f"seed={seed}: nearest 簇 {cells_clu} != nearest 点 {cells_pt}"
        env.close()
    print("[nearest 簇 ≡ nearest 点] OK")


def test_band_superset_cluster():
    """nearest_band 在锚点集上仍 ⊇ nearest（规则作用于锚点池）。"""
    env, belief = scanned_env_belief(seed=7)
    fron = frontier_cells(belief) - {belief.cell}
    anchors = set(cluster_anchors(belief, fron))
    from algo.actions import _rule_cells
    near = _rule_cells(belief, anchors, "nearest")
    band = _rule_cells(belief, anchors, "nearest_band")
    assert near <= band and near <= anchors
    env.close()
    print("[band ⊇ nearest（锚点池）] OK")


def test_mask_never_empty_cluster():
    """簇粒度下合法集非空（含 Pick/Deliver 位不受影响）。"""
    for seed in (3, 11, 29, 47):
        env, belief = scanned_env_belief(seed=seed)
        mask = legal_mask(belief, frontier_only=True, fallback_unvisited=True,
                          explore_granularity="cluster")
        assert mask.any(), f"seed={seed} 合法集为空"
        m_pt = legal_mask(belief, frontier_only=True, fallback_unvisited=True,
                          explore_granularity="point")
        # 任务位（259 低 3 位）不受簇粒度影响
        assert (mask[256:] == m_pt[256:]).all()
        env.close()
    print("[簇粒度合法集非空] OK（4 seeds）")


if __name__ == "__main__":
    test_anchors_partition_frontier()
    test_degenerate_singletons()
    test_nearest_cluster_equals_nearest_point()
    test_band_superset_cluster()
    test_mask_never_empty_cluster()
    print("\nexplore_cluster 单测全部通过 [PASS]")
