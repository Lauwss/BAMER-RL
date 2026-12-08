# -*- coding: utf-8 -*-
"""零参数规则 baseline（2026-11-24 转正登记，与 tools/train.py --eval 同口径）。

策略 = 只读合法掩码的任务时机规则（无任何参数、无特权信息，R1 合规）：
    Pick(quyuan) → Pick(zhaojun) → Deliver → 唯一 Explore（掩码内首格）。
    探索排序由 legal_mask 的 explore_rule="nearest" 承担（掩码只给一个候选），
    任务时机由本规则承担。评测时合法掩码之外的信息一概不读。

背景（2026-11-24 规则等价对照，见 docs/CHANGELOG.md）：该零参数策略与
standard_v1 训练策略在 held-out 100 seeds 上逐 seed 全指标相同（success/total/
search/delivery/options 100/100 零差异），官方图同数（409 步 / 100%）——即
标准配方的评估行为可由本规则完整复现。本脚本把它落成可复现的正式 baseline
/ 下界，供后续任何策略改进对照。

参考成绩（--config algo/configs/standard_v1.yaml）：
    held-out 100 seeds：100.00% / 461.7 步（搜寻 432.16 / 派送 29.52 / 98.1 options）
    官方图：            100% / 409 步（搜寻 370 / 派送 39）

用法：
    python tools/eval_rule_baseline.py --config algo/configs/standard_v1.yaml --eval-seeds 100
    python tools/eval_rule_baseline.py --config algo/configs/standard_v1.yaml --official
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np

from algo.actions import IDX_DELIVER, IDX_PICK
from algo.belief import BeliefState
from algo.eval import evaluate, omniscient_reference, summarize_with_reference
from algo.executor import Executor
from algo.trainer import TrainConfig, build_fixed_maze
from bamer_env.env import BamerEnv
from bamer_mouse.lidar import LidarSpec


class RuleTimingPolicy:
    """零参数任务时机规则：合法集中 Pick 优先 → Deliver → 否则掩码首格 Explore。

    explore_rule="nearest" 下合法 Explore 恒为单点（最近前沿），"掩码首格"
    即该点；explore_rule=None 时不保证单点，此时本策略退化为"掩码序首个
    候选"，仅作诊断（不作为 baseline 口径）。
    """

    def act(self, tensor: np.ndarray, mask: np.ndarray, greedy: bool = False) -> int:
        if mask[IDX_PICK["quyuan"]]:
            return IDX_PICK["quyuan"]
        if mask[IDX_PICK["zhaojun"]]:
            return IDX_PICK["zhaojun"]
        if mask[IDX_DELIVER]:
            return IDX_DELIVER
        legal = np.flatnonzero(mask)
        if legal.size == 0:
            raise RuntimeError("合法选项集为空（信念图异常：来路边界缺失？）")
        return int(legal[0])


def _topology_kwargs(cfg):
    return dict(
        maze=build_fixed_maze(cfg) if cfg.maze_fixed is not None else None,
        maze_braiding=cfg.maze_braiding_stage1,
        maze_loops_range=tuple(cfg.maze_loops_stage1) if cfg.maze_loops_stage1 is not None else None,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="零参数规则 baseline 评估（无 torch 依赖）")
    ap.add_argument("--config", required=True, help="algo/configs/*.yaml")
    ap.add_argument("--eval-seeds", type=int, default=100, help="held-out 评估 seed 数")
    ap.add_argument("--official", action="store_true", help="改跑官方固定赛图（env_randomize=False）")
    args = ap.parse_args()

    cfg = TrainConfig.from_yaml(args.config)
    if args.official:
        cfg.maze_fixed = "official"
        cfg.env_randomize = False
    if cfg.explore_rule not in ("nearest", "unvisited"):
        print(f"[警告] config 的 explore_rule={cfg.explore_rule!r} 非 'nearest'/"
              f"'unvisited'，合法 Explore 非单点，baseline 口径不成立（结果仅作诊断）")

    def factory():
        return BamerEnv(randomize=cfg.env_randomize, max_steps=cfg.env_max_steps,
                        **_topology_kwargs(cfg),
                        lidar=LidarSpec(n_beams=cfg.lidar_n_beams,
                                        max_range=cfg.lidar_max_range, noise_sigma=0.0))

    seeds = [int(s) for s in np.random.default_rng(cfg.seed + 777).integers(0, 2**31 - 1,
                                                                           args.eval_seeds)]
    belief = BeliefState(n=cfg.maze_n, max_range=cfg.lidar_max_range, scan_memo=cfg.scan_memo,
                         use_dist=cfg.dist_channel, use_dir=cfg.dir_channel)
    executor = Executor(belief, max_option_steps=cfg.env_max_steps, lazy_replan=cfg.lazy_replan,
                        cluster_sweep=cfg.cluster_sweep)
    suite = "official" if args.official else "held-out"
    summary = evaluate(RuleTimingPolicy(), factory, seeds, belief, executor, suite=suite,
                       frontier_only=cfg.frontier_mask,
                       fallback_unvisited=cfg.fallback_unvisited,
                       explore_rule=cfg.explore_rule,
                       explore_granularity=cfg.explore_granularity,
                       channel_keep=cfg.channel_keep,
                       use_traj=cfg.use_traj)

    # 逐 seed 场景复现（全知参照需要布点 GT：评估侧特权）
    scenes = {}
    for seed in seeds:
        env = BamerEnv(randomize=cfg.env_randomize, max_steps=cfg.env_max_steps,
                       **_topology_kwargs(cfg),
                       lidar=LidarSpec(n_beams=cfg.lidar_n_beams, max_range=cfg.lidar_max_range))
        env.reset(seed=seed)
        scenes[seed] = env.scene
        env.close()
    summary = summarize_with_reference(summary, scenes)

    print(f"\n[零参数规则 baseline | 套件 {suite}] {summary.n_episodes} seeds")
    print(f"  成功率        {summary.success_rate:.2%}")
    if summary.mean_total_steps is not None:
        print(f"  平均总步数    {summary.mean_total_steps:.1f}")
        print(f"  平均搜寻步数  {summary.mean_search_steps}")
        print(f"  平均派送步数  {summary.mean_delivery_steps}")
        print(f"  平均 option 数 {summary.mean_options:.1f}")
    print(f"  探索区域率    {summary.mean_explored_ratio:.2%}")
    print(f"  墙知识率      {summary.mean_wall_knowledge_ratio:.2%}")
    if summary.mean_gap_to_reference is not None:
        print(f"  与全知参照差距 {summary.mean_gap_to_reference:.1f} 步")


if __name__ == "__main__":
    main()
