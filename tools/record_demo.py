# -*- coding: utf-8 -*-
"""演示录制（2026-11-24）：官方固定图主模型 checkpoint 逐步回放数据 → demo/demo_data.js。

两套件：
    official = 固定官方 PPT 赛图（maze_fixed="official"，场景确定性，1 集）；
    random   = held-out 协议随机图（randomize + braiding 0.8 + 补环 U[25,50]），
               seed 取 held-out 评估协议（default_rng(seed+777)）的前 N 个——
               逐集成绩与已发布 held-out 统计同源可比。

录制方式：无侵入环境代理截获 env.step（评估侧特权，机器鼠算法侧输入不变，
R1 不受影响）。每低层步一帧：位姿/朝向/携带/识别/送达、信念墙账本（南/西，
0 未知 1 空 2 墙）、到访格集、非 Reported 事件、option 边界（选项/种类/目标
格/合法候选数/Q 统计）。每集附 GT（真实墙线/布点，仅渲染对照用）。

帧的信念快照取自"下一步 env.step 调用时"的 belief 状态（executor 在
env.step 后才 b.observe），故实现为 pending 帧惰性落账，保证帧与账本严格
同步；episode 结束统一冲账。

用法：
    python tools/record_demo.py
        # 默认：algo/configs/demo.yaml + algo/runs/official_fixed/checkpoint_stage1_final.pt
        # 生成 demo/demo_data.js（官方固定图 + 随机图 ×10 套件）
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np

from algo.actions import IDX_DELIVER, IDX_PICK, N_EXPLORE, legal_mask, option_target
from algo.agent import SMDPDQNAgent
from algo.belief import BeliefState, HEADINGS
from algo.eval import omniscient_reference_path
from algo.executor import Executor
from algo.trainer import TrainConfig, build_fixed_maze, input_channels
from bamer_env.env import BamerEnv
from bamer_mouse.lidar import LidarSpec

# 事件类型 → 单字符码（Reported 每步必发，不入帧）
EVENT_CODES = {"Arrived": "A", "ImageFeed": "I", "Pickup": "P", "DestinationFeed": "F",
               "Collision": "C", "TaskComplete": "T", "Timeout": "O"}


def _pack3(arr: np.ndarray) -> str:
    """(n,n) uint8 [x][y]（值 0/1/2）→ 128 hex，展平序 i = y*n+x，2 bit/格。"""
    bits = 0
    for v in arr.T.reshape(-1):
        bits = (bits << 2) | int(v)
    return format(bits, "0128x")


def _pack1(vals) -> str:
    """bool 序列（长 256，i = y*n+x）→ 64 hex。"""
    bits = 0
    for v in vals:
        bits = (bits << 1) | (1 if v else 0)
    return format(bits, "064x")


def _maze_hex(maze, direction: str) -> str:
    """真实墙线 GT：has_wall 位掩码（1=墙），i = y*n+x，64 hex。"""
    n = maze.n
    bits = 0
    for i in range(n * n):
        bits = (bits << 1) | (1 if maze.has_wall(i % n, i // n, direction) else 0)
    return format(bits, "064x")


def _option_kind(idx: int) -> str:
    if idx < N_EXPLORE:
        return "E"
    for name, code in IDX_PICK.items():
        if idx == code:
            return f"P:{name}"
    if idx == IDX_DELIVER:
        return "D"
    return "?"


def _topology_kwargs(cfg: TrainConfig):
    return dict(
        maze=build_fixed_maze(cfg) if cfg.maze_fixed is not None else None,
        maze_braiding=cfg.maze_braiding_stage1,
        maze_loops_range=tuple(cfg.maze_loops_stage1) if cfg.maze_loops_stage1 is not None else None,
    )


class DemoRecorder:
    """环境代理：截获 step/reset 逐低层步记录帧，其余属性透传真实 env。

    信念快照时机：pending 帧在"下一次 env.step"时落账——此刻 executor 已对
    上一步 obs/info 完成 b.observe，帧与账本严格同步（episode 结束统一冲账）。
    """

    def __init__(self, env: BamerEnv, belief: BeliefState):
        self.env = env
        self.belief = belief
        self.frames = []
        self.pending = None
        self.gt = None
        self.cur_opt = None          # 下一帧将携带的 option 边界标注

    # ---- 代理接口（executor/评估环只用 reset/step）----
    def reset(self, **kw):
        out = self.env.reset(**kw)
        scene = self.env.scene
        maze = scene.maze
        self.gt = {
            "maze_s": _maze_hex(maze, "S"),
            "maze_w": _maze_hex(maze, "W"),
            "machines": {k: [int(v[0]), int(v[1])] for k, v in scene.state_machines.items()},
            "dests": {k: [int(v[0]), int(v[1])] for k, v in scene.destinations.items()},
            "delivery": {k: str(v) for k, v in scene.delivery_map.items()},
            "start": [int(scene.start[0]), int(scene.start[1])],
            "start_heading": str(scene.start_heading),
        }
        self.frames = []
        obs_r, _ = out
        self.pending = {"car": None,
                        "id": [int(v) for v in obs_r["identified"]],
                        "dl": [int(v) for v in obs_r["delivered"]],
                        "e": [], "opt": None}
        return out

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._on_step(obs, info)
        return obs, reward, terminated, truncated, info

    def __getattr__(self, name):
        return getattr(self.env, name)

    # ---- 录制 ----
    def _flush(self):
        """落账 pending 帧：此刻 belief 已反映该帧步的全部 observe。"""
        if self.pending is None:
            return
        b = self.belief
        n = b.n
        frame = dict(self.pending)
        frame["c"] = int(b.cell[1] * n + b.cell[0])          # idx = y*n+x
        frame["h"] = HEADINGS.index(b.heading)
        frame["w"] = _pack3(b.ledger.sensed_south) + _pack3(b.ledger.sensed_west)
        visited = np.zeros(n * n, dtype=bool)
        for (x, y) in b.visited:
            visited[y * n + x] = True
        frame["v"] = _pack1(visited)
        frame["mk"] = {k: [int(v[0]), int(v[1])] for k, v in b.machine_known.items()}
        frame["dk"] = {k: [int(v[0]), int(v[1])] for k, v in b.dest_known.items()}
        self.frames.append(frame)
        self.pending = None

    def _on_step(self, obs, info):
        self._flush()
        events = [[EVENT_CODES.get(ev.type, ev.type),
                   {k: (int(v) if isinstance(v, (int, np.integer)) else str(v))
                    for k, v in ev.payload.items()}]
                  for ev in info.get("events", ()) if ev.type != "Reported"]
        self.pending = {
            "car": None if self.belief.carrying is None else str(self.belief.carrying),
            "id": [int(v) for v in obs["identified"]],
            "dl": [int(v) for v in obs["delivered"]],
            "e": events,
            "opt": self.cur_opt,
        }
        self.cur_opt = None

    def flush_final(self):
        self._flush()


def record_episode(agent, cfg: TrainConfig, seed: int, with_optimal: bool = False) -> dict:
    """贪心跑一条完整 episode 并录制（口径同 algo.eval.run_eval_episode）。

    with_optimal=True 时在 gt 中附带全图已知最优路径（固定官方图演示对照用）：
    gt["optimal"] = {"steps": int, "cells": [[x,y], ...]}。
    """
    belief = BeliefState(n=cfg.maze_n, max_range=cfg.lidar_max_range, scan_memo=cfg.scan_memo,
                         use_dist=cfg.dist_channel, use_dir=cfg.dir_channel)
    executor = Executor(belief, max_option_steps=cfg.env_max_steps, lazy_replan=cfg.lazy_replan,
                        cluster_sweep=cfg.cluster_sweep)
    env = BamerEnv(randomize=cfg.env_randomize, max_steps=cfg.env_max_steps,
                   **_topology_kwargs(cfg),
                   lidar=LidarSpec(n_beams=cfg.lidar_n_beams, max_range=cfg.lidar_max_range,
                                   noise_sigma=0.0))
    rec = DemoRecorder(env, belief)
    obs, info = rec.reset(seed=seed)                # 走代理：采集 GT + 生成初始帧
    if with_optimal:
        opt = omniscient_reference_path(env.scene)
        if opt is not None:
            rec.gt["optimal"] = {"steps": int(opt["steps"]), "cells": opt["cells"]}
    belief.reset(env.scene.maze.n)
    belief.observe(obs, info)
    steps = 0
    options = 0
    search_steps = None
    terminated = truncated = False
    abort_guard = 0
    while True:
        s = belief.tensor(use_traj=cfg.use_traj)
        s = s[cfg.channel_keep] if cfg.channel_keep is not None else s
        mask = legal_mask(belief, frontier_only=cfg.frontier_mask,
                          fallback_unvisited=cfg.fallback_unvisited,
                          explore_rule=cfg.explore_rule,
                          explore_granularity=cfg.explore_granularity)
        action = agent.act(s, mask, greedy=True)
        target = option_target(action, belief)
        rec.cur_opt = {
            "o": int(action), "k": _option_kind(action),
            "t": [int(target[0]), int(target[1])],
            "n": int(mask.sum()), "ne": int(mask[:N_EXPLORE].sum()),
            "q": dict(agent.last_q_stats) if agent.last_q_stats else None,
        }
        result = executor.run(rec, action)          # 代理 env：逐步被录制
        options += 1
        steps += result.steps
        belief.commit_option(result.path, result.start_cell)
        if search_steps is None and belief.poi_complete():
            search_steps = steps
        terminated, truncated = result.terminated, result.truncated
        if result.steps == 0:
            abort_guard += 1
            if abort_guard >= 8:
                break
        else:
            abort_guard = 0
        if terminated or truncated:
            break
    rec.flush_final()
    env.close()
    n = belief.n
    metrics = {
        "success": bool(terminated),
        "steps": int(steps),
        "search": None if search_steps is None else int(search_steps),
        "delivery": (int(steps - search_steps)
                     if (search_steps is not None and terminated) else None),
        "options": int(options),
        "explored": len(belief.visited) / (n * n),
    }
    return {"seed": int(seed), "metrics": metrics, "gt": rec.gt, "frames": rec.frames}


def main() -> None:
    ap = argparse.ArgumentParser(description="演示回放数据录制（17 通道 nearest_top3 固定场景 checkpoint）")
    ap.add_argument("--config", default="algo/configs/demo.yaml")
    ap.add_argument("--checkpoint",
                    default="algo/runs/official_fixed/checkpoint_stage1_final.pt")
    ap.add_argument("--random-seeds", type=int, default=10, help="随机图套件 seed 数")
    ap.add_argument("--out", default="demo/demo_data.js")
    args = ap.parse_args()

    import torch

    cfg = TrainConfig.from_yaml(args.config)
    ckpt = torch.load(args.checkpoint, weights_only=False, map_location="cpu")
    agent = SMDPDQNAgent(in_channels=input_channels(cfg), n=cfg.maze_n, aux_head=cfg.aux_head,
                         dist_channel=cfg.dist_channel, dilated=cfg.dilated_backbone,
                         dir_channel=cfg.dir_channel, device="cpu", seed=cfg.seed,
                         compact=cfg.compact_actions, trunk_width=cfg.trunk_width)
    agent.load_state_dict(ckpt["agent"])
    agent.online.eval()
    print(f"[录制] checkpoint={args.checkpoint}（评估 device=cpu，贪心 ε=0）")

    suites = {}

    # ── 固定官方赛图：场景确定性，1 集 ──
    cfg_official = TrainConfig.from_yaml(args.config)
    cfg_official.maze_fixed = "official"
    cfg_official.env_randomize = False
    ep = record_episode(agent, cfg_official, seed=0, with_optimal=True)
    suites["official"] = {
        "label": "固定官方赛图",
        "note": "官方 PPT 赛图、固定官方布点（屈原(7,11)/昭君(2,9)）——场景确定性，回放恒为同一条轨迹",
        "episodes": [ep],
    }
    m = ep["metrics"]
    print(f"  official seed0: success={m['success']} steps={m['steps']} "
          f"search={m['search']} delivery={m['delivery']} options={m['options']}")

    # ── 随机地图：held-out 协议 seed 前 N 个 ──
    seeds = [int(v) for v in np.random.default_rng(cfg.seed + 777).integers(
        0, 2**31 - 1, args.random_seeds)]
    episodes = []
    for i, seed in enumerate(seeds):
        ep = record_episode(agent, cfg, seed=seed)
        m = ep["metrics"]
        episodes.append(ep)
        print(f"  random [{i + 1}/{len(seeds)}] seed={seed}: success={m['success']} "
              f"steps={m['steps']} search={m['search']} delivery={m['delivery']} "
              f"options={m['options']}")
    ok = [e for e in episodes if e["metrics"]["success"]]
    tot = [e["metrics"]["steps"] for e in ok]
    suites["random"] = {
        "label": f"随机地图 ×{len(seeds)}",
        "note": ("held-out 评估协议同款随机图（braiding 0.8 + 补环 U[25,50] + 随机布点），"
                 "seed 取 held-out 协议前 %d 个" % len(seeds)),
        "episodes": episodes,
    }
    print(f"  random 汇总: {len(ok)}/{len(episodes)} 成功，"
          f"成功集平均 {np.mean(tot):.1f} 步")

    data = {
        "generated": time.strftime("%Y-%m-%d %H:%M"),
        "config": args.config,
        "checkpoint": args.checkpoint,
        "suites": suites,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("window.DEMO_DATA = ")
        f.write(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
        f.write(";\n")
    size = os.path.getsize(args.out) / 1e6
    print(f"[录制完成] {args.out}（{size:.2f} MB）")


if __name__ == "__main__":
    main()
