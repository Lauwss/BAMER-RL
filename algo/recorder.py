# -*- coding: utf-8 -*-
"""训练 episode 逐步录制（2026-12-01，用户确认立项："每一个 episode 的执行过程"）。

`TrainingRecorder` 是 `BamerEnv` 的只读代理：截获 `reset`/`step`，逐低层步记录
帧与 option 边界，供 `demo/train.html` 训练过程可视化（数据由
`tools/export_train_demo.py` 从 `record/episodes.jsonl` 导出）。

铁律（AGENT.md §4 语义不变）：
- 只读：不调用 `env.step`、不消耗任何 RNG（环境 seed 流 / ε 流 / 采样流 / torch）；
- `TrainConfig.record_episodes=False`（默认）时本模块完全不参与，训练逐位不变；
- GT（scene 墙线/布点）只在录制侧使用（评估侧特权，R1 不受影响——算法侧
  输入仍只有传感器与事件）。

帧格式（JSON-able，增量墙账本；JS 端按帧序应用 `w` 基底 + `dW` 增量）：
    c: 格索引 (y*n+x)     h: 朝向索引 0-3（N/E/S/W）
    car: 携带（null / "quyuan" / "zhaojun"）
    id/dl: 已识别/已送达 [2]int（来自 obs，算法合法观测）
    e: 非 Reported 事件 [[code, payload], ...]
    oi: 所属 option 序号（决策边界联动；帧区间由 finish 时回填 i0/i1）
    w: 首帧基底——墙账本完整 256 hex（南层 128 + 西层 128，2bit/格，序 y*n+x）
    dW: 后续帧增量 "s<hex2><v>,w<hex2><v>,..."（相对上一帧；无变化则省略）
    mk/dk: 信念已知机器/终点 {name:[x,y]}（渲染用）

每 episode 一行 JSONL（`record/episodes.jsonl`，append+flush，崩溃不丢已录集）：
    {stage, idx, seed, metrics, gt, options, frames}

option 记录（决策即录）：{a,k,t,n,ne,eps,rand,q,tau,reward,success,aborted,
terminated,truncated,i0,i1}；`rand=True` = ε 随机分支（无前向，last_q_stats 为空）。
"""
import csv
import json
import os

import numpy as np

from .actions import N_EXPLORE, IDX_DELIVER, IDX_PICK, option_target
from .belief import HEADINGS

_EVENT_CODES = {"Arrived": "A", "ImageFeed": "I", "Pickup": "P", "DestinationFeed": "F",
                "Collision": "C", "TaskComplete": "T", "Timeout": "O"}
_MINI_FIELDS = ["options", "success_rate", "mean_total_steps", "mean_search_steps",
                "mean_options", "mean_explored_ratio"]


def _jsonable(v):
    """numpy 标量 → 原生类型（json.dumps 兼容）。"""
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v


def _pack3(arr: np.ndarray) -> str:
    """(n,n) uint8 [x][y]（值 0 未知 / 1 空 / 2 墙）→ 128 hex，序 i = y*n+x，2 bit/格。"""
    bits = 0
    for v in arr.T.reshape(-1):
        bits = (bits << 2) | int(v)
    return format(bits, "0128x")


def _maze_hex(maze, direction: str) -> str:
    """真实墙线 GT：has_wall 位掩码（1=墙），序 i = y*n+x，64 hex。"""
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


class TrainingRecorder:
    """训练 episode 逐步录制（只读 env 代理，零 RNG 消耗）。"""

    def __init__(self, env, belief, record_dir: str):
        self.env = env
        self.belief = belief
        self.record_dir = record_dir
        os.makedirs(record_dir, exist_ok=True)
        self.spool_path = os.path.join(record_dir, "episodes.jsonl")
        self.gt = None
        self.frames = []
        self.options = []
        self.pending = None
        self._prev = None          # 上一帧墙账本（南, 西）快照
        self._cur_opt = None       # 当前执行中的 option 序号

    # ---- 代理接口（训练环只用 reset / step / scene）----
    def reset(self, **kw):
        out = self.env.reset(**kw)
        obs, _ = out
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
        self.options = []
        self.pending = {"car": None,
                        "id": [int(v) for v in obs["identified"]],
                        "dl": [int(v) for v in obs["delivered"]],
                        "e": [], "oi": None}
        self._prev = None
        self._cur_opt = None
        return out

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._flush()
        events = [[_EVENT_CODES.get(ev.type, ev.type),
                   {k: (int(v) if isinstance(v, (int, np.integer)) else str(v))
                    for k, v in ev.payload.items()}]
                  for ev in info.get("events", ()) if ev.type != "Reported"]
        self.pending = {"car": None if self.belief.carrying is None else str(self.belief.carrying),
                        "id": [int(v) for v in obs["identified"]],
                        "dl": [int(v) for v in obs["delivered"]],
                        "e": events, "oi": self._cur_opt}
        return obs, reward, terminated, truncated, info

    def __getattr__(self, name):
        return getattr(self.env, name)

    # ---- 录制 ----
    def begin_option(self, action: int, mask: np.ndarray, agent) -> None:
        """决策即录（executor.run 之前；belief 为决策时刻状态）。"""
        target = option_target(action, self.belief)
        self._cur_opt = len(self.options)
        self.options.append({
            "a": int(action), "k": _option_kind(int(action)),
            "t": [int(target[0]), int(target[1])],
            "n": int(mask.sum()), "ne": int(mask[:N_EXPLORE].sum()),
            "eps": round(float(agent.epsilon()), 4),
            "rand": bool(agent.last_q_stats is None),
            "q": dict(agent.last_q_stats) if agent.last_q_stats else None,
            "tau": 0, "reward": 0.0, "success": False, "aborted": False,
            "terminated": False, "truncated": False, "i0": None, "i1": None,
        })

    def end_option(self, result, reward: float) -> None:
        o = self.options[self._cur_opt]
        o.update({"tau": int(result.steps), "reward": round(float(reward), 3),
                  "success": bool(result.success), "aborted": bool(result.aborted),
                  "terminated": bool(result.terminated),
                  "truncated": bool(result.truncated)})

    def _flush(self) -> None:
        """落账 pending 帧：此刻 belief 已反映该帧步的全部 observe。"""
        if self.pending is None:
            return
        b = self.belief
        n = b.n
        frame = dict(self.pending)
        frame["c"] = int(b.cell[1] * n + b.cell[0])       # idx = y*n+x
        frame["h"] = HEADINGS.index(b.heading)
        s, w = b.ledger.sensed_south, b.ledger.sensed_west
        if self._prev is None:
            frame["w"] = _pack3(s) + _pack3(w)            # 首帧基底
        else:
            parts = []
            for layer, prev, cur in (("s", self._prev[0], s), ("w", self._prev[1], w)):
                prev_f, cur_f = prev.T.ravel(), cur.T.ravel()   # 展平序 i = y*n+x
                for i in np.flatnonzero(prev_f != cur_f):
                    parts.append(f"{layer}{int(i):02x}{int(cur_f[i])}")
            if parts:
                frame["dW"] = ",".join(parts)
        self._prev = (s.copy(), w.copy())
        frame["mk"] = {k: [int(v[0]), int(v[1])] for k, v in b.machine_known.items()}
        frame["dk"] = {k: [int(v[0]), int(v[1])] for k, v in b.dest_known.items()}
        self.frames.append(frame)
        self.pending = None

    def finish_episode(self, row: dict) -> None:
        """episode 结束：回填 option 帧区间，追加一行 JSONL 并 flush。"""
        self._flush()
        bounds = {}
        for i, f in enumerate(self.frames):
            oi = f.get("oi")
            if oi is None:
                continue
            if oi not in bounds:
                bounds[oi] = [i, i]
            else:
                bounds[oi][1] = i
        for oi, o in enumerate(self.options):
            if oi in bounds:
                o["i0"], o["i1"] = bounds[oi]
        rec = {
            "stage": row.get("stage"),
            "idx": int(row.get("episode", -1)),
            "seed": int(row.get("seed", -1)),
            "metrics": _jsonable({k: v for k, v in row.items()
                                  if k not in ("stage", "episode", "seed")}),
            "gt": self.gt,
            "options": self.options,
            "frames": self.frames,
        }
        with open(self.spool_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
            fh.flush()
        self.frames = []
        self.options = []

    def log_mini_eval(self, options_seen: int, summary) -> None:
        """mini-eval 结果落盘（record/mini_eval.csv），供训练曲线打点。"""
        path = os.path.join(self.record_dir, "mini_eval.csv")
        new_file = not os.path.exists(path)
        with open(path, "a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=_MINI_FIELDS)
            if new_file:
                writer.writeheader()
            writer.writerow({
                "options": int(options_seen),
                "success_rate": round(float(summary.success_rate), 4),
                "mean_total_steps": (round(float(summary.mean_total_steps), 1)
                                     if summary.mean_total_steps is not None else ""),
                "mean_search_steps": (round(float(summary.mean_search_steps), 1)
                                      if summary.mean_search_steps is not None else ""),
                "mean_options": (round(float(summary.mean_options), 1)
                                 if summary.mean_options is not None else ""),
                "mean_explored_ratio": round(float(summary.mean_explored_ratio), 4),
            })
            fh.flush()
