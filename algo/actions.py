# -*- coding: utf-8 -*-
"""高层动作空间（D6 定稿，docs/rl_algorithm_design.md §3 / contract_v1.md §5）。

259 个离散选项 = 256 Explore(点) + 2 Pick(标签) + 1 Deliver(无参)：

    索引 0~255   Explore 目标格（idx = y*n+x，与 env obs cell 同构）
    索引 256     Pick("quyuan")
    索引 257     Pick("zhaojun")
    索引 258     Deliver

合法条件（动态掩码，网络侧 Q 置 −∞ 且不进 dueling 均值）：
    Explore(x,y)：目标格已知空闲（信念图开放边界/到访格）且从当前格在信念图上
                  BFS 可达，且 ≠ 当前格（τ=0 的空转 option 会被掩码排除——
                  否则可能构造出步数永不推进的死循环）；
    Pick(标签)：  该机已识别 且 手上为空（单机负载已确认）；
    Deliver：    手上有机器 且 对应终点已定位（delivery_map 硬编码执行器——
                 题目规则"识别为屈原→楚国 / 昭君→西汉"，非场景泄漏）。

Deliver 合法性引入时序约束：终点未定位前 Deliver 非法，策略被迫先完成足够
探索；无需终止动作——选择 Pick/Deliver 而非 Explore 本身就是"停止探索"。
"""
from collections import deque
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from bamer_env.maze import DIRS

from .belief import (BeliefState, DEST_NAMES, HEADINGS, MACHINE_NAMES,  # noqa: F401 (re-export)
                     W_UNKNOWN)

Cell = Tuple[int, int]

N_EXPLORE = 256
IDX_PICK = {"quyuan": 256, "zhaojun": 257}
IDX_DELIVER = 258
N_OPTIONS = 259

# 识别结果 → 派送目的地（题目规则；硬编码执行器，R1 允许：非场景内部字段）
DELIVERY_MAP = {"quyuan": "chuguo", "zhaojun": "xihan"}
DEST_NAMES = ("chuguo", "xihan")


def explore_index(cell: Cell, n: int = 16) -> int:
    """格 (x,y) → Explore 选项索引（= env obs cell 序号 y*n+x）。"""
    x, y = cell
    return y * n + x


def index_cell(idx: int, n: int = 16) -> Cell:
    """Explore 选项索引 → 格 (x,y)。"""
    return (int(idx) % n, int(idx) // n)


def option_label(idx: int, n: int = 16) -> str:
    """选项的人类可读标签（日志/诊断用）。"""
    if idx < N_EXPLORE:
        return f"Explore{index_cell(idx, n)}"
    for name, code in IDX_PICK.items():
        if idx == code:
            return f"Pick({name})"
    if idx == IDX_DELIVER:
        return "Deliver"
    raise ValueError(f"选项索引越界: {idx}")


def reachable_cells(belief: BeliefState, start: Cell) -> Set[Cell]:
    """信念图上的格级可达集（开放边界 = 已探明无墙；unknown = 不可通行的悲观约定）。

    起点恒在集合中；经开放边界扩展——开放边界意味着两侧格子均已知空闲
    （射线穿越即证），故可达集 ⊆ 已知空闲集。
    """
    seen = {start}
    stack = [start]
    n = belief.n
    while stack:
        x, y = stack.pop()
        for d, (dx, dy) in zip(HEADINGS, ((0, 1), (1, 0), (0, -1), (-1, 0))):
            nx, ny = x + dx, y + dy
            if 0 <= nx < n and 0 <= ny < n and (nx, ny) not in seen \
                    and belief.open_boundary((x, y), d):
                seen.add((nx, ny))
                stack.append((nx, ny))
    return seen


def frontier_cells(belief: BeliefState) -> Set[Cell]:
    """信念前沿格：可达且至少一个邻接墙槽未观测（站上扫描后信息量必严格增加）。

    几何性质（2026-11-21 诊断实验论证）：unknown 槽两侧格子必然从未被任何射线
    照亮，故任一 unknown 槽旁必存在"已照亮未扫描"的可达格 → frontier 为空
    ⟺ 可达区域完全观测（此时剩余 unknown 区域与可达部分真实隔离）。
    """
    fron: Set[Cell] = set()
    ledger = belief.ledger
    for (x, y) in reachable_cells(belief, belief.cell):
        for d in ("S", "W", "N", "E"):
            if ledger.wall_value(x, y, d) == W_UNKNOWN:
                fron.add((x, y))
                break
    return fron


def explore_premise_alive(belief: BeliefState, cell: Cell) -> bool:
    """Explore 目标的信息前提：目标格仍有未观测邻接墙槽（站上扫描后信息量必增）。

    frontier_cells 的 O(1) 单格版（同一槽位判据，逐格循环的提前退出）；执行器
    D6 重决策（失效即重选）逐步检测用。Pick/Deliver 的前提（已识别/已定位）
    为不可逆事实，恒成立——调用方只需对 Explore 索引调用。
    """
    ledger = belief.ledger
    x, y = cell
    return any(ledger.wall_value(x, y, d) == W_UNKNOWN for d in ("S", "W", "N", "E"))


def _cell_dists(belief: BeliefState, pool: Set[Cell]) -> Dict[Cell, int]:
    """单次 (格,朝向) BFS：返回 pool 内每格的最少原语数（不可达格不出现）。

    与"逐目标 bfs_path"逐位等价：状态图边权全 1，BFS 出队序 = 最短原语数，
    首达某格的距离 = min_h dist[(格, h)] = bfs_path 返回路径的长度。池外格
    不记录，候选全部出队即提前终止——实测比逐候选 BFS 快 ~30×（训练吞吐
    21.5 → 87.6 option/s，同一 seed 轨迹逐位相同）。
    """
    from .executor import _TURN          # 惰性：executor 反向依赖本模块（option_target）

    n = belief.n
    open_fn = belief.open_boundary
    start = (belief.cell[0], belief.cell[1], HEADINGS.index(belief.heading))
    dist = {start: 0}
    best: Dict[Cell, int] = {}
    remaining = set(pool)
    if belief.cell in remaining:         # 起点即目标 = 空路径（bfs_path 同义）
        best[belief.cell] = 0
        remaining.discard(belief.cell)
    dq = deque([start])
    while dq and remaining:
        x, y, h = dq.popleft()
        d0 = dist[(x, y, h)]
        if (x, y) in remaining:
            best[(x, y)] = d0
            remaining.discard((x, y))
            if not remaining:
                break
        d = HEADINGS[h]
        dx, dy = DIRS[d]
        nx, ny = x + dx, y + dy
        if 0 <= nx < n and 0 <= ny < n and open_fn((x, y), d):
            ns = (nx, ny, h)
            if ns not in dist:
                dist[ns] = d0 + 1
                dq.append(ns)
        for _prim, dh in _TURN.items():
            ns = (x, y, (h + dh) % 4)
            if ns not in dist:
                dist[ns] = d0 + 1
                dq.append(ns)
    return best


def _rule_cells(belief: BeliefState, pool: Set[Cell], mode: str) -> Set[Cell]:
    """规则选点集（2026-11-23 降 repeat/步数，oracle 探针实证可达域）。

    oracle 实测（30 seeds，cap1500）：nearest 100% 成功 / 搜寻 438 步 / 搜寻段
    repeat 0.266——系统性邻近选点即在目标域（400-500 步 / ≤30%），远优于学习
    Q 的自由排序（820 步 / 0.619）。pool = legal_mask 已收窄的候选池
    （frontier/fallback 之后），规则只做进一步收窄：
      nearest       → 最近单点（BFS 原语数 argmin，tie 取 (x,y) 字典序）
      nearest_band  → 距离 ≤ 1.5× 最近的带宽集（Q 在带宽内保留排序权）
      nearest_top3  → 距离最近的 3 个候选（固定基数，Q 在 top3 内排序）
      nearest_top5  → 距离最近的 5 个候选（固定基数，Q 在 top5 内排序）
    top-k 按 (距离, (x,y) 字典序) 升序取前 k（不足 k 个全给），
    nearest_topk 是 nearest_band 的固定基数替代（避免近距带宽退化为单点）。
    返回空集 = 不限制（池空/全不可达的保底，合法集非空性质由调用方保证）。
    实现注记：距离由一次单源 BFS 全给（_cell_dists），不再逐候选跑 bfs_path。
    """
    dist = _cell_dists(belief, pool)
    if not dist:
        return set()
    near_len = min(dist.values())
    if mode == "nearest":
        return {min((ln, c) for c, ln in dist.items())[1]}
    if mode == "nearest_band":
        return {c for c, ln in dist.items() if ln <= near_len * 1.5}
    if mode in ("nearest_top3", "nearest_top5"):
        k = int(mode.rsplit("top", 1)[1])
        ranked = sorted((ln, c) for c, ln in dist.items())
        return {c for _, c in ranked[:k]}
    raise ValueError(f"explore_rule 非法: {mode!r}")


def _clusters(pool: Set[Cell]) -> List[Set[Cell]]:
    """前沿池的 8-连通分量（D6.0，2026-11-23 探索对象点→簇）。

    纯集合运算（与信念无关）：走廊口的连续前沿线自然成簇，单格簇 = 退化情形
    （全体单格簇时簇粒度 ≡ 点粒度，见 test_explore_cluster 退化等价）。
    """
    remaining = set(pool)
    comps: List[Set[Cell]] = []
    while remaining:
        seed = remaining.pop()
        comp = {seed}
        dq = deque([seed])
        while dq:
            x, y = dq.popleft()
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nb = (x + dx, y + dy)
                    if nb in remaining:
                        remaining.discard(nb)
                        comp.add(nb)
                        dq.append(nb)
        comps.append(comp)
    return comps


def cluster_anchors(belief: BeliefState, pool: Set[Cell]) -> Dict[Cell, Set[Cell]]:
    """前沿池的簇锚点表（D6.0）：{锚点格: 簇成员集}。

    锚点 = 簇内 BFS 距离最近成员（tie 取 (x,y) 字典序），距离由一次单源 BFS
    全给（_cell_dists 复用，µs 级）。锚点性质（test_explore_cluster 锁死）：
    锚点 ∈ 其簇；簇划分 = pool 的 8-连通划分；全体单格簇时锚点表 ≡ pool 自身。
    无可达成员的簇不产生锚点（与点级规则对不可达前沿的丢弃同义）；
    pool 空/全不可达 → 空表（调用方保底，不收窄）。
    不变量：nearest 簇锚点 ≡ nearest 点（全局最近前沿格必为其簇锚点）。
    """
    if not pool:
        return {}
    dists = _cell_dists(belief, pool)
    if not dists:
        return {}
    anchors: Dict[Cell, Set[Cell]] = {}
    for comp in _clusters(pool):
        best: Optional[Tuple[Tuple[int, Cell], Cell]] = None
        for c in comp:
            d = dists.get(c)
            if d is None:                           # 不可达成员不能当锚点
                continue
            key = (d, c)
            if best is None or key < best[0]:
                best = (key, c)
        if best is not None:
            anchors[best[1]] = comp
    return anchors


def legal_mask(belief: BeliefState, frontier_only: bool = False,
               fallback_unvisited: bool = False,
               explore_rule: Optional[str] = None,
               explore_granularity: str = "point") -> np.ndarray:
    """当前信念下的合法选项掩码 (259,) bool。

    调用时机 = 决策边界（belief 已消费到当前步的 obs/info）。
    frontier_only=True（2026-11-21 探索塌缩修复，§改动1）：Explore 目标收窄为
    信念前沿格——零信息目标被排除出候选集，消除贪心微步环；Explore 执行必然
    揭示 ≥1 未知墙槽，与势能 shaping 的增量语义一致。frontier 为空（可达区域
    完全观测）时回退全可达集。
    fallback_unvisited=True（2026-11-22 盲区修复，评估侧验证）：frontier 空的回退
    集再收窄为"未到访可达格"——信息已闭合但 POI 未识别时，剩余唯一任务信号就是
    踩格（识别须进格、进零信息格在 frontier/shaping 语义下无梯度），全可达回退
    会令贪心在已到访格间极限环绕（failure_anatomy 实测末段 ~560 步零进展）。
    未到访集为空（全覆盖）时回退全可达集，保证合法集非空。
    explore_rule（2026-11-23 降 repeat/步数，oracle 实证）：在上述池内再做规则
    收窄——"nearest" 单点 / "nearest_band" 1.5× 带宽 /
    "nearest_top3"/"nearest_top5" 固定最近 k 个候选（Q 在 top-k 内排序）。
    规则集空 = 不限制保底。
    "unvisited"（2026-12-03 搜索效率实验，默认关）：目标池整体切换为"可达未访
    格"（不再只在前沿内选），池内仍取最近单点；未访集为空时回落上述
    frontier/fallback 语义。与 frontier_only 的差异 = 已观测但未踩的格也进入
    候选：POI 识别按"踩格"触发（机器/终点均如此），故先踩近处的已观测格
    可更早完成识别。实验证据见 docs/CHANGELOG 2026-12-03：held-out 100
    seeds cap1500 总步数 461.7→431.2、搜寻 432.2→408.8（100% 成功）；
    cap600 成功率 80%→93%。
    explore_granularity（D6.0，2026-11-23 探索对象点→簇，默认 point 逐位不变）：
    "cluster" = 前沿池收窄为每 8-连通簇一个锚点（Q 在簇粒度排序/规则选最近簇）；
    仅作用于前沿池——fallback 踩格保持点级（踩格识别的语义就是进格，非扫簇）；
    frontier_only=False 时忽略（簇原料只来自前沿）。锚点集空 = 不收窄保底。
    合法集保证非空：机器鼠来路边界必然已探明无墙（每个到访格的入射开放
    边界由扫描揭示），Explore 回溯目标恒存在。
    """
    if explore_granularity not in ("point", "cluster"):
        raise ValueError(f"explore_granularity 仅支持 'point'/'cluster'，得到 {explore_granularity!r}")
    n = belief.n
    mask = np.zeros(N_OPTIONS, dtype=bool)
    reach = reachable_cells(belief, belief.cell)
    reach.discard(belief.cell)                      # 排除 τ=0 空转目标
    # "unvisited" 规则 = 目标池切换到未访可达格（见 docstring）；未访集为空时
    # 不覆盖，继续走原 frontier/fallback 逻辑。池内选择复用 nearest。
    rule_mode = explore_rule
    unvisited_override = False
    if explore_rule == "unvisited":
        rule_mode = "nearest"
        unvisited = {c for c in reach if c not in belief.visited}
        if unvisited:
            reach = unvisited
            unvisited_override = True
    if frontier_only and not unvisited_override:
        fron = frontier_cells(belief)
        fron.discard(belief.cell)
        if fron:                                    # 空 = 可达区域完全观测 → 回退
            reach = fron
            if explore_granularity == "cluster":
                anchors = cluster_anchors(belief, reach)
                if anchors:                         # 全簇不可达的保底：维持点池
                    reach = set(anchors)
        elif fallback_unvisited:
            unvisited = {c for c in reach if c not in belief.visited}
            if unvisited:                           # 仍有未踩格 → 踩格回退
                reach = unvisited
    if rule_mode is not None:
        rule_set = _rule_cells(belief, reach, rule_mode)
        if rule_set:
            reach = rule_set
    for cell in reach:
        mask[explore_index(cell, n)] = True
    if belief.carrying is None:
        for name in MACHINE_NAMES:
            if name in belief.machine_known and name not in belief.machine_delivered:
                mask[IDX_PICK[name]] = True    # 已识别未送达才可 Pick（送达后回取无意义）
    else:
        dest = DELIVERY_MAP[belief.carrying]
        if dest in belief.dest_known:
            mask[IDX_DELIVER] = True
    if not mask.any():
        raise RuntimeError("合法选项集为空（信念图异常：来路边界缺失？）")
    return mask


def option_target(idx: int, belief: BeliefState) -> Cell:
    """选项目标格：Explore → 目标点；Pick → 该机已识别位置；Deliver → 终点定位格。"""
    if idx < N_EXPLORE:
        return index_cell(idx, belief.n)
    for name, code in IDX_PICK.items():
        if idx == code:
            if name not in belief.machine_known:
                raise ValueError(f"Pick({name}) 非法：该机未识别")
            return belief.machine_known[name]
    if idx == IDX_DELIVER:
        if belief.carrying is None:
            raise ValueError("Deliver 非法：手上无机器")
        dest = DELIVERY_MAP[belief.carrying]
        if dest not in belief.dest_known:
            raise ValueError(f"Deliver 非法：终点 {dest} 未定位")
        return belief.dest_known[dest]
    raise ValueError(f"选项索引越界: {idx}")
