# -*- coding: utf-8 -*-
"""确定性执行器：(格,朝向) 1024 态 BFS + 每步重规划 + 不可达中止（rl_algorithm_design.md §3.2）。

⚠️ 转向计步（铁律 R4）后最短路不是格子 BFS——纯格子图搜出的路多转弯，直接
吃掉步数指标。状态空间 (cell, heading) = 16×16×4 = 1024 态，每条边恰对应一个
D5 原语（F/TL/TR/TB），BFS 最短路 = 最少原语数 = 最少步数。

核心机制：
    - 每步重规划：option 执行途中信念在更新（新墙揭示），已规划路径可能被
      新发现的墙堵死——每步在最新信念图上重规划（1024 态 BFS，微秒级），
      只执行规划的第一个原语；
    - 不可达中止：目标在信念图上彻底不可达 → option 以失败终止，控制权交还
      高层（失败信号本身是探索信息）；
    - 碰撞一致性：执行器只在"已探明无墙"边界上规划 F，无噪声下不会碰撞；
      若发生（信念/环境不一致，如 Collision 事件揭示新墙），由每步重规划自然
      纠正（belief 已从事件更新账本）。

执行器展开的低层动作全部落在 D5 原语 {F, TL, TR, TB} 上（§3.2 约束）；option
终止条件 = 到达目标格 / 不可达中止 / 环境终止（terminated/truncated）/（门控
d6_redecide）前沿前提失效中止——Explore 目标的信息前提（目标格仍有未观测
墙槽）在执行途中被顺路扫描消掉时立即中止交还高层重选，不再 commit-until-done
走向已死目标。不可达中止在无噪声设定下中途不可触发（规划只走已探明开放边界，
开放事实不翻转），前提失效才是真正的途中失效信号（2026-11-23 D6 重决策）。
"""
from collections import deque
from dataclasses import dataclass, field
from typing import List, Optional, Set, Tuple

import heapq

import numpy as np

from bamer_env.maze import DIRS

from .actions import (N_EXPLORE, cluster_anchors, explore_premise_alive,
                      frontier_cells, option_target)
from .belief import HEADINGS, W_UNKNOWN, BeliefState

# 朝向转移：TL/TR/TB 作用在 HEADINGS 下标上（模 4），每个旋转原语计 1 步（R4）
_TURN = {"TL": -1, "TR": +1, "TB": +2}

Cell = Tuple[int, int]


def bfs_path(n: int, start_cell: Cell, start_heading: str, target: Cell,
             open_fn) -> Optional[List[str]]:
    """(格,朝向) BFS 最短路（最少原语数）。

    open_fn(cell, direction) -> bool：该边界"已探明无墙"判据。执行器传入
    belief.open_boundary（信念图），全知参照（eval.py）传入 GT 墙查询的取反。
    返回原语列表；起点即目标返回空表；不可达返回 None。
    """
    h0 = HEADINGS.index(start_heading)
    if start_cell == target:
        return []
    start = (start_cell[0], start_cell[1], h0)
    prev = {start: None}                    # state → (prev_state, primitive)
    dq = deque([start])
    while dq:
        x, y, h = dq.popleft()
        d = HEADINGS[h]
        dx, dy = DIRS[d]
        nx, ny = x + dx, y + dy
        if 0 <= nx < n and 0 <= ny < n and open_fn((x, y), d):
            ns = (nx, ny, h)
            if ns not in prev:
                prev[ns] = ((x, y, h), "F")
                if (nx, ny) == target:
                    return _reconstruct(prev, ns)
                dq.append(ns)
        for prim, dh in _TURN.items():
            ns = (x, y, (h + dh) % 4)
            if ns not in prev:
                prev[ns] = ((x, y, h), prim)
                dq.append(ns)
    return None


def bfs_path_weighted(n: int, start_cell: Cell, start_heading: str, target: Cell,
                      open_fn, gain, lam: float) -> Optional[List[str]]:
    """(格,朝向) 加权最短路（Dijkstra，2026-11-22 搜索效率修复 P1）。

    移动边 cost = max(0.1, 1 − λ·gain(进入格))，旋转边 cost = 1——路径代价
    = 步数 − 沿途信息收益折现，"顺路收割"未扫格。gain = 计划时账本快照的
    逐格未揭示邻接槽位数（0~4；规划期间账本不变，一次预计算查表）。非负
    托底 0.1 保证 Dijkstra 有效（哪怕信息赚翻，一步至少值一步）。λ=0 恒等
    退化为步数最短路（executor.plan 门控，λ=0 走原 bfs_path 逐位不变）。
    确定性 tie-break：(cost, 插入序) 二级键 + _TURN 固定顺序。
    """
    h0 = HEADINGS.index(start_heading)
    if start_cell == target:
        return []
    start = (start_cell[0], start_cell[1], h0)
    best = {start: 0.0}
    prev = {start: None}
    counter = 0
    heap = [(0.0, counter, start)]
    while heap:
        cost, _, st = heapq.heappop(heap)
        if cost > best.get(st, float("inf")):
            continue                                    # 过期堆项（已找到更优）
        x, y, h = st
        if (x, y) == target:                            # 弹出即最优（非负权 Dijkstra）
            return _reconstruct(prev, st)
        d = HEADINGS[h]
        dx, dy = DIRS[d]
        nx, ny = x + dx, y + dy
        if 0 <= nx < n and 0 <= ny < n and open_fn((x, y), d):
            ns = (nx, ny, h)
            nc = cost + max(0.1, 1.0 - lam * float(gain[nx, ny]))
            if nc < best.get(ns, float("inf")):
                best[ns] = nc
                prev[ns] = (st, "F")
                counter += 1
                heapq.heappush(heap, (nc, counter, ns))
        for prim, dh in _TURN.items():
            ns = (x, y, (h + dh) % 4)
            if cost + 1.0 < best.get(ns, float("inf")):
                best[ns] = cost + 1.0
                prev[ns] = (st, prim)
                counter += 1
                heapq.heappush(heap, (cost + 1.0, counter, ns))
    return None


def _reconstruct(prev: dict, state: Tuple[int, int, int]) -> List[str]:
    prims = []
    cur = state
    while prev[cur] is not None:
        cur, prim = prev[cur][0], prev[cur][1]
        prims.append(prim)
    prims.reverse()
    return prims


@dataclass
class OptionResult:
    """一次 option 执行的完整记录（SMDP 转移的原始材料）。"""
    option: int                     # 选项索引
    steps: int                      # τ：实际消耗的低层步数
    events: List[object] = field(default_factory=list)   # 执行期间全部交互事件
    path: List[Cell] = field(default_factory=list)       # 实际走过的格序列（含起点）
    success: bool = False           # 到达目标格
    aborted: bool = False           # 不可达中止（失败信号交还高层）
    invalidated: bool = False       # 前沿前提失效中止（D6 重决策：目标信息前提
                                    # 被顺路扫描消掉 → 途中中止交还高层重选）
    terminated: bool = False        # 环境终止（全任务完成 / 课程终止）
    truncated: bool = False         # 环境截断（超时）

    @property
    def start_cell(self) -> Optional[Cell]:
        return self.path[0] if self.path else None


class Executor:
    """option 执行器：持有一个 BeliefState，驱动 BamerEnv 直到 option 终止。"""

    def __init__(self, belief: BeliefState, max_option_steps: int = 512,
                 lazy_replan: bool = True, path_gain_lambda: float = 0.0,
                 redecide: bool = False, cluster_sweep: bool = False):
        self.belief = belief
        self.max_option_steps = int(max_option_steps)
        # D6 重决策（2026-11-23 失效即重选；默认关 = 逐位不变）：True 时 Explore
        # 目标的前沿前提（目标格有未观测墙槽，与 legal_mask frontier 语义同源）
        # 在 option 执行途中被顺路扫描消掉 → 立即中止交还高层重选。O(1)/步
        # （4 槽位查询），相对 1024 态 BFS 可忽略。零槽位目标（frontier 空回退 /
        # 宽掩码踩格语义）开始时即无前提，不检测——避免误杀"进格识别"目标。
        self.redecide = bool(redecide)
        # 按需重规划（2026-11-21 性能等价变换）：账本自上次规划后无变化时，确定性
        # BFS 从当前 (cell,heading) 必然给出缓存路径的剩余后缀 → 直接沿缓存执行，
        # 跳过逐步 BFS。等价性：BFS/运动学均确定性，路径后缀 = 现状重规划结果。
        # 账本逐帧比对（脏检测）保证任何新墙揭示即刻触发重规划，语义不变。
        # λ>0 时路径 = 账本快照的确定函数不变（gain 亦为账本纯函数）→ 等价性保持。
        self.lazy_replan = bool(lazy_replan)
        # 信息加权寻路（2026-11-22 搜索效率修复 P1）：λ>0 时移动边权
        # max(0.1, 1 − λ·gain(进入格))，路径顺路收割未扫格。默认 0 = 步数最短路
        # （逐位不变）。gain 为账本纯函数 → lazy_replan 等价性不受影响。
        self.path_gain_lambda = float(path_gain_lambda)
        # 扫簇语义（D6.1，2026-11-23 探索对象点→簇，用户确认立项；默认关逐位不变）：
        # 仅对 Explore 选项生效——到达锚点后不交还控制权，继续压向本簇快照中
        # 仍在前沿的最近成员，直至簇耗尽 / 剩余成员全不可达 / τ 上限 / 环境终止。
        # 攻击点级语义的回头路（ruleA 成功集 repeat 0.372：吃掉最近前沿后新最近
        # 前沿常在来路方向，贪心弃坑折返）。簇内寻路仍是确定性 BFS——Q 的排序权
        # 不进执行器（ruleB/qrank/hybrid 三连负：排序 RL 无增益）。
        self.cluster_sweep = bool(cluster_sweep)

    # ---------- 规划 ----------
    def plan(self, target: Cell) -> Optional[List[str]]:
        """在最新信念图上规划到 target 的原语序列（1024 态搜索）。

        实测注记（2026-11-20）：曾试做 numpy 前沿扩展版，微基准 0.85ms vs 标量
        0.56ms（0.7×，更慢）——标量版提前终止只访问路径半径内 ~150 态，而逐层
        numpy 的固定开销（fancy indexing/unique/分配）在 1024 态规模摊不平，
        短路占优时标量更快。负结果详见 CHANGELOG，勿再重复此优化方向。
        """
        b = self.belief
        if self.path_gain_lambda > 0.0:
            gain = self._gain_array()
            return bfs_path_weighted(b.n, b.cell, b.heading, target,
                                     b.open_boundary, gain, self.path_gain_lambda)
        return bfs_path(b.n, b.cell, b.heading, target, b.open_boundary)

    def _gain_array(self) -> np.ndarray:
        """逐格未揭示邻接槽位数（账本纯函数；256 格 × 4 槽查表，µs 级）。

        语义 = "站在该格，本次扫描将揭示的 own 槽位数"（雷达 2.0 量程内更远
        槽位的收益未计入——v1 取最直接的主项，避免对角几何的模糊归属）。
        """
        b = self.belief
        led = b.ledger
        g = np.zeros((b.n, b.n), dtype=np.float32)
        for x in range(b.n):
            for y in range(b.n):
                c = 0
                for d in HEADINGS:
                    if led.wall_value(x, y, d) == W_UNKNOWN:
                        c += 1
                g[x, y] = c
        return g

    # ---------- 执行 ----------
    def _nearest_member(self, members: Set[Cell]) -> Optional[Cell]:
        """簇内最近可达成员（bfs_path 原语数 argmin，tie 取 (x,y) 字典序）。

        剩余成员全不可达（新墙揭示隔断）→ None：扫簇以正常完成交还（非 abort
        ——已扫部分算数，不可达部分本就归 "隔离区域"，frontier 几何性质保证）。
        """
        b = self.belief
        best: Optional[Tuple[Tuple[int, Cell], Cell]] = None
        for c in sorted(members):
            p = bfs_path(b.n, b.cell, b.heading, c, b.open_boundary)
            if p is None:
                continue
            key = (len(p), c)
            if best is None or key < best[0]:
                best = (key, c)
        return None if best is None else best[1]

    def run(self, env, option_idx: int) -> OptionResult:
        """执行一个高层选项：展开为原语序列，每步重规划，直至 option 终止。

        终止：到达目标（success）/ 不可达（aborted）/ 环境终止 / 步数保险丝 /
        前提失效（invalidated，仅 redecide 门控开启时）——均交还高层。
        前置条件：option_idx 已过合法性掩码（trainer 负责；此处仅防御校验）。
        信念逐步更新（belief.observe），option 结束后由 trainer 登记轨迹账本。
        cluster_sweep=True 且为 Explore 选项（D6.1，2026-11-23）：到达锚点后不
        交还控制权，继续压向本簇快照中仍在前沿的最近成员，直至簇耗尽 / 剩余
        成员全不可达 / τ 上限 / 环境终止——点语义（默认关）保持"到达即交还"
        逐位不变。攻击点级语义的回头路（吃掉最近前沿后新最近前沿常在来路方向，
        贪心弃坑折返，ruleA 成功集 repeat 0.372）。
        """
        b = self.belief
        target = option_target(option_idx, b)
        result = OptionResult(option=option_idx, steps=0)
        result.path = [b.cell]

        if b.cell == target:
            # 目标即当前格：合法掩码已排除 Explore 自身格；Pick/Deliver 到位即完成
            # 的状态在掩码语义下不可能持久（拾取/派送随到达即时生效），防御性立即成功
            result.success = True
            return result

        # D6 重决策（失效即重选）：仅对"option 开始时仍带信息前提"的 Explore
        # 目标做逐步失效检测（前提 = 掩码 frontier 语义的目标格未观测墙槽）。
        # 途中前提死亡 → 中止交还高层重选；到达/不可达判定不受影响（到达在
        # 观测后先判，未被顺路扫描杀死的目标照常走满）。
        watch = (self.redecide and option_idx < N_EXPLORE
                 and explore_premise_alive(b, target))

        # D6.1 扫簇：锚点簇成员快照（掩码时刻与 run 之间信念不变，锚点必在簇表）
        sweep: Optional[Set[Cell]] = None
        if self.cluster_sweep and option_idx < N_EXPLORE:
            fron = frontier_cells(b)
            fron.discard(b.cell)
            anchors = cluster_anchors(b, fron)
            if target in anchors:
                sweep = {c for c in anchors[target] if c != b.cell}

        active_target = target
        plan: Optional[List[str]] = None    # 缓存路径（lazy 模式沿后缀执行）
        plan_i = 0
        plan_ledger: Optional[Tuple[np.ndarray, np.ndarray]] = None
        while result.steps < self.max_option_steps:
            if watch and not explore_premise_alive(b, target):
                result.invalidated = True   # 前提失效 → 失败信号交还高层（重选）
                break
            if self.lazy_replan:
                dirty = (plan is None or plan_i >= len(plan)
                         or not (np.array_equal(plan_ledger[0], b.ledger.sensed_south)
                                 and np.array_equal(plan_ledger[1], b.ledger.sensed_west)))
                if dirty:
                    plan = self.plan(active_target)
                    plan_i = 0
                    if plan is None:
                        result.aborted = True   # 不可达中止（失败信号交还高层）
                        break
                    plan_ledger = (b.ledger.sensed_south.copy(), b.ledger.sensed_west.copy())
                prim = plan[plan_i]             # 无新信息：缓存后缀 = 现状重规划结果
                plan_i += 1
            else:
                plan = self.plan(active_target)
                if plan is None:
                    result.aborted = True       # 不可达中止（失败信号交还高层）
                    break
                prim = plan[0]                  # 每步重规划：只执行第一个原语
            obs, _, terminated, truncated, info = env.step(prim)
            result.steps += 1
            result.events.extend(info["events"])
            result.terminated = bool(terminated)
            result.truncated = bool(truncated)
            b.observe(obs, info)
            if b.cell != result.path[-1]:
                result.path.append(b.cell)
            if b.cell == active_target:
                result.success = True       # 到达即成功（terminated 标志已先行记录）
                if sweep is not None:
                    fron = frontier_cells(b)
                    sweep = {c for c in sweep if c in fron and c != b.cell}
                    nxt = self._nearest_member(sweep) if sweep else None
                else:
                    nxt = None
                if nxt is None:
                    break                   # 点语义到达 / 簇耗尽 / 剩余成员全不可达 → 交还
                active_target = nxt         # 扫簇续压：换内部目标，强制重规划
                plan = None
                plan_i = 0
                plan_ledger = None
                if terminated or truncated:  # 环境终止优先于簇续扫
                    break
                continue
            if terminated or truncated:
                break
        else:
            result.aborted = True           # 步数保险丝（理论上不可达：BFS 有路必进展）
        return result
