/* BAMER 共享回放模块（demo/index.html 与 demo/train.html 共用）。
 *
 * 职责：数据解码 / 帧归一化（全量墙 vs 增量墙）/ 迷宫画布渲染 / 文案映射。
 * 页面侧只负责面板、控制条与播放引擎。
 *
 * 帧字段（两种数据来源统一归一化为 {ws, ww, v} 数组）：
 *   c 格索引(y*16+x)  h 朝向 0-3  car 携带  id/dl [2]  e [[code,payload]]
 *   opt 演示数据决策标记 / oi 训练数据 option 序号  mk/dk 已知机器/终点
 *   墙账本：演示数据每帧 "w"（256 hex 全量）；训练数据首帧 "w" + 后续 "dW"
 *   增量（"s<hex2><v>,w<hex2><v>"）。visited：演示数据 "v"（64 hex）；
 *   训练数据由 c 序列累加推导。
 */
window.BAMER = (function () {
  "use strict";
  var N = 16, CELL = 38, PAD = 12;
  var INK = "#111827", FREE = "#d1d5db", GTW = "#ef4444", VIS = "#dbeafe",
      PATH = "#93c5fd", TGT = "#2563eb", OPT = "#f97316";
  var MCOLOR = { quyuan: "#dc2626", zhaojun: "#7c3aed" };
  var MCHAR = { quyuan: "屈", zhaojun: "昭" };
  var DCOLOR = { chuguo: "#059669", xihan: "#d97706" };
  var DCHAR = { chuguo: "楚", xihan: "汉" };
  var DLABEL = { quyuan: "屈原", zhaojun: "昭君", chuguo: "楚国", xihan: "西汉" };
  var HEADINGS = ["N", "E", "S", "W"];
  var EV_LABEL = { A: "送达", I: "识别", P: "拾取", F: "发现终点", C: "碰撞", T: "任务完成", O: "超时" };

  /* ---- 解码 ---- */
  function decode2(str, off) {          // 128 hex（从 off*128 起）→ 256 格 × 2bit
    var out = new Uint8Array(256);
    for (var i = 0; i < 128; i++) {
      var v = parseInt(str[off * 128 + i], 16);
      out[2 * i] = (v >> 2) & 3; out[2 * i + 1] = v & 3;
    }
    return out;
  }
  function decode1(str) {               // 64 hex → 256 格 × 1bit
    var out = new Uint8Array(256);
    for (var i = 0; i < str.length; i++) {
      var v = parseInt(str[i], 16);
      for (var b = 0; b < 4; b++) out[4 * i + b] = (v >> (3 - b)) & 1;
    }
    return out;
  }
  function applyDelta(ws, ww, dW) {
    var parts = dW.split(",");
    for (var i = 0; i < parts.length; i++) {
      var p = parts[i];
      if (!p) continue;
      var arr = p[0] === "s" ? ws : ww;
      arr[parseInt(p.slice(1, 3), 16)] = parseInt(p[3], 10);
    }
  }

  /* ---- 归一化 ---- */
  // raw: 页面数据集的帧数组；opts.delta: true = 训练数据（首帧基底 + dW 增量）
  function normalizeFrames(raw, opts) {
    opts = opts || {};
    var delta = !!opts.delta;
    var out = [], south = null, west = null, visited = new Uint8Array(256);
    for (var k = 0; k < raw.length; k++) {
      var f = raw[k], ws, ww, v;
      if (!delta) {
        ws = decode2(f.w, 0); ww = decode2(f.w, 1);
        v = f.v ? decode1(f.v) : null;
      } else {
        if (k === 0) { ws = decode2(f.w, 0); ww = decode2(f.w, 1); south = ws; west = ww; }
        else if (f.dW) { applyDelta(south, west, f.dW); }
        ws = south.slice(); ww = west.slice();
      }
      visited[f.c] = 1;
      out.push({
        c: f.c, h: f.h, car: f.car, id: f.id, dl: f.dl, e: f.e,
        opt: f.opt || null, oi: (f.oi === undefined ? null : f.oi),
        mk: f.mk || {}, dk: f.dk || {},
        ws: ws, ww: ww, v: v || visited.slice(),
      });
    }
    return out;
  }

  function normalizeGt(gt) {
    if (!gt) return null;
    return {
      ws: decode1(gt.maze_s), ww: decode1(gt.maze_w),
      machines: gt.machines, dests: gt.dests, delivery: gt.delivery,
      start: gt.start, start_heading: gt.start_heading,
      optimal: gt.optimal || null,
    };
  }

  /* ---- 几何 ---- */
  function cx(x) { return PAD + x * CELL; }
  function cy(y) { return PAD + (N - 1 - y) * CELL; }   // y=0（南）画在底部

  /* ---- 渲染 ---- */
  // ep = {frames: 归一化帧, gt: 归一化 GT 或 null}
  function drawMaze(ctx, ep, step, opts) {
    opts = opts || {};
    var f = ep.frames[step], gt = ep.gt;
    ctx.clearRect(0, 0, 640, 640);

    // 已探索格
    ctx.fillStyle = VIS;
    for (var i = 0; i < 256; i++) if (f.v[i]) {
      ctx.fillRect(cx(i % N), cy((i / N) | 0), CELL, CELL);
    }

    // 当前 option 轨迹（回扫到本 option 首帧）
    var j0 = optionStart(ep.frames, step);
    if (step > 0 && j0 >= 0) {
      ctx.strokeStyle = PATH; ctx.lineWidth = 7; ctx.lineCap = "round"; ctx.lineJoin = "round";
      ctx.globalAlpha = 0.55; ctx.beginPath();
      for (var k = j0; k <= step; k++) {
        var idx = ep.frames[k].c, px = cx(idx % N) + CELL / 2, py = cy((idx / N) | 0) + CELL / 2;
        k === j0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py);
      }
      ctx.stroke(); ctx.globalAlpha = 1;
    }

    // 信念墙账本：南边（屏幕下缘）+ 西边（屏幕左缘）
    for (var layer = 0; layer < 2; layer++) {
      var arr = layer === 0 ? f.ws : f.ww;
      for (var y = 0; y < N; y++) for (var x = 0; x < N; x++) {
        var v = arr[y * N + x];
        if (v === 0) continue;
        ctx.beginPath();
        if (layer === 0) { ctx.moveTo(cx(x), cy(y) + CELL); ctx.lineTo(cx(x) + CELL, cy(y) + CELL); }
        else { ctx.moveTo(cx(x), cy(y)); ctx.lineTo(cx(x), cy(y) + CELL); }
        ctx.lineWidth = v === 2 ? 3 : 1;
        ctx.strokeStyle = v === 2 ? INK : FREE;
        ctx.stroke();
      }
    }
    // 外框（场景边界恒为墙；左上角 = 顶行 cy(N-1)）
    ctx.strokeStyle = INK; ctx.lineWidth = 3;
    ctx.strokeRect(cx(0), cy(N - 1), N * CELL, N * CELL);

    // 全图已知最优路径（固定官方图演示对照；橙色虚线，独立于 GT 墙对照开关）
    if (opts.showOpt !== false && gt && gt.optimal && gt.optimal.cells) {
      var oc = gt.optimal.cells;
      ctx.strokeStyle = OPT; ctx.lineWidth = 5; ctx.lineCap = "round";
      ctx.lineJoin = "round"; ctx.setLineDash([9, 6]); ctx.globalAlpha = 0.85;
      ctx.beginPath();
      for (var ko = 0; ko < oc.length; ko++) {
        var ox = cx(oc[ko][0]) + CELL / 2, oy = cy(oc[ko][1]) + CELL / 2;
        ko === 0 ? ctx.moveTo(ox, oy) : ctx.lineTo(ox, oy);
      }
      ctx.stroke(); ctx.setLineDash([]); ctx.globalAlpha = 1;
    }

    // GT 对照：未知真实墙（红虚线）+ 未识别布点虚影
    if (opts.showGT && gt) {
      ctx.strokeStyle = GTW; ctx.lineWidth = 1.5; ctx.setLineDash([4, 3]);
      for (var layer2 = 0; layer2 < 2; layer2++) {
        var g = layer2 === 0 ? gt.ws : gt.ww;
        for (var y2 = 0; y2 < N; y2++) for (var x2 = 0; x2 < N; x2++) {
          if (!g[y2 * N + x2]) continue;
          var bel = layer2 === 0 ? f.ws[y2 * N + x2] : f.ww[y2 * N + x2];
          if (bel === 2) continue;
          ctx.beginPath();
          if (layer2 === 0) { ctx.moveTo(cx(x2), cy(y2) + CELL); ctx.lineTo(cx(x2) + CELL, cy(y2) + CELL); }
          else { ctx.moveTo(cx(x2), cy(y2)); ctx.lineTo(cx(x2), cy(y2) + CELL); }
          ctx.stroke();
        }
      }
      ctx.setLineDash([]);
      for (var name in gt.machines) {
        if (f.mk && f.mk[name]) continue;
        var mc = gt.machines[name];
        ghostCircle(ctx, mc[0], mc[1], MCOLOR[name], MCHAR[name]);
      }
      for (var dname in gt.dests) {
        if (f.dk && f.dk[dname]) continue;
        var dc = gt.dests[dname];
        ghostRing(ctx, dc[0], dc[1], DCOLOR[dname], DCHAR[dname] || "?");
      }
    }

    // 已知终点（环）
    for (var dn in (f.dk || {})) ring(ctx, f.dk[dn][0], f.dk[dn][1], DCOLOR[dn] || INK, DCHAR[dn] || "?");
    // 已识别机器（送达后画到终点并打勾）
    for (var mn in (f.mk || {})) {
      var mi = mn === "quyuan" ? 0 : 1;
      var pos = f.mk[mn];
      if (f.dl && f.dl[mi]) {
        var destName = gt.delivery[mn];
        var dp = (f.dk || {})[destName] || pos;
        ring(ctx, dp[0], dp[1], DCOLOR[destName] || INK, DCHAR[destName] || "?");
        dot(ctx, dp[0], dp[1], MCOLOR[mn], MCHAR[mn], true);
      } else {
        dot(ctx, pos[0], pos[1], MCOLOR[mn], MCHAR[mn], false);
      }
    }

    // 当前 option 目标（蓝虚线圆；演示数据帧内自带，训练数据由页面传入）
    var t = (f.opt && f.opt.t) || opts.target || null;
    if (t) {
      ctx.strokeStyle = TGT; ctx.lineWidth = 2; ctx.setLineDash([5, 4]);
      ctx.beginPath(); ctx.arc(cx(t[0]) + CELL / 2, cy(t[1]) + CELL / 2, CELL * 0.34, 0, 7);
      ctx.stroke(); ctx.setLineDash([]);
    }

    // 机器鼠（三角，颜色 = 携带状态）
    var mi2 = f.c, mx = cx(mi2 % N) + CELL / 2, my = cy((mi2 / N) | 0) + CELL / 2;
    var color = f.car ? MCOLOR[f.car] : INK;
    var deg = { N: 0, E: 90, S: 180, W: 270 }[HEADINGS[f.h]];
    ctx.save(); ctx.translate(mx, my); ctx.rotate(deg * Math.PI / 180);
    ctx.beginPath(); ctx.moveTo(0, -13); ctx.lineTo(10, 10); ctx.lineTo(-10, 10); ctx.closePath();
    ctx.fillStyle = color; ctx.fill();
    ctx.lineWidth = 1.5; ctx.strokeStyle = "#fff"; ctx.stroke();
    ctx.restore();
  }

  // option 起点帧：演示数据看 opt 标记；训练数据看 oi 变化
  function optionStart(frames, step) {
    var f = frames[step];
    if (f.opt) return step;
    if (f.oi === null) return -1;
    var j = step;
    while (j > 0 && frames[j - 1].oi === f.oi) j--;
    return j;
  }

  function dot(ctx, x, y, color, ch, delivered) {
    var px = cx(x) + CELL / 2, py = cy(y) + CELL / 2;
    ctx.globalAlpha = delivered ? 0.5 : 1;
    ctx.beginPath(); ctx.arc(px, py, 12, 0, 7);
    ctx.fillStyle = color; ctx.fill();
    ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.5; ctx.stroke();
    ctx.fillStyle = "#fff"; ctx.font = "bold 12px sans-serif";
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText(ch, px, py + 0.5);
    if (delivered) { ctx.fillStyle = "#059669"; ctx.font = "bold 13px sans-serif"; ctx.fillText("✓", px + 13, py - 9); }
    ctx.globalAlpha = 1;
  }
  function ring(ctx, x, y, color, ch) {
    var px = cx(x) + CELL / 2, py = cy(y) + CELL / 2;
    ctx.beginPath(); ctx.arc(px, py, 15, 0, 7);
    ctx.strokeStyle = color; ctx.lineWidth = 3; ctx.stroke();
    ctx.fillStyle = color; ctx.font = "bold 11px sans-serif";
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText(ch, px, py + 0.5);
  }
  function ghostCircle(ctx, x, y, color, ch) {
    var px = cx(x) + CELL / 2, py = cy(y) + CELL / 2;
    ctx.save(); ctx.globalAlpha = 0.45;
    ctx.beginPath(); ctx.arc(px, py, 12, 0, 7);
    ctx.strokeStyle = color; ctx.lineWidth = 1.5; ctx.setLineDash([3, 3]); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = color; ctx.font = "12px sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText(ch, px, py + 0.5);
    ctx.restore();
  }
  function ghostRing(ctx, x, y, color, ch) {
    var px = cx(x) + CELL / 2, py = cy(y) + CELL / 2;
    ctx.save(); ctx.globalAlpha = 0.45;
    ctx.beginPath(); ctx.arc(px, py, 14, 0, 7);
    ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.setLineDash([4, 3]); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = color; ctx.font = "10px sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText(ch, px, py + 0.5);
    ctx.restore();
  }

  /* ---- 文案 ---- */
  function evLabel(e) {
    var p = e.p || {}, head = EV_LABEL[e.code] || e.code;
    if (e.code === "I") return head + " " + (p.label || DLABEL[p.machine] || p.machine || "");
    if (e.code === "P") return head + " " + (DLABEL[p.machine] || p.machine || "");
    if (e.code === "F") return head + " " + (DLABEL[p.destination] || p.destination || "");
    if (e.code === "A") return head + " " + (DLABEL[p.machine] || p.machine) + " → " + (DLABEL[p.destination] || p.destination);
    if (e.code === "T") return head + " ✓（" + p.steps + " 步）";
    if (e.code === "C") return head + "（" + (p.direction || "") + "）";
    return head;
  }
  function kindLabel(k, t) {
    if (!k) return "—";
    if (k === "E") return t ? "探索 → (" + t[0] + ", " + t[1] + ")" : "探索";
    if (k[0] === "P") return "拾取 " + (DLABEL[k.slice(2)] || k.slice(2));
    if (k === "D") return "派送（前往映射终点）";
    return k;
  }

  return {
    N: N, CELL: CELL, PAD: PAD,
    colors: { INK: INK, FREE: FREE, GTW: GTW, VIS: VIS, PATH: PATH, TGT: TGT,
              OPT: OPT, MCOLOR: MCOLOR, DCOLOR: DCOLOR, MCHAR: MCHAR, DCHAR: DCHAR, DLABEL: DLABEL },
    decode2: decode2, decode1: decode1, applyDelta: applyDelta,
    normalizeFrames: normalizeFrames, normalizeGt: normalizeGt,
    drawMaze: drawMaze, optionStart: optionStart,
    evLabel: evLabel, kindLabel: kindLabel,
  };
})();
