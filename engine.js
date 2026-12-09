window.StarfishSim = window.StarfishSim || {};

(() => {
  const S = window.StarfishSim;
  const NS = "http://www.w3.org/2000/svg";

  function measurePath(d) {
    if (!d) return { total: 0, xs: [0], ys: [0], ls: [0] };
    const nums = (d.match(/-?[\d.]+(?:e-?\d+)?/gi) || []).map(Number);
    const cmds = d.match(/[MLQC]/g) || [];
    if (!cmds.length || nums.length < 2) return { total: 0, xs: [0], ys: [0], ls: [0] };
    let x = nums[0], y = nums[1], k = 2, len = 0;
    const xs = [x], ys = [y], ls = [0];
    for (let cIdx = 1; cIdx < cmds.length; cIdx++) {
      const c = cmds[cIdx], q = c === "L" ? 2 : c === "Q" ? 4 : 6;
      const v = nums.slice(k, k + q); k += q;
      if (v.length < q) break;
      const steps = c === "L" ? 1 : 24, x0 = x, y0 = y;
      for (let i = 1; i <= steps; i++) {
        const t = i / steps, u = 1 - t;
        let px, py;
        if (c === "L") { px = v[0]; py = v[1]; }
        else if (c === "Q") {
          px = u * u * x0 + 2 * u * t * v[0] + t * t * v[2];
          py = u * u * y0 + 2 * u * t * v[1] + t * t * v[3];
        } else {
          px = u * u * u * x0 + 3 * u * u * t * v[0] + 3 * u * t * t * v[2] + t * t * t * v[4];
          py = u * u * u * y0 + 3 * u * u * t * v[1] + 3 * u * t * t * v[3] + t * t * t * v[5];
        }
        len += Math.hypot(px - x, py - y);
        x = px; y = py;
        xs.push(x); ys.push(y); ls.push(len);
      }
    }
    return { total: len, xs, ys, ls };
  }

  function sampleMeasured(m, dist) {
    if (!m || m.total <= 0) return { x: m?.xs[0] || 0, y: m?.ys[0] || 0 };
    const target = Math.max(0, Math.min(m.total, dist)), ls = m.ls;
    let lo = 0, hi = ls.length - 1;
    while (lo + 1 < hi) {
      const mid = (lo + hi) >> 1;
      if (ls[mid] <= target) lo = mid; else hi = mid;
    }
    const span = ls[hi] - ls[lo];
    const frac = span > 0 ? (target - ls[lo]) / span : 0;
    return {
      x: m.xs[lo] + (m.xs[hi] - m.xs[lo]) * frac,
      y: m.ys[lo] + (m.ys[hi] - m.ys[lo]) * frac,
    };
  }

  S.PathMath = { measurePath, sampleMeasured };
  S.createEngine = ({ stage, wires, flows, sky, heldG }) => {
    const cache = new WeakMap();
    let hubBox = { l: 0, t: 0, r: 0, b: 0 };
    const mkSvg = (tag, cls) => {
      const el = document.createElementNS(NS, tag);
      if (cls) el.setAttribute("class", cls);
      return el;
    };
    const getTable = (p) => {
      const d = p ? p.getAttribute("d") : "";
      let rec = cache.get(p);
      if (!rec || rec.d !== d) { rec = { d, m: measurePath(d) }; cache.set(p, rec); }
      return rec.m;
    };
    const pathLength = (p) => getTable(p).total;
    const pointAt = (p, dist) => sampleMeasured(getTable(p), dist);
    const wireTip = (p, atEnd, revDir) => () => {
      const len = pathLength(p);
      if (!len) return null;
      const a = pointAt(p, atEnd ? len : 0);
      const b = pointAt(p, atEnd ? Math.max(0, len - 3) : Math.min(len, 3));
      const dx = atEnd ? a.x - b.x : b.x - a.x, dy = atEnd ? a.y - b.y : b.y - a.y;
      const mag = Math.hypot(dx, dy) || 1, sign = revDir ? -1 : 1;
      return { x: a.x, y: a.y, tx: (dx / mag) * sign, ty: (dy / mag) * sign };
    };

    function layout(srcEl, srcWire, hubEl, armItems) {
      const r = stage.getBoundingClientRect();
      if (!r.width || !r.height) return;
      const box = (el) => {
        const b = el.getBoundingClientRect();
        return { l: b.left - r.left, r: b.right - r.left, t: b.top - r.top, b: b.bottom - r.top, cx: (b.left + b.right) / 2 - r.left, cy: (b.top + b.bottom) / 2 - r.top };
      };
      const vb = `0 0 ${r.width} ${r.height}`;
      wires.setAttribute("viewBox", vb); flows.setAttribute("viewBox", vb); sky.setAttribute("viewBox", vb);
      const s = box(srcEl), h = box(hubEl);
      hubBox = h;
      if (h.l > s.r) {
        const mx = (s.r + h.l) / 2;
        srcWire.setAttribute("d", `M${s.r} ${s.cy} C${mx} ${s.cy} ${mx} ${h.cy} ${h.l} ${h.cy}`);
      } else {
        srcWire.setAttribute("d", `M${s.cx} ${s.b} L${h.cx} ${h.t}`);
      }
      for (const item of armItems) {
        const b = box(item.li);
        if (b.l > h.r) {
          const mx = (h.r + b.l) / 2;
          item.wire.setAttribute("d", `M${h.r} ${h.cy} C${mx} ${h.cy} ${mx} ${b.cy} ${b.l} ${b.cy}`);
        } else {
          const x = b.l - 14;
          item.wire.setAttribute("d", `M${h.cx} ${h.b} C${h.cx} ${h.b + 24} ${x} ${h.b + 2} ${x} ${h.b + 26} L${x} ${b.cy - 10} Q${x} ${b.cy} ${b.l} ${b.cy}`);
        }
      }
    }

    function createVia(fromFn, toFn) {
      const p = mkSvg("path", "via"); sky.appendChild(p);
      let lastKey = "";
      const sync = () => {
        const a = fromFn(), b = toFn();
        if (!a || !b) { p.removeAttribute("d"); lastKey = ""; return; }
        const key = `${a.x.toFixed(1)},${a.y.toFixed(1)},${b.x.toFixed(1)},${b.y.toFixed(1)}`;
        if (key === lastKey) return; lastKey = key;
        const dx = b.x - a.x, dy = b.y - a.y, dist = Math.hypot(dx, dy);
        let c1, c2;
        if (dist < 6) {
          const w = Math.max(40, hubBox.r - hubBox.l), k = Math.min(w, Math.max(36, hubBox.b - hubBox.t)) * .46, m = k * .65;
          const nx = a.ty, ny = -a.tx;
          c1 = [a.x + a.tx * k - nx * m, a.y + a.ty * k - ny * m];
          c2 = [b.x - b.tx * k + nx * m, b.y - b.ty * k + ny * m];
        } else {
          const L = hubBox.l, T = hubBox.t, R = hubBox.r, B = hubBox.b;
          const side = (pt) => { const e = [Math.abs(pt.x - L), Math.abs(pt.y - T), Math.abs(pt.x - R), Math.abs(pt.y - B)]; return e.indexOf(Math.min(...e)); };
          const sa = side(a), sb = side(b);
          if (R > L && sa % 2 === 0 && sb % 2 === 0 && sa !== sb) {
            const cy = (8 * (T - 8) - a.y - b.y) / 6; c1 = [a.x, cy]; c2 = [b.x, cy];
          } else if (R > L && sa % 2 !== sb % 2) {
            const x = sa % 2 === 0 ? a.x : b.x, y = sa % 2 === 1 ? a.y : b.y; c1 = [x, y]; c2 = [x, y];
          } else {
            const k = dist * .38, l = Math.min(16, dist * .12), nx = dy / dist, ny = -dx / dist;
            c1 = [a.x + a.tx * k + nx * l, a.y + a.ty * k + ny * l]; c2 = [b.x - b.tx * k + nx * l, b.y - b.ty * k + ny * l];
          }
        }
        p.setAttribute("d", `M${a.x} ${a.y} C${c1[0]} ${c1[1]} ${c2[0]} ${c2[1]} ${b.x} ${b.y}`);
      };
      sync(); return { p, j: sync };
    }
    const flowing = new Map(), aloft = new Set(), holds = new Set();
    let slowTimer = 0, calmMode = false, simTime = 0, trips = [];

    function slowTick() {
      if (!flowing.size && !holds.size) {
        clearInterval(slowTimer); slowTimer = 0;
        flows.style.removeProperty("--rt-dash"); flows.style.removeProperty("opacity");
        heldG.style.removeProperty("opacity");
        return;
      }
      const now = performance.now();
      const fade = (1 - .55 * (1 - Math.cos(2 * Math.PI * (now % 1200) / 1200)) / 2).toFixed(3);
      if (flowing.size) {
        if (calmMode) { flows.style.opacity = fade; flows.style.removeProperty("--rt-dash"); }
        else { flows.style.setProperty("--rt-dash", (-(now % 700) / 700 * 8).toFixed(2) + "px"); flows.style.removeProperty("opacity"); }
      }
      if (holds.size) heldG.style.opacity = fade; else heldG.style.removeProperty("opacity");
    }

    function syncFlows(activeMap) {
      for (const [p, copy] of flowing) {
        if (!activeMap.has(p)) { copy.remove(); p.classList.remove("flown"); flowing.delete(p); }
      }
      for (const [p, color] of activeMap) {
        const d = p.getAttribute("d") || "";
        let copy = flowing.get(p);
        if (!copy) { copy = mkSvg("path"); flows.appendChild(copy); flowing.set(p, copy); p.classList.add("flown"); }
        if (copy.getAttribute("d") !== d) copy.setAttribute("d", d);
        if (color) copy.style.setProperty("--agent", color); else copy.style.removeProperty("--agent");
      }
      if ((flowing.size || holds.size) && !slowTimer) { slowTick(); slowTimer = setInterval(slowTick, 66); }
    }

    function createPacket(color) {
      const dot = mkSvg("circle", "pkt");
      dot.setAttribute("r", 4.5);
      dot.setAttribute("visibility", "hidden");
      if (color) dot.style.setProperty("--agent", color);
      sky.appendChild(dot);
      return dot;
    }

    function spawnCarrier(color, calm) {
      for (const b of aloft) if (!b.isConnected) aloft.delete(b);
      if (aloft.size >= 8) flyAway(aloft.values().next().value, true);
      const g = mkSvg("g", "star-flier" + (calm ? " calm" : ""));
      if (color) g.style.setProperty("--agent", color);
      g.innerHTML = S.STARFISH_FLIER_SVG;
      sky.appendChild(g); aloft.add(g);
      return g;
    }

    function flyAway(b, immediate) {
      if (!b || b._off) return;
      b._off = true; aloft.delete(b);
      const waitMs = b.classList.contains("calm") && !immediate ? 500 : 0;
      if (waitMs) setTimeout(() => b.classList.add("away"), waitMs);
      else b.classList.add("away");
      setTimeout(() => b.remove(), waitMs + 440);
    }

    function spawnBadge(wire, text, variant, calm) {
      const at = wireTip(wire, false, false)();
      if (!at) return;
      const g = mkSvg("g", `rt-badge ${variant || ""}` + (calm ? " calm" : ""));
      const w = Math.max(72, text.length * 10 + 18);
      g.setAttribute("transform", `translate(${at.x.toFixed(1)} ${(at.y - 16).toFixed(1)})`);
      g.innerHTML = `<g class="rt-badge-up"><rect x="${-w / 2}" y="-11" width="${w}" height="20" rx="6"/><text y="2.5">${text}</text></g>`;
      sky.appendChild(g);
      setTimeout(() => g.remove(), 1750);
    }

    function holdDot(dot) { holds.add(dot); heldG.appendChild(dot); if (!slowTimer) { slowTick(); slowTimer = setInterval(slowTick, 66); } }
    function releaseDot(dot) { holds.delete(dot); sky.appendChild(dot); }
    function pose(tr, e) {
      for (const l of tr.legs) if (l.j) l.j();
      const lens = tr.legs.map((l) => pathLength(l.p));
      const total = lens.reduce((a, b) => a + b, 0);
      if (!total) {
        tr.dot.setAttribute("visibility", "hidden");
        if (tr.bird) tr.bird.setAttribute("visibility", "hidden");
        return;
      }
      const point = (d) => {
        d = Math.max(0, Math.min(total, d));
        let i = 0;
        while (i < lens.length - 1 && (d > lens[i] || !lens[i])) { d -= lens[i]; i++; }
        const l = tr.legs[i];
        return pointAt(l.p, l.rev ? lens[i] - d : d);
      };
      const edge = Math.min(6, total / 4), d = edge + e * (total - 2 * edge), pt = point(d);
      tr.dot.setAttribute("cx", pt.x.toFixed(2));
      tr.dot.setAttribute("cy", pt.y.toFixed(2));
      tr.dot.removeAttribute("visibility");
      const b = tr.bird;
      if (!b) return;
      b.removeAttribute("visibility");
      const p0 = point(d - 3), p1 = point(d + 3);
      let vx = p1.x - p0.x, vy = p1.y - p0.y;
      if (Math.abs(vx) + Math.abs(vy) < .01) { vx = b._vx ?? (tr.legs[0].rev ? -1 : 1); vy = 0; }
      b._vx = vx;
      const aim = Math.max(-24, Math.min(24, Math.atan2(vy, Math.abs(vx)) * 180 / Math.PI));
      const flip = vx < 0;
      b._a = b._a === undefined || b._flip !== flip ? aim : b._a + (aim - b._a) * .14;
      b._flip = flip;
      b.setAttribute("transform", `translate(${pt.x.toFixed(1)} ${pt.y.toFixed(1)}) scale(${flip ? -1 : 1} 1) rotate(${b._a.toFixed(1)})`);
    }

    const fly = (dot, bird, legs, ms, gen) => new Promise((res) => trips.push({ dot, bird, legs, ms: calmMode ? 0 : ms, t0: simTime, gen, res }));
    const wait = (ms, gen) => new Promise((res) => trips.push({ dot: null, bird: null, legs: [], ms: calmMode ? Math.min(ms, 240) : ms, t0: simTime, gen, res }));

    function step(dt, currentGen) {
      simTime += dt;
      const cur = trips; trips = [];
      const cleanVia = (tr) => { for (const l of tr.legs) if (l.j) l.p.remove(); };
      for (const tr of cur) {
        if (tr.gen !== currentGen) { cleanVia(tr); tr.res(false); continue; }
        const k = tr.ms > 0 ? Math.min(1, (simTime - tr.t0) / tr.ms) : 1;
        if (tr.dot) pose(tr, (1 - Math.cos(Math.PI * k)) / 2);
        if (k >= 1) { cleanVia(tr); tr.res(true); } else trips.push(tr);
      }
      return simTime;
    }

    function clearAll() {
      for (const tr of trips) { for (const l of tr.legs) if (l.j) l.p.remove(); tr.res(false); }
      trips = []; holds.clear(); aloft.clear();
      for (const el of sky.querySelectorAll(".pkt, .star-flier, .rt-badge, path.via")) el.remove();
      for (const [, copy] of flowing) copy.remove();
      flowing.clear(); slowTick();
    }

    return {
      layout, createVia, wireTip, syncFlows, createPacket, spawnCarrier, flyAway,
      spawnBadge, holdDot, releaseDot, fly, wait, step, clearAll,
      setCalm: (v) => { calmMode = !!v; },
      counts: () => ({ birds: aloft.size, flows: flowing.size }),
    };
  };
})();
