/* Starfish 实时推理页
   - 后端：server/server.py（FastAPI，NDJSON 流式）+ server/live_engine.py（逐步解码与 Eye 路由）
   - POST /api/generate multipart：policy="eye" + allowed_actions=JSON.stringify(原始动作索引数组)
   - 路由只在后端完成：事件的 router_probs 已是“已选子集内归一化”的 6 维概率（未选精确为 0）
   - 复用 engine.js 的三层 SVG 动画舞台；流式事件先入队，动画循环按 queue 逐 Token 播放
   - 每个 step 自带 allowed_actions，回看历史 Token 时按该步子集展示，不受当前新选择污染 */
window.StarfishSim = window.StarfishSim || {};

(() => {
  const S = window.StarfishSim;
  const rt = document.getElementById("lv");
  if (!rt || !S || !S.createEngine) return;
  const $ = (sel) => rt.querySelector(sel);
  const NS = "http://www.w3.org/2000/svg";

  // http 同源部署时用相对路径；file:// 直开时回退到本地后端
  const API = location.protocol.startsWith("http") ? "" : "http://127.0.0.1:8765";

  const NEG_LABEL = { blind: "盲视觉", vcd: "噪声图", m3id: "纯文本", icd: "ICD", high: "高通", low: "低通" };
  const NEG_COLOR = { blind: "#2e9fc9", vcd: "#d97757", m3id: "#25a98f", icd: "#c9a227", high: "#b55fc9", low: "#8b93a7" };

  const svgIcon = (inner) => `<svg viewBox="0 0 24 24" aria-hidden="true">${inner}</svg>`;
  // ICD：带问号的对话气泡（指令扰动 / confused observer）
  const ICD_ICON = svgIcon(
    '<path d="M4 5.5h16v11H12l-4.5 4v-4H4z" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linejoin="round"/>' +
    '<path d="M10.1 9.4c0-1.25 1.05-2.1 2.1-2.1s2.1.85 2.1 1.95c0 1.45-2.1 1.5-2.1 3.05" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>' +
    '<circle cx="12.2" cy="14.6" r="1.05" fill="currentColor"/>'
  );
  // MFCD：高通（密而小）与低通（疏而大）两条频率波形
  const MFCD_ICON = svgIcon(
    '<path d="M2 8.2q1.25-2.4 2.5 0t2.5 0t2.5 0t2.5 0t2.5 0t2.5 0t2.5 0" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>' +
    '<path d="M2 16.6q5-5 10 0t10 0" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>'
  );

  // action 索引顺序固定：0 No action, 1 AvisC, 2 VCD, 3 M3ID, 4 ICD, 5 MFCD
  const ARMS = [
    { id: "none", action: 0, name: "No action", short: "No", cause: "安全词", perturb: "直接用原分布 (1× 前向)", color: S.ARM_COLORS.none, icon: S.ARM_ICONS.none },
    { id: "avisc", action: 1, name: "AvisC", short: "AV", cause: "注意力偏置", perturb: "盲视觉 Token 置零", color: S.ARM_COLORS.avisc, icon: S.ARM_ICONS.avisc },
    { id: "vcd", action: 2, name: "VCD", short: "VCD", cause: "语言先验", perturb: "图像加扩散噪声", color: S.ARM_COLORS.vcd, icon: S.ARM_ICONS.vcd },
    { id: "m3id", action: 3, name: "M3ID", short: "M3", cause: "视觉遗忘", perturb: "去掉图像仅文本", color: S.ARM_COLORS.m3id, icon: S.ARM_ICONS.m3id },
    { id: "icd", action: 4, name: "ICD", short: "ICD", cause: "指令扰动", perturb: "加 confused observer 前缀", color: "#c9a227", icon: ICD_ICON },
    { id: "mfcd", action: 5, name: "MFCD", short: "MF", cause: "频域", perturb: "高通/低通双分支 (3× 前向)", color: "#b55fc9", icon: MFCD_ICON },
  ];

  // ---------- 纯函数：动作子集 / 显示百分比 ----------
  // 本段不依赖 DOM，可用 Node 抽取做无浏览器逻辑测试（见交付报告）。
  // 只做展示层格式化：路由概率一律来自后端 router_probs，前端不重新算 softmax / logits。
  //@pure-start
  const ACTION_IDS = ARMS.map((arm) => arm.action);

  function normaliseAllowed(list, fallback) {
    const pick = (src) => {
      if (!Array.isArray(src)) return [];
      const seen = new Set();
      for (const raw of src) {
        const n = typeof raw === "number" ? raw
          : (typeof raw === "string" && raw.trim() !== "" ? Number(raw.trim()) : NaN);
        if (Number.isInteger(n) && n >= 0 && n < ARMS.length) seen.add(n);
      }
      return ACTION_IDS.filter((i) => seen.has(i));
    };
    const primary = pick(list);
    if (primary.length) return primary;
    const secondary = pick(fallback);
    return secondary.length ? secondary : ACTION_IDS.slice();
  }

  // 后端已给出“已选子集内归一化”的 6 维概率；这里只换成整数百分比。
  // 最大余数法保证显示合计恰好 100%；未选动作返回 null（UI 标注“未选”），
  // 已选但概率为 0 的动作返回 0。条宽与 title 仍用后端精确概率。
  function largestRemainder(probs, allowed) {
    const out = new Array(ARMS.length).fill(null);
    const ids = [];
    for (const i of allowed) {
      if (!(i >= 0 && i < ARMS.length)) continue;
      out[i] = 0;
      const v = probs ? Number(probs[i]) : NaN;
      if (Number.isFinite(v) && v > 0) ids.push(i);
    }
    const value = (i) => Math.max(0, Number(probs[i]));
    const total = ids.reduce((sum, i) => sum + value(i), 0);
    if (!ids.length || !(total > 0)) return out;

    const parts = ids.map((i) => {
      const exact = (value(i) / total) * 100;
      const base = Math.floor(exact + 1e-9);
      out[i] = base;
      return { i, base, frac: exact - base, p: value(i) };
    });
    let left = 100 - parts.reduce((sum, part) => sum + part.base, 0);
    const byFrac = parts.slice().sort((a, b) => (b.frac - a.frac) || (b.p - a.p) || (a.i - b.i));
    for (let k = 0; left > 0 && byFrac.length; k++) {
      out[byFrac[k % byFrac.length].i] += 1;
      left -= 1;
    }
    // 浮点误差让基数合计 >100 时，从余数最小且可回收的动作里减回去
    if (left < 0) {
      const back = parts.slice().sort((a, b) => (a.frac - b.frac) || (a.p - b.p) || (b.i - a.i));
      for (let k = 0; left < 0 && back.length && k < back.length * 4; k++) {
        const slot = back[k % back.length];
        if (out[slot.i] > 0) { out[slot.i] -= 1; left += 1; }
      }
    }
    return out;
  }

  function checkRouteEvent(ev, expected) {
    const received = ev.allowed_actions;
    if (!Array.isArray(received) || received.length !== expected.length ||
        received.some((id, i) => !Number.isInteger(id) || id !== expected[i])) {
      throw new Error("后端未确认当前动作子集，请重启 server\\start.cmd 后再生成");
    }
    if (ev.type !== "step") return;
    const probs = ev.router_probs;
    if (!Array.isArray(probs) || probs.length !== ARMS.length ||
        probs.some((p, i) => typeof p !== "number" || !Number.isFinite(p) || p < 0 || p > 1 ||
          (!expected.includes(i) && p !== 0)) ||
        Math.abs(probs.reduce((sum, p) => sum + p, 0) - 1) > 1e-9 ||
        !expected.includes(ev.action) || ev.router_choice !== ev.action || ev.forced !== false ||
        probs[ev.action] < Math.max(...probs) - 1e-12) {
      throw new Error("后端路由结果不符合动作限制或概率归一化，请重启后端");
    }
  }

  const trimZeros = (s) => s.replace(/(\.\d*?)0+$/, "$1").replace(/\.$/, "");
  const isNum = (p) => p !== null && p !== undefined && p !== "" && Number.isFinite(Number(p));
  const exactProb = (p) => (isNum(p) ? trimZeros(Number(p).toFixed(6)) : "—");
  const exactPct = (p) => (isNum(p) ? trimZeros((Number(p) * 100).toFixed(2)) + "%" : "—");
  //@pure-end

  // ---------- DOM ----------
  const stage = $("#lvStage"), wires = $("#lvWires"), flows = $("#lvFlows"), sky = $("#lvSky"), heldG = $("#lvHeld");
  const srcCard = $("#lvSrc"), sceneArt = $("#sceneArt"), sceneQuery = $("#sceneQuery");
  const hStates = $("#hStates"), hub = $("#lvHub"), hubChip = $("#hubChip"), hubBars = $("#hubBars");
  const list = $("#lvAccts"), cap = $("#lvCap");
  const tokStream = $("#tokStream"), seqStrip = $("#seqStrip"), streamNote = $("#streamNote");
  const inspStep = $("#inspStep"), eqLine = $("#eqLine"), logitsBox = $("#logitsBox");
  const sampleSel = $("#sampleSel"), thumb = $("#thumb"), fileInput = $("#fileInput"), btnUpload = $("#btnUpload");
  const question = $("#question"), maxTok = $("#maxTok");
  const actionGrid = $("#actionGrid"), btnAllActions = $("#btnAllActions");
  const actionCount = $("#actionCount"), actionSum = $("#actionSum"), actionWarn = $("#actionWarn");
  const statusPill = $("#statusPill"), statusHint = $("#statusHint");
  const btnStart = $("#btnStart"), btnStop = $("#btnStop"), btnStep = $("#btnStep"), btnPause = $("#btnPause"), btnReset = $("#btnReset");
  const backlogEl = $("#backlog");
  const stTokens = $("#stTokens"), stNoAct = $("#stNoAct"), stFwd = $("#stFwd"), stFwdFix = $("#stFwdFix");
  const stMs = $("#stMs"), stDev = $("#stDev"), lvDist = $("#lvDist"), lvDistLegend = $("#lvDistLegend");
  const routeLine = $("#routeLine");
  const btnMotion = document.getElementById("btnMotion"), btnTheme = document.getElementById("btnTheme");

  const engine = S.createEngine({ stage, wires, flows, sky, heldG });

  // ---------- 状态 ----------
  let speed = 1, style = "star";
  let allowed = new Set(ACTION_IDS);   // 当前 UI 多选（生成结束后可继续调整）
  let requestAllowed = null;           // 本次请求的动作快照：开始生成时锁定，事件自带同一份
  let actionInputs = [];
  let calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
  let gen = 0;
  let selIdx = -1, animBusy = false, autoPlay = true, single = false;
  let running = false, abortCtl = null, abortMsg = "已停止生成";
  let conn = "connecting", backend = null, device = "", samplesLoaded = false;
  let sampleId = null, file = null, previewUrl = "", samples = [];
  let received = 0, noAct = 0, fwdSum = 0, msSum = 0, doneEv = null;
  const counts = [0, 0, 0, 0, 0, 0];
  const flowRefs = new Map(), tagTimers = new Map();
  let queue = [], history = [], items = [], fills = [], hbarEls = [], hbarLabs = [], srcWire = null;
  let lookbackEv = null;   // 回看中的历史 Token；避免空闲文案覆盖其子集/概率展示
  let vis = true, prev = 0, barScale = 100;

  // ---------- 小工具 ----------
  const esc = (s) => String(s ?? "")
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;").replace(/'/g, "&#39;");

  // 模型文本一律转义；换行显示为 ↵、Tab 为 ⇥，行首空格保留为可见间隔
  function fmtToken(raw) {
    let s = esc(raw);
    s = s.replace(/\r\n|\r|\n/g, "↵").replace(/\t/g, "⇥");
    s = s.replace(/^ +/, (m) => "\u00A0".repeat(m.length));
    return s || "␣";
  }
  const plainToken = (raw) => String(raw ?? "").replace(/\r\n|\r|\n/g, "↵").replace(/\t/g, "⇥") || "␣";
  const armOf = (action) => ARMS[Number(action)] || ARMS[0];
  const selectedActions = () => ACTION_IDS.filter((i) => allowed.has(i));
  // 每个 step 以自身 allowed_actions 为准（请求快照由后端回显）；
  // 缺失时才回退到本次请求快照，保证回看历史不受新选择污染。
  // ev 为 null 表示“尚无事件”的预览视图，跟随当前 UI 选择。
  const allowedOf = (ev) => (ev
    ? normaliseAllowed(ev.allowed_actions, requestAllowed || selectedActions())
    : selectedActions());
  const subsetText = (ev) => {
    const allowedList = allowedOf(ev);
    return `${allowedList.length}/${ACTION_IDS.length} · ${allowedList.map((i) => armOf(i).name).join(" / ")}`;
  };
  const currentQuestion = () => (question.value || "").trim() || "Describe this image.";

  // ---------- 主题 / 动效 / 载体 / 倍速 ----------
  document.getElementById("brandStar").innerHTML = S.STARFISH_LOGO_SVG;
  document.getElementById("hubStar").innerHTML = S.STARFISH_LOGO_SVG;
  const wagStar = (host) => {
    const svg = host.querySelector("svg.star-svg");
    if (!svg || calm) return;
    svg.classList.remove("wag"); void svg.offsetWidth; svg.classList.add("wag");
  };
  document.querySelector(".brand").addEventListener("mouseenter", () => wagStar(document.getElementById("brandStar")));
  hub.addEventListener("mouseenter", () => wagStar(hub));

  const syncMotion = () => {
    document.documentElement.dataset.motion = calm ? "reduce" : "auto";
    engine.setCalm(calm);
    btnMotion.setAttribute("aria-pressed", String(calm));
  };
  syncMotion();
  btnMotion.addEventListener("click", () => { calm = !calm; syncMotion(); });
  btnTheme.addEventListener("click", () => {
    const cur = document.documentElement.dataset.theme === "dark" ? "dark" : "light";
    window.StarfishSimTheme?.set(cur === "dark" ? "light" : "dark");
  });
  document.querySelectorAll("[data-style]").forEach((b) => b.addEventListener("click", () => {
    style = b.dataset.style;
    document.querySelectorAll("[data-style]").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
  }));
  document.querySelectorAll("[data-speed]").forEach((b) => b.addEventListener("click", () => {
    speed = Number(b.dataset.speed) || 1;
    document.querySelectorAll("[data-speed]").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
  }));

  const tick = (el) => { if (!el || calm) return; el.classList.remove("tick"); void el.offsetWidth; el.classList.add("tick"); };
  const mkWire = () => { const p = document.createElementNS(NS, "path"); wires.appendChild(p); return p; };
  const carrierIf = (color) => (style === "star" ? engine.spawnCarrier(color, calm) : null);

  function setFlow(wire, color, delta) {
    if (!wire) return;
    const rec = flowRefs.get(wire) || { n: 0, color };
    rec.n = Math.max(0, rec.n + delta);
    if (color) rec.color = color;
    if (rec.n > 0) flowRefs.set(wire, rec); else flowRefs.delete(wire);
    const active = new Map();
    for (const [w, r] of flowRefs) active.set(w, r.color);
    engine.syncFlows(active);
  }

  function flashTag(item, text, isErr) {
    if (!item?.tg) return;
    item.tg.textContent = text;
    item.tg.classList.toggle("err", !!isErr);
    if (isErr) { item.li.classList.remove("hit"); void item.li.offsetWidth; item.li.classList.add("hit"); }
    item.li.classList.add("tagged");
    clearTimeout(tagTimers.get(item.li));
    tagTimers.set(item.li, setTimeout(() => item.li.classList.remove("tagged"), 1550));
  }

  function show(text, isErr) {
    cap.textContent = text;
    cap.classList.toggle("err", !!isErr);
    cap.classList.remove("in"); void cap.offsetWidth; cap.classList.add("in");
  }
  const showError = (msg) => {
    show(`⚠ ${msg}`, true);
    streamNote.textContent = "出错：" + msg;
  };

  // ---------- 舞台构建（源卡 + 中枢 + 6 条星臂） ----------
  function buildStage() {
    wires.innerHTML = "";
    srcWire = mkWire();
    items = ARMS.map((arm) => ({ arm, wire: mkWire() }));
    list.innerHTML = items.map(({ arm }) =>
      `<li style="--agent:${arm.color}">` +
        `<i class="dot"></i>` +
        `<b><span class="ic">${arm.icon}</span><span class="who">${esc(arm.name)}</span><span class="cause">${esc(arm.cause)}</span></b>` +
        `<em>—</em>` +
        `<div class="bar"><i></i></div>` +
        `<div class="subrow"><span class="perturb">${esc(arm.perturb)}</span>` +
          `<span class="pick"><span class="fwd"></span><span class="tokpick"></span></span></div>` +
        `<span class="tag"></span>` +
      `</li>`
    ).join("");
    items.forEach((it, i) => {
      it.li = list.children[i];
      it.em = it.li.querySelector("em");
      it.bi = it.li.querySelector(".bar i");
      it.fw = it.li.querySelector(".fwd");
      it.pk = it.li.querySelector(".tokpick");
      it.tg = it.li.querySelector(".tag");
    });
    hubBars.innerHTML = ARMS.map((arm) =>
      `<div class="hub-bar" title="${esc(arm.name)} · ${esc(arm.cause)}">` +
        `<div class="track"><div class="fill" style="--bar-c:${arm.color}"></div></div>` +
        `<span class="hb-lab">${esc(arm.short)}</span>` +
      `</div>`
    ).join("");
    fills = [...hubBars.querySelectorAll(".fill")];
    hbarEls = [...hubBars.children];
    hbarLabs = hbarEls.map((el) => el.querySelector(".hb-lab"));
    engine.layout(srcCard, srcWire, hub, items);
  }

  // 六种动作的多选区：原生 checkbox，全选 / 已选 N/6 / 未选概率恒为 0
  function buildActionPicker() {
    actionGrid.innerHTML = ARMS.map((arm) =>
      `<label class="lv-action" style="--act-c:${arm.color}" title="${esc(arm.name)} · ${esc(arm.perturb)}">` +
        `<input type="checkbox" data-action="${arm.action}" checked aria-label="${esc(arm.name)}">` +
        `<span class="lv-action-box" aria-hidden="true"></span>` +
        `<span class="lv-action-ic" aria-hidden="true">${arm.icon}</span>` +
        `<span class="lv-action-name">${esc(arm.name)}</span>` +
      `</label>`
    ).join("");
    actionInputs = [...actionGrid.querySelectorAll("input[data-action]")];
    actionInputs.forEach((inp) => inp.addEventListener("change", () => {
      const action = Number(inp.dataset.action);
      if (inp.checked) allowed.add(action); else allowed.delete(action);
      renderActionSelection();
      // 尚未产生任何 Token 时，卡片/中枢的“未选”标注跟随当前选择；
      // 一旦有事件（含动画积压期间），显示保持该 event 的历史子集。
      if (!running && !animBusy && !queue.length && !history.length && !doneEv) renderRoute(null, null);
    }));
    btnAllActions.addEventListener("click", () => {
      if (running) return;
      allowed = new Set(ACTION_IDS);
      actionInputs.forEach((inp) => { inp.checked = true; });
      renderActionSelection();
      if (!animBusy && !queue.length && !history.length && !doneEv) renderRoute(null, null);
    });
  }

  function renderActionSelection() {
    const n = selectedActions().length;
    actionInputs.forEach((inp) => {
      const on = allowed.has(Number(inp.dataset.action));
      inp.checked = on;
      inp.disabled = running;
      const label = inp.closest(".lv-action");
      if (label) {
        label.classList.toggle("on", on);
        label.classList.toggle("disabled", running);
      }
    });
    btnAllActions.disabled = running;
    actionCount.textContent = `已选 ${n}/${ACTION_IDS.length}`;
    actionCount.classList.toggle("none", n === 0);
    actionSum.textContent = n ? "已选 Σp = 100% · 未选 = 0" : "无已选动作";
    actionWarn.hidden = n > 0;
    updateButtons();
  }

  function renderHiddenStates(stepNum) {
    const start = Math.max(1, stepNum - 2);
    const chips = ['<span class="h-chip">v</span>', '<span class="h-chip">q</span>'];
    for (let i = start; i <= stepNum; i++) chips.push(`<span class="h-chip">h<sub>${i}</sub></span>`);
    chips.push('<span class="h-chip route" title="Eye 路由器读取隐状态 h_t，本身不是决策 Token">路由输入 h<sub>t</sub></span>');
    hStates.innerHTML = chips.join("");
  }

  // ev：step 事件（router_probs / allowed_actions 均来自后端）；chosen：已选子集内胜出的原始索引或 null
  function renderRoute(ev, chosen) {
    const probs = ev && Array.isArray(ev.router_probs) ? ev.router_probs : null;
    const allowedList = allowedOf(ev);
    const allowedSet = new Set(allowedList);
    const shares = largestRemainder(probs, allowedList);
    const hasProbs = !!probs && probs.length > 0;

    ARMS.forEach((arm, i) => {
      const ok = allowedSet.has(i);
      const raw = probs ? Number(probs[i]) : NaN;
      const exact = ok && Number.isFinite(raw) ? Math.max(0, raw) : 0;
      const p = Math.min(1, exact);
      const pct = shares[i];
      const title = ok
        ? `${arm.name} · 已选${hasProbs ? ` · 精确概率 ${exactProb(exact)}（${exactPct(exact)}）· 显示 ${pct}%` : " · 等待路由分布"}`
        : `${arm.name} · 未选动作，后端概率精确为 0`;

      if (fills[i]) fills[i].style.height = ok ? (p * 100).toFixed(2) + "%" : "0%";
      if (hbarEls[i]) {
        hbarEls[i].classList.toggle("off", !ok);
        hbarEls[i].title = title;
        hbarEls[i].setAttribute("aria-label", ok
          ? (hasProbs ? `${arm.name} ${pct}%` : `${arm.name} 已选，等待路由分布`)
          : `${arm.name} 未选`);
      }
      if (hbarLabs[i]) hbarLabs[i].textContent = ok ? arm.short : "未选";

      const it = items[i];
      if (!it) return;
      it.li.classList.toggle("off", !ok);
      it.em.textContent = ok ? (hasProbs ? `${pct}%` : "—") : "未选";
      it.em.title = title;
      it.bi.style.width = ok ? (p * 100).toFixed(2) + "%" : "0%";
      const on = ok && chosen != null && Number(chosen) === i;
      it.li.classList.toggle("on", on);
      it.wire.classList.toggle("lit", on);
      it.wire.classList.toggle("dim", !on && (chosen != null || !ok));
      if (chosen == null || !ok) { it.pk.textContent = ""; it.fw.textContent = ""; }
    });

    if (srcWire) {
      srcWire.classList.toggle("lit", chosen != null && allowedSet.has(Number(chosen)));
      if (chosen != null && allowedSet.has(Number(chosen))) srcWire.style.setProperty("--agent", armOf(chosen).color);
    }

    renderRouteLine(ev, allowedList, shares, hasProbs);
  }

  // Logits 面板顶部的子集摘要；回看时这里展示该 event 的历史子集
  function renderRouteLine(ev, allowedList, shares, hasProbs) {
    const names = allowedList.map((i) => armOf(i).name).join(" / ");
    let html = allowedList.length
      ? `<b>路由子集 ${allowedList.length}/${ACTION_IDS.length}</b> · ${esc(names)}`
      : "<b>未选择动作</b> · 至少选择 1 种才能开始生成";
    let tip = `已选动作：${names || "—"}`;
    if (ev && hasProbs && allowedList.length) {
      const total = allowedList.reduce((sum, i) => sum + Math.max(0, Number(ev.router_probs[i]) || 0), 0);
      const shown = allowedList.reduce((sum, i) => sum + (shares[i] || 0), 0);
      html += ` · 显示合计 ${shown}% · 未选 = 0`;
      tip += `\n后端精确 Σp(${allowedList.length} 项) = ${exactProb(total)}；未选动作精确为 0`;
      tip += "\n显示百分比按最大余数法取整、合计 100%；条宽与 title 使用后端精确概率";
      allowedList.forEach((i) => { tip += `\n${armOf(i).name}: p=${exactProb(ev.router_probs[i])} → 显示 ${shares[i]}%`; });
    } else if (allowedList.length) {
      html += " · 未选动作概率恒为 0，已选归一化为 1";
      tip += "\n概率由后端 Eye 路由器给出；未选动作精确为 0，已选动作归一化为 1";
    } else {
      tip += "\n空集无法生成：开始按钮已禁用";
    }
    routeLine.innerHTML = html;
    routeLine.title = tip;
  }

  // ---------- 图像 ----------
  function setSceneImage(src, label) {
    if (!src) {
      sceneArt.innerHTML = '<div class="lv-scene-empty">拖入图片 / 上传 / 选择 AMBER 样本</div>';
      return;
    }
    sceneArt.innerHTML = `<img class="lv-shot" src="${esc(src)}" alt="${esc(label || "输入图像")}">`;
    const img = sceneArt.querySelector("img");
    if (img) img.addEventListener("load", () => engine.layout(srcCard, srcWire, hub, items), { once: true });
  }

  function adoptSample(id) {
    sampleId = Number(id);
    file = null; fileInput.value = "";
    if (previewUrl) { URL.revokeObjectURL(previewUrl); previewUrl = ""; }
    const url = `${API}/api/samples/${sampleId}/image`;
    setSceneImage(url, `样本 #${sampleId}`);
    thumb.innerHTML = `<img src="${esc(url)}" alt="样本 ${esc(String(sampleId))}">`;
    sceneQuery.textContent = "Q: " + currentQuestion();
  }

  function adoptFile(f) {
    if (!f) return;
    if (f.type && !f.type.startsWith("image/")) { showError("请选择图片文件"); return; }
    file = f; sampleId = null; sampleSel.value = "";
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = URL.createObjectURL(f);
    setSceneImage(previewUrl, f.name);
    thumb.innerHTML = `<img src="${esc(previewUrl)}" alt="">`;
    sceneQuery.textContent = "Q: " + currentQuestion();
    show("已载入本地图片，可直接开始生成。");
  }

  // ---------- 后端状态 ----------
  function renderStatus() {
    const dev = (backend && backend.device) || device || "cpu";
    const map = {
      connecting: ["连接中", ""],
      loading: ["模型加载中", ""],
      ready: [`就绪 · ${dev}`, ""],
      busy: ["推理中", ""],
      down: ["后端未启动", "运行 server\\start.cmd"],
      error: ["模型加载失败", ""],
    };
    const [label, hint] = map[conn] || map.connecting;
    statusPill.dataset.state = conn;
    statusPill.textContent = label;
    statusHint.textContent = conn === "down" ? hint : (conn === "error" && backend?.error ? String(backend.error).slice(0, 60) : "");
    statusPill.title = conn === "down"
      ? "无法访问 " + (API || location.origin) + " · 运行 server\\start.cmd 启动 FastAPI 后端"
      : (backend?.error || (backend?.model ? `model: ${backend.model}\neye: ${backend.eye}` : ""));
    if (!device && backend?.device) { device = backend.device; stDev.textContent = device; }
    updateButtons();
  }

  async function poll() {
    try {
      const r = await fetch(API + "/api/status", { cache: "no-store" });
      if (!r.ok) throw new Error("HTTP " + r.status);
      const j = await r.json();
      backend = j || {};
      if (j.device) { device = j.device; }
      conn = j.state === "ready" ? (j.busy ? "busy" : "ready") : (j.state === "error" ? "error" : "loading");
      if (j.methods && !samplesLoaded && conn !== "error") loadSamples();
    } catch {
      backend = null; conn = "down";
    }
    renderStatus();
    stDev.textContent = device || "—";
  }

  async function loadSamples() {
    if (samplesLoaded) return;
    samplesLoaded = true;
    try {
      const r = await fetch(API + "/api/samples", { cache: "no-store" });
      if (!r.ok) throw new Error("HTTP " + r.status);
      const arr = await r.json();
      samples = Array.isArray(arr) ? arr : [];
      sampleSel.innerHTML = '<option value="">自定义（上传图片）</option>' + samples.map((s) => {
        const truth = Array.isArray(s.truth) ? s.truth.join(", ") : String(s.truth || "");
        return `<option value="${esc(String(s.id))}">#${esc(String(s.id))}${truth ? " · " + esc(truth) : ""}</option>`;
      }).join("");
      if (samples.length) {
        sampleSel.value = String(samples[0].id);
        adoptSample(samples[0].id);
      } else {
        setSceneImage(null);
      }
    } catch {
      samplesLoaded = false;
      sampleSel.innerHTML = '<option value="">样本列表不可用</option>';
    }
  }

  sampleSel.addEventListener("change", () => {
    const v = sampleSel.value;
    if (!v) {
      sampleId = null; file = null; fileInput.value = "";
      if (previewUrl) { URL.revokeObjectURL(previewUrl); previewUrl = ""; }
      thumb.textContent = "—";
      setSceneImage(null);
      return;
    }
    adoptSample(Number(v));
  });
  btnUpload.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => adoptFile(fileInput.files && fileInput.files[0]));
  question.addEventListener("input", () => { sceneQuery.textContent = "Q: " + currentQuestion(); });

  ["dragenter", "dragover"].forEach((ev) => srcCard.addEventListener(ev, (e) => {
    e.preventDefault(); e.stopPropagation(); srcCard.classList.add("drag");
  }));
  ["dragleave", "dragend"].forEach((ev) => srcCard.addEventListener(ev, (e) => {
    e.preventDefault(); srcCard.classList.remove("drag");
  }));
  srcCard.addEventListener("drop", (e) => {
    e.preventDefault(); e.stopPropagation();
    srcCard.classList.remove("drag");
    const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (f) adoptFile(f);
  });

  // ---------- 统计 ----------
  function renderStats() {
    const total = doneEv && typeof doneEv.forwards_total === "number" ? doneEv.forwards_total : fwdSum;
    const fixed = doneEv && typeof doneEv.forwards_fixed_cd === "number" ? doneEv.forwards_fixed_cd : received * 2;
    const n = doneEv && typeof doneEv.tokens === "number" ? Math.max(received, doneEv.tokens) : received;
    stTokens.textContent = n;
    stNoAct.textContent = noAct;
    stFwd.textContent = total;
    stFwdFix.textContent = fixed;
    stMs.textContent = received ? Math.round(msSum / received) : "—";
    stDev.textContent = device || "—";
    const sum = counts.reduce((a, b) => a + b, 0);
    lvDist.innerHTML = sum
      ? ARMS.map((arm, i) => (counts[i] ? `<span style="flex:${counts[i]} 1 0; background:${arm.color}" title="${esc(arm.name)} · ${counts[i]}"></span>` : "")).join("")
      : "";
    lvDistLegend.textContent = sum
      ? ARMS.filter((_, i) => counts[i]).map((arm) => {
        const i = arm.action;
        return `${arm.short} ${counts[i]}`;
      }).join(" · ")
      : "—";
  }

  // 流式备注：播放进度 / 完成摘要
  function renderNote() {
    if (!received && !doneEv) return;
    if (doneEv && !running && !queue.length) {
      const secs = Number(doneEv.elapsed_s);
      streamNote.textContent = `完成 · ${doneEv.tokens ?? received} tokens` +
        (Number.isFinite(secs) ? ` · ${secs.toFixed(1)} s` : "") +
        ` · 前向 ${doneEv.forwards_total ?? fwdSum}/${doneEv.forwards_fixed_cd ?? received * 2}`;
      return;
    }
    streamNote.textContent = `已接收 ${received} 个 Token · 已播放 ${history.length} · 待播放 ${queue.length}`;
  }

  function updateBacklog() {
    backlogEl.hidden = queue.length === 0;
    backlogEl.textContent = `待播放 ${queue.length}`;
    backlogEl.classList.toggle("fast", queue.length > 2);
    backlogEl.title = queue.length > 2
      ? "动画积压，已自动加速播放（时长 ×" + Math.max(0.15, 1 / (1 + (queue.length - 2) * 0.6)).toFixed(2) + "）"
      : "等待播放的 Token 数";
    updateButtons();
  }

  function updateButtons() {
    const ready = conn === "ready" || conn === "busy";
    const hasActions = selectedActions().length > 0;
    btnStart.disabled = running || conn !== "ready" || !hasActions;
    btnStart.title = hasActions ? "" : "至少选择 1 种动作才能开始生成";
    btnStop.disabled = !running;
    btnStep.disabled = !running && queue.length === 0 && !animBusy;
    sampleSel.disabled = running || !ready;
    btnUpload.disabled = running;
    question.disabled = running;
    maxTok.disabled = running;
    actionInputs.forEach((inp) => {
      inp.disabled = running;
      const label = inp.closest(".lv-action");
      if (label) label.classList.toggle("disabled", running);
    });
    btnAllActions.disabled = running;
  }

  function syncPlayBtn() {
    btnPause.textContent = autoPlay ? "暂停动画" : "继续动画";
    btnPause.setAttribute("aria-pressed", String(!autoPlay));
  }

  // ---------- Logits 面板 ----------
  function trackRow(label, v, color, isCd) {
    const val = Number(v);
    const ok = Number.isFinite(val);
    const width = ok ? Math.max(0, Math.min(100, val * barScale)).toFixed(1) : "0.0";
    const text = ok ? Math.round(val * barScale) + "%" : "—";
    return `<div class="ltrack${isCd ? " cd" : ""}" style="--cd-c:${color}">` +
      `<span>${esc(label)}</span>` +
      `<div class="lbar"><i style="width:${width}%;background:${color}"></i></div>` +
      `<span>${text}</span></div>`;
  }

  function renderLogits(ev) {
    if (!ev) return;
    const arm = armOf(ev.action);
    const hasAlpha = ev.alpha !== null && ev.alpha !== undefined && Number.isFinite(Number(ev.alpha));
    const alpha = hasAlpha ? `α=${Number(ev.alpha).toFixed(2)}` : "α=—";
    const allowedList = allowedOf(ev);
    inspStep.textContent = `t = ${ev.t} · ${arm.name} · ${alpha}`;
    inspStep.title = [
      ev.forwards != null ? ev.forwards + "× 前向" : "",
      ev.ms != null ? Math.round(ev.ms) + " ms" : "",
      `路由子集 ${allowedList.length}/${ACTION_IDS.length}`,
    ].filter(Boolean).join(" · ");
    eqLine.textContent = ev.action === 0
      ? "直接使用原分布 p(y|v,q) · 本步不引入负样本前向"
      : ev.action === 5
        ? "ℓ = ℓ + w_h·(ℓ−ℓ_high) + w_l·(ℓ−ℓ_low), w=exp(−JSD)"
        : "ℓ = (1+α)·logit(v,q) − α·logit(v*,q*), 仅在 plausibility 掩码内";

    const negs = Array.isArray(ev.negatives) ? ev.negatives : [];
    const topk = Array.isArray(ev.topk) ? ev.topk.slice(0, 6) : [];
    const nums = [];
    for (const r of topk) {
      nums.push(Number(r.orig), Number(r.cd));
      if (Array.isArray(r.dist)) for (const d of r.dist) nums.push(Number(d));
    }
    const maxNum = nums.filter(Number.isFinite).reduce((a, b) => Math.max(a, b), 0);
    barScale = maxNum <= 1.0001 ? 100 : 1;

    if (!topk.length) {
      logitsBox.innerHTML = '<div class="lv-note">该步没有 top-k 记录。</div>';
      return;
    }
    logitsBox.innerHTML = topk.map((row) => {
      const emitted = ev.token_id != null && row.id === ev.token_id;
      const tracks = [trackRow("orig", row.orig, "var(--ink3)", false)];
      negs.forEach((n, i) => {
        const v = Array.isArray(row.dist) ? row.dist[i] : undefined;
        tracks.push(trackRow(NEG_LABEL[n] || n, v, NEG_COLOR[n] || "var(--ink3)", false));
      });
      tracks.push(trackRow("ℓ_cd", row.cd, arm.color, true));
      return `<div class="lv-lrow${emitted ? " emitted" : ""}" style="--cd:${arm.color}">` +
        `<span class="lv-ltok">${fmtToken(row.text)}${emitted ? '<i class="lv-out">输出</i>' : ""}</span>` +
        `<div class="lv-lbars">${tracks.join("")}</div>` +
      `</div>`;
    }).join("");
  }

  // ---------- Token 流 ----------
  function renderHistory() {
    const chips = history.map((ev, i) => {
      const arm = armOf(ev.action);
      const cls = ["tok", i === selIdx ? "selected" : ""].filter(Boolean).join(" ");
      const raw = String(ev.text ?? "");
      const title = `t=${ev.t} · ${arm.name} · 路由子集 ${subsetText(ev)} · ${ev.forwards ?? 1}× 前向 · ${raw.trim() || raw}`;
      return `<button type="button" class="${cls}" data-idx="${i}" style="--tok-c:${arm.color}" aria-label="t=${ev.t} ${esc(raw.trim() || "空格")}" title="${esc(title)}">${fmtToken(raw)}</button>`;
    }).join("");
    tokStream.innerHTML = chips || '<span class="lv-note">等待首个 Token 进入 Starfish 路由器…</span>';
    seqStrip.innerHTML = history.map((ev) => {
      const arm = armOf(ev.action);
      const label = ev.action === 0 ? "·" : arm.short;
      return `<span class="seq-pill" style="--seq-c:${arm.color}" title="t=${ev.t} · ${esc(arm.name)} · 路由子集 ${esc(subsetText(ev))} · ${esc(plainToken(ev.text))}">${esc(label)}</span>`;
    }).join("");
  }

  function showLookback(ev) {
    const idx = history.indexOf(ev);
    if (idx < 0) return;
    selIdx = idx;
    lookbackEv = ev;
    renderHistory();
    // 关键：用该 event 自带的 allowed_actions 还原历史子集，而不是当前新选择
    renderRoute(ev, ev.action);
    renderLogits(ev);
    renderHiddenStates(Number(ev.t) || idx + 1);
    const allowedList = allowedOf(ev);
    const share = largestRemainder(ev.router_probs || null, allowedList)[ev.action];
    hubChip.classList.remove("waiting");
    hubChip.textContent = `回看 t=${ev.t} · ${armOf(ev.action).name}${Number.isFinite(share) ? ` ${share}%` : ""}`;
    show(`回看第 ${ev.t} 步「${plainToken(ev.text)}」 · ${armOf(ev.action).name} · 历史子集 ${subsetText(ev)} · ${ev.forwards ?? 1}× 前向 · ${ev.ms != null ? Math.round(ev.ms) + " ms" : "ms —"}`);
  }

  tokStream.addEventListener("click", (e) => {
    const btn = e.target.closest(".tok[data-idx]");
    if (!btn) return;
    const ev = history[Number(btn.dataset.idx)];
    if (ev) showLookback(ev);
  });

  // ---------- 单 Token 动画（沿用原单 Token 编排：源 → 中枢 → 星臂 → 回源） ----------
  async function runToken(ev, g) {
    const arm = armOf(ev.action);
    const item = items[ev.action] || items[0];
    const stepNum = ev.t || history.length + 1;
    lookbackEv = null;
    hubChip.classList.remove("waiting");
    renderHiddenStates(stepNum);

    try {
      const dot = engine.createPacket("#7a7a82");
      let carrier = carrierIf("#7a7a82");
      setFlow(srcWire, "#7a7a82", 1);
      tick(srcCard);
      if (!(await engine.fly(dot, carrier, [{ p: srcWire }], 430, g))) return;

      tick(hub);
      hubChip.textContent = "Eye 路由器读取 h_t …";
      renderRoute(ev, null);
      engine.holdDot(dot);
      await engine.wait(360, g);
      engine.releaseDot(dot);
      if (g !== gen) return;

      const share = largestRemainder(ev.router_probs || null, allowedOf(ev))[ev.action];
      const predName = ev.router_choice != null ? armOf(ev.router_choice).name : "—";
      hubChip.textContent = ev.forced
        ? `固定 ${arm.name} · Eye 本会选 ${predName}`
        : (ev.router_probs ? `Eye → ${arm.name}${Number.isFinite(share) ? ` ${share}%` : ""}` : `${arm.name} · 无 Eye 分布`);
      renderRoute(ev, ev.action);
      dot.style.setProperty("--agent", arm.color);
      if (carrier) carrier.style.setProperty("--agent", arm.color);
      setFlow(srcWire, arm.color, 0);
      setFlow(item.wire, arm.color, 1);

      const outLegs = [
        engine.createVia(engine.wireTip(srcWire, true, false), engine.wireTip(item.wire, false, false)),
        { p: item.wire },
      ];
      if (!(await engine.fly(dot, carrier, outLegs, 520, g))) return;
      engine.flyAway(carrier); carrier = null;
      engine.holdDot(dot);

      item.fw.textContent = `${ev.forwards ?? 1}×前向`;
      item.pk.textContent = `→ ${plainToken(ev.text)}`;
      renderLogits(ev);
      flashTag(item, `✓ ${plainToken(ev.text)}`, false);
      await engine.wait(340, g);
      engine.releaseDot(dot);
      if (g !== gen) return;

      dot.classList.add("back");
      dot.setAttribute("r", 4);
      const back = carrierIf(arm.color);
      const homeLegs = [
        { p: item.wire, rev: true },
        engine.createVia(engine.wireTip(item.wire, false, true), engine.wireTip(srcWire, true, true)),
        { p: srcWire, rev: true },
      ];
      if (!(await engine.fly(dot, back, homeLegs, 620, g))) return;
      engine.flyAway(back); dot.remove(); tick(srcCard);

      const fw = Number(ev.forwards) || 1;
      if (fw <= 1) engine.spawnBadge(srcWire, "省 1× 前向", "save", calm);
      else if (fw >= 3) engine.spawnBadge(srcWire, `${fw}× 前向`, "cost", calm);
      else engine.spawnBadge(srcWire, `${fw}× 前向`, "", calm);

      history.push(ev);
      selIdx = history.length - 1;
      renderHistory();
      renderStats();
      renderNote();
    } finally {
      if (g === gen) {
        setFlow(srcWire, null, -1);
        setFlow(item?.wire, null, -1);
      }
    }
  }

  function playHead(g) {
    if (animBusy) return;
    const ev = queue.shift();
    if (!ev) return;
    animBusy = true;
    updateBacklog();
    runToken(ev, g).catch((err) => {
      if (g === gen) showError("动画异常：" + (err && err.message ? err.message : err));
    }).finally(() => {
      if (g !== gen) return;
      animBusy = false;
      updateBacklog();
    });
  }

  // 队列积压时的整体加速（等价于把每段时长乘以 1/(1+backlog*0.6)，下限 0.15）
  function paceFactor() {
    const backlog = Math.max(0, queue.length - 2);
    return Math.max(0.15, 1 / (1 + backlog * 0.6));
  }

  function syncIdle() {
    if (animBusy || queue.length || lookbackEv) return;
    let msg = "";
    if (running) msg = "LVLM 前向中…";
    else if (doneEv) msg = "生成完成";
    if (!msg) return;
    const waiting = msg === "LVLM 前向中…";
    if (hubChip.textContent !== msg) hubChip.textContent = msg;
    hubChip.classList.toggle("waiting", waiting);
  }

  // ---------- 运行 / 重置 ----------
  function clearRun() {
    gen++;
    animBusy = false; single = false; autoPlay = true; syncPlayBtn();
    queue = []; history = []; selIdx = -1; doneEv = null;
    received = 0; noAct = 0; fwdSum = 0; msSum = 0;
    requestAllowed = null;
    lookbackEv = null;
    counts.fill(0);
    for (const id of tagTimers.values()) clearTimeout(id);
    tagTimers.clear(); flowRefs.clear();
    engine.clearAll();
    buildStage();
    hubChip.textContent = "待机";
    hubChip.classList.remove("waiting");
    renderRoute(null, null);
    renderHiddenStates(0);
    renderHistory();
    inspStep.textContent = "t = 0";
    inspStep.title = "";
    eqLine.textContent = "ℓ_cd = m·log p(y_t|v,q,y_<t) − n·log p(y_t|v*,q*,y_<t)";
    logitsBox.innerHTML = "";
    streamNote.textContent = "";
    renderStats();
    updateBacklog();
  }

  function stopRun(msg) {
    abortMsg = msg || "已停止生成";
    if (running) {
      try { abortCtl?.abort(); } catch {}
    }
    gen++; // Invalidate both the stopped stream and its pending animations.
    queue = [];
    animBusy = false;
    single = false;
    flowRefs.clear();
    engine.clearAll();
    running = false;
    abortCtl = null;
    hubChip.textContent = "已停止";
    hubChip.classList.remove("waiting");
    show(abortMsg);
    streamNote.textContent = abortMsg;
    updateBacklog();
  }

  async function start() {
    if (running) return;
    if (conn !== "ready") {
      showError(conn === "down" ? "后端未启动：先运行 server\\start.cmd" : "模型尚未就绪，请稍候");
      return;
    }
    if (!file && sampleId == null) { showError("请先选择 AMBER 样本或上传一张图片"); return; }
    const allowedSnapshot = selectedActions();
    if (!allowedSnapshot.length) { showError("至少选择一种路由动作（No action / AvisC / VCD / M3ID / ICD / MFCD）"); return; }

    clearRun();
    // 请求快照：生成期间锁定；之后即使动画积压时改选择，回看仍按各 event 的子集
    requestAllowed = allowedSnapshot;
    const generation = gen;
    autoPlay = true; syncPlayBtn();
    single = false;
    const ctl = new AbortController();
    abortCtl = ctl;
    running = true;
    renderActionSelection();
    updateButtons();

    const fd = new FormData();
    if (file) fd.append("image", file, file.name || "upload.jpg");
    else fd.append("sample_id", String(sampleId));
    fd.append("question", currentQuestion());
    fd.append("policy", "eye");
    fd.append("allowed_actions", JSON.stringify(allowedSnapshot));
    fd.append("max_tokens", String(Math.max(1, Math.min(128, Number(maxTok.value) || 64))));
    fd.append("seed", "1208");

    streamNote.textContent = "请求后端中…";
    show(`正在推理（Eye 路由 · 动作子集 ${allowedSnapshot.length}/6：${allowedSnapshot.map((i) => armOf(i).name).join(" / ")}）…`);

    try {
      const res = await fetch(API + "/api/generate", { method: "POST", body: fd, signal: ctl.signal });
      if (res.status === 409) throw new Error("后端忙：已有生成任务在跑，请稍后重试");
      if (!res.ok) throw new Error(`请求失败 HTTP ${res.status}`);
      if (!res.body) throw new Error("当前浏览器不支持流式响应体");
      await readNDJSON(res.body, generation);
    } catch (err) {
      if (generation !== gen) return;
      ctl.abort();
      if (err && err.name === "AbortError") {
        show(abortMsg);
        streamNote.textContent = abortMsg;
      } else {
        showError(err && err.message ? err.message : String(err));
      }
    } finally {
      if (generation === gen) {
        if (abortCtl === ctl) abortCtl = null;
        running = false;
        updateBacklog();
        updateButtons();
        poll();
      }
    }
  }

  async function readNDJSON(body, generation) {
    const reader = body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    let ended = false;
    try {
      for (;;) {
        const { value, done } = await reader.read();
        if (generation !== gen) return;
        if (done) { ended = true; break; }
        buf += dec.decode(value, { stream: true });
        let i;
        while ((i = buf.indexOf("\n")) >= 0) {
          const line = buf.slice(0, i).replace(/\r$/, "").trim();
          buf = buf.slice(i + 1);
          if (line) onEvent(line);
        }
      }
      buf += dec.decode();
      if (buf.trim()) onEvent(buf.trim());
    } finally {
      if (!ended) { try { await reader.cancel(); } catch {} }
      reader.releaseLock();
    }
  }

  function onEvent(line) {
    let ev;
    try { ev = JSON.parse(line); } catch { return; }
    if (!ev || typeof ev !== "object") return;
    if (ev.type === "start" || ev.type === "step") checkRouteEvent(ev, requestAllowed || []);
    if (ev.type === "start") onStart(ev);
    else if (ev.type === "step") onStep(ev);
    else if (ev.type === "done") onDone(ev);
    else if (ev.type === "error") showError(ev.message || "后端返回错误");
  }

  function onStart(ev) {
    if (ev.device) { device = ev.device; stDev.textContent = device; }
    if (ev.question) { sceneQuery.textContent = "Q: " + ev.question; }
    if (Array.isArray(ev.allowed_actions)) requestAllowed = normaliseAllowed(ev.allowed_actions, requestAllowed);
    const subset = requestAllowed || [];
    if (Array.isArray(ev.image_size)) {
      streamNote.textContent = `图像 ${ev.image_size[0]}×${ev.image_size[1]} · Eye 路由 · 动作子集 ${subset.length}/${ACTION_IDS.length}`;
    }
    show(`推理已开始：LVLM 逐 Token 前向，Eye 路由器只在已选 ${subset.length} 种动作内给出分布。`);
  }

  function onStep(ev) {
    queue.push(ev);
    received++;
    const action = Number(ev.action);
    if (Number.isInteger(action) && action >= 0 && action < counts.length) {
      if (action === 0) noAct++;
      counts[action] += 1;
    }
    fwdSum += Number(ev.forwards) || 1;
    msSum += Number(ev.ms) || 0;
    renderStats();
    updateBacklog();
    renderNote();
  }

  function onDone(ev) {
    doneEv = ev;
    if (typeof ev.forwards_total === "number") fwdSum = ev.forwards_total;
    if (typeof ev.tokens === "number") received = Math.max(received, ev.tokens);
    if (typeof ev.forwards_fixed_cd === "number") stFwdFix.textContent = ev.forwards_fixed_cd;
    renderStats();
    renderNote();
    show(ev.caption ? `生成完成：${ev.caption}` : "生成完成");
  }

  // ---------- 按钮 ----------
  btnStart.addEventListener("click", () => { start(); });
  btnStop.addEventListener("click", () => stopRun("已停止生成"));
  btnStep.addEventListener("click", () => {
    autoPlay = false;
    syncPlayBtn();
    single = true;
    if (!animBusy && queue.length) playHead(gen);
  });
  btnPause.addEventListener("click", () => {
    autoPlay = !autoPlay;
    syncPlayBtn();
  });
  btnReset.addEventListener("click", () => {
    abortMsg = "已重置";
    if (running) {
      try { abortCtl?.abort(); } catch {}
      running = false;
      abortCtl = null;
    }
    clearRun();
    renderActionSelection();
    show("已重置：可以重新选择动作与样本后开始生成。");
    streamNote.textContent = "";
    updateButtons();
  });

  // ---------- 主循环 ----------
  function frame(now) {
    const raw = Math.max(0, Math.min(now - (prev || now), 50)); prev = now;
    if (vis && !document.hidden) {
      engine.step((raw * speed) / paceFactor(), gen);
      if (!animBusy && queue.length && (autoPlay || single)) {
        single = false;
        playHead(gen);
      }
      syncIdle();
    }
    requestAnimationFrame(frame);
  }

  new IntersectionObserver((es) => { vis = es[0].isIntersecting; }).observe(rt);
  new ResizeObserver(() => { if (srcWire) engine.layout(srcCard, srcWire, hub, items); }).observe(stage);

  // ---------- 启动 ----------
  buildStage();
  buildActionPicker();
  renderActionSelection();
  renderRoute(null, null);
  renderHiddenStates(0);
  renderHistory();
  renderStats();
  syncPlayBtn();
  updateBacklog();
  renderStatus();
  setSceneImage(null);
  poll();
  setInterval(poll, 2000);
  requestAnimationFrame(frame);
})();
