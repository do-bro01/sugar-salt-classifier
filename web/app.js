// 맛보지 않고 구별하는 AI - 화면 동작
// 서버(/api/analyze)는 판정 과정을 한 줄짜리 JSON으로 흘려보낸다.
// 프레임이 하나씩 도착할 때마다 결정 저울에 알갱이를 떨어뜨리고, 평균 바늘을 옮긴다.
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const VIDEO_EXT = ["mov", "mp4", "m4v", "avi", "mkv"];
  const KO = { salt: "소금", sugar: "설탕" };
  const BINS = 10;          // 저울 칸: 설탕 확률 10% 단위
  const PLOT_MAX = 168;     // 알갱이가 가장 높이 쌓여도 이 높이(px)를 넘지 않게 크기를 고른다

  const el = {
    model: $("model"), stage: $("stage"), drop: $("drop"), preview: $("preview"),
    video: $("pv-video"), img: $("pv-img"), fallback: $("pv-fallback"),
    file: $("file"), fileRow: $("file-row"), fileName: $("file-name"), reset: $("reset"),
    analyze: $("analyze"), analyzeText: $("analyze-text"), analyzeFill: $("analyze-fill"),
    panel: $("verdict-panel"),
    liveStatus: $("live-status"), liveN: $("live-n"), liveTotal: $("live-total"), liveLean: $("live-lean"),
    result: $("result"), vWord: $("v-word"), vConf: $("v-conf"), vN: $("v-n"),
    vDropWrap: $("v-drop-wrap"), vDrop: $("v-drop"), vTip: $("v-tip"),
    scaleRead: $("scale-read"), plot: $("plot"), bins: $("bins"), tipPop: $("tip-pop"), needle: $("needle"),
    look: $("look"), lookDesc: $("look-desc"), cams: $("cams"), toast: $("toast"),
  };

  let current = null;     // 선택한 파일
  let objectUrl = null;
  let busy = false;
  let frames = [];        // {i, t, sugar, thumb}
  let total = 0;
  let cams = [];

  // 저울 칸 만들기
  for (let b = 0; b < BINS; b++) el.bins.append(document.createElement("div"));
  const binEls = [...el.bins.children];
  binEls.forEach((b) => { b.className = "bin"; });

  const setState = (s) => { el.panel.dataset.state = s; };

  // ---------- 모델 목록 ----------
  async function loadModels() {
    try {
      const res = await fetch("/api/models");
      const list = await res.json();
      el.model.innerHTML = "";
      if (!list.length) {
        el.model.append(new Option("학습된 모델이 없어요", ""));
        el.model.disabled = true;
        return;
      }
      for (const m of list) el.model.append(new Option(m.label, m.id));
      let saved = null;
      try { saved = localStorage.getItem("model"); } catch (_) { /* 저장소를 못 쓰면 기본값 */ }
      if (saved && list.some((m) => m.id === saved)) el.model.value = saved;
    } catch (_) {
      toast("모델 목록을 불러오지 못했어요. 서버가 켜져 있는지 확인해 주세요.");
    }
  }
  el.model.addEventListener("change", () => {
    try { localStorage.setItem("model", el.model.value); } catch (_) { /* 무시 */ }
  });

  // ---------- 파일 고르기 ----------
  const ext = (name) => (name.split(".").pop() || "").toLowerCase();
  const isVideo = (f) => f.type.startsWith("video/") || VIDEO_EXT.includes(ext(f.name));

  function pick() { if (!current && !busy) el.file.click(); }
  el.stage.addEventListener("click", pick);
  el.stage.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); }
  });
  el.file.addEventListener("change", () => { if (el.file.files[0]) setFile(el.file.files[0]); });

  ["dragenter", "dragover"].forEach((t) => el.stage.addEventListener(t, (e) => {
    e.preventDefault();
    if (!busy) el.stage.classList.add("dragging");
  }));
  ["dragleave", "drop"].forEach((t) => el.stage.addEventListener(t, (e) => {
    e.preventDefault();
    el.stage.classList.remove("dragging");
  }));
  el.stage.addEventListener("drop", (e) => {
    const f = e.dataTransfer.files[0];
    if (f && !busy) setFile(f);
  });
  // 시료 칸 밖에 떨어뜨려도 브라우저가 파일을 열어 버리지 않게 한다
  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("drop", (e) => e.preventDefault());

  function setFile(f) {
    current = f;
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = URL.createObjectURL(f);
    el.drop.hidden = true;
    el.preview.hidden = false;
    el.fallback.hidden = true;
    el.stage.classList.add("has-file");
    el.stage.setAttribute("aria-label", "선택한 시료 미리보기");
    if (isVideo(f)) {
      el.img.hidden = true;
      el.video.hidden = false;
      el.video.src = objectUrl;
      el.video.play().catch(() => {});
    } else {
      el.video.hidden = true;
      el.video.removeAttribute("src");
      el.img.hidden = false;
      el.img.src = objectUrl;
    }
    el.fileName.textContent = f.name;
    el.fileRow.hidden = false;
    el.analyze.disabled = false;
    clearResult();
  }
  // HEVC·HEIC처럼 브라우저가 못 여는 형식은 안내 문구를 보여준다 (판별은 서버가 하므로 가능)
  el.video.addEventListener("error", () => { if (current) { el.video.hidden = true; el.fallback.hidden = false; } });
  el.img.addEventListener("error", () => { if (current && el.img.src.startsWith("blob:")) { el.img.hidden = true; el.fallback.hidden = false; } });

  el.reset.addEventListener("click", () => {
    if (busy) return;
    current = null;
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = null;
    el.video.pause(); el.video.removeAttribute("src"); el.video.load();
    el.img.removeAttribute("src");
    el.preview.hidden = true;
    el.drop.hidden = false;
    el.fileRow.hidden = true;
    el.file.value = "";
    el.analyze.disabled = true;
    el.stage.classList.remove("has-file");
    el.stage.setAttribute("aria-label", "영상이나 사진 파일 선택");
    clearResult();
  });

  // ---------- 결과 초기화 ----------
  function clearResult() {
    frames = []; total = 0; cams = [];
    binEls.forEach((b) => b.replaceChildren());
    el.result.classList.remove("reveal");
    el.look.hidden = true;
    el.cams.innerHTML = "";
    el.scaleRead.textContent = "";
    moveNeedle(0.5);
    el.needle.classList.remove("on");
    hideTip();
    setState("idle");
  }
  clearResult();

  // ---------- 판별 ----------
  el.analyze.addEventListener("click", () => { if (current && !busy) run(); });

  function setBusy(on) {
    busy = on;
    el.analyze.classList.toggle("busy", on);
    el.analyze.disabled = on || !current;
    el.analyzeText.textContent = on ? "판별하는 중" : "판별하기";
    el.model.disabled = on;
    el.reset.disabled = on;
    if (!on) progress(0);
  }
  // 버튼 진행 막대: 올리기 0~20%, 프레임 판정 20~90%, 판단 근거 90~100%
  const progress = (k) => { el.analyzeFill.style.width = `${(k * 100).toFixed(1)}%`; };
  const live = (text) => { el.liveStatus.textContent = text; };

  function run() {
    clearResult();
    setBusy(true);
    setState("busy");
    live("시료를 올리고 있어요");
    el.liveN.textContent = "0";
    el.liveTotal.textContent = "–";
    el.liveLean.textContent = "";

    const form = new FormData();
    form.append("file", current);
    form.append("model", el.model.value);

    const xhr = new XMLHttpRequest();
    let seen = 0;
    let buffer = "";
    const consume = () => {
      buffer += xhr.responseText.slice(seen);
      seen = xhr.responseText.length;
      let nl;
      while ((nl = buffer.indexOf("\n")) >= 0) {
        const raw = buffer.slice(0, nl).trim();
        buffer = buffer.slice(nl + 1);
        if (raw) handle(JSON.parse(raw));
      }
    };
    xhr.upload.onprogress = (e) => {
      if (!e.lengthComputable) return;
      const k = e.loaded / e.total;
      live(`시료를 올리고 있어요 ${Math.round(k * 100)}%`);
      progress(k * 0.2);
    };
    xhr.upload.onload = () => { live("프레임을 읽고 있어요"); progress(0.2); };
    xhr.onprogress = () => { if (xhr.status === 200) consume(); };
    xhr.onload = () => {
      if (xhr.status !== 200) {
        let msg = "판별하지 못했어요.";
        try { msg = JSON.parse(xhr.responseText).detail || msg; } catch (_) { /* 기본 문구 */ }
        fail(msg);
        return;
      }
      consume();
      if (busy) fail("판별이 중간에 끊겼어요. 다시 판별해 주세요.");
    };
    xhr.onerror = () => fail("서버에 연결하지 못했어요. 터미널에서 python app.py가 켜져 있는지 확인해 주세요.");
    xhr.open("POST", "/api/analyze");
    xhr.send(form);
  }

  function fail(msg) {
    setBusy(false);
    if (frames.length) live("판별이 멈췄어요. 다시 판별해 주세요.");
    else setState("idle");
    toast(msg);
  }

  function handle(ev) {
    switch (ev.type) {
      case "status": live(ev.text); if (/근거/.test(ev.text)) progress(0.92); break;
      case "start": onStart(ev); break;
      case "frame": onFrame(ev); break;
      case "cam": cams = ev.items; break;
      case "done": onDone(ev); break;
      case "error": fail(ev.text); break;
    }
  }

  function onStart(ev) {
    total = ev.n;
    el.liveTotal.textContent = String(total);
    live(total > 1 ? "프레임마다 판정하고 있어요" : "사진을 판정하고 있어요");
    sizeGrains();
  }

  // 모든 프레임이 한 칸에 몰려도 PLOT_MAX 높이 안에 들어가도록 알갱이 크기를 고른다
  function sizeGrains() {
    const gap = 2;
    const w = binEls[0].clientWidth - 6;
    let g = 4;
    for (const size of [12, 10, 9, 8, 7, 6, 5]) {
      const perRow = Math.max(1, Math.floor((w + gap) / (size + gap)));
      if (Math.ceil(total / perRow) * (size + gap) <= PLOT_MAX) { g = size; break; }
    }
    el.bins.style.setProperty("--g", `${g}px`);
  }

  function onFrame(ev) {
    frames.push(ev);
    const n = frames.length;
    el.liveN.textContent = String(n);
    // 미리보기를 못 띄운 형식이면 첫 프레임을 대신 보여준다
    if (n === 1 && !el.fallback.hidden) {
      el.fallback.hidden = true; el.img.hidden = false; el.img.src = ev.thumb;
    }
    const mean = frames.reduce((s, f) => s + f.sugar, 0) / n;
    moveNeedle(mean);
    el.needle.classList.add("on");
    el.scaleRead.textContent = `평균 설탕 확률 ${pct(mean)}`;
    el.liveLean.textContent = mean >= 0.5 ? `지금까지 설탕 쪽 ${pct(mean)}` : `지금까지 소금 쪽 ${pct(1 - mean)}`;
    progress(0.2 + 0.7 * (n / Math.max(1, total)));
    addGrain(ev, n - 1);
  }

  function addGrain(f, i) {
    const bin = Math.min(BINS - 1, Math.floor(f.sugar * BINS));
    const base = f.sugar >= 0.5 ? "var(--sugar)" : "var(--salt)";
    const strength = Math.abs(f.sugar - 0.5) * 2;   // 0 = 반반, 1 = 확신
    const g = document.createElement("span");
    g.className = "grain";
    g.style.background = `color-mix(in srgb, ${base} ${Math.round(35 + 65 * strength)}%, var(--mid))`;
    g.dataset.i = String(i);
    g.addEventListener("mouseenter", () => showTip(g, f));
    g.addEventListener("mouseleave", hideTip);
    binEls[bin].append(g);
  }

  function showTip(g, f) {
    const host = el.plot.getBoundingClientRect();
    const r = g.getBoundingClientRect();
    const side = f.sugar >= 0.5 ? "sugar" : "salt";
    const p = side === "sugar" ? f.sugar : 1 - f.sugar;
    el.tipPop.innerHTML = "";
    const im = new Image(); im.src = f.thumb; im.alt = "";
    const tx = document.createElement("span");
    tx.textContent = total > 1 ? `${f.t.toFixed(1)}초, ${KO[side]} ${pct(p)}` : `${KO[side]} ${pct(p)}`;
    el.tipPop.append(im, tx);
    // 팝업이 저울 밖으로 나가지 않게 가로 위치를 묶는다
    const x = Math.min(host.width - 56, Math.max(56, r.left - host.left + r.width / 2));
    el.tipPop.style.left = `${x}px`;
    el.tipPop.style.top = `${r.top - host.top - 8}px`;
    el.tipPop.hidden = false;
  }
  function hideTip() { el.tipPop.hidden = true; }

  function moveNeedle(p) {
    el.needle.style.left = `${(p * 100).toFixed(2)}%`;
    el.needle.classList.toggle("edge-l", p < 0.06);
    el.needle.classList.toggle("edge-r", p > 0.94);
  }

  function onDone(ev) {
    setBusy(false);
    const side = ev.label;
    moveNeedle(ev.sugar);
    el.scaleRead.textContent = `평균 설탕 확률 ${pct(ev.sugar)}`;

    el.vWord.textContent = ev.unsure ? "판단 보류" : KO[side];
    el.vN.textContent = ev.n > 1 ? `${ev.n}장` : "사진 1장";
    el.vDropWrap.hidden = !ev.dropped;
    el.vDrop.textContent = `${ev.dropped}장`;
    el.vTip.hidden = !ev.unsure;
    el.vTip.textContent = ev.unsure
      ? `${KO[side]} 쪽으로 조금 기울었지만 확신이 낮아요. 초점을 맞춰 더 가까이, 천천히 다시 찍어 보세요.`
      : "";

    setState(ev.unsure ? "unsure" : side);
    el.result.classList.remove("reveal");
    void el.result.offsetWidth; // 애니메이션을 처음부터 다시 재생
    el.result.classList.add("reveal");
    countUp(el.vConf, Math.round(ev.conf * 100));

    renderLook(ev);
  }

  function renderLook(ev) {
    if (!cams.length) return;
    el.lookDesc.innerHTML = "";
    el.lookDesc.append(
      "모델이 ", Object.assign(document.createElement("b"), { textContent: KO[ev.label] }),
      "(이)라고 판단할 때 크게 본 자리예요. 결정 위가 밝으면 결정 모양을 보고 판단한 것이고, 배경이 밝으면 엉뚱한 단서를 본 거예요.",
    );
    el.cams.innerHTML = "";
    cams.forEach((c) => {
      const f = frames[c.i];
      const side = f && f.sugar >= 0.5 ? "sugar" : "salt";
      const p = f ? (side === "sugar" ? f.sugar : 1 - f.sugar) : 0;
      const fig = document.createElement("figure");
      fig.className = "cam";
      fig.innerHTML = `<div class="cam-img"><img class="vw" alt=""><img class="ov" alt=""></div>
        <figcaption><span></span><span class="${side}"></span></figcaption>`;
      const [vw, ov] = fig.querySelectorAll("img");
      vw.src = c.view; vw.alt = `${c.t.toFixed(1)}초 프레임`;
      ov.src = c.overlay; ov.alt = `${c.t.toFixed(1)}초 프레임의 판단 근거`;
      const [t, s] = fig.querySelectorAll("figcaption span");
      t.textContent = ev.n > 1 ? `${c.t.toFixed(1)}초` : "사진";
      s.textContent = `${KO[side]} ${pct(p)}`;
      // 저울의 알갱이와 서로 연결: 그림에 올리면 해당 알갱이가 표시된다
      fig.addEventListener("mouseenter", () => highlight(c.i, true));
      fig.addEventListener("mouseleave", () => highlight(c.i, false));
      el.cams.append(fig);
    });
    setMode("cam");
    el.look.hidden = false;
  }

  function highlight(i, on) {
    const g = el.bins.querySelector(`.grain[data-i="${i}"]`);
    if (g) g.classList.toggle("hot", on);
  }

  // 원본 / 판단 근거 전환
  const segButtons = [...document.querySelectorAll(".seg button")];
  function setMode(mode) {
    el.look.classList.toggle("cam-mode", mode === "cam");
    segButtons.forEach((b) => b.setAttribute("aria-selected", String(b.dataset.mode === mode)));
  }
  segButtons.forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));

  // ---------- 작은 도구 ----------
  function pct(p) { return `${Math.round(p * 100)}%`; }

  function countUp(node, to) {
    const start = performance.now();
    const dur = 700;
    const step = (now) => {
      const k = Math.min(1, (now - start) / dur);
      node.textContent = String(Math.round(to * (1 - Math.pow(1 - k, 3))));
      if (k < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }

  let toastTimer = null;
  function toast(msg) {
    el.toast.textContent = msg;
    el.toast.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { el.toast.hidden = true; }, 4800);
  }

  loadModels();
})();
