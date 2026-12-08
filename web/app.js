// 맛보지 않고 구별하는 AI - 화면 동작
// 서버(/api/analyze)는 판정 과정을 한 줄짜리 JSON으로 흘려보낸다.
// 프레임이 하나씩 도착할 때마다 판정 띠에 막대를 더하고, 저울 바늘을 평균 설탕 확률로 옮긴다.
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const VIDEO_EXT = ["mov", "mp4", "m4v", "avi", "mkv"];
  const KO = { salt: "소금", sugar: "설탕" };

  const el = {
    model: $("model"), stage: $("stage"), drop: $("drop"), preview: $("preview"),
    video: $("pv-video"), img: $("pv-img"), fallback: $("pv-fallback"), chip: $("stage-chip"),
    file: $("file"), fileRow: $("file-row"), fileName: $("file-name"), reset: $("reset"),
    analyze: $("analyze"), analyzeText: $("analyze-text"),
    guide: $("guide"), result: $("result"), verdict: $("verdict"), vIcon: $("v-icon"), vWord: $("v-word"),
    vConf: $("v-conf"), vDetail: $("v-detail"), vTip: $("v-tip"),
    balance: $("balance"), needle: $("needle"), balanceRead: $("balance-read"),
    ribbonWrap: $("ribbon-wrap"), bars: $("bars"), ribbonCount: $("ribbon-count"), tipPop: $("tip-pop"),
    t0: $("t0"), t1: $("t1"),
    look: $("look"), lookDesc: $("look-desc"), cams: $("cams"), toast: $("toast"),
  };

  let current = null;     // 선택한 파일
  let objectUrl = null;
  let busy = false;
  let frames = [];        // {i, t, sugar, thumb}
  let total = 0;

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
  // 슬라이드 밖에 떨어뜨려도 브라우저가 파일을 열어 버리지 않게 한다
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
    frames = []; total = 0;
    el.result.hidden = true;
    el.result.classList.remove("reveal");
    el.guide.hidden = false;
    el.look.hidden = true;
    el.ribbonWrap.hidden = true;
    el.bars.innerHTML = "";
    el.cams.innerHTML = "";
    el.balance.classList.add("idle");
    el.needle.style.left = "50%";
    el.balanceRead.textContent = "기다리는 중";
  }
  clearResult();

  // ---------- 판별 ----------
  el.analyze.addEventListener("click", () => { if (current && !busy) run(); });

  function setBusy(on, text) {
    busy = on;
    el.analyze.classList.toggle("busy", on);
    el.analyze.disabled = on || !current;
    el.analyzeText.textContent = on ? (text || "판별하는 중") : "판별하기";
    el.stage.classList.toggle("busy", on);
    el.chip.hidden = !on;
    el.model.disabled = on;
    el.reset.disabled = on;
  }
  const chip = (text) => { el.chip.textContent = text; };

  function run() {
    clearResult();
    setBusy(true, "올리는 중");
    chip("시료를 올리고 있어요");
    el.guide.hidden = true;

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
      if (e.lengthComputable) chip(`시료를 올리고 있어요 ${Math.round((e.loaded / e.total) * 100)}%`);
    };
    xhr.upload.onload = () => { el.analyzeText.textContent = "판별하는 중"; chip("프레임을 읽고 있어요"); };
    xhr.onprogress = () => { if (xhr.status === 200) consume(); };
    xhr.onload = () => {
      if (xhr.status !== 200) {
        let msg = "판별하지 못했어요.";
        try { msg = JSON.parse(xhr.responseText).detail || msg; } catch (_) { /* 기본 문구 */ }
        fail(msg);
        return;
      }
      consume();
      if (busy) fail("판별이 중간에 끊겼어요. 다시 시도해 주세요.");
    };
    xhr.onerror = () => fail("서버에 연결하지 못했어요. 터미널에서 python app.py가 켜져 있는지 확인해 주세요.");
    xhr.open("POST", "/api/analyze");
    xhr.send(form);
  }

  function fail(msg) {
    setBusy(false);
    if (!frames.length) { el.guide.hidden = false; }
    toast(msg);
  }

  function handle(ev) {
    switch (ev.type) {
      case "status": chip(ev.text); break;
      case "start": onStart(ev); break;
      case "frame": onFrame(ev); break;
      case "cam": onCam(ev); break;
      case "done": onDone(ev); break;
      case "error": fail(ev.text); break;
    }
  }

  function onStart(ev) {
    total = ev.n;
    el.balance.classList.remove("idle");
    el.balanceRead.textContent = "재는 중";
    el.ribbonWrap.hidden = total < 2;
    el.ribbonCount.textContent = `0 / ${total}장`;
    chip(`프레임 0 / ${total}`);
  }

  function onFrame(ev) {
    frames.push(ev);
    const n = frames.length;
    chip(total > 1 ? `프레임 ${n} / ${total}` : "사진을 판정하고 있어요");
    // 미리보기를 못 띄운 형식이면 첫 프레임을 대신 보여준다
    if (n === 1 && !el.fallback.hidden) {
      el.fallback.hidden = true; el.img.hidden = false; el.img.src = ev.thumb;
    }
    const mean = frames.reduce((s, f) => s + f.sugar, 0) / n;
    moveNeedle(mean);
    el.balanceRead.textContent = `설탕 확률 평균 ${pct(mean)}`;
    if (total > 1) addBar(ev);
  }

  function addBar(f) {
    const bar = document.createElement("div");
    const side = f.sugar >= 0.5 ? "sugar" : "salt";
    bar.className = `bar ${side}`;
    const strength = Math.max(0.04, Math.abs(f.sugar - 0.5) * 2);
    const fill = document.createElement("i");
    fill.style.height = `${(strength * 50).toFixed(1)}%`;
    bar.append(fill);
    bar.dataset.i = String(frames.length - 1);
    bar.addEventListener("mouseenter", () => showTip(bar, f));
    bar.addEventListener("mouseleave", hideTip);
    el.bars.append(bar);
    el.ribbonCount.textContent = `${frames.length} / ${total}장`;
    el.t1.textContent = `${f.t.toFixed(1)}초`;
    if (frames.length === 1) el.t0.textContent = `${f.t.toFixed(1)}초`;
  }

  function showTip(bar, f) {
    const host = el.tipPop.parentElement.getBoundingClientRect();
    const b = bar.getBoundingClientRect();
    const side = f.sugar >= 0.5 ? "sugar" : "salt";
    const p = side === "sugar" ? f.sugar : 1 - f.sugar;
    el.tipPop.innerHTML = "";
    const im = new Image(); im.src = f.thumb; im.alt = "";
    const tx = document.createElement("span");
    tx.textContent = `${f.t.toFixed(1)}초 · ${KO[side]} ${pct(p)}`;
    el.tipPop.append(im, tx);
    el.tipPop.style.left = `${b.left - host.left + b.width / 2}px`;
    el.tipPop.hidden = false;
  }
  function hideTip() { el.tipPop.hidden = true; }

  function moveNeedle(p) {
    el.needle.style.left = `${(p * 100).toFixed(2)}%`;
  }

  let cams = [];
  function onCam(ev) { cams = ev.items; }

  function onDone(ev) {
    setBusy(false);
    moveNeedle(ev.sugar);
    const side = ev.label;
    const lean = side === "sugar" ? ev.sugar : 1 - ev.sugar;
    el.balanceRead.textContent = `${KO[side]} 쪽 ${pct(lean)}`;

    el.verdict.className = `verdict ${ev.unsure ? "unsure" : side}`;
    el.vIcon.src = ev.unsure ? "/icons/unsure.svg" : `/icons/${side}.svg`;
    el.vIcon.alt = ev.unsure ? "판단 보류" : KO[side];
    el.vWord.textContent = ev.unsure ? "판단하기 어려워요" : KO[side];
    el.vTip.hidden = !ev.unsure;
    let detail = ev.n > 1 ? `프레임 ${ev.n}장 분석` : "사진 1장 분석";
    if (ev.dropped) detail += ` · 흐린 프레임 ${ev.dropped}장 제외`;
    if (ev.unsure) detail = `${KO[side]} 쪽으로 조금 기울었어요 · ${detail}`;
    el.vDetail.textContent = detail;
    el.guide.hidden = true;
    el.result.hidden = false;
    void el.result.offsetWidth; // 애니메이션을 처음부터 다시 재생
    el.result.classList.add("reveal");
    countUp(el.vConf, Math.round(ev.conf * 100));

    renderLook(ev);
  }

  function renderLook(ev) {
    if (!cams.length) return;
    const ko = KO[ev.label];
    el.lookDesc.innerHTML = "";
    el.lookDesc.append(
      "모델이 ", Object.assign(document.createElement("b"), { textContent: ko }),
      "(이)라고 판단할 때 크게 영향을 준 위치예요. 결정 위가 밝으면 결정 모양을 보고 판단한 것이고, 배경이 밝으면 엉뚱한 단서를 본 거예요.",
    );
    el.cams.innerHTML = "";
    cams.forEach((c, k) => {
      const f = frames[c.i];
      const side = f && f.sugar >= 0.5 ? "sugar" : "salt";
      const p = f ? (side === "sugar" ? f.sugar : 1 - f.sugar) : 0;
      const fig = document.createElement("figure");
      fig.className = "cam";
      fig.style.animationDelay = `${k * 60}ms`;
      fig.innerHTML = `<div class="cam-img"><img class="vw" alt=""><img class="ov" alt=""></div>
        <figcaption><span></span><span class="${side}"></span></figcaption>`;
      const [vw, ov] = fig.querySelectorAll("img");
      vw.src = c.view; vw.alt = `${c.t.toFixed(1)}초 프레임`;
      ov.src = c.overlay; ov.alt = `${c.t.toFixed(1)}초 프레임의 판단 근거`;
      const [t, s] = fig.querySelectorAll("figcaption span");
      t.textContent = ev.n > 1 ? `${c.t.toFixed(1)}초` : "사진";
      s.textContent = `${KO[side]} ${pct(p)}`;
      // 띠의 막대와 서로 연결: 그림에 올리면 해당 막대가 강조된다
      fig.addEventListener("mouseenter", () => highlight(c.i, true));
      fig.addEventListener("mouseleave", () => highlight(c.i, false));
      el.cams.append(fig);
    });
    setMode("cam");
    el.look.hidden = false;
  }

  function highlight(i, on) {
    const bar = el.bars.querySelector(`.bar[data-i="${i}"]`);
    if (bar) bar.classList.toggle("hot", on);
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
      const eased = 1 - Math.pow(1 - k, 3);
      node.textContent = String(Math.round(to * eased));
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
