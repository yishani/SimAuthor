/* SimAuthor project page: contact link, contents, example cards with their simulators, preview switches. */
(() => {
"use strict";
// Set this to the Google Form once it exists; until then the Contact links go to the "Use it" section.
const CONTACT_URL = "";
if (CONTACT_URL) document.querySelectorAll("[data-contact]").forEach((a) => { a.href = CONTACT_URL; a.target = "_blank"; a.rel = "noopener"; });
const esc = (s) => String(s).replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));

/* Examples: one card per task. A card drives the comparison (app.js #hero-task) and shows the final program. */
const KEYS = ["VSD", "AS", "COPD", "AF", "LQT", "WPW"];
const EX = [
  ["Heart sounds", "Ventricular septal defect", "A hole between the ventricles; a harsh murmur through systole."],
  ["Heart sounds", "Aortic stenosis", "A narrowed aortic valve; a murmur that rises and falls between the heart sounds."],
  ["Lung sounds", "COPD", "Obstructed airways; wheezes and crackles over a longer expiration."],
  ["PPG", "Atrial fibrillation", "An irregular rhythm; pulses arrive at irregular intervals."],
  ["ECG", "Long QT syndrome", "Slow recovery between beats; the T wave ends late."],
  ["ECG", "Wolff–Parkinson–White", "An extra conduction path; a short PR interval and a slurred upstroke."],
];
const AUDIO = { 0: "media/hero/VSD/authored.mp3", 1: "media/hero/AS/authored.mp3", 2: "media/hero/COPD/authored.mp3" };   // a simulated sample, for the cards that have one
const cards = document.getElementById("cards"), code = document.querySelector("#sim-code code"), cache = {};
async function showCode(i){
  const k = KEYS[i];
  if (!cache[k]){ const r = await fetch(`data/runs/${k}.json`).then((x) => x.json()); const n = r.nodes.find((n) => n.id === r.best); cache[k] = { code: n.code, best: r.best, seed: r.seed }; }
  const c = cache[k];
  code.parentElement.dataset.title = `final program · ${EX[i][1]} · seed ${c.seed}, attempt ${c.best}`;
  code.innerHTML = window.hljs ? hljs.highlight(c.code, { language: "python" }).value : esc(c.code);
  code.parentElement.scrollTop = 0;
}
if (cards){
  cards.innerHTML = EX.map(([m, n, s], i) => `<div class="card" role="button" tabindex="0" data-i="${i}" aria-pressed="${i === 0}"><span class="m">${m}</span><b>${n}</b><span class="s">${s}</span>${AUDIO[i] ? `<button class="play" data-src="${AUDIO[i]}" aria-label="Play a simulated sample"><svg viewBox="0 0 24 24"><path d="M8 5v14l11-7z"/></svg></button>` : ""}</div>`).join("");
  let au = null, auBtn = null;
  const stop = () => { if (au) au.pause(); if (auBtn) auBtn.classList.remove("on"); au = auBtn = null; };
  cards.addEventListener("click", (e) => { const p = e.target.closest(".play");
    if (p){ e.stopPropagation(); if (auBtn === p) return stop(); stop(); au = new Audio(p.dataset.src); auBtn = p; p.classList.add("on"); au.play().catch(() => {}); au.onended = stop; }
    const c = e.target.closest(".card"); if (!c) return;
    [...cards.children].forEach((b) => b.setAttribute("aria-pressed", b === c));
    const b = document.querySelector(`#hero-task button[data-t="${c.dataset.i}"]`); if (b) b.click();
    showCode(+c.dataset.i); });
  cards.addEventListener("keydown", (e) => { if ((e.key === "Enter" || e.key === " ") && e.target.classList.contains("card")) { e.preventDefault(); e.target.click(); } });
  showCode(0).catch((e) => console.error(e));
}

/* contents: shown after the header, highlights the section in view */
const links = [...document.querySelectorAll(".toc a")], heads = links.map((a) => document.querySelector(a.getAttribute("href")));
const toc = document.querySelector(".toc"), intro = document.querySelector(".head");
const spy = () => { if (toc && intro) toc.classList.toggle("show", intro.getBoundingClientRect().bottom < 0);
  let k = 0; heads.forEach((h, i) => { if (h && h.getBoundingClientRect().top < 160) k = i; }); links.forEach((a, i) => a.classList.toggle("on", i === k)); };
addEventListener("scroll", spy, { passive: true }); spy();

})();

/* videos play by themselves while in view; the harness film loops from its first full layout */
(() => {
  const vids = [...document.querySelectorAll("video.auto")];
  vids.forEach((v) => { const from = +(v.dataset.from || 0);
    if (from) v.addEventListener("ended", () => { v.currentTime = from; v.play().catch(() => {}); });
    v.addEventListener("loadedmetadata", () => { if (from && v.currentTime < from) v.currentTime = from; }, { once: true }); });
  const io = new IntersectionObserver((es) => es.forEach((e) => { const v = e.target;
    if (e.isIntersecting) { if (v.preload === "none") v.preload = "auto"; v.play().catch(() => {}); } else v.pause(); }), { threshold: .35 });
  vids.forEach((v) => io.observe(v));
  vids.forEach((v) => v.addEventListener("click", () => v.paused ? v.play() : v.pause()));
})();

/* intrinsic evaluation: best-so-far curves, one small panel per task */
(() => {
  const el = document.getElementById("curves"); if (!el) return;
  const NAMES = { VSD: "VSD · heart sounds", AS: "AS · heart sounds", COPD: "COPD · lung sounds", AF: "AF · PPG", LQT: "LQT · ECG", WPW: "WPW · ECG" };
  const SER = [["Sampling", "#cbd5e1", 1.6], ["PUCT score search", "#94a3b8", 2], ["SimAuthor", "#2563eb", 2.6]];
  const bsf = (a) => { let m = -1; return a.map((v) => (m = Math.max(m, v))); };
  const med = (runs) => { const c = runs.map(bsf), n = Math.max(...c.map((r) => r.length));
    return Array.from({ length: n }, (_, i) => { const v = c.map((r) => r[Math.min(i, r.length - 1)]).sort((a, b) => a - b); return v[(v.length - 1) >> 1]; }); };
  fetch("data/curves.json").then((r) => r.json()).then((C) => {
    const W = 220, H = 130, m = { l: 26, r: 8, t: 22, b: 18 }, X = (i) => m.l + i / 100 * (W - m.l - m.r), Y = (v) => H - m.b - v / .8 * (H - m.t - m.b);
    el.innerHTML = `<div class="curve-leg">${SER.slice().reverse().map(([n, c]) => `<span><i style="background:${c}"></i>${n === "Sampling" ? "Independent sampling" : n === "PUCT score search" ? "Score-only search" : n}</span>`).join("")}</div>` +
      Object.keys(NAMES).map((k) => { let s = `<svg viewBox="0 0 ${W} ${H}"><text x="${m.l}" y="12" class="t">${NAMES[k]}</text>`;
        [0, .4, .8].forEach((v) => s += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(v)}" y2="${Y(v)}" class="g"/><text x="${m.l - 4}" y="${Y(v) + 3}" class="y">${v}</text>`);
        SER.forEach(([n, col, w]) => { const y = med(C[k][n]); s += `<polyline fill="none" stroke="${col}" stroke-width="${w}" points="${y.map((v, i) => `${X(i).toFixed(1)},${Y(v).toFixed(1)}`).join(" ")}"/>`; });
        return s + `</svg>`; }).join("");
  }).catch((e) => console.error("curves", e));
})();


/* One run, up close: play a step; run the final program again */
(() => {
  const au = new Audio();
  document.querySelectorAll('.step').forEach(b => b.addEventListener('click', () => {
    const on = b.classList.contains('on') && !au.paused;
    document.querySelectorAll('.step').forEach(x => x.classList.remove('on'));
    au.pause(); if (on) return;
    b.classList.add('on'); au.src = b.dataset.src; au.currentTime = 0; au.play();
  }));
  au.addEventListener('ended', () => document.querySelectorAll('.step').forEach(x => x.classList.remove('on')));
  const btn = document.getElementById('rerun-btn'); if (!btn || !window.RERUN) return;
  let k = 0;
  btn.addEventListener('click', () => {
    k = (k + 1) % window.RERUN.length;
    document.getElementById('rerun-path').setAttribute('d', window.RERUN[k]);
    document.getElementById('rerun-n').textContent = `recording ${k + 1} of ${window.RERUN.length}`;
    document.querySelectorAll('.step').forEach(x => x.classList.remove('on'));
    au.src = `media/blog/as_run_${k}.mp3`; au.currentTime = 0; au.play();
  });
})();
