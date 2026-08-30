/* Dashboard client. One fetch helper, one render pass per view. */
const $ = id => document.getElementById(id);
const pct = v => Math.round(v * 100) + "%";
const STATE_COLOR = { Sunny: "#f0b429", Cloudy: "#9fb3c2", Rainy: "#4ea3e0", Stormy: "#a97bd6" };
const SKY = {
  Sunny: ["#1f4f66", "#4d87a1", "#e0bd7d"],
  Cloudy: ["#2b3a44", "#5d7481", "#9aa9ae"],
  Rainy: ["#1b3646", "#3d6a85", "#7e9aa3"],
  Stormy: ["#141f27", "#3a5460", "#6d8579"],
};
const HEAD = { Sunny: "Sunshine", Cloudy: "Cloud Cover", Rainy: "Rain", Stormy: "Storm" };
const TAIL = { Sunny: "with sunny breaks", Cloudy: "with cloudy spells",
               Rainy: "with rain likely", Stormy: "with storms possible" };
const P = {
  Sunny: '<circle cx="12" cy="12" r="4.5"/><path d="M12 2v2M12 20v2M2 12h2M20 12h2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M19.1 4.9l-1.4 1.4M6.3 17.7l-1.4 1.4"/>',
  Cloudy: '<path d="M7 18h10a4 4 0 0 0 .3-8 5.5 5.5 0 0 0-10.5 1.4A3.4 3.4 0 0 0 7 18Z"/>',
  Rainy: '<path d="M7 15h10a4 4 0 0 0 .3-8 5.5 5.5 0 0 0-10.5 1.4A3.4 3.4 0 0 0 7 15Z"/><path d="M9 18l-1 3M13 18l-1 3M17 18l-1 3"/>',
  Stormy: '<path d="M7 15h10a4 4 0 0 0 .3-8 5.5 5.5 0 0 0-10.5 1.4A3.4 3.4 0 0 0 7 15Z"/><path d="M13 17l-3 4h4l-3 4"/>',
};
const icon = (s, n = 22) =>
  `<svg class="ico" width="${n}" height="${n}" viewBox="0 0 24 24" style="color:${STATE_COLOR[s]}">${P[s]}</svg>`;

let META, LOADED = {};

async function api(url, opts) {
  const r = await fetch(url, opts);
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(JSON.stringify(body.error?.detail ?? r.statusText));
  return body;
}
function toast(msg, err) {
  const t = $("toast");
  t.textContent = msg; t.className = "toast show" + (err ? " err" : "");
  clearTimeout(toast.t); toast.t = setTimeout(() => t.className = "toast", err ? 6000 : 2200);
}
const q = extra => new URLSearchParams({ season: $("season").value, order: $("order").value, ...extra });
const loc = () => $("city").value;

/* ---------------- forecast ---------------- */
function wave(values) {
  const n = values.length, W = 1000, H = 120;
  const lo = Math.min(...values), hi = Math.max(...values), span = hi - lo || 1;
  const pts = values.map((v, i) => [(i + 0.5) * W / n, H - 18 - ((v - lo) / span) * (H - 46)]);
  let d = `M0 ${pts[0][1].toFixed(1)}`;
  pts.forEach(([x, y], i) => {
    if (i === 0) return d += ` L${x.toFixed(1)} ${y.toFixed(1)}`;
    const [px, py] = pts[i - 1], mx = (px + x) / 2;
    d += ` C${mx.toFixed(1)} ${py.toFixed(1)} ${mx.toFixed(1)} ${y.toFixed(1)} ${x.toFixed(1)} ${y.toFixed(1)}`;
  });
  d += ` L${W} ${pts[n - 1][1].toFixed(1)}`;
  $("wave").innerHTML = `<path class="fill" d="${d} L${W} ${H} L0 ${H} Z"/><path class="line" d="${d}"/>`;
}

function renderForecast(f, next) {
  const top = f.daily[0], sorted = Object.entries(top.probabilities).sort((a, b) => b[1] - a[1]);
  const [s1] = sorted[0], [s2] = sorted[1];
  document.querySelector(".frame").style.cssText =
    `--sky-a:${SKY[s1][0]};--sky-b:${SKY[s1][1]};--sky-c:${SKY[s1][2]}`;

  $("pill").textContent = `Weather Forecast · ${f.label} · order ${$("order").value}`;
  $("headline").innerHTML = `${HEAD[s1]}<em>${TAIL[s2]}</em>`;
  const o = next.observed;
  $("lede").innerHTML =
    `Most likely state for <b>${top.date}</b> is <b>${s1}</b> at ${pct(top.confidence)} confidence, `
    + `from a ${f.history.join(" → ")} history. Across ${f.paths.toLocaleString()} simulated paths: `
    + `${pct(f.simulation.rain_within_3)} chance of rain within three days, `
    + `${f.simulation.wet_days} wet days expected over ${f.daily.length}.`
    + (o ? `<br>Last observed ${o.date}: ${o.temp_max}° / ${o.temp_min}°C, wind ${o.wind} km/h, ${o.precip} mm.` : "");

  const n = f.daily.length;
  document.querySelectorAll(".strip-row").forEach(r => r.style.setProperty("--n", n));
  $("strip").innerHTML = f.daily.map(d =>
    `<div class="cell"><div class="val">${Math.round(d.confidence * 100)}<sup>%</sup></div>${icon(d.state)}</div>`).join("");
  $("days").innerHTML = f.daily.map((d, i) => {
    const name = new Date(d.date + "T00:00").toLocaleDateString(undefined, { weekday: "long" });
    return `<div>${i ? name : `<b>${name}</b>`}</div>`;
  }).join("");
  wave(f.daily.map(d => d.confidence));
}

function mainCard(next) {
  const o = next.observed, wet = next.probabilities.Rainy + next.probabilities.Stormy;
  return `<article class="glass main-card">
    <div class="loc"><svg viewBox="0 0 24 24"><path d="M12 21s7-6.3 7-11a7 7 0 1 0-14 0c0 4.7 7 11 7 11Z"/><circle cx="12" cy="10" r="2.5"/></svg>
      ${next.location === "All" ? "All India" : next.location}</div>
    <div class="big">${Math.round(next.confidence * 100)}<sup>%</sup></div>
    <div class="cond">${next.predicted_state} on ${next.predicted_date}</div>
    <div class="metrics">
      ${o ? `<span>${icon(o.state, 14)} ${o.temp_max}°C</span>` : ""}
      <span><svg viewBox="0 0 24 24"><path d="M12 3s5 6 5 10a5 5 0 0 1-10 0c0-4 5-10 5-10Z"/></svg> ${pct(wet)} wet</span>
      ${o ? `<span><svg viewBox="0 0 24 24"><path d="M3 8h11a3 3 0 1 0-3-3M3 16h13a3 3 0 1 1-3 3M3 12h17"/></svg> ${o.wind} km/h</span>` : ""}
    </div></article>`;
}

const cityCard = p => `<article class="glass city-card" data-city="${p.location}">
    <div><div class="k">India</div><div class="n">${p.location}</div><div class="s">${p.predicted_state}</div></div>
    <div class="p">${Math.round(p.confidence * 100)}<sup>%</sup>${icon(p.predicted_state, 20)}</div>
  </article>`;

async function loadForecast() {
  const [f, next] = await Promise.all([
    api("/api/predict/" + loc() + "/forecast?" + q({ days: 7 })),
    api("/api/predict/" + loc() + "/next?" + q()),
  ]);
  renderForecast(f, next);
  const others = META.locations.filter(c => c !== loc()).slice(0, 3);
  const cards = await Promise.all(others.map(c => api(`/api/predict/${c}/next?` + q())));
  $("side").innerHTML = mainCard(next) + cards.map(cityCard).join("");
  $("side").querySelectorAll(".city-card").forEach(el =>
    el.onclick = () => { $("city").value = el.dataset.city; refresh(); });
}

/* ---------------- analytics ---------------- */
const heat = v => `background:rgba(255,255,255,${(0.04 + 0.34 * v).toFixed(3)})`;

function table(head, rows, bestFirst) {
  return `<table><thead><tr>${head.map(h => `<th>${h}</th>`).join("")}</tr></thead><tbody>${
    rows.map((r, i) => `<tr class="${bestFirst && !i ? "best" : ""}">${
      r.map(c => `<td>${c}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
}

async function loadAnalytics() {
  const [m, ss, cmp, cm, acc] = await Promise.all([
    api(`/api/model/${loc()}?` + q()),
    api(`/api/model/${loc()}/steady-state?` + q()),
    api(`/api/eval/${loc()}/compare?season=${$("season").value}`),
    api(`/api/eval/${loc()}/confusion-matrix?` + q()),
    api(`/api/eval/${loc()}/accuracy?` + q()),
  ]);
  $("m-meta").textContent = `${m.level} · order ${m.order} · ${m.support.toLocaleString()} transitions`;
  $("matrix").innerHTML = `<table><thead><tr><th>context</th>${
    m.states.map(s => `<th>${s}</th>`).join("")}</tr></thead><tbody>${
    m.matrix.map((row, i) => `<tr><td>${m.contexts[i]}</td>${
      row.map(v => `<td class="cell-num" style="${heat(v)}">${v.toFixed(3)}</td>`).join("")}</tr>`).join("")}</tbody></table>`;

  const e = Object.entries(ss.distribution);
  $("steady").innerHTML = `<div class="bars">${e.map(([s, v]) =>
    `<div class="bar"><span>${s}</span><span class="track"><span class="fill" style="width:${v * 100}%;background:${STATE_COLOR[s]}"></span></span><span class="pct">${(v * 100).toFixed(1)}%</span></div>`).join("")}</div>`;

  $("confusion").innerHTML = `<table><thead><tr><th>actual \\ pred</th>${
    cm.states.map(s => `<th>${s}</th>`).join("")}</tr></thead><tbody>${
    cm.row_normalised.map((row, i) => `<tr><td>${cm.states[i]}</td>${
      row.map(v => `<td class="cell-num" style="${heat(v)}">${pct(v)}</td>`).join("")}</tr>`).join("")}</tbody></table>`;

  $("cmp-meta").textContent = `${cmp.n_test.toLocaleString()} held-out windows after ${cmp.split}`;
  $("compare").innerHTML = table(["Model", "Accuracy", "Log-loss", "Brier"],
    cmp.models.map(r => [r.model, r.acc.toFixed(4), r.logloss.toFixed(4), r.brier.toFixed(4)]), true);

  $("perclass").innerHTML = table(["State", "Precision", "Recall", "F1", "Support"],
    Object.entries(acc.per_class).map(([s, v]) =>
      [s, v.precision.toFixed(3), v.recall.toFixed(3), v.f1.toFixed(3), v.support.toLocaleString()]));
}

/* ---------------- data ---------------- */
async function loadData() {
  const seq = await api(`/api/data/${loc()}/states?limit=180`);
  $("seq-meta").textContent = `${seq.n} days, ${seq.from} → ${seq.to}`;
  $("sequence").innerHTML = seq.states.map(s =>
    `<i title="${s}" style="background:${STATE_COLOR[s]}"></i>`).join("");

  const head = await api(`/api/data/${loc()}?limit=1`);
  const recs = await api(`/api/data/${loc()}?limit=25&offset=${Math.max(0, head.total - 25)}`);
  $("rec-meta").textContent = `${head.total.toLocaleString()} stored · showing the 25 most recent`;
  $("records").innerHTML = table(["Date", "Location", "State", "Code", "Max °C", "Min °C", "Precip mm", "Wind km/h"],
    recs.records.slice().reverse().map(r =>
      [r.date, r.location, `${icon(r.state, 14)} ${r.state}`, r.weather_code, r.temp_max, r.temp_min, r.precip, r.wind]));

  const log = await api("/api/eval/log?limit=15");
  $("plog").innerHTML = log.entries.length
    ? table(["Logged", "Location", "Season", "For", "Predicted", "Confidence", "Model"],
        log.entries.map(e => [e.logged_at.replace("T", " ").replace("+00:00", "Z"), e.location, e.season,
          e.predicted_date, e.predicted_state,
          pct(Math.max(...Object.values(e.probabilities))), e.model_version.split(":").slice(0, 2).join(":")]))
    : `<p class="note">No predictions served yet.</p>`;
}

/* ---------------- wiring ---------------- */
const VIEWS = { forecast: loadForecast, analytics: loadAnalytics, data: loadData };
let view = "forecast";

async function refresh(force = true) {
  if (force) LOADED = {};
  if (LOADED[view]) return;
  try {
    await VIEWS[view]();
    LOADED[view] = true;
  } catch (e) { toast("Error: " + e.message, true); }
}

(async function init() {
  META = await api("/api/data/summary");
  const opt = (s, v = s) => `<option value="${v}">${s}</option>`;
  $("city").innerHTML = opt("All India", "All") + META.locations.map(c => opt(c)).join("");
  $("season").innerHTML = opt("All seasons", "All") + META.seasons.map(s => opt(s)).join("");
  $("city").value = "Mumbai";
  $("avatar").title = `${META.records.toLocaleString()} records · ${META.span[0]} → ${META.span[1]}`;

  $("nav").onclick = ev => {
    const b = ev.target.closest("button[data-view]");
    if (!b) return;
    $("nav").querySelectorAll("button").forEach(x => x.classList.toggle("on", x === b));
    view = b.dataset.view;
    document.querySelectorAll(".view").forEach(v => v.classList.toggle("on", v.id === "v-" + view));
    $("side").style.display = view === "forecast" ? "" : "none";
    refresh(false);
  };
  ["city", "season", "order"].forEach(id => $(id).onchange = () => refresh());
  $("reload").onclick = async () => {
    try {
      const r = await api("/api/data/reload", { method: "POST" });
      toast(`Reloaded ${r.records.toLocaleString()} records`);
      refresh();
    } catch (e) { toast("Reload failed: " + e.message, true); }
  };
  refresh();
})();
