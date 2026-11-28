// OTT Recommender web app (Module 10, W2). Talks only to the local server (same origin). No libraries.
"use strict";

const state = { profiles: [], user: null, gap: 10, model: "M2", device: "tv", home: null };
const $ = (id) => document.getElementById(id);

// ---------------------------------------------------------------- small helpers
function el(tag, attrs = {}, ...children) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") n.className = v;
    else if (k === "text") n.textContent = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else if (k === "style") n.setAttribute("style", v);
    else n.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) if (c !== null && c !== undefined && c !== false) n.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return n;
}

function fill(node, ...kids) { node.replaceChildren(...kids.flat().filter((k) => k !== null && k !== undefined && k !== false)); return node; }

async function api(path, body) {
  const opts = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  $("loading").classList.remove("hidden");
  try {
    const r = await fetch(path, opts);
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw Object.assign(new Error(data.error || `HTTP ${r.status}`), { status: r.status });
    return data;
  } finally {
    $("loading").classList.add("hidden");
  }
}

let toastTimer = null;
function toast(msg) {
  const t = $("toast");
  t.textContent = msg;
  t.classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.add("hidden"), 3200);
}

// Colours: a hue per leading genre, varied a little per movie, so title cards look designed rather than random.
const GENRE_HUE = { Action: 4, Adventure: 22, Animation: 192, Children: 168, Comedy: 18, Crime: 222, Documentary: 150, Drama: 262, Fantasy: 288,
  "Film-Noir": 232, Horror: 352, Musical: 318, Mystery: 248, Romance: 338, "Sci-Fi": 205, Thriller: 0, War: 120, Western: 30, IMAX: 210 };
function hueFor(movie) {
  const g = (movie.genres || [])[0];
  const base = g in GENRE_HUE ? GENRE_HUE[g] : (movie.movie_id * 47) % 360;
  return (base + ((movie.movie_id * 37) % 70) - 35 + 360) % 360;
}
function gradient(movie) {
  const h = hueFor(movie);
  const h2 = (h + 40) % 360;
  return `radial-gradient(120% 80% at 20% 0%, hsl(${h} 70% 55% / 0.95) 0%, transparent 60%), linear-gradient(165deg, hsl(${h} 60% 38%) 0%, hsl(${h2} 55% 20%) 65%, hsl(${h2} 45% 10%) 100%)`;
}
const PROFILE_COLOURS = ["#e8a33d", "#00a4bd", "#e5484d", "#3fb68b", "#8b5cf6", "#ec4899"];

function poster(movie, extra) {
  const box = el("div", { class: "poster" });
  if (movie.poster) {
    box.append(el("img", { src: movie.poster, alt: "", loading: "lazy" }));
  } else {
    box.style.background = gradient(movie);
    box.append(el("div", { class: "titlecard" },
      el("div", { class: "tc-genre", text: (movie.genres || [])[0] || "" }),
      el("div", { class: "tc-title", text: movie.title }),
      el("div", { class: "tc-year", text: movie.year || "" })));
  }
  if (extra) box.append(...[].concat(extra));
  return box;
}

function meta(movie) {
  const parts = [movie.year, (movie.genres || []).slice(0, 3).join(" · "), movie.runtime ? `${movie.runtime} min` : null];
  return parts.filter(Boolean).join("  ·  ");
}

// ---------------------------------------------------------------- profiles
function initials(p) { return p.top_genres.map((g) => g[0]).join(""); }

function renderProfiles() {
  const grid = $("profile-grid");
  grid.replaceChildren();
  state.profiles.forEach((p, i) => {
    grid.append(el("button", { class: "profile", type: "button", role: "listitem", onclick: () => openProfile(p.user_id) },
      el("div", { class: "face", style: `background:${PROFILE_COLOURS[i % PROFILE_COLOURS.length]}`, text: initials(p) }),
      el("div", { class: "name", text: `User ${p.user_id}` }),
      el("div", { class: "taste", text: p.label })));
  });
}

async function openProfile(userId) {
  state.user = userId;
  $("profiles-screen").classList.add("hidden");
  $("home-screen").classList.remove("hidden");
  const i = state.profiles.findIndex((p) => p.user_id === userId);
  const btn = $("btn-switch");
  btn.style.background = PROFILE_COLOURS[(i < 0 ? 0 : i) % PROFILE_COLOURS.length];
  btn.textContent = i < 0 ? "?" : initials(state.profiles[i]);
  btn.title = `User ${userId}: switch profile`;
  await loadHome(true);
}

// ---------------------------------------------------------------- home
function query(extra = {}) {
  const q = new URLSearchParams({ user: state.user, gap: state.gap, model: state.model, ...extra });
  if (state.model === "M3b") q.set("device", state.device);
  return q.toString();
}

async function loadHome(record, keepScroll = false) {
  try {
    const y = window.scrollY;
    state.home = await api(`/api/home?${query({ record: record ? 1 : 0 })}`);
    renderHome();
    window.scrollTo({ top: keepScroll ? y : 0 });
  } catch (e) {
    toast(`Could not load the home screen: ${e.message}`);
  }
}

function renderLabels(h) {
  const box = $("labels");
  box.replaceChildren();
  for (const label of h.labels) box.append(el("span", { class: "chip sim", text: label }));
  const c = h.clock;
  box.append(el("span", { class: "chip", text: `Simulated request time: ${String(Math.round(c.hour_utc)).padStart(2, "0")}:00 UTC, ${c.in_session ? "mid-session" : "new session"}` }));
}

function renderHero(h) {
  const hero = $("hero");
  hero.replaceChildren();
  const top = h.rows[0].items[0];
  if (!top) return;
  const bg = el("div", { class: top.poster ? "bg blurred" : "bg" });
  bg.style.backgroundImage = top.poster ? `url("${top.poster}")` : gradient(top);
  hero.append(bg, el("div", { class: "shade" }),
    top.poster ? el("img", { class: "side-poster", src: top.poster, alt: `Poster: ${top.title}` }) : null,
    el("div", { class: "content" },
      el("div", { class: "kicker", text: "#1 pick for you" }),
      el("h2", { text: top.title }),
      el("div", { class: "meta", text: meta(top) }),
      top.tagline ? el("p", { class: "tagline", text: top.tagline }) : null,
      el("p", { class: "overview", text: top.overview || "No description in the TMDB data for this title." }),
      el("button", { class: "btn primary", type: "button", onclick: () => openDetail(top, "top_picks") }, "Why this title?"),
      el("button", { class: "btn secondary", type: "button", onclick: () => openDetail(top, "top_picks") }, "More info")));
}

function card(movie, row) {
  const extras = [];
  let sub = meta(movie);
  if (row.id === "top_picks") {
    extras.push(el("div", { class: "badge rankbadge", text: `#${movie.position}` }));
  } else if (row.id === "new_releases") {
    extras.push(el("div", { class: "badge new", text: movie.chosen_for_slot ? `NEW · slot ${movie.chosen_for_slot}` : "NEW" }));
    sub = `shown ${movie.impressions} · simulated likes ${movie.simulated_likes}`;
  } else if (row.id === "popular_now") {
    extras.push(el("div", { class: "badge base", text: "BASELINE" }));
    sub = `${movie.likes_before.toLocaleString()} likes so far`;
  }
  const wrap = el("div", { class: "card-wrap" });
  const button = el("button", { class: "card", type: "button", "aria-label": `${movie.title}, open details`, onclick: () => openDetail(movie, row.id) },
    poster(movie, extras),
    el("div", { class: "under" }, el("div", { class: "c-title", text: movie.title }), el("div", { class: "c-sub", text: sub })));
  wrap.append(button);
  if (row.id === "new_releases") {
    wrap.append(el("div", { class: "fb" },
      el("button", { class: "like", type: "button", title: "SIMULATED like", onclick: () => feedback(movie, 1) }, "👍 Like"),
      el("button", { class: "dislike", type: "button", title: "SIMULATED dislike", onclick: () => feedback(movie, 0) }, "👎 Pass")));
  }
  return wrap;
}

function renderRows(h) {
  const box = $("rows");
  box.replaceChildren();
  for (const row of h.rows) {
    const track = el("div", { class: "track" });
    if (row.items.length) row.items.forEach((m) => track.append(card(m, row)));
    const scroll = (dir) => track.scrollBy({ left: dir * track.clientWidth * 0.85 });
    box.append(el("section", { class: "row", "aria-label": row.title },
      el("div", { class: "row-head" },
        el("h3", { text: row.title }),
        row.kind === "baseline" ? el("span", { class: "chip base", text: "Baseline for comparison" }) : null,
        row.note ? el("span", { class: "row-note", text: row.note }) : null),
      row.items.length
        ? el("div", { class: "track-wrap" },
            el("button", { class: "arrow left", type: "button", "aria-label": `Scroll ${row.title} left`, onclick: () => scroll(-1) }, "‹"),
            track,
            el("button", { class: "arrow right", type: "button", "aria-label": `Scroll ${row.title} right`, onclick: () => scroll(1) }, "›"))
        : el("p", { class: "empty", text: row.id === "new_releases" ? "No new releases are on the shelf for this person at this time." : "Nothing to show here." })));
  }
}

function updateArrows() {
  for (const wrap of document.querySelectorAll(".track-wrap")) {
    const track = wrap.querySelector(".track");
    const overflow = track.scrollWidth > track.clientWidth + 4;
    wrap.querySelectorAll(".arrow").forEach((a) => a.classList.toggle("hidden", !overflow));
  }
}
window.addEventListener("resize", updateArrows);

function renderHome() {
  const h = state.home;
  renderLabels(h);
  renderHero(h);
  renderRows(h);
  updateArrows();
  const t = h.engine_timings_ms;
  $("engine-line").textContent = `Engine: local, same handler as AWS Lambda · ranker ${t.ranker.toFixed(1)} ms · request ${t.server_total.toFixed(1)} ms · whole page ${h.page_ms} ms · ` +
    `model ${h.model}${h.device_simulated ? ` · device ${h.device_simulated} (SIMULATED)` : ""}`;
}

// ---------------------------------------------------------------- feedback (SIMULATED)
async function feedback(movie, reward) {
  try {
    await api("/api/feedback", { user: state.user, movie: movie.movie_id, reward });
    toast(`SIMULATED ${reward ? "like" : "dislike"} recorded for “${movie.title}”. The bandit updates its counts and picks again.`);
    await loadHome(true, true);
  } catch (e) {
    toast(`Feedback failed: ${e.message}`);
  }
}

// ---------------------------------------------------------------- detail and "Why this title?"
const CLUE_NAMES = {
  tt_score: ["Two-tower model", "Similarity to your taste"], tt_rank: ["Two-tower model", "Position in the 200-title shortlist"],
  ncf_logit: ["NCF model", "Predicted like (score)"], ncf_user_known: ["NCF model", "NCF knows you"], ncf_item_known: ["NCF model", "NCF knows this movie"],
  pop_asof: ["Popularity", "Likes before this moment"], content_sim: ["Content", "Story similarity to films you liked"],
  genre_aff: ["Content", "Match with your favourite genres"], item_age_days: ["The movie", "Age in days at this moment"], lane: ["The movie", "From the new-release lane"],
  hour: ["Time (UTC)", "Hour of day"], dow: ["Time (UTC)", "Day of week (0 = Monday)"],
  mins_since_last: ["Session", "Minutes since your last activity"], in_session: ["Session", "Mid-session (30 minutes or less)"],
  session_len: ["Session", "Session length so far"], session_like_rate: ["Session", "Share of likes in this session"],
  sess_genre_match: ["Session", "Genre match with this session"], sess_content_sim: ["Session", "Story match with this session"],
};
const YES_NO = new Set(["ncf_user_known", "ncf_item_known", "lane", "in_session"]);

function fmt(name, v) {
  if (v === null) return "not known";
  if (YES_NO.has(name)) return v ? "yes" : "no";
  if (name === "tt_rank") return `#${v + 1}`;
  if (name === "pop_asof" || name === "session_len" || name === "hour" || name === "dow") return Math.round(v).toLocaleString();
  if (name === "item_age_days" || name === "mins_since_last") return Math.round(v).toLocaleString();
  return Number(v).toFixed(3);
}

function clueTable(clues) {
  const table = el("table", { class: "clue-table" });
  const genres = clues.filter((c) => c.name.startsWith("g_") && c.value === 1).map((c) => c.name.slice(2));
  const devices = clues.filter((c) => c.name.startsWith("dev_"));
  let group = null;
  for (const c of clues) {
    if (c.name.startsWith("g_") || c.name.startsWith("dev_")) continue;
    const [g, label] = CLUE_NAMES[c.name] || ["Other", c.name];
    if (g !== group) { table.append(el("tr", { class: "group" }, el("td", { colspan: 2, text: g }))); group = g; }
    table.append(el("tr", {}, el("td", { text: label }), el("td", { text: fmt(c.name, c.value) })));
    if (c.name === "lane") {
      table.append(el("tr", {}, el("td", { text: "19 genre flags: the ones that are yes" }), el("td", { text: genres.join(", ") || "none" })));
    }
  }
  if (devices.length) {
    table.append(el("tr", { class: "group" }, el("td", { colspan: 2, text: "Device (SIMULATED, M3b only)" })));
    const on = devices.find((d) => d.value === 1);
    table.append(el("tr", {}, el("td", { text: "Device" }), el("td", { text: on ? on.name.slice(4) : "none" })));
  }
  return table;
}

function rowExplanation(rowId) {
  return {
    because_you_liked: "This title comes from the “Because you liked” row: people who liked that film also liked it.",
    popular_now: "This title comes from the popularity baseline: the most-liked films, the same for everyone.",
    search: "You found this title with search.",
  }[rowId] || "";
}

async function openDetail(movie, rowId) {
  const body = $("modal-body");
  fill(body,
    el("div", { class: "m-top" },
      poster(movie),
      el("div", {},
        el("h3", { class: "m-title", id: "modal-title", text: movie.title }),
        el("div", { class: "m-meta", text: meta(movie) }),
        movie.tagline ? el("p", { class: "tagline", text: movie.tagline }) : null,
        el("p", { class: "m-overview", text: movie.overview || "No description in the TMDB data for this title." }))),
    el("div", { class: "why", id: "why" }, el("h4", { text: "Why this title?" }), el("p", { class: "note", text: "Asking the ranker…" })));
  $("modal").classList.remove("hidden");
  setTimeout(() => $("modal-close").focus(), 0);  // after the key that opened the window has finished
  const why = $("why");
  try {
    const e = await api(`/api/explain?${query({ movie: movie.movie_id })}`);
    fill(why,
      el("h4", { text: "Why this title?" }),
      el("div", { class: "score-line", text: `Ranker score ${e.score.toFixed(4)}` + (e.rank_in_main_list ? ` · #${e.rank_in_main_list} of the main shortlist` : " · new-release lane") +
        ` · model ${e.model}` }),
      rowExplanation(rowId) ? el("p", { class: "note", text: rowExplanation(rowId) + " The ranker also scored it, as below." }) : null,
      el("div", { class: "hints" }, ...(e.hints.length ? e.hints : ["No single clue stands out: the score comes from many small ones"]).map((t) => el("span", { class: "hint", text: t }))),
      el("p", { class: "note", text: e.note }),
      el("details", { class: "clues" }, el("summary", { text: `All ${e.clues.length} clues the ranker saw` }), clueTable(e.clues)));
  } catch (err) {
    fill(why, el("h4", { text: "Why this title?" }),
      el("p", { class: "note", text: (rowExplanation(rowId) || "This title was not scored by the ranker.") +
        (err.status === 404 ? " It is not among this person's 230 candidates at this moment, so the ranker did not score it" +
          (rowId === "search" ? ": the shortlist step would not put it in front of this person now." : ".") : ` (${err.message})`) }));
  }
}

function closeModal() { $("modal").classList.add("hidden"); }

// ---------------------------------------------------------------- About / Credits
function openAbout() {
  fill($("modal-body"), el("div", { class: "about" },
    el("h3", { id: "modal-title", text: "About this app" }),
    el("p", { text: "A streaming-style home screen that shows a hyper-personalized recommendation engine at work. It was built as an MBA (Business Analytics) project." }),
    el("h4", { text: "What runs behind the page" }),
    el("p", { text: "Every list comes live from the same request-handling code that ran in AWS Lambda, with the same models and the same 20,000 user records, running on this laptop. " +
      "Nothing is sent anywhere: the server listens on this machine only." }),
    el("ul", {},
      el("li", { text: "Top picks: a two-tower model (TensorFlow) shortlists 230 of 33,392 movies; an XGBoost ranker with 37 clues orders them." }),
      el("li", { text: "New releases: a UCB bandit picks two titles that have no ratings yet and learns from your Like and Pass clicks." }),
      el("li", { text: "Because you liked: people who liked that film also liked these (item-kNN on past likes)." }),
      el("li", { text: "Popular right now: the simple popularity baseline, shown for comparison." })),
    el("h4", { text: "What is simulated" }),
    el("ul", {},
      el("li", { text: "The request clock: MovieLens ends in 2019, so each request is dated the person's last activity plus a chosen gap." }),
      el("li", { text: "The device: MovieLens has none. The M3b model reacts to a planted effect, a pipeline demonstration, not a finding." }),
      el("li", { text: "Likes on new releases: your clicks are SIMULATED feedback. SIMULATION, NOT AN A/B TEST." })),
    el("p", { text: "The profiles are real MovieLens users (anonymous numbers), labelled by the genres they like more than the average viewer." }),
    el("h4", { text: "Credits" }),
    el("p", { text: "Ratings: MovieLens 25M, GroupLens Research, University of Minnesota (Harper & Konstan, 2015). Movie descriptions and posters: The Movie Database (TMDB)." }),
    el("p", { class: "credit", text: "This product uses the TMDB API but is not endorsed or certified by TMDB." }),
    el("p", { text: "Code and reports: github.com/randommarcus/ott-recsys" })));
  $("modal").classList.remove("hidden");
  setTimeout(() => $("modal-close").focus(), 0);
}

// ---------------------------------------------------------------- search
let searchTimer = null, searchSeq = 0, searchHits = [], searchActive = -1;
function closeSearch() { $("search-results").classList.add("hidden"); searchActive = -1; }

function renderSearch(data) {
  const box = $("search-results");
  searchHits = data.results;
  searchActive = -1;
  fill(box, data.results.length
    ? data.results.map((m, i) => el("button", { class: "sr-item", type: "button", role: "option", "data-i": i,
        onclick: () => { closeSearch(); openDetail(m, "search"); } },
        poster(m),
        el("div", {}, el("div", { class: "sr-title", text: m.title }), el("div", { class: "sr-meta", text: meta(m) }))))
    : [el("div", { class: "sr-empty", text: "No title matches." })],
    data.total > data.results.length ? el("div", { class: "sr-empty", text: `Showing ${data.results.length} of ${data.total} matches` }) : null);
  box.classList.remove("hidden");
}

$("search").addEventListener("input", (e) => {
  const q = e.target.value.trim();
  clearTimeout(searchTimer);
  if (q.length < 2) { closeSearch(); return; }
  const seq = ++searchSeq;
  searchTimer = setTimeout(async () => {
    try {
      const data = await fetch(`/api/search?${new URLSearchParams({ q })}`).then((r) => r.json());
      if (seq === searchSeq && data.results) renderSearch(data);  // ignore answers to older keystrokes
    } catch (err) { /* the page keeps working without search */ }
  }, 180);
});
$("search").addEventListener("keydown", (e) => {
  const items = [...document.querySelectorAll(".sr-item")];
  if (e.key === "ArrowDown" || e.key === "ArrowUp") {
    if (!items.length) return;
    e.preventDefault();
    searchActive = (searchActive + (e.key === "ArrowDown" ? 1 : -1) + items.length) % items.length;
    items.forEach((n, i) => n.classList.toggle("active", i === searchActive));
  } else if (e.key === "Enter" && searchHits.length) {
    e.preventDefault();  // this Enter must not also press the Close button that gets the focus next
    const m = searchHits[Math.max(0, searchActive)];
    closeSearch();
    openDetail(m, "search");
  } else if (e.key === "Escape") {
    closeSearch();
  }
});
document.addEventListener("click", (e) => { if (!e.target.closest(".search")) closeSearch(); });

// ---------------------------------------------------------------- wiring
$("modal-close").addEventListener("click", closeModal);
$("modal").addEventListener("click", (e) => { if (e.target === $("modal")) closeModal(); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeModal(); });
$("btn-switch").addEventListener("click", () => { closeModal(); $("home-screen").classList.add("hidden"); $("profiles-screen").classList.remove("hidden"); });
$("ctl-gap").addEventListener("change", (e) => { state.gap = Number(e.target.value); loadHome(false); });
$("ctl-model").addEventListener("change", (e) => {
  state.model = e.target.value;
  $("ctl-device-wrap").classList.toggle("hidden", state.model !== "M3b");
  loadHome(false);
});
$("ctl-device").addEventListener("change", (e) => { state.device = e.target.value; loadHome(false); });
$("btn-about").addEventListener("click", openAbout);
$("btn-about-2").addEventListener("click", openAbout);
$("btn-reset").addEventListener("click", async () => {
  await api("/api/reset", {});
  toast("Bandit counts cleared: every new release starts again at 0 impressions.");
  loadHome(false);
});

(async function start() {
  try {
    const data = await api("/api/profiles");
    state.profiles = data.profiles;
    renderProfiles();
  } catch (e) {
    $("profile-grid").replaceChildren(el("p", { class: "fineprint", text: `Could not reach the local server: ${e.message}` }));
  }
})();
