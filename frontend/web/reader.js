const $ = (selector) => document.querySelector(selector);
const root = $("#root"),
  sheet = $("#sheet");
const defaults = {
  translator: null,
  paint: "auto",
  protection: "all",
  direction: "rtl",
  layout: "single",
  fit: "screen",
  background: "dark",
  theme: "system",
  comparison: "swipe",
  sort: "recent",
  offlineOnly: false,
};
let prefs = { ...defaults };
try {
  Object.assign(
    prefs,
    JSON.parse(localStorage.getItem("tralens-reader") || "{}"),
  );
} catch {}
let offlineMode = false, enteringOffline = false;
let config,
  catalog = { books: [], bytes: 0 },
  query = "",
  view = "translated",
  draft,
  noticeTimer,
  hideTimer;
let pendingPosition = Promise.resolve(),
  focusReturn,
  dismissed = "",
  pendingImport = null;
const webUploads = [], failedUploads = [];
let deviceUploads = [];
const esc = (text) =>
  String(text ?? "").replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );
const icon = (name) =>
  '<svg class="icon" aria-hidden="true"><use href="#i-' +
  name +
  '"></use></svg>';
const btn = (action, label, cls = "", symbol = "") =>
  '<button type="button" class="' +
  cls +
  '" data-action="' +
  action +
  '">' +
  (symbol ? icon(symbol) : "") +
  esc(label) +
  "</button>";
const ib = (action, label, symbol) =>
  '<button class="icon-btn" type="button" data-action="' +
  action +
  '" aria-label="' +
  esc(label) +
  '" title="' +
  esc(label) +
  '">' +
  icon(symbol) +
  "</button>";
const pagesOf = (book) => book.chapters.flatMap((c) => c.pages);
const url = (p, which, suffix = "") =>
  "/api/library/pages/" +
  p.id +
  "/" +
  which + suffix +
  (which !== "original" ? "?v=" + p.updated : "");
const best = (p) => url(p, p.ready ? "translated" : "original");
const comparisonImage = (p) => url(p, p.reflow ? "aligned" : "translated");
const thumbnail = (p) => url(p, p.ready ? "translated" : "original", "/thumbnail");
const readURL = (b, p) => "#read/" + b.id + "/" + p.id;
const readableChapters = book => book.chapters.filter(c => !c.unavailable);
const lastPage = book => {
  const pages = readableChapters(book).flatMap(c => c.pages);
  return pages.find(p => p.id === book.position) || pages[0];
};
function imageSource(page, onlineURL, cover = "") {
  return offlineMode ? 'data-offline-page="' + esc(page.id) + '" data-cover="' + esc(cover) + '"' : 'src="' + esc(onlineURL) + '"';
}
const route = () => location.hash.slice(1).split("/");
function current() {
  const [screen, id, pid] = route(),
    book = catalog.books.find((b) => b.id === id);
  const chapter = book?.chapters.find((c) => !c.unavailable && c.pages.some((p) => p.id === pid));
  return {
    screen,
    book,
    chapter,
    page: chapter?.pages.find((p) => p.id === pid),
  };
}
function save() {
  localStorage.setItem(config?.username ? "tralens-reader:" + config.username : "tralens-reader", JSON.stringify(prefs));
  document.documentElement.dataset.theme = prefs.theme;
}
document.documentElement.dataset.theme = prefs.theme;
function toast(message) {
  const dialog = document.querySelector("dialog[open]:focus-within") || document.querySelector("dialog[open]");
  let notice = $("#notice");
  if (dialog) {
    notice = dialog.querySelector(".dialog-notice");
    if (!notice) {
      notice = document.createElement("div");
      notice.className = "dialog-notice";
      notice.setAttribute("role", "status");
      dialog.append(notice);
    }
  }
  for (const other of document.querySelectorAll("#notice,.dialog-notice")) other.textContent = "";
  notice.textContent = message;
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => (notice.textContent = ""), 4500);
}
async function api(path, body, reconnect = true, send = fetch) {
  if (offlineMode && path !== "config") throw Error("Connect to your server to use this feature.");
  const opts =
    body === undefined
      ? {}
      : { method: "POST", headers: { "X-Tralens-Token": config.token }, body };
  if (body !== undefined && !(body instanceof FormData)) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  if (path === "config" || (path === "library" && offline) || path.startsWith("library/imports/")) opts.signal = AbortSignal.timeout(6000);
  let res;
  try {
    res = await send("/api/" + path, opts);
  } catch (err) {
    if (err instanceof TypeError) throw Error("Couldn’t reach your server. Check your connection.");
    throw err;
  }
  if (res.status === 401) {
    config = null;
    bindDownloads(null);
    showAccountForm();
    throw Error("Sign in to your Tralens server.");
  }
  const data = res.ok ? await res.json() : await res.json().catch(() => ({}));
  if (
    res.status === 403 &&
    reconnect &&
    body !== undefined &&
    /token|reload/i.test(data.error || "")
  ) {
    const fresh = await api("config");
    if (fresh.username !== config?.username) {
      location.reload();
      throw Error("The signed-in account changed.");
    }
    if (fresh.chatgpt_connected && !fresh.chatgpt_models) fresh.chatgpt_models = config.chatgpt_models;
    config = fresh;
    return api(path, body, false, send);
  }
  if (!res.ok) {
    const error = Error(data.error || "Server request failed (HTTP " + res.status + "). Try again.");
    error.status = res.status;
    throw error;
  }
  return data;
}
let pollTimer, refreshId = 0;
function schedulePoll() {
  clearTimeout(pollTimer);
  if (document.hidden || !config || offlineMode) return;
  const busy = deviceUploads.some(j => ["queued", "uploading"].includes(j.state)) || catalog.books.some(b => b.chapters.some(c =>
    c.pages.some(p => ["queued", "running", "waiting"].includes(p.status))));
  const idleInterval = route()[0] === "queue" ? 6000 : 60000;
  pollTimer = setTimeout(poll, busy ? 2500 : idleInterval);
}
async function poll() {
  if (!config || document.hidden || offlineMode) return schedulePoll();
  try { await refresh(); }
  catch (err) { toast(err.message); schedulePoll(); }
}
async function refresh(force = false) {
  const id = ++refreshId;
  const uploads = nativeUploads ? await nativeUploads.list({user: config.username}) : {jobs: []};
  let data;
  try { data = await api("library"); }
  catch (error) {
    if (id === refreshId && config) {
      deviceUploads = uploads.jobs;
      if (route()[0] === "queue") render();
      if (offline && !offlineMode && (error.name === "TimeoutError" || error.message.includes("reach your server") || error.status >= 500)) {
        await enterOffline();
        return;
      }
      schedulePoll();
    }
    throw error;
  }
  if (id !== refreshId || !config) return;
  const uploadsChanged = JSON.stringify(deviceUploads) !== JSON.stringify(uploads.jobs);
  deviceUploads = uploads.jobs;
  const before = current();
  const previous = catalog;
  catalog = data;
  const catalogChanged = JSON.stringify(previous) !== JSON.stringify(data);
  if (offline && (force || catalogChanged))
    offline.cacheCatalog(data, thumbnail).catch(() => {});
  schedulePoll();
  const after = current();
  if (!force && before.page && after.page && $(".reader") &&
      before.book.title === after.book.title && before.chapter.title === after.chapter.title &&
      before.book.chapters.at(-1).id === after.book.chapters.at(-1).id &&
      before.chapter.pages.length === after.chapter.pages.length) {
    const continuous = $(".continuous");
    const start = after.chapter.pages.indexOf(after.page);
    const count = prefs.layout === "spread" && view !== "compare" ? 2 : 1;
    const visible = continuous ? after.chapter.pages : after.chapter.pages.slice(start, start + count);
    const offset = continuous ? 0 : start;
    for (const [i, page] of visible.entries()) {
      const old = before.chapter.pages[offset + i];
      if (JSON.stringify(old) === JSON.stringify(page)) continue;
      if (!continuous || old.id !== page.id) return render();
      continuous.children[i].outerHTML = pageImage(page, view);
    }
    if (continuous && JSON.stringify(before.page) !== JSON.stringify(after.page)) {
      $("#page-status").innerHTML = pageBanner(after.page);
    }
    return;
  }
  if (force || (uploadsChanged && route()[0] === "queue") || catalogChanged) render();
}
function translationModel() {
  const terra = "gpt-6.1-terra";
  return prefs.translator ?? (config.chatgpt_connected && config.chatgpt_models?.includes(terra) ? terra : "local");
}
function settings() {
  const protect = prefs.protection === "protect";
  return {
    mode: "render",
    translation_model: translationModel(),
    reconstruction_policy: protect ? "classical" : prefs.paint,
    replacement_policy: protect ? "confidence-gated" : "all",
    removal_policy: protect ? "preserve" : "aggressive",
    visibility_policy: protect ? "replacement-only" : "always-show",
    luna_mode: "reviewed",
  };
}
function privacy() {
  if (translationModel() === "local") return "Pages stay on your server. Text is sent to your configured Ollama service.";
  if (config.learning_mode === "astra" && settings().reconstruction_policy === "auto")
    return "OpenAI receives pages and detected text for translation, plus previews and comparison crops for Astra review.";
  return "Page images and detected text are sent to OpenAI through the account connected to your server.";
}
function header(back, title = "", actions = "") {
  const lead = (back
    ? '<a href="#library" class="btn icon-btn" aria-label="Library" title="Library">' + icon("chev-l") + '</a>'
    : title ? "" : '<a href="#library" class="brand"><span class="mark" aria-hidden="true">文<b>A</b></span>Tralens</a>') +
    (title ? '<h1>' + esc(title) + '</h1>' : "") + '<span class="grow"></span>';
  if (offlineMode) return '<header class="hdr">' + lead + '<span class="offline-state">Offline</span>' +
    btn("reconnect", "Go online", "text") + '</header>';
  return '<header class="hdr">' + lead + actions +
    '<span class="hdr-links"><a class="btn text" href="#queue">' + icon("list") + 'Queue</a>' +
    (offline ? btn("offline-library", "Downloads", "text", "download") : "") +
    '<a class="btn text" href="#settings">' + icon("gear") + 'Settings</a></span>' +
    (!back ? btn("add", "Add manga", "primary wide", "plus") : "") +
    ib("theme", "Switch theme", "contrast") +
    "</header>";
}
const activePages = pages => pages.some(p => ["queued", "running", "waiting"].includes(p.status));
function navigation(current) {
  const queued = offlineMode ? 0 : catalog.books.reduce((n, b) => n + b.chapters.filter(c => activePages(c.pages)).length, 0) +
    (nativeUploads ? deviceUploads.length : [pendingImport, ...webUploads, ...failedUploads].filter(Boolean).length);
  const attrs = key => key === current ? ' aria-current="page"' : "";
  const link = (key, label, symbol, count = 0) => '<a href="#' + key + '"' + attrs(key) + '><i>' + icon(symbol) +
    (count ? '<b>' + (count > 99 ? "99+" : count) + '</b>' : "") + '</i>' + label + '</a>';
  return '<nav class="nav" aria-label="Main">' + link("library", "Library", "book") +
    (offlineMode ? "" : link("queue", "Queue", "list", queued)) +
    (offline ? '<button type="button" data-action="offline-library"' + attrs("downloads") + '><i>' + icon("download") + '</i>Downloads</button>' : "") +
    (offlineMode ? "" : link("settings", "Settings", "gear")) + '</nav>';
}
function queueView() {
  const groups = [];
  const order = new Map((catalog.queue || []).map((id, i) => [id, i]));
  for (const book of catalog.books) for (const chapter of book.chapters) {
    const pages = chapter.pages;
    const active = pages.findIndex(p => p.status === "running");
    const counts = {};
    for (const p of pages) counts[p.status] = (counts[p.status] || 0) + 1;
    const pending = (counts.queued || 0) + (counts.waiting || 0) + (counts.running || 0);
    if (!pending) continue;
    const details = [active >= 0 ? "Translating page " + (active + 1) : "",
      counts.queued ? counts.queued + " queued" : "",
      counts.waiting ? counts.waiting + " waiting for the local translator" : "",
      counts.failed ? counts.failed + " failed" : ""].filter(Boolean);
    groups.push({rank: active >= 0 ? 0 : counts.queued ? 1 : 2, order: order.get(chapter.id) ?? Infinity,
      html: '<li><a href="#book/' + book.id + '"><b>' + esc(book.title) + '</b><span>' + esc(chapter.title) +
        '</span></a><progress value="' + (pages.length - pending) + '" max="' + pages.length + '"></progress><small>' +
        esc(details.join(" · ")) + '</small><small>' + (pages.length - pending) + ' of ' + pages.length + ' processed</small></li>'});
  }
  groups.sort((a,b) => a.rank - b.rank || a.order - b.order);
  const uploads = nativeUploads ? deviceUploads : [pendingImport, ...webUploads, ...failedUploads].filter(Boolean);
  const rows = uploads.map(j => {
    const title = j.name || catalog.books.find(b => b.id === j.book)?.title || j.title;
    const progress = j.state === "uploading" && j.percent >= 0;
    let status = j.state === "paused" ? "Upload paused" : j.message || "Queued";
    if (j.state === "uploading") status = j.percent === 100 ? "Preparing pages on server" :
      progress ? "Uploading · " + j.percent + "%" : "Preparing upload";
    const action = (key, label) => '<button data-action="' + key + '" data-id="' + esc(j.id) + '">' + label + '</button>';
    const buttons = j.state === "failed" ? action("retry-upload", "Retry") + action("dismiss-upload", "Dismiss") :
      nativeUploads && j.state === "paused" ? action("retry-upload", "Resume") + action("dismiss-upload", "Remove") :
      nativeUploads && ((j.state === "uploading" && j.percent !== 100) || j.state === "queued") ? action("dismiss-upload", "Stop upload") : "";
    return '<li><b>' + esc(title) + '</b><span>' + esc(j.chapter) + '</span><small>' + esc(status) + '</small>' +
      (progress ? '<progress max="100" value="' + j.percent + '"></progress>' : '') +
      (buttons ? '<div class="actions">' + buttons + '</div>' : '') + '</li>';
  });
  const section = (heading, entries) => entries.length ? '<section><h2 class="section-title">' + heading +
    '</h2><ol class="queue-items">' + entries.join("") + '</ol></section>' : "";
  const idle = !uploads.length && !groups.length;
  return header(false, "Queue") + '<main class="wrap queue">' + section("Uploads", rows) +
    section("Translation", groups.map(g => g.html)) +
    (idle ? '<div class="blank"><span class="empty-mark">' + icon("check") + '</span><h2>Nothing in the queue</h2>' +
      '<p>No uploads or translations in your queue.</p>' + btn("add", "Add manga", "primary", "plus") + '</div>'
      : '<p class="actions section-title">' + btn("add", "Add manga", "", "plus") + '</p>') +
    '</main>' + navigation("queue");
}

function statusText(pages) {
  const working = pages.filter((p) =>
      ["queued", "running"].includes(p.status),
    ).length,
    failed = pages.filter((p) => p.status === "failed").length;
  return [
    working
      ? "Translating · " +
        (pages.length - working) +
        " of " +
        pages.length +
        " processed"
      : "",
    failed ? failed + " failed" : "",
    pages.some(p => p.status === "waiting") ? "Waiting for local translator" : "",
  ]
    .filter(Boolean)
    .join(" · ");
}
function card(b) {
  const pages = pagesOf(b),
    p = lastPage(b),
    idx = pages.findIndex(page => page.id === b.position) + 1;
  const failed = pages.filter(page => page.status === "failed").length;
  const working = pages.filter(page => ["queued", "running"].includes(page.status)).length;
  const [tone, state] = offlineMode ? ["", p ? "Available offline" : "Not downloaded"]
    : failed ? ["bad", failed + " failed"]
    : working ? ["busy", "Translating " + (pages.length - working) + "/" + pages.length]
    : pages.some(page => page.status === "waiting") ? ["busy", "Waiting"] : ["", ""];
  return (
    (p ? '<a class="book" href="#book/' + b.id + '">' : '<div class="book unavailable" aria-disabled="true">') +
    '<div class="book-art"><img loading="lazy" ' + imageSource(pages[0], thumbnail(pages[0]), b.id) +
    ' alt="">' + (!p ? '<span class="download-missing" aria-label="Not downloaded">' + icon("ban") + '</span>' : "") + '</div><b>' +
    esc(b.title) +
    "</b><small>" +
    (b.position ? "Page " + idx + " of " + pages.length : pages.length + (pages.length === 1 ? " page" : " pages")) +
    "</small>" +
    (b.position
      ? '<progress class="bar" value="' +
        idx +
        '" max="' +
        pages.length +
        '"></progress>'
      : "") +
    '<small class="' + tone + '">' + esc(state) + "</small>" + (p ? "</a>" : "</div>")
  );
}
function shelf() {
  const offlineOnly = !offlineMode && offline && prefs.offlineOnly;
  const term = query.toLocaleLowerCase();
  const books = catalog.books.filter(book => book.title.toLocaleLowerCase().includes(term) &&
    (!offlineOnly || book.chapters.some(chapter => {
      const copy = offline.progress(chapter.id);
      return copy?.saved > 0 && copy.saved === copy.total;
    })));
  books.sort((a, b) =>
    prefs.sort === "title"
      ? a.title.localeCompare(b.title)
      : prefs.sort === "added"
        ? b.added - a.added
        : (b.last_read || b.added) - (a.last_read || a.added),
  );
  if (offlineOnly && !books.length)
    return '<p class="meta shelf-empty">' + (query ? 'No downloaded manga match your search.' :
      'No downloaded manga yet. Open a manga and choose Save offline on a chapter.') + '</p>';
  return books.map(card).join("") || '<p class="meta">No matching manga.</p>';
}
function library() {
  if (offlineMode && !catalog.books.length) return header(false) + '<main class="empty"><span class="empty-mark">' +
    icon("download") + '</span><h1>Your library</h1><p class="meta">No saved manga on this device yet.</p></main>' + navigation("library");
  if (!catalog.books.length)
    return (
      header(false) +
      '<main class="empty"><span class="empty-mark">' + icon("book") + '</span><h1>Your library is empty</h1><p class="meta">Add Japanese, Chinese, or Korean comics to read them in English, side by side with the originals.</p>' +
      btn("add", "Add manga", "primary", "plus") +
      '<p class="hint">PNG, JPEG, WebP, PDF, CBZ or ZIP' + (nativeUploads ? "" : " · Drop files here to get started") + '</p></main>' +
      navigation("library")
    );
  const recent = [...catalog.books]
    .filter((b) => b.position && lastPage(b)?.id === b.position)
    .sort((a, b) => b.last_read - a.last_read)[0];
  let hero = "";
  if (recent) {
    const page = lastPage(recent), chapter = recent.chapters.find((c) => c.pages.includes(page));
    hero = '<a class="hero" href="' + readURL(recent, page) + '"><img alt="" ' + imageSource(page, thumbnail(page)) +
      '><div><small>Continue reading</small><b>' + esc(recent.title) + '</b><span>' + esc(chapter.title) +
      ' · Page ' + (chapter.pages.indexOf(page) + 1) + '</span></div><i aria-hidden="true">' + icon("play") + '</i></a>';
  }
  const sorts = [["recent", "Recently read"], ["added", "Recently added"], ["title", "Title"]];
  return (
    header(false) +
    '<main class="wrap"><h1 class="sr">Your library</h1>' +
    '<div class="tools"><label class="search">' + icon("search") +
    '<input id="search" type="search" aria-label="Search manga" placeholder="Search your library" value="' +
    esc(query) +
    '"></label><div class="chips"><label class="chip-select"><span class="sr">Sort library</span><select data-pref="sort">' +
    sorts.map(([value, text]) => '<option value="' + value + '"' + (prefs.sort === value ? " selected" : "") + '>' + text + '</option>').join("") +
    '</select></label>' +
    (!offlineMode && offline ? '<button type="button" class="offline-filter" data-action="filter-offline" aria-pressed="' +
      Boolean(prefs.offlineOnly) + '">' + icon(prefs.offlineOnly ? "check" : "download") + 'Downloaded</button>' : '') +
    '</div></div>' +
    (!offlineMode && offline && prefs.offlineOnly ? "" : hero) +
    '<div class="grid" id="shelf">' +
    shelf() +
    "</div></main>" +
    (offlineMode ? "" : btn("add", "Add manga", "primary fab", "plus")) +
    navigation("library")
  );
}

const readingFields = [
  [
    "direction",
    "Reading direction",
    [
      ["rtl", "Right to left"],
      ["ltr", "Left to right"],
    ],
  ],
  [
    "layout",
    "Page layout",
    [
      ["single", "One page"],
      ["spread", "Two pages"],
      ["continuous", "Scroll"],
    ],
  ],
  [
    "fit",
    "Page size",
    [
      ["screen", "Fit screen"],
      ["width", "Fit width"],
    ],
  ],
  [
    "background",
    "Reader background",
    [
      ["dark", "Dark"],
      ["paper", "Paper"],
    ],
  ],
];
function field([key, label, choices], selected = prefs[key]) {
  return '<label class="field">' + esc(label) + '<select data-pref="' + key + '">' +
    choices.map(([value, text, unavailable]) =>
      '<option value="' + esc(value) + '"' + (selected === value ? ' selected' : '') +
      (unavailable ? ' disabled' : '') + '>' + esc(text) +
      (unavailable ? ' · unavailable' : '') + '</option>'
    ).join('') + '</select></label>';
}

const reviewModes = { off: "Off", local: "Local GPU", astra: "GPU + GPT-6.3 Astra" };

function reviewSettings(state) {
  const option = (key, text) =>
    '<button type="button" data-action="review-' + key + '" aria-pressed="' + (key === state.mode) +
    '"><span>' + reviewModes[key] + '<small>' + text + '</small></span>' + (key === state.mode ? icon("check") : "") + '</button>';
  const remote = config.learning_available && config.chatgpt_connected && state.budget > 0;
  const active = state.active.map(name => name.replace(/^mono /, "monochrome "));
  const metric = (number, label) => '<div><dt>' + label + '</dt><dd>' + number.toLocaleString() + '</dd></div>';
  const checks = [];
  for (const kind of ["repair", "lettering"]) {
    for (const style of ["mono", "color"]) {
      const test = state.training[kind]?.styles?.[style]?.stock;
      if (!test?.pages) continue;
      const name = (style === "mono" ? "Monochrome " : "Color ") + kind;
      checks.push('<p class="hint">' + name + ' · ' + test.wins + ' better · ' + test.regressions + ' worse</p>');
    }
  }
  modal("Background review",
    '<p>' + (config.learning_available ? "Learn from new imports with Auto and Replace it anyway when the queue is idle." :
          "Background review is paused. This server needs GPU OCR, GPU LaMa and visual scoring.") + '</p>' +
    '<div class="review-options">' + option("off", "Use the built-in evaluator only.") +
    (config.learning_available ? option("local", "Learn from artwork on your server.") : "") +
    (remote ? option("astra", "Also send GPT pages and close-ups to OpenAI. Local imports stay local.") : "") + '</div>' +
    (!remote && config.learning_available ? '<p class="hint">Astra needs a ChatGPT connection and a review budget.</p>' : "") +
    '<details class="review-history"><summary>Review history and controls</summary>' +
    '<dl>' + metric(state.improved, "Updated") + metric(state.pending, "Pending") + metric(state.examples, "Examples") + '</dl>' +
    '<p class="hint">' + (active.length ? 'Learned models for ' + esc(active.join(" and ")) + '.' :
        "Using the built-in evaluator until a model passes validation.") +
    (state.improved ? ' Undo individual edits in Page actions.' : '') + '</p>' +
    (remote ? '<p class="hint">' + state.calls + ' of ' + state.budget + ' Astra calls today. Each page uses up to two.</p>' : '') +
    (state.incomplete ? '<p class="hint">Incomplete Astra reviews · ' + state.incomplete + '. Those pages kept their first translation.</p>' : '') +
    (checks.length ? '<details><summary>Latest validation</summary><p class="hint">Candidate edits compared with the built-in evaluator on titles held out of training.</p>' +
      checks.join("") + '</details>' : '') +
    (state.training.retired?.length ? '<p class="hint">Latest checks disabled ' + esc(state.training.retired.join(" and ")) + '.</p>' : '') +
    (state.skipped || state.failed ? '<p class="hint">' + state.skipped + ' skipped · ' + state.failed + ' failed</p>' : '') +
    (state.rollback ? btn("review-rollback", "Restore previous model") : '') +
    (state.pages || state.active.length ? btn("review-forget", "Clear learning data", "danger") : '') + '</details>');
}

function preferences() {
  const translators = [
    ["local", "Local · " + config.model],
    ["gpt-6.1-terra", "GPT-6.1 Terra"],
    ["gpt-6-luna", "GPT-6 Luna"],
    ["gpt-6.2-sol", "GPT-6.2 Sol"],
  ].filter(([id]) => id === "local" || !config.chatgpt_models || config.chatgpt_models.includes(id));
  const section = (title, content) => '<h2 class="section-title">' + title + '</h2><section class="panel">' + content + '</section>';
  const rowAction = (action, label, symbol, cls = "") => btn(action, label, "row-action " + cls, symbol);
  return (
    header(false, "Settings") +
    '<main class="wrap settings">' +
    section("Translation",
      field(["translator", "Translation model", translators], translationModel()) +
      '<p class="hint">' + esc(privacy()) + "</p>" +
      field([
        "protection",
        "When text is hard to remove",
        [
          ["all", "Replace it anyway"],
          ["protect", "Keep the artwork"],
        ],
      ]) +
      field([
        "paint",
        "Inpainting model",
        [
          ["auto", "Auto · per region"],
          ["classical", "Classical"],
          ["lama", "LaMa", !config.reconstruction_available],
          ["sdxl", "SDXL · GPU", !config.sdxl_available],
        ],
      ]) +
      (prefs.protection === "protect"
        ? '<p class="hint">Keep the artwork uses classical cleanup. Your model choice applies when replacing all text.</p>'
        : "") +
      (config.learning_mode && !offlineMode ? rowAction("review-settings", "Background review · " + reviewModes[config.learning_mode], "regions") : "") +
      (config.chatgpt_connected ? rowAction("disconnect-chatgpt", "Disconnect ChatGPT", "ban", "danger") : "")) +
    section("Reading",
      readingFields.map(setting => field(setting)).join("") +
      field([
        "theme",
        "Appearance",
        [
          ["system", "System"],
          ["light", "Light"],
          ["dark", "Dark"],
        ],
      ])) +
    section("Server",
      '<div class="row"><span>Address<small>' + esc(location.origin) + '</small></span></div>' +
      rowAction("configure-server", "Change server", "server") +
      (offline ? rowAction("work-offline", "Work offline", "download") : "")) +
    section("Account",
      '<div class="row"><span>Signed in as<small>' + esc(config.username) + '</small></span></div>' +
      rowAction("owner-logout", "Sign out", "arrow-r", "danger")) +
    section("Storage",
      '<div class="row"><span>Page images on this server<small>' + (catalog.bytes / 1048576).toFixed(1) + ' MiB</small></span></div>' +
      '<p class="hint">Reading preferences are saved on this device.</p>') +
    '</main>' + navigation("settings")
  );
}
function offlineButtonContent(id) {
  const state = offline.progress(id);
  if (!state) return icon("download") + "Save offline";
  const {running, saved, total} = state;
  if (saved === total) return icon("check") + "Saved offline";
  if (!running) return icon("download") + "Resume · " + saved + "/" + total;
  return '<span class="chapter-download">Downloading · ' + saved + '/' + total +
    '<progress aria-label="Pages saved" value="' + saved + '" max="' + total + '"></progress></span>';
}
function detail(b) {
  const pages = pagesOf(b);
  return (
    header(true, "", offlineMode ? "" : ib("download-book", "Export ZIP", "archive") + ib("book-menu", "Manga actions", "more")) +
    '<main class="wrap detail"><div><div class="about"><img class="cover" ' + imageSource(pages[0], thumbnail(pages[0]), b.id) + ' alt="' +
    esc(b.title) +
    ' cover"><div><h1>' +
    esc(b.title) +
    '</h1><p class="meta">' +
    b.chapters.length +
    (b.chapters.length === 1 ? " chapter · " : " chapters · ") +
    pages.length +
    (pages.length === 1 ? " page" : " pages") +
    '</p></div></div><a class="btn primary wide-action" href="' +
    readURL(b, lastPage(b)) +
    '">' +
    icon("play") +
    (b.position ? "Continue reading" : "Start reading") +
    '</a></div><div><div class="line chapter-head"><h2>Chapters</h2>' +
    btn("add-chapter", "Add chapter", "text", "plus") +
    '</div><div class="chapters">' +
    b.chapters
      .map(
        (c) => {
          if (c.unavailable) return '<article class="chapter-card unavailable" aria-disabled="true"><div class="chapter"><span>' +
            esc(c.title) + '</span><small>Not downloaded</small></div></article>';
          const status = offlineMode ? (c.pages.length < c.downloadTotal ? c.pages.length + " of " + c.downloadTotal + " saved" : "Available offline") : statusText(c.pages);
          return '<article class="chapter-card"><a class="chapter" href="' +
          readURL(b, c.pages.find((p) => p.id === c.position) || c.pages[0]) +
          '"><span>' +
          esc(c.title) +
          "</span><small>" +
          esc(
            [
              c.pages.length + (c.pages.length === 1 ? " page" : " pages"),
              c.position
                ? c.pages.at(-1).id === c.position
                  ? "Read"
                  : "Page " +
                    (c.pages.findIndex((p) => p.id === c.position) + 1)
                : "",
            ]
              .filter(Boolean)
              .join(" · "),
          ) +
          "</small>" + (status ? '<small class="status">' + esc(status) + "</small>" : "") +
          '</a><div class="chapter-tools"><button data-action="chapter-language" data-id="' + c.id +
          '" title="Change chapter language">' + icon("lang") + sourceLanguages[c.source_language || "ja"] +
          (c.source_language === "auto" && c.detected_language ? " (" + sourceLanguages[c.detected_language] + (c.language_uncertain ? ", uncertain" : "") + ")" : "") +
          '</button>' + (offline ? '<button data-action="save-offline" data-id="' + c.id +
            '">' + offlineButtonContent(c.id) + '</button>' : "") +
          '</div><details class="chapter-pages"><summary aria-label="Browse pages in ' + esc(c.title) + '">' +
          icon("chev-d") +
          '</summary><div class="pages" data-chapter="' + c.id + '"></div></details></article>';
        },
      )
      .join("") +
    "</div></div></main>"
  );
}
root.addEventListener("toggle", (event) => {
  if (!event.target.matches("details[open]")) return;
  const list = event.target.querySelector(".pages[data-chapter]");
  if (!list || list.childElementCount) return;
  const { book } = current();
  const chapter = book?.chapters.find(c => c.id === list.dataset.chapter);
  if (chapter) list.innerHTML = chapter.pages.map((p, i) =>
    '<a href="' + readURL(book, p) + '"><img loading="lazy" ' + imageSource(p, thumbnail(p)) +
    ' alt="">Page ' + (i + 1) + '</a>').join("");
}, true);
function pageImage(p, mode) {
  const columns = prefs.layout === "spread" || (view === "compare" && prefs.comparison === "side") ? 2 : 1;
  const width = Math.min(innerWidth / columns, prefs.fit === "width" ? Infinity : innerHeight * p.width / p.height, p.width);
  const reading = mode !== "original" && p.has_text;
  const documentPage = p.reflow && mode !== "original" && view !== "compare";
  const tapToRead = reading && !documentPage && view !== "compare" && (p.reading_width < 0 || width < p.reading_width);
  const translated = mode !== "original" && p.ready;
  return (
    '<div class="imagebox" data-page="' +
    p.id +
    '"' + (documentPage ? ' data-document' : '') + (tapToRead ? ' data-reading-fallback' : '') + '><img class="page-image" ' +
    (!documentPage && p.width && p.height
      ? 'width="' + p.width + '" height="' + p.height + '" '
      : "") +
    imageSource(p, translated ? (view === "compare" ? comparisonImage(p) : best(p)) : url(p, "original")) +
    ' alt="' +
    esc(p.name) +
    " · " +
    (translated ? "translated" : "original") +
    (prefs.layout === "continuous" && view !== "compare" ? '" loading="lazy">' : '">') +
    (mode !== "original" && !p.ready
      ? '<small class="badge">Original</small>'
      : "") +
    "</div>"
  );
}
function pageBanner(p) {
  const pending = ["queued", "running"].includes(p.status),
    error = p.error || (p.status === "skipped" ? "Translation skipped." : null);
  const message = pending
    ? p.status === "queued" ? (error || "Waiting to translate…") : "Translating this page…"
    : /^Worker exited/.test(error) ? "This page couldn’t be translated." : error;
  return view !== "original" &&
    (pending || error) &&
    dismissed !== p.id + ":" + p.status
      ? '<div class="banner" role="status"><span>' +
        esc(message) +
        "</span>" +
        (!pending && p.status !== "waiting" ? btn("retry-page", "Try again") : "") +
        ib("dismiss", "Dismiss", "x") +
        "</div>"
      : "";
}
function reader(b, c, p) {
  const i = c.pages.indexOf(p),
    rtl = prefs.direction === "rtl",
    pair = c.pages.slice(i, i + 2);
  const compare = view === "compare" && p.ready;
  let content = pageImage(p, view);
  if (compare && prefs.comparison === "side")
    content =
      '<div class="sidepair">' +
      pageImage(p, "original") +
      pageImage(p, "translated") +
      "</div>";
  else if (compare)
    content =
      '<div class="wipe"><img class="page-image" src="' +
      comparisonImage(p) +
      '" alt="Translated"><img class="page-image overlay" src="' +
      url(p, "original") +
      '" alt="Original"><input id="wipe" type="range" value="50" aria-label="Original and translated divider"></div>';
  else if (prefs.layout === "spread" && view !== "compare")
    content =
      '<div class="spread">' +
      (rtl ? pair.reverse() : pair).map((x) => pageImage(x, view)).join("") +
      "</div>";
  else if (prefs.layout === "continuous" && view !== "compare")
    content = c.pages.map((x) => pageImage(x, view)).join("");
  return (
    '<main class="reader ' +
    (prefs.background === "paper" ? "paper " : "") +
    (prefs.fit === "width" ? "width" : "") +
    '"><div class="canvas ' +
    (prefs.layout === "continuous" && view !== "compare" ? "continuous" : "") +
    '">' +
    content +
    "</div>" +
    '<div id="page-status">' + pageBanner(p) + "</div>" +
    '<header><a class="btn icon-btn" href="#book/' +
    b.id +
    '" aria-label="Back to manga">' +
    icon("chev-l") +
    '</a><div class="title"><b>' +
    esc(b.title) +
    "</b><small>" +
    esc(c.title) + (offlineMode ? " · Offline" : "") +
    "</small></div>" +
    (compare
      ? ib(
          "toggle-comparison",
          prefs.comparison === "side"
            ? "Switch to swipe comparison"
            : "Switch to side-by-side comparison",
          prefs.comparison === "side" ? "split" : "columns",
        )
      : "") +
    ib("reader-prefs", "Reader settings", "sliders") +
    ib("page-menu", "Page actions", "more") +
    "</header>" +
    '<button class="edge left" data-action="' +
    (rtl ? "next" : "prev") +
    '" aria-label="' +
    (rtl ? "Next" : "Previous") +
    ' page">' +
    icon("chev-l") +
    '</button><button class="edge right" data-action="' +
    (rtl ? "prev" : "next") +
    '" aria-label="' +
    (rtl ? "Previous" : "Next") +
    ' page">' +
    icon("chev-r") +
    "</button>" +
    '<footer><div class="seg">' +
    ["translated", "original", "compare"]
      .map(
        (v) =>
          '<button data-action="' +
          v +
          '" class="' +
          (v === view ? "active" : "") +
          '" aria-pressed="' +
          (v === view) +
          '">' +
          v[0].toUpperCase() +
          v.slice(1) +
          "</button>",
      )
      .join("") +
    '</div><div class="scrub">' +
    ib(
      rtl ? "next-ch" : "prev-ch",
      rtl ? "Next chapter" : "Previous chapter",
      "skip-l",
    ) +
    '<input type="range" id="scrub" dir="' +
    prefs.direction +
    '" min="1" max="' +
    c.pages.length +
    '" value="' +
    (i + 1) +
    '" aria-label="Page"><output>' +
    (i + 1) +
    " / " +
    c.pages.length +
    "</output>" +
    ib(
      rtl ? "prev-ch" : "next-ch",
      rtl ? "Previous chapter" : "Next chapter",
      "skip-r",
    ) +
    "</div></footer></main>"
  );
}
function setWipe(value) {
  const image = $(".overlay");
  if (image) image.parentElement.style.setProperty("--divider", value + "%");
  if (image) image.style.clipPath = "inset(0 " + (100 - value) + "% 0 0)";
}
// Keep at most the next screen in this signed-in tab. Reuse the image element
// on a turn so private pages never need a persistent browser cache.
const preparedPages = new Map();
function keepPrepared(sources) {
  for (const [src, img] of preparedPages) {
    if (!sources.includes(src)) {
      img.removeAttribute("src");
      preparedPages.delete(src);
    }
  }
}
function prepareNext(book, chapter, page, canvas) {
  if (offlineMode || canvas.classList.contains("continuous") || navigator.connection?.saveData) {
    keepPrepared([]);
    return;
  }
  const spread = prefs.layout === "spread" && view !== "compare";
  const step = spread ? 2 : 1;
  const index = chapter.pages.indexOf(page) + step;
  const nextChapter = index < chapter.pages.length ? chapter : book.chapters[book.chapters.indexOf(chapter) + 1];
  const start = nextChapter === chapter ? index : 0;
  const next = nextChapter?.pages.slice(start, start + step) || [];
  const sources = next.flatMap(p => view === "compare" && p.ready ? [comparisonImage(p), url(p, "original")] :
    [view === "original" ? url(p, "original") : best(p)]);
  keepPrepared(sources);
  const visible = [...canvas.querySelectorAll(".page-image")];
  Promise.allSettled(visible.map(img => img.decode())).then(() => {
    if (!canvas.isConnected || canvas !== $(".canvas") || !config) return;
    for (const src of sources) {
      if (preparedPages.has(src)) continue;
      const img = new Image();
      img.fetchPriority = "low";
      img.onerror = () => { if (preparedPages.get(src) === img) preparedPages.delete(src); };
      preparedPages.set(src, img);
      img.src = src;
    }
  });
}
function mountReader(markup) {
  if (!preparedPages.size) {
    root.innerHTML = markup;
    return;
  }
  const template = document.createElement("template");
  template.innerHTML = markup;
  const replacements = [];
  for (const target of template.content.querySelectorAll(".page-image")) {
    const src = target.getAttribute("src");
    const img = preparedPages.get(src);
    if (!img) continue;
    preparedPages.delete(src);
    img.onerror = null;
    img.fetchPriority = "auto";
    for (const attr of target.attributes) {
      if (attr.name !== "src") img.setAttribute(attr.name, attr.value);
    }
    target.removeAttribute("src");
    replacements.push([target, img]);
  }
  root.replaceChildren(template.content);
  for (const [target, img] of replacements) target.replaceWith(img);
}
let lastRender = "",
  lastFocusPage = "";
function render() {
  if (!config) return;
  const { screen, book, chapter, page } = current(),
    reading = screen === "read" && page;
  if (offlineMode && (screen === "read" && !page || screen === "book" && (!book || !lastPage(book)) ||
      !["library", "read", "book", ""].includes(screen))) {
    history.replaceState(null, "", "#library");
    return render();
  }
  const searchFocused = document.activeElement?.id === "search",
    caret = searchFocused ? $("#search").selectionStart : 0;
  const wipeValue = $("#wipe")?.value;
  const oldCanvas = $(".canvas"),
    oldScroll = oldCanvas?.scrollTop,
    same = lastRender === location.hash;
  const expanded = same && screen === "book" ? [...root.querySelectorAll("details[open] .pages")].map(el => el.dataset.chapter) : [];
  const hidden = !oldCanvas || $(".reader").classList.contains("clean");
  clearTimeout(hideTimer);
  if (reading) mountReader(reader(book, chapter, page));
  else {
    keepPrepared([]);
    root.innerHTML = screen === "queue" ? queueView() : screen === "settings"
      ? preferences()
      : screen === "book" && book
        ? detail(book)
        : library();
  }
  document.title =
    (reading
      ? book.title + " · " + chapter.title
      : screen === "settings"
        ? "Settings"
        : screen === "queue" ? "Queue" : book?.title || "Library") + " · Tralens";
  lastRender = location.hash;
  for (const id of expanded) {
    const list = root.querySelector('.pages[data-chapter="' + id + '"]');
    if (list) list.parentElement.open = true;
  }
  if (searchFocused && $("#search")) {
    $("#search").focus();
    $("#search").setSelectionRange(caret, caret);
  }
  if (reading) {
    if (same && wipeValue && $("#wipe")) $("#wipe").value = wipeValue;
    setWipe($("#wipe")?.value || 50);
    if (hidden) $(".reader").classList.add("clean");
    else showChrome();
    const canvas = $(".canvas");
    prepareNext(book, chapter, page, canvas);
    const keepScroll = same && oldCanvas?.className === canvas.className;
    if (keepScroll) canvas.scrollTop = oldScroll;
    if (canvas.classList.contains("continuous")) {
      const target = canvas.querySelector('[data-page="' + page.id + '"]');
      if (!keepScroll) target?.scrollIntoView({ block: "start" });
      let timer;
      canvas.onscroll = () => {
        clearTimeout(timer);
        timer = setTimeout(() => {
          if (!canvas.isConnected) return;
          const middle =
            canvas.getBoundingClientRect().top + canvas.clientHeight * 0.45;
          const el = [...canvas.children].find(
            (x) => x.getBoundingClientRect().bottom > middle,
          );
          if (el && el.dataset.page !== current().page?.id) {
            const { book, chapter } = current();
            const next = chapter.pages.find((x) => x.id === el.dataset.page);
            history.replaceState(null, "", readURL(book, next));
            lastRender = location.hash;
            $("#scrub").value = chapter.pages.indexOf(next) + 1;
            $(".reader output").textContent =
              $("#scrub").value + " / " + chapter.pages.length;
            persistPosition(book, next);
            $("#page-status").innerHTML = pageBanner(next);
            updateEndLink(book, next);
          }
        }, 180);
      };
    }
    updateEndLink(book, page);
    persistPosition(book, page);
  } else lastFocusPage = "";
}
function persistPosition(book, page) {
  if (lastFocusPage === page.id) return;
  lastFocusPage = page.id;
  if (offline) {
    const chapter = book.chapters.find(c => c.pages.some(p => p.id === page.id));
    const entry = {book:book.id, chapter:chapter.id, page:page.id, time:Date.now()};
    const key = positionKey(config.username);
    const positions = JSON.parse(localStorage.getItem(key) || "{}");
    positions[chapter.id] = entry;
    localStorage.setItem(key, JSON.stringify(positions));
    book.position = chapter.position = page.id;
    book.last_read = entry.time / 1000;
    if (!offlineMode) pendingPosition = pendingPosition.then(() => sendPosition(key, entry)).catch(e => toast(e.message));
    return;
  }
  pendingPosition = pendingPosition
    .then(() => api("library/position", { book: book.id, page: page.id }))
    .catch((e) => toast(e.message));
}
function showChrome() {
  const r = $(".reader");
  if (!r) return;
  r.classList.remove("clean");
  clearTimeout(hideTimer);
  hideTimer = setTimeout(() => {
    if (!sheet.open && !r.querySelector(":focus-visible"))
      r.classList.add("clean");
  }, 4300);
}
function updateEndLink(book, page) {
  const forward = $('.edge[data-action="next"], .edge[data-action="chapters"]');
  const atEnd = readableChapters(book).at(-1).pages.at(-1).id === page.id ||
    (prefs.layout === "spread" && view !== "compare" && readableChapters(book).at(-1).pages.at(-2)?.id === page.id);
  forward.dataset.action = atEnd ? "chapters" : "next";
  forward.textContent = atEnd ? "Back to chapters" : "";
  if (atEnd) forward.setAttribute("aria-label", "Back to chapters");
  else {
    forward.setAttribute("aria-label", "Next page");
    forward.innerHTML = icon(prefs.direction === "rtl" ? "chev-l" : "chev-r");
  }
}
function goToPage(book, page) {
  const from = current();
  const previous = $(".canvas");
  history.replaceState(null, "", readURL(book, page));
  if (previous?.classList.contains("continuous") && current().chapter === from.chapter) {
    previous.querySelector('[data-page="' + page.id + '"]').scrollIntoView({block: "start"});
    lastRender = location.hash;
    const index = from.chapter.pages.indexOf(page) + 1;
    $("#scrub").value = index;
    $(".reader output").textContent = index + " / " + from.chapter.pages.length;
    $("#page-status").innerHTML = pageBanner(page);
    updateEndLink(book, page);
    persistPosition(book, page);
    return;
  }
  const top = previous?.scrollTop;
  render();
  const images = [...$(".canvas").querySelectorAll(".page-image")];
  if (!offlineMode && previous && !previous.classList.contains("continuous") && !$(".continuous") &&
      images.some(img => !img.complete)) {
    previous.querySelectorAll("[id]").forEach(el => el.removeAttribute("id"));
    previous.inert = true;
    previous.setAttribute("aria-hidden", "true");
    previous.classList.add("previous-page");
    $(".reader").append(previous);
    previous.scrollTop = top;
    Promise.allSettled(images.map(img => img.decode())).then(() => previous.remove());
  }
}
function turn(delta, chapterOnly = false) {
  const { book, chapter, page } = current();
  if (!page) return;
  const chapters = readableChapters(book);
  if (chapterOnly) {
    const c = chapters[chapters.indexOf(chapter) + delta];
    if (c) return goToPage(book, c.pages[0]);
    return;
  }
  const pages = chapters.flatMap(c => c.pages);
  let offset = delta;
  if (prefs.layout === "spread" && view !== "compare") {
    const index = chapter.pages.indexOf(page);
    if (delta > 0) {
      offset = Math.min(2, chapter.pages.length - index);
    } else if (index > 0) {
      offset = -Math.min(2, index);
    } else {
      const previous = chapters[chapters.indexOf(chapter) - 1];
      offset = previous?.pages.length % 2 === 0 ? -2 : -1;
    }
  }
  const n = pages[pages.indexOf(page) + offset];
  if (n) return goToPage(book, n);

}
function modal(title, html) {
  if (!sheet.open) focusReturn = document.activeElement;
  sheet.innerHTML =
    '<div class="dialog-in"><div class="line"><h2>' +
    esc(title) +
    "</h2>" +
    ib("close", "Close", "x") +
    "</div>" +
    html +
    "</div>";
  if (!sheet.open) sheet.showModal();
}
function releaseDraft() {
  if (draft) {
    draft.files.forEach(f => { if (f.url?.startsWith("blob:")) URL.revokeObjectURL(f.url); });
    nativeUploads?.clearSelection().catch(() => {});
    draft = null;
  }
}
function closeSheet() {
  releaseDraft();
  sheet.close();
}
sheet.addEventListener("close", () => {
  if (sheet.open) return;
  releaseDraft();
  focusReturn?.focus();
  showChrome();
});
const sourceLanguages = {auto: "Auto", ja: "Japanese", zh: "Chinese", ko: "Korean"};
function languageSelect(value, autoLabel = sourceLanguages.auto) {
  return '<label class="field">Source language<select id="source-language">' +
    Object.entries(sourceLanguages).map(([code, name]) =>
      '<option value="' + code + '"' + (code === value ? " selected" : "") + '>' + (code === "auto" ? autoLabel : name) + '</option>'
    ).join("") + '</select></label>';
}
function addBook(id = "", files = []) {
  draft = {
    book: id,
    title: "",
    chapter: id
      ? "Chapter " +
        (catalog.books.find((b) => b.id === id).chapters.length + 1)
      : "Chapter 1",
    files: [],
    sourceLanguage: "auto",
  };
  addFiles(files);
  drawAdd();
  if (!files.length && window.Capacitor?.isNativePlatform?.()) chooseFiles().catch(err => toast(err.message));
}
async function chooseFiles() {
  if (!nativeUploads) return $("#files").click();
  const target = draft;
  const {files} = await nativeUploads.choose();
  if (draft !== target || !files.length) return;
  addFiles(files);
  drawAdd();
}
function addFiles(files) {
  draft.fileError = "";
  for (const file of [...files].sort((a, b) =>
    a.name.localeCompare(b.name, undefined, { numeric: true }),
  )) {
    if (
      !/\.(png|jpe?g|webp|pdf|cbz|zip)$/i.test(file.name) ||
      (!/\.(pdf|cbz|zip)$/i.test(file.name) && file.size > config.max_upload_bytes)
    ) {
      draft.fileError = "Choose PNG, JPEG, WebP, PDF, CBZ or ZIP. Images can be up to 32 MiB each.";
      continue;
    }
    draft.files.push({file, url: file.handle ? window.Capacitor.convertFileSrc(file.uri) : URL.createObjectURL(file)});
  }
  if (!draft.title && draft.files.length)
    draft.title = draft.files[0].file.name
      .replace(/\.[^.]+$/, "")
      .replace(/[_-]+/g, " ");
}
function drawAdd() {
  const selected = draft.files.length;
  const move = (i, delta, label, symbol, cls, disabled) => '<button type="button" class="icon-btn ' + cls + '" aria-label="' + label +
    '" data-item="' + i + '" data-move="' + delta + '"' + (disabled ? " disabled" : "") + '>' + icon(symbol) + '</button>';
  modal(
    draft.book ? "Add chapter" : "Add manga",
    '<form id="import" class="fields"><div class="picker' + (selected ? " compact" : "") + '">' +
      (selected ? "" : '<span class="empty-mark">' + icon("upload") + '</span><b>Import manga pages</b><small>PNG, JPEG, WebP, PDF, CBZ or ZIP · Up to 4 GiB per import</small>') +
      btn("choose", selected ? "Choose more pages" : "Choose pages", selected ? "" : "primary", "plus") +
      '<input id="files" type="file" accept="image/png,image/jpeg,image/webp,application/pdf,application/zip,application/x-zip-compressed,application/vnd.comicbook+zip,application/x-cbz,.cbz,.zip" multiple hidden></div>' +
      (selected
        ? '<div><p class="meta file-count">' + selected + (selected === 1 ? " file" : " files") + ' · Reading order</p><ol class="files">' +
          draft.files.map((f, i) => '<li class="file" draggable="true" data-index="' + i + '"><b>' + (i + 1) + '</b>' +
            (/\.(pdf|cbz|zip)$/i.test(f.file.name) ? '<span class="pdf-thumb">' + esc(f.file.name.split(".").pop().toUpperCase()) + '</span>' : '<img loading="lazy" src="' + esc(f.url) + '" alt="">') +
            '<span>' + esc(f.file.name) + '</span><div class="tools-row">' +
            (selected > 1 ? move(i, -1, "Move earlier", "chev-d", "up", i === 0) + move(i, 1, "Move later", "chev-d", "down", i === selected - 1) : "") +
            move(i, 0, "Remove page", "x", "", false) + '</div></li>').join("") +
          '</ol></div>'
        : "") +
      '<label class="field">Add to<select id="target"><option value="">New manga</option>' +
      catalog.books
        .map(
          (b) =>
            '<option value="' +
            b.id +
            '" ' +
            (draft.book === b.id ? "selected" : "") +
            ">" +
            esc(b.title) +
            "</option>",
        )
        .join("") +
      "</select></label>" +
      (!draft.book
        ? '<label class="field">Title<input id="title" maxlength="200" required value="' +
          esc(draft.title) +
          '"></label>'
        : "") +
      '<label class="field">Chapter<input id="chapter" maxlength="200" required value="' +
      esc(draft.chapter) +
      '"></label>' +
      languageSelect(draft.sourceLanguage) + '<p class="hint">' +
      esc(privacy()) +
      '</p><div class="submit-bar"><div class="error" role="alert" id="import-error">' + esc(draft.fileError) + '</div><button class="primary" ' +
      (!draft.files.length || !config.render_enabled ? "disabled" : "") +
      (translationModel() === "local" ? ">Add &amp; translate</button>" : ">Add &amp; translate with ChatGPT</button>") +
      (!config.render_enabled
        ? '<p class="error">Rendering is unavailable. Start the backend with a font manifest.</p>'
        : "") +
      "</div></form>",
  );
}
function reorder(i, j) {
  if (j < 0 || j >= draft.files.length) return;
  draft.files.splice(j, 0, draft.files.splice(i, 1)[0]);
  drawAdd();
}
async function retry(book, page) {
  if (translationModel() !== "local" &&
      !window.confirm("Translate again with ChatGPT? Tralens will send the selected pages and detected text to OpenAI and process the queue in the background.")) return;
  await api("library/retry", {
    book: book.id,
    page: page?.id,
    options: settings(),
  });
  closeSheet();
  dismissed = "";
  await refresh(true);
  toast("Queued for translation.");
}
async function translationInfo(book) {
  modal("Translation info", '<div class="translation-info" aria-live="polite">Loading…</div>');
  const panel = sheet.querySelector(".translation-info");
  try {
    const chapters = await api("library/books/" + book.id + "/translation-info");
    if (!panel.isConnected || !sheet.open) return;
    panel.innerHTML = chapters.map(chapter => '<section><h3>' + esc(chapter.title) + '</h3>' +
      chapter.groups.map(({first, last, ready, settings}) => {
        const pages = first === last ? "Page " + first : "Pages " + first + "–" + last;
        if (!settings) return '<p><b>' + pages + '</b> · ' +
          (ready ? 'Settings unavailable for this translation.' : 'No translated image yet.') + '</p>';
        const model = settings.translation_model;
        const rows = [
          ["Translator", model === "local" ? "Local" + (settings.local_model ? " · " + settings.local_model : "") : model],
          ["Source language", sourceLanguages[settings.source_language]],
          ["Text removal", {preserve: "Keep the artwork", aggressive: "Replace it anyway", legacy: "Legacy"}[settings.removal_policy]],
          ["Inpainting", {auto: "Auto · per region", classical: "Classical", lama: "LaMa", sdxl: "SDXL"}[settings.reconstruction_policy]],
        ];
        return '<p><b>' + pages + '</b></p><dl>' + rows.map(([label, value]) =>
          '<dt>' + esc(label) + '</dt><dd>' + esc(value || "Not recorded") + '</dd>').join("") + '</dl>';
      }).join("") + '</section>').join("") || 'No pages yet.';
  } catch (err) {
    panel.textContent = err.message;
  }
}

// Android draws the status and navigation bars outside the page, so tell it which colors sit beside them.
let immersive = false, appliedBars = "", barsFrame = 0;
const fullscreenLabel = () => !nativeConnection ? "Toggle full screen" : immersive ? "Exit full screen" : "Full screen";
function mix(color, over, amount) {
  const channel = (hex, i) => parseInt(hex.slice(1 + i * 2, 3 + i * 2), 16);
  return "#" + [0, 1, 2].map(i => Math.round(channel(color, i) * (1 - amount) + channel(over, i) * amount)
    .toString(16).padStart(2, "0")).join("");
}
function syncBars() {
  if (!nativeConnection) return;
  const style = getComputedStyle(document.documentElement);
  const color = name => {
    const value = style.getPropertyValue(name).trim();
    return value.length === 4 ? "#" + [...value.slice(1)].map(c => c + c).join("") : value;
  };
  const downloads = offline?.isOpen();
  const reading = !downloads && Boolean(root.querySelector(".reader"));
  if (!root.querySelector(".reader")) immersive = false;
  let top = reading ? "#0d100f" : color("--bg");
  // In landscape the navigation is a side rail, so nothing sits above the bottom system bar.
  const rail = matchMedia("(max-height: 500px) and (min-width: 600px)").matches;
  let bottom = reading ? "#0d100f" : !rail && (downloads || root.querySelector(".nav")) ? color("--nav") : top;
  if (sheet.open) {
    top = mix(top, "#04100d", 0.6);
    bottom = color("--panel");
  }
  const next = JSON.stringify({top, bottom, immersive: immersive && reading});
  if (next === appliedBars) return;
  appliedBars = next;
  Promise.resolve(nativeConnection.appearance(JSON.parse(next))).catch(() => {});
}
function scheduleBars() {
  cancelAnimationFrame(barsFrame);
  barsFrame = requestAnimationFrame(syncBars);
}
function menu(kind) {
  const { book, page } = current();
  if (kind === "reader-prefs")
    return modal(
      "Reader settings",
      '<div class="fields">' +
        readingFields.map(setting => field(setting)).join("") +
        field([
          "comparison",
          "Compare pages",
          [
            ["swipe", "Swipe divider"],
            ["side", "Side by side"],
          ],
        ]) +
        "</div>",
    );
  if (kind === "book-menu")
    return modal(
      book.title,
      '<div class="menu-list">' +
        btn("rename", "Rename manga", "", "draw") +
        btn("book-language", "Manga language", "", "lang") +
        btn("translation-info", "Translation info", "", "info") +
        btn("add-chapter", "Add chapter", "", "plus") +
        btn("retry-book", "Translate again", "", "retry") +
        btn("delete", "Delete from library", "danger", "trash") +
        "</div>",
    );
  if (kind === "download-book") {
    const pages = pagesOf(book);
    const ready = pages.filter(p => p.ready).length;
    return modal(
      "Download manga",
      '<div class="menu-list">' +
        ["translated", "original", "both"].filter(v => v !== "translated" || ready)
          .map(
            (v) =>
              '<a class="btn" href="/api/library/books/' +
              book.id +
              "/" +
              v +
              '.zip" download="' + esc(book.title + "-" + v + ".zip") + '">' +
              icon("archive") + esc(
                {
                  translated: "Translated pages (" + ready + " of " + pages.length + ")",
                  original: "Original pages",
                  both: "All originals + " + ready + " translated",
                }[v],
              ) +
              " · ZIP</a>",
          )
          .join("") +
        "</div>",
    );
  }
  if (kind === "rename")
    return modal(
      "Rename manga",
      '<form id="rename" class="fields"><label class="field">Title<input id="new-title" required maxlength="200" value="' +
        esc(book.title) +
        '"></label><button class="primary">Save title</button></form>',
    );
  if (kind === "delete")
    return modal(
      "Delete " + book.title + "?",
      '<p>This removes its chapters, page images and reading position from your library.</p><div class="actions">' +
        btn("close", "Cancel", "text") +
        btn("delete-confirm", "Delete manga", "danger") +
        "</div>",
    );
  if (kind === "page-menu" && offlineMode) return modal("Page actions",
    '<div class="menu-list">' + btn("chapters", "Back to chapters", "", "book") + btn("fullscreen", fullscreenLabel(), "", "expand") + '</div>');
  if (kind === "page-menu") {
    const {chapter} = current();
    const index = chapter.pages.indexOf(page);
    const shown = prefs.layout === "spread" && view !== "compare" ? chapter.pages.slice(index, index + 2) : [page];
    const transcripts = shown.filter(p => p.has_text).map(p =>
      '<button type="button" data-action="transcript" data-id="' + esc(p.id) + '">' + icon("text") + 'Read English' +
      (shown.length > 1 ? ' · Page ' + (chapter.pages.indexOf(p) + 1) : '') + '</button>').join("");
    return modal(
      "Page actions",
      '<div class="menu-list"><a class="btn" href="' +
        url(page, "original") +
        '" download="' +
        esc(page.name) +
        '">' + icon("image") + 'Download original</a>' +
        (page.ready
          ? '<a class="btn" href="' +
            best(page) +
            '" download="translated.png">' + icon("download") + 'Download translation</a>'
          : "") +
        transcripts +
        (page.reviewed && !offlineMode ? btn("review-undo", "Undo background review", "", "retry") : "") +
        (["queued", "running", "waiting"].includes(page.status) ? btn("skip-page", "Skip translation", "", "ban") : btn("retry-page", "Translate again", "", "retry")) +
        btn("fullscreen", fullscreenLabel(), "", "expand") +
        "</div>",
    );
  }
}
async function openReading(pageId, point) {
  const page = pagesOf(current().book).find(p => p.id === pageId);
  if (!page) return;
  const locationAtTap = location.hash;
  const lines = await api("library/pages/" + page.id + "/transcript");
  if (location.hash !== locationAtTap) return;
  const index = point ? lines.findIndex(({box: [left, top, right, bottom]}) =>
    point.x >= left && point.x <= right && point.y >= top && point.y <= bottom) : -1;
  if (point && index < 0) {
    return;
  }
  modal("Page text", '<ol class="reading-text">' + lines.map(({box, text}) => {
    const [x, y, right, bottom] = box;
    const width = right - x + 8, height = bottom - y + 8;
    const region = [x - 4, y - 4, width, height].join(" ");
    return '<li><svg aria-hidden="true" viewBox="' + esc(region) +
      '" style="aspect-ratio:' + width + '/' + height + '"><image href="' + url(page, "original") +
      '" width="' + page.width + '" height="' + page.height + '"/></svg><p>' + esc(text) + '</p></li>';
  }).join("") + '</ol>');
  if (index >= 0) sheet.querySelectorAll(".reading-text li")[index].scrollIntoView({block:"center"});
}
async function act(action, pageId) {
  if (action === "review-settings") return reviewSettings(await api("learning"));
  if (action.startsWith("review-")) {
    const choice = action.slice(7);
    if (choice === "astra" && config.learning_mode !== choice &&
        !window.confirm("Allow GPT-6.3 Astra to review new GPT imports? OpenAI will receive page previews and comparison crops. Each review uses up to two ChatGPT calls.")) return;
    if (choice === "forget" && !window.confirm("Turn off background review and erase the learned models and examples? Existing page edits will remain reversible.")) return;
    if (choice === "undo" && !window.confirm("Restore this page to the translation before background review?")) return;
    const result = await api("learning", {action: choice, page: choice === "undo" ? current().page.id : undefined});
    config.learning_mode = result.mode;
    closeSheet();
    if (choice === "undo") await refresh(true);
    else render();
    toast(choice === "undo" ? "Previous page restored." : choice === "rollback" ? "Previous model restored." :
      "Background review · " + reviewModes[result.mode]);
    return;
  }
  if (action === "reconnect") return offlineMode ? reconnect() : init();
  if (action === "work-offline") {
    await enterOffline();
    if (offlineMode) sessionStorage.setItem("tralens-work-offline", offlineUser);
    return;
  }
  if (action === "book-language" || action === "chapter-language") {
    const {book} = current();
    const chapter = action === "chapter-language" ? book.chapters.find(c => c.id === pageId) : null;
    const detected = sourceLanguages[book.detected_language];
    const autoLabel = !chapter && detected
      ? "Auto · " + detected + (book.language_uncertain ? " (uncertain)" : "") : undefined;
    modal(chapter ? chapter.title : "Manga language", '<form id="language-form" class="fields"' +
      (chapter ? ' data-chapter="' + chapter.id + '"' : "") + '>' +
      languageSelect((chapter || book).source_language, autoLabel) +
      (chapter ? '<p>Re-translate this chapter using its saved translation settings.</p>' :
        '<p>Applies to new chapters and re-translates chapters using the manga language.</p>') +
      '<button class="primary">Apply and translate</button></form>');
    return;
  }
  if (action === "filter-offline") {
    prefs.offlineOnly = !prefs.offlineOnly;
    save();
    render();
    root.querySelector(".offline-filter")?.focus({preventScroll: true});
    return;
  }
  if (action === "offline-library") return offline?.list();
  if (action === "save-offline") {
    const {book} = current();
    const chapter = book?.chapters.find(c => c.id === pageId);
    if (offline && chapter) return offline.save({id: chapter.id, bookId:book.id, book: book.title, title: chapter.title, originals: chapter.pages.filter(p => !p.ready).length, urls: chapter.pages.map(best)});
    return;
  }
  if (action === "transcript") return openReading(pageId);
  if (action === "skip-page") {
    const {book, page} = current();
    await api("library/skip", {book: book.id, page: page.id});
    closeSheet();
    return refresh(true);
  }
  if (action === "owner-logout") {
    const reply = await fetch("/api/auth/logout", {method: "POST"});
    if (reply.ok || reply.status === 401) accountChanged();
    else toast("Could not sign out.");
    return;
  }
  if (action === "configure-server") return showServerForm();
  const { book, page } = current();
  if (action === "translation-info") return translationInfo(book);
  if (
    [
      "book-menu",
      "reader-prefs",
      "page-menu",
      "delete",
      "rename",
      "download-book",
    ].includes(action)
  )
    return menu(action);
  if (["translated", "original", "compare"].includes(action)) {
    view = action;
    return render();
  }
  if (action === "toggle-comparison") {
    prefs.comparison = prefs.comparison === "side" ? "swipe" : "side";
    save();
    render();
    return;
  }
  if (action === "dismiss") {
    dismissed = page.id + ":" + page.status;
    return render();
  }
  if (action === "close") return closeSheet();
  if (action === "theme") {
    prefs.theme =
      document.documentElement.dataset.theme === "dark" ||
      (prefs.theme === "system" &&
        matchMedia("(prefers-color-scheme: dark)").matches)
        ? "light"
        : "dark";
    save();
    return;
  }
  if (action === "add" || action === "add-chapter")
    return addBook(action === "add-chapter" ? book.id : "");
  if (action === "chapters") return location.replace("#book/" + book.id);
  if (action === "choose") return chooseFiles();
  if (action === "retry-upload" || action === "dismiss-upload") {
    if (!nativeUploads) {
      const index = failedUploads.findIndex(j => j.id === pageId);
      if (index < 0) return;
      const [item] = failedUploads.splice(index, 1);
      if (action === "retry-upload") {
        item.state = "queued";
        item.message = "Queued for retry";
        item.retry = true;
        if (pendingImport) webUploads.push(item);
        else runImport(pendingImport = item, true);
      }
      return render();
    }
    if (action === "dismiss-upload" && !window.confirm("Remove this upload from the queue?")) return;
    await nativeUploads.change({id: pageId, user: config.username, retry: action === "retry-upload"});
    return refresh(true);
  }
  if (action === "next" || action === "prev")
    return turn(action === "next" ? 1 : -1);
  if (action === "next-ch" || action === "prev-ch")
    return turn(action === "next-ch" ? 1 : -1, true);
  if (action === "disconnect-chatgpt") {
    if (!window.confirm("Disconnect the ChatGPT account from this server? Queued ChatGPT translations may fail and can be retried with Local.")) return;
    await api("chatgpt/disconnect", {});
    if (config.learning_mode === "astra") config.learning_mode = config.learning_available ? "local" : "off";
    config.chatgpt_connected = false;
    config.chatgpt_models = null;
    prefs.translator = null;
    save();
    render();
    toast("ChatGPT disconnected.");
    return;
  }
  if (action === "retry-page" || action === "retry-book")
    return retry(book, action === "retry-page" ? page : null);
  if (action === "delete-confirm") {
    await api("library/delete", { book: book.id });
    closeSheet();
    location.hash = "library";
    await refresh(true);
  }
  if (action === "fullscreen") {
    closeSheet();
    if (nativeConnection) {
      immersive = !immersive;
      return syncBars();
    }
    if (document.fullscreenElement) await document.exitFullscreen();
    else await document.documentElement.requestFullscreen();
  }
}
document.addEventListener("click", (e) => {
  const download = e.target.closest("a[download]");
  if (download && window.Capacitor?.isPluginAvailable?.("ReaderConnection")) {
    e.preventDefault();
    const path = new URL(download.href).pathname;
    api("library/download-ticket", {path})
      .then(({ticket}) => window.Capacitor.Plugins.ReaderConnection.download({
        path, ticket, filename: download.download
      }))
      .then(() => toast("Download started."))
      .catch(error => toast(error.message));
    return;
  }
  const a = e.target.closest("[data-action]");
  if (a) {
    if (a.matches(".edge")) a.closest(".reader").classList.add("clean");
    act(a.dataset.action, a.dataset.id).catch((err) => toast(err.message));
    return;
  }
  const m = e.target.closest("[data-item]");
  if (m) {
    const i = Number(m.dataset.item),
      delta = Number(m.dataset.move);
    if (delta) reorder(i, i + delta);
    else {
      URL.revokeObjectURL(draft.files.splice(i, 1)[0].url);
      drawAdd();
    }
    return;
  }
  const canvas = e.target.closest(".canvas");
  if (!canvas || e.target.closest("input")) return;
  const reader = canvas.closest(".reader");
  const bounds = reader.getBoundingClientRect();
  const y = (e.clientY - bounds.top) / bounds.height;
  if (y < 0.2 || y > 0.8) {
    if (reader.classList.contains("clean")) showChrome();
    else reader.classList.add("clean");
    return;
  }
  const x = (e.clientX - bounds.left) / bounds.width;
  const original = e.target.closest("[data-reading-fallback] .page-image");
  if (original && x > 0.25 && x < 0.75) {
    const image = original.getBoundingClientRect();
    openReading(original.parentElement.dataset.page, {
      x: (e.clientX - image.left) * original.naturalWidth / image.width,
      y: (e.clientY - image.top) * original.naturalHeight / image.height,
    }).catch(err => toast(err.message));
    return;
  }
  if (isZoomed()) return;
  reader.classList.add("clean");
  turn((x < 0.5) === (prefs.direction === "rtl") ? 1 : -1);
});
document.addEventListener("input", (e) => {
  if (e.target.id === "search") {
    query = e.target.value;
    $("#shelf").innerHTML = shelf();
  }
  if (e.target.id === "wipe") setWipe(e.target.value);
  if (draft && e.target.id === "source-language") draft.sourceLanguage = e.target.value;
  if (draft && ["title", "chapter"].includes(e.target.id)) draft[e.target.id] = e.target.value;
});
function showChatGPTConsent(model) {
  const phonePlugin = window.Capacitor?.isPluginAvailable?.("PhoneSignIn");
  const androidBrowser = (/Android/i.test(navigator.userAgent) || navigator.userAgentData?.platform === "Android") && !phonePlugin;
  if (androidBrowser) {
    modal("Connect on your phone",
      '<p>Open Tralens and choose a GPT model in Settings → Translation to sign in.</p>' +
      '<a id="open-tralens" class="btn primary" href="intent://signin/return#Intent;scheme=tralens-reader;package=app.tralens.reader;end">Open Tralens</a>' +
      '<div role="status" id="chatgpt-connect"></div>');
    const panel = $("#chatgpt-connect");
    const onReturn = async () => {
      if (document.hidden || !sheet.open || !panel.isConnected) return;
      try {
        const result = await api("chatgpt/models");
        if (sheet.open && panel.isConnected && result.state === "connected") useChatGPTModel(model, result);
      } catch (err) {
        if (panel.isConnected) panel.textContent = err.message;
      }
    };
    $("#open-tralens").onclick = () => document.addEventListener("visibilitychange", onReturn);
    sheet.addEventListener("close", () => document.removeEventListener("visibilitychange", onReturn), {once: true});
    return;
  }
  modal("Connect to ChatGPT",
    '<div id="chatgpt-consent"><p>GPT translations send selected pages and text to OpenAI using your ChatGPT plan.</p>' +
    '<details><summary>Privacy details</summary><p>Your server stores your account ID, email and sign-in tokens. Translations can finish in the background. Disconnect anytime in Settings.</p>' +
    '<a href="/privacy" target="_blank" rel="noopener">Tralens privacy notice</a> · <a href="https://openai.com/policies/privacy-policy/" target="_blank" rel="noopener">OpenAI Privacy Policy</a></details>' +
    '<button id="consent-chatgpt" class="primary" type="button">Continue with ChatGPT</button></div>' +
    '<div id="chatgpt-connect" role="status"></div>');
  $("#consent-chatgpt").onclick = () => {
    $("#chatgpt-consent").remove();
    selectChatGPT(model, $("#chatgpt-connect"));
  };
}

function useChatGPTModel(model, result) {
  config.chatgpt_connected = true;
  config.chatgpt_models = result.models;
  if (!result.models.includes(model)) throw Error("Your ChatGPT account does not offer this model.");
  prefs.translator = model;
  save();
  closeSheet();
  render();
}

async function selectChatGPT(model, panel) {
  panel.textContent = "Checking your connection…";
  const active = () => sheet.open && panel.isConnected && config;
  try {
    let result;
    if (window.Capacitor?.isPluginAvailable?.("PhoneSignIn")) {
      const phone = window.Capacitor.Plugins.PhoneSignIn;
      const {port} = await phone.prepare();
      const cancel = () => phone.cancel({port}).catch(() => {});
      sheet.addEventListener("close", cancel, {once: true});
      try {
        if (!active()) return;
        result = await api("chatgpt/phone/start", {port});
        if (!active()) return;
        if (result.state === "authorize") {
          panel.textContent = "Finish signing in, then tap Open Tralens.";
          const fields = await phone.authorize({url: result.url});
          if (!active()) return;
          result = await api("chatgpt/phone/finish", fields);
        }
      } finally {
        sheet.removeEventListener("close", cancel);
        cancel();
      }
    } else {
      result = await api("chatgpt/connect", {});
    }
    let displayedURL;
    while (active() && result.state === "pending") {
      if (result.url && displayedURL !== result.url) {
        const url = new URL(result.url);
        if (url.protocol !== "http:" || url.hostname !== "127.0.0.1") throw Error("Invalid sign-in address.");
        displayedURL = result.url;
        const remote = config.owner_mode && !["localhost", "127.0.0.1"].includes(location.hostname);
        panel.innerHTML = remote
          ? '<p>Finish signing in on your server.</p>' +
            '<details><summary>Use an SSH tunnel</summary><p>Forward port ' + esc(url.port) +
            ' from your computer to the same loopback port on the server over SSH, then open this link on your computer.</p>' +
            '<a href="' + esc(url.href) + '" target="_blank" rel="noopener noreferrer">Continue with ChatGPT</a></details>'
          : '<a class="btn primary" href="' + esc(url.href) + '" target="_blank" rel="noopener noreferrer">Continue with ChatGPT</a>';
      }
      await new Promise(resolve => setTimeout(resolve, 800));
      if (!active()) return;
      result = await api("chatgpt/status");
      if (result.state === "connected") result = await api("chatgpt/connect", {});
    }
    if (!active()) return;
    if (result.state !== "connected") throw Error(result.error || "Sign-in did not finish.");
    useChatGPTModel(model, result);
  } catch (err) {
    if (active()) panel.textContent = err.message;
  }
}
document.addEventListener("change", async (e) => {
  const el = e.target;
  if (el.dataset.pref) {
    if (el.dataset.pref === "translator" && el.value !== "local" && config.frontier_provider === "chatgpt" &&
        !(config.chatgpt_connected && config.chatgpt_models?.includes(el.value))) {
      const requested = el.value;
      el.value = translationModel();
      if (config.chatgpt_connected) {
        let result;
        try { result = await api("chatgpt/models"); } catch (err) { toast(err.message); return; }
        if (result.state === "connected") {
          config.chatgpt_models = result.models;
          if (result.models.includes(requested)) prefs.translator = requested;
          else toast("This model is unavailable for your account.");
          save();
          render();
        } else showChatGPTConsent(requested);
      } else showChatGPTConsent(requested);
      return;
    }
    const restoreFocus = el === document.activeElement;
    prefs[el.dataset.pref] = el.value;
    save();
    render();
    if (restoreFocus && !el.isConnected)
      root.querySelector('select[data-pref="' + el.dataset.pref + '"], input[data-pref="' + el.dataset.pref + '"]:checked')?.focus({preventScroll:true});
  }
  if (el.id === "scrub") {
    const { book, chapter } = current();
    await goToPage(book, chapter.pages[Number(el.value) - 1]);
  }
  if (el.id === "files") {
    addFiles(el.files);
    drawAdd();
  }
  if (el.id === "target") {
    draft.book = el.value;
    draft.chapter =
      "Chapter " +
      ((catalog.books.find((b) => b.id === el.value)?.chapters.length || 0) +
        1);
    drawAdd();
  }
});
function importStatus(message, percent = null, failed = false) {
  pendingImport.message = message;
  if (route()[0] === "queue") render();
  $("#import-status").hidden = false;
  $("#import-name").textContent = pendingImport.name;
  $("#import-message").textContent = message;
  const progress = $("#import-progress");
  progress.hidden = failed;
  if (percent === null) progress.removeAttribute("value");
  else progress.value = percent;
  $("#import-stop").hidden = failed || !pendingImport.request;
  $("#import-retry").hidden = $("#import-dismiss").hidden = !failed;
}

function clearImport(advance = false) {
  pendingImport?.request?.abort();
  pendingImport = null;
  $("#import-status").hidden = true;
  if (advance && webUploads.length) {
    pendingImport = webUploads.shift();
    runImport(pendingImport, pendingImport.retry);
  }
  if (route()[0] === "queue") render();
}

function sendImport(url, opts) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    const item = pendingImport;
    item.request = xhr;
    $("#import-stop").hidden = false;
    $("#import-stop").textContent = "Stop upload";
    xhr.open("POST", url);
    xhr.setRequestHeader("X-Tralens-Token", opts.headers["X-Tralens-Token"]);
    let timer;
    function watch(ms) {
      clearTimeout(timer);
      timer = setTimeout(() => xhr.abort(), ms);
    }
    xhr.upload.onprogress = event => {
      watch(90000);
      if (event.lengthComputable) {
        const percent = Math.round(100 * event.loaded / event.total);
        importStatus("Uploading · " + percent + "%", percent);
      }
    };
    xhr.upload.onload = () => {
      $("#import-stop").textContent = "Stop waiting";
      watch(6 * 60000);
      importStatus("Upload sent. Preparing pages on your server…");
    };
    xhr.onload = () => resolve(new Response(xhr.responseText || null, {status: xhr.status}));
    xhr.onerror = () => reject(Error("Connection lost. Reconnect and retry."));
    xhr.onabort = () => reject(Error(item.stopped ? "Stopped waiting. Retry checks whether your chapter was saved." :
      "Your server stopped responding. Check your connection and retry."));
    xhr.onloadend = () => clearTimeout(timer);
    watch(90000);
    xhr.send(opts.body);
  });
}

async function runImport(item, retry = false) {
  item.request = null;
  item.stopped = false;
  importStatus(retry ? "Checking your library…" : "Uploading…");
  const receipt = () => api("library/imports/" + item.id);
  let added;
  try {
    if (retry) added = await receipt();
    if (pendingImport !== item) return;
    if (!added) {
      importStatus("Uploading…");
      added = await api("library/add", item.form, true, sendImport);
    }
  } catch (err) {
    if (pendingImport !== item) return;
    // A disconnect after the upload can hide a successful commit.
    item.request = null;
    importStatus("Checking whether your chapter was saved…");
    try { added = await receipt(); } catch { /* Keep the files available for retry. */ }
    if (pendingImport !== item) return;
    if (!added) {
      const network = err instanceof TypeError || err.name === "TimeoutError";
      importStatus(network ? "Couldn’t reach your server. Reconnect and retry." : err.message, null, true);
      if (webUploads.length) {
        item.state = "failed";
        failedUploads.push(item);
        clearImport(true);
        toast("An upload needs attention in Queue.");
      }
      return;
    }
  }
  if (pendingImport !== item) return;
  clearImport(true);
  toast("Added to your library.");
  try {
    await refresh();
  } catch {
    if (config) toast("Added to your library. Reconnect to see your pages.");
    schedulePoll();
    return;
  }
}
$("#import-stop").onclick = () => {
  if (!pendingImport || !window.confirm("Stop this upload?")) return;
  pendingImport.stopped = true;
  pendingImport.request?.abort();
};
$("#import-retry").onclick = () => runImport(pendingImport, true);
$("#import-dismiss").onclick = () => clearImport(true);

document.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (e.target.id === "account-form") return;
  if (e.target.id === "import") {
    const button = e.target.querySelector("button.primary");
    if (button.disabled) return;
    button.disabled = true;
    const id = Array.from(crypto.getRandomValues(new Uint8Array(16)), b => b.toString(16).padStart(2, "0")).join("");
    const metadata = {import_id: id, book: draft.book, title: draft.title, chapter: draft.chapter,
      source_language: draft.sourceLanguage, options: settings()};
    if (nativeUploads) {
      try {
        await nativeUploads.enqueue({metadata, user: config.username, origin: location.origin,
          handles: draft.files.map(f => f.file.handle)});
      } catch (err) {
        button.disabled = false;
        if ($("#import-error")) $("#import-error").textContent = err.message;
        return;
      }
      closeSheet();
      toast("Upload queued.");
      try { await refresh(); } catch (err) { toast(err.message); }
      return;
    }
    const form = new FormData();
    form.append("metadata", JSON.stringify(metadata));
    draft.files.forEach(f => form.append("page", f.file));
    const item = {id, form, name: catalog.books.find(b => b.id === draft.book)?.title || draft.title,
      chapter: draft.chapter};
    closeSheet();
    if (!pendingImport) return runImport(pendingImport = item);
    webUploads.push(item);
    if (!pendingImport.request && !$("#import-retry").hidden) {
      pendingImport.state = "failed";
      failedUploads.push(pendingImport);
      clearImport(true);
    }
    if (route()[0] === "queue") render();
    return toast("Upload queued.");
  }
  const button = e.target.querySelector('button:not([type="button"])');
  if (button) button.disabled = true;
  try {
    if (e.target.id === "language-form") {
      const chapter = e.target.dataset.chapter;
      await api(chapter ? "library/chapter-language" : "library/book-language", {book: current().book.id, chapter,
        source_language: $("#source-language").value});
      closeSheet();
      await refresh(true);
    }
    if (e.target.id === "rename") {
      await api("library/rename", {
        book: current().book.id,
        title: $("#new-title").value,
      });
      closeSheet();
      await refresh(true);
    }
  } catch (err) {
    toast(err.message);
  } finally {
    if (button) button.disabled = false;
  }
});
let dragged = -1;
document.addEventListener("dragstart", (e) => {
  dragged = Number(e.target.closest("[data-index]")?.dataset.index ?? -1);
});
document.addEventListener("dragover", (e) => {
  if (draft || e.dataTransfer.types.includes("Files")) e.preventDefault();
});
document.addEventListener("drop", (e) => {
  e.preventDefault();
  if (!config || offlineMode) return;
  if (e.dataTransfer.files.length) {
    if (nativeUploads) { toast("Use Choose pages for background uploads."); return; }
    if (!draft) addBook("", e.dataTransfer.files);
    else {
      addFiles(e.dataTransfer.files);
      drawAdd();
    }
  } else if (draft && dragged >= 0) {
    const slot = e.target.closest("[data-index]");
    if (slot) reorder(dragged, Number(slot.dataset.index));
  }
  dragged = -1;
});
document.addEventListener("keydown", (e) => {
  if (
    sheet.open || offline?.isOpen() ||
    !current().page ||
    e.target.matches("input,select,textarea")
  )
    return;
  if (["ArrowLeft", "ArrowRight"].includes(e.key)) {
    e.preventDefault();
    turn((e.key === "ArrowLeft") === (prefs.direction === "rtl") ? 1 : -1);
  }
  if (e.key === "Escape") location.hash = "book/" + current().book.id;
});
function isZoomed() {
  return (window.visualViewport?.scale ?? 1) > 1;
}
window.visualViewport?.addEventListener("resize", () => {
  document.documentElement.classList.toggle("zoomed", isZoomed());
});
let touch;
document.addEventListener(
  "touchstart",
  (e) => {
    touch =
      e.touches.length === 1 && !isZoomed() && e.target.closest(".canvas") && !e.target.closest("input,.wipe")
        ? e.touches[0]
        : null;
  },
  { passive: true },
);
document.addEventListener(
  "touchend",
  (e) => {
    if (!touch || isZoomed()) { touch = null; return; }
    const dx = e.changedTouches[0].clientX - touch.clientX,
      dy = e.changedTouches[0].clientY - touch.clientY;
    touch = null;
    if (Math.abs(dx) > 65 && Math.abs(dx) > Math.abs(dy) * 1.6) {
      if (e.cancelable) e.preventDefault();
      $(".reader")?.classList.add("clean");
      turn(dx > 0 === (prefs.direction === "rtl") ? 1 : -1);
    }
  },
  { passive: false },
);
document.addEventListener("touchcancel", () => { touch = null; });
addEventListener("resize", () => { if (config && route()[0] === "read" && !sheet.open) render(); });
addEventListener("tralens-back", event => {
  if (offline?.back()) { event.preventDefault(); return; }
  if (sheet.open) closeSheet();
  else if ($("#keep-server")) $("#keep-server").click();
  else if ($('#account-form input[autocomplete="new-password"]') && $(".account-switch:not([hidden])")) $(".account-switch").click();
  else if (current().page) location.replace("#book/" + current().book.id);
  else if (config && ["book", "settings", "queue"].includes(route()[0])) location.replace("#library");
  else return;
  event.preventDefault();
});
addEventListener("hashchange", () => {
  if (!config) return;
  if (sheet.open) closeSheet();
  render();
  if (route()[0] === "queue") poll();
  if (!offlineMode && route()[0] === "downloads") offline?.list().catch(err => toast(err.message));
  window.scrollTo(0, 0);
});
function accountChanged() {
  bindDownloads(null);
  try { localStorage.setItem("tralens-account-change", crypto.randomUUID()); } catch {}
  location.reload();
}
addEventListener("storage", event => {
  if (event.key === "tralens-account-change") location.reload();
});
addEventListener("pageshow", event => {
  if (event.persisted) location.reload();
});
function serverOrigin(value) {
  const raw = value.trim();
  const scheme = /^(localhost|127\.0\.0\.1|\[::1\])(:|\/|$)/i.test(raw) ? "http://" : "https://";
  const url = new URL(raw.includes("://") ? raw : scheme + raw);
  const loopback = ["localhost", "127.0.0.1", "[::1]"].includes(url.hostname);
  if ((url.protocol !== "https:" && !(loopback && url.protocol === "http:")) ||
      url.username || url.password || url.pathname !== "/" || url.search || url.hash)
    throw Error("Enter an HTTPS server address, or use HTTP on localhost.");
  return url.origin;
}
const nativeConnection = window.Capacitor?.isPluginAvailable?.("ReaderConnection")
  ? window.Capacitor.Plugins.ReaderConnection : null;
const nativeUploads = window.Capacitor?.isPluginAvailable?.("ReaderUploads") ? window.Capacitor.Plugins.ReaderUploads : null;
const offlineModule = nativeConnection ? await import("./offline.js") : null;
const offlineKey = "tralens-offline-account";
let offline, offlineUser, shelfFrame;
function bindDownloads(user) {
  if (!offlineModule) return;
  if (user) localStorage.setItem(offlineKey, user);
  else { localStorage.removeItem(offlineKey); sessionStorage.removeItem("tralens-work-offline"); }
  if (offlineUser === user) return;
  if (offlineMode) {
    stopImages?.();
    offlineMode = false;
    document.body.classList.remove("offline-mode");
  }
  offline?.dispose();
  offlineUser = user;
  offline = user ? offlineModule.downloads(user, {
    escape: esc, notify: toast,
    icon, navigation: () => navigation("downloads"),
    openSaved: id => enterOffline(id),
    progressChanged(id, availabilityChanged) {
      if (availabilityChanged && prefs.offlineOnly && $("#shelf") && !shelfFrame) {
        shelfFrame = requestAnimationFrame(() => {
          shelfFrame = 0;
          const grid = $("#shelf");
          if (grid && prefs.offlineOnly) grid.innerHTML = shelf();
        });
      }
      const button = root.querySelector('[data-action="save-offline"][data-id="' + CSS.escape(id) + '"]');
      if (button && offline) button.innerHTML = offlineButtonContent(id);
    },
    unauthorized: () => { config = null; bindDownloads(null); showAccountForm(); }
  }) : null;
}
const serverKey = "tralens-verified-server";
let selectedServer = "";
try {
  const stored = localStorage.getItem(serverKey);
  if (stored) selectedServer = serverOrigin(stored);
  else if (localStorage.getItem("tralens-account-change")) selectedServer = location.origin;
} catch {}
if (nativeConnection) {
  try { if ((await nativeConnection.selected()).selected) selectedServer = location.origin; } catch {}
}
function rememberServer(origin) {
  selectedServer = origin;
  try { localStorage.setItem(serverKey, origin); } catch {}
}
function verifyServer(origin) {
  return new Promise((resolve, reject) => {
    const worker = new Worker("/verify-server.js");
    const finish = ok => {
      clearTimeout(timer);
      worker.terminate();
      if (ok) resolve();
      else reject(Error("Couldn’t verify this Tralens server. Check the address and connection, then try again."));
    };
    const timer = setTimeout(() => finish(false), 8000);
    worker.onmessage = event => finish(event.data === true);
    worker.onerror = () => finish(false);
    worker.postMessage(origin);
  });
}
function accountCard(title, intro, content) {
  keepPrepared([]);
  webUploads.length = failedUploads.length = 0;
  deviceUploads = [];
  if (pendingImport) clearImport();
  if (sheet.open) sheet.close();
  clearTimeout(pollTimer);
  catalog = {books: [], bytes: 0};
  document.title = title + " · Tralens";
  root.innerHTML = `<main class="account-screen"><section class="account-card">
    <div class="account-brand"><span class="mark" aria-hidden="true">文<b>A</b></span>Tralens</div>
    <h1 tabindex="-1">${esc(title)}</h1><p class="account-intro">${esc(intro)}</p>${content}</section></main>`;
}
function showServerForm(message = "", initial = selectedServer || (nativeConnection ? "" : location.origin)) {
  config = null;
  accountCard("Connect to your server", "Verify the address of your Tralens server to continue.", `
    <form id="account-form" method="post">
      <label class="field">Server address<input name="server" required inputmode="url" autocomplete="url" autocapitalize="none" spellcheck="false" value="${esc(initial)}" placeholder="manga.example.com"></label>
      <p class="error" role="alert">${esc(message)}</p><button class="primary">Verify server</button>
    </form>${selectedServer === location.origin ? '<button type="button" class="account-switch" id="keep-server">Back to current server</button>' : ""}`);
  const form = $("#account-form"), input = form.elements.server, button = form.querySelector("button");
  const back = $("#keep-server");
  if (back) back.onclick = () => location.reload();
  form.onsubmit = async event => {
    event.preventDefault();
    if (button.disabled) return;
    const error = form.querySelector(".error");
    error.textContent = "";
    button.disabled = input.readOnly = true;
    button.textContent = "Verifying…";
    try {
      const origin = serverOrigin(input.value);
      await verifyServer(origin);
      if (!form.isConnected) return;
      if (nativeConnection && origin !== location.origin) {
        await nativeConnection.connect({url: origin});
      } else if (origin !== location.origin) {
        rememberServer(origin);
        location.assign(origin + "/#verify-server");
      } else {
        rememberServer(origin);
        await init();
        $(".account-card h1")?.focus();
      }
    } catch (err) {
      error.textContent = err.message;
      input.focus();
    } finally {
      button.disabled = input.readOnly = false;
      button.textContent = "Verify server";
    }
  };
}
function showAccountForm(message = "") {
  if ($("#account-form")) return;
  if (selectedServer === location.origin) showCredentials(message);
  else showServerForm(message);
}
function requestSetupLink(form, message) {
  $(".account-card h1").textContent = "Use your setup link";
  document.title = "Owner setup · Tralens";
  $(".account-intro").textContent = "Open the private link from your server, or paste it here to continue in the app.";
  form.innerHTML = `
    <label class="field">Private setup link<input name="link" type="url" required autocomplete="off" autocapitalize="none" spellcheck="false"></label>
    <p class="account-guidance">On the server, find the link in <code>/library/owner-setup.url</code> inside the reader container.</p>
    <p class="error" role="alert"></p><button class="primary">Continue setup</button>`;
  const alert = form.querySelector('[role="alert"]');
  alert.textContent = message;
  form.onsubmit = event => {
    event.preventDefault();
    const prefix = location.origin + "/#setup=";
    const link = form.elements.link.value.trim();
    const token = link.slice(prefix.length);
    if (!link.startsWith(prefix) || !/^[A-Za-z0-9_-]{43}$/.test(token)) {
      alert.textContent = "Paste the full setup link for this server, including #setup=.";
      return;
    }
    form.reset();
    showCredentials("", token);
    $('input[name="username"]')?.focus();
  };
}
function showCredentials(message = "", setupToken = "") {
  accountCard("Sign in", "Open your manga library.", `
    <div class="account-server"><span>${esc(location.origin)}</span><button type="button" id="change-server" aria-label="Change server">Change</button></div>
    <form id="account-form" method="post">
      <label class="field">Username<input name="username" required maxlength="32" autocomplete="username" autocapitalize="none" spellcheck="false"></label>
      <label class="field">Password<input name="password" type="password" required autocomplete="current-password"></label>
      <p class="account-guidance" hidden>Use a 3–32 character username and a password of at least 15 characters.</p>
      <p role="alert" class="error">${esc(message)}</p><button class="primary">Sign in</button>
    </form><button type="button" class="account-switch" hidden>Create an account</button>`);
  const form = $("#account-form"), password = form.elements.password;
  const submit = form.querySelector("button"), toggle = $(".account-switch"), alert = form.querySelector('[role="alert"]');
  const change = $("#change-server");
  change.onclick = () => { showServerForm(); $(".account-card h1").focus(); };
  let action = "login";
  function setMode(next) {
    action = next;
    const creating = next !== "login", owner = next === "setup";
    password.value = "";
    password.autocomplete = creating ? "new-password" : "current-password";
    password.minLength = creating ? 15 : 1;
    form.elements.username.pattern = creating ? "[a-zA-Z0-9][a-zA-Z0-9._\\-]{2,31}" : ".*";
    $(".account-guidance").hidden = !creating;
    submit.textContent = owner ? "Create owner account" : creating ? "Create account" : "Sign in";
    $(".account-card h1").textContent = owner ? "Create your owner account" : creating ? "Create an account" : "Sign in";
    document.title = $(".account-card h1").textContent + " · Tralens";
    $(".account-intro").textContent = owner ? "As owner, you can connect ChatGPT. Each reader gets a separate library." :
      creating ? "Start a private library on this server." : "Open your manga library.";
    toggle.textContent = creating ? "Back to sign in" : "Create an account";
  }
  fetch("/api/auth/settings", {redirect:"error"}).then(r => r.ok ? r.json() : null).then(data => {
    if (!form.isConnected || !data) return;
    if (data.setup_required) {
      if (data.setup_link_required && !setupToken) requestSetupLink(form, message);
      else setMode("setup");
    } else {
      toggle.hidden = !data.registration;
      if (setupToken) alert.textContent = "This server already has an owner. Sign in to continue.";
    }
  }).catch(() => {});
  toggle.onclick = () => {
    setMode(action === "register" ? "login" : "register");
    alert.textContent = "";
    form.elements.username.focus();
  };
  form.onsubmit = async event => {
    event.preventDefault();
    if (submit.disabled) return;
    submit.disabled = toggle.disabled = change.disabled = true;
    alert.textContent = "";
    try {
      const response = await fetch("/api/auth/" + action, {
        method: "POST", redirect: "error", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({username: form.elements.username.value, password: password.value,
          ...(action === "setup" && setupToken ? {setup_token: setupToken} : {})}),
      });
      if (!response.ok) {
        const reason = (await response.json()).error || "Sign-in failed.";
        if (action === "setup" && (response.status === 403 || response.status === 409)) {
          showCredentials(reason);
          return;
        }
        throw Error(reason);
      }
      password.value = "";
      rememberServer(location.origin);
      accountChanged();
    } catch (error) {
      alert.textContent = error.message;
    } finally {
      submit.disabled = toggle.disabled = change.disabled = false;
    }
  };
}
const positionKey = user => "tralens-reading-positions:" + user;
async function sendPosition(key, entry) {
  if (offlineMode || !config || positionKey(config.username) !== key) return;
  await api("library/position", {book:entry.book, page:entry.page});
  const positions = JSON.parse(localStorage.getItem(key) || "{}");
  if (positions[entry.chapter]?.time === entry.time && positions[entry.chapter]?.page === entry.page) {
    positions[entry.chapter].synced = true;
    localStorage.setItem(key, JSON.stringify(positions));
  }
}
async function syncPositions(user) {
  const key = positionKey(user);
  const entries = Object.values(JSON.parse(localStorage.getItem(key) || "{}")).filter(e => !e.synced);
  if (!entries.length) return;
  const {books} = await api("library");
  for (const entry of entries.sort((a,b) => a.time-b.time)) {
    // Older downloads stored chapter IDs but lacked their parent book ID.
    const book = books.find(b => b.chapters.some(c => c.id === entry.chapter && c.pages.some(p => p.id === entry.page)));
    if (!book || (book.last_read || 0) * 1000 > entry.time) {
      const positions = JSON.parse(localStorage.getItem(key) || "{}");
      if (positions[entry.chapter]?.time === entry.time) delete positions[entry.chapter];
      localStorage.setItem(key, JSON.stringify(positions));
      continue;
    }
    await sendPosition(key, {...entry, book:book.id});
  }
}
let stopImages, reconnecting = false;
async function enterOffline(chapterId) {
  if (!offline || enteringOffline) return;
  enteringOffline = true;
  const user = offlineUser, downloads = offline;
  try {
    const data = await downloads.offlineCatalog();
    if (downloads !== offline) return;
    ++refreshId;
    clearTimeout(pollTimer);
    if (sheet.open) closeSheet();
    downloads.back();
    config = {username:user};
    loadPreferences();
    offlineMode = true;
    document.body.classList.add("offline-mode");
    stopImages?.();
    stopImages = offlineModule.displaySavedImages(root, downloads.imageSource);
    catalog = data;
    const positions = Object.values(JSON.parse(localStorage.getItem(positionKey(user)) || "{}"));
    for (const entry of positions.sort((a,b) => a.time-b.time)) {
      const book = data.books.find(b => b.id === entry.book);
      const chapter = book?.chapters.find(c => c.id === entry.chapter);
      if (!chapter?.pages.some(p => p.id === entry.page)) continue;
      if (!entry.synced || !chapter.position || entry.time >= (book.last_read || 0)*1000) chapter.position = entry.page;
      if (!entry.synced || entry.time >= (book.last_read || 0)*1000) {
        book.position = entry.page;
        book.last_read = entry.time/1000;
      }
    }
    if (chapterId) {
      const book = data.books.find(b => b.chapters.some(c => c.id === chapterId && !c.unavailable));
      const chapter = book?.chapters.find(c => c.id === chapterId);
      if (chapter) location.hash = readURL(book, chapter.pages.find(p => p.id === chapter.position) || chapter.pages[0]);
    }
    view = "translated";
    render();
  } finally { enteringOffline = false; }
}
async function reconnect() {
  if (!offlineMode || reconnecting) return;
  reconnecting = true;
  try {
    await api("config");
    sessionStorage.removeItem("tralens-work-offline");
    location.reload();
  } catch (err) { if (config) toast(err.message); }
  finally { reconnecting = false; }
}
addEventListener("offline", () => { if (offline && config && !offlineMode) enterOffline().catch(err => toast(err.message)); });
addEventListener("online", () => { if (!sessionStorage.getItem("tralens-work-offline")) reconnect(); });
function loadPreferences() {
    try {
      const saved = localStorage.getItem("tralens-reader:" + config.username) ||
        (config.username === "owner" ? localStorage.getItem("tralens-reader") : null);
      prefs = {...defaults, ...JSON.parse(saved || "{}")};
      document.documentElement.dataset.theme = prefs.theme;
    } catch { prefs = {...defaults}; }
}
async function init() {
  root.innerHTML = '<main class="empty"><h1>Connecting to your library…</h1><p>' + esc(location.origin) + '</p></main>';
  try {
    if (offlineModule && !navigator.onLine && localStorage.getItem(offlineKey)) throw Error("Offline");
    config = await api("config");
    bindDownloads(config.username);
    if (offline && sessionStorage.getItem("tralens-work-offline") === config.username) return await enterOffline();
    if (nativeUploads && !document.hidden) {
      const user = config.username;
      const paused = (await nativeUploads.list({user})).jobs.find(j => j.state === "paused");
      if (paused) await nativeUploads.change({id: paused.id, user, retry: true}).catch(() => {});
    }
    rememberServer(location.origin);
    loadPreferences();
    if (!prefs.translator && config.chatgpt_connected && !config.chatgpt_models) {
      try {
        const result = await api("chatgpt/models");
        config.chatgpt_connected = result.state === "connected";
        if (config.chatgpt_connected) config.chatgpt_models = result.models;
      } catch { /* Local translation remains available when the catalog is unreachable. */ }
    }
    if (prefs.translator && prefs.translator !== "local" && (config.chatgpt_connected === false ||
        (config.chatgpt_models && !config.chatgpt_models.includes(prefs.translator)))) {
      prefs.translator = null;
      save();
      toast("Local translation is selected. Choose a GPT model in Settings to connect.");
    }
    if (offline) await syncPositions(config.username);
    await refresh(true);
    if (!offlineMode && route()[0] === "downloads") await offline?.list();
  } catch (err) {
    if ($("#account-form")) return;
    config = null;
    const remembered = offlineModule && localStorage.getItem(offlineKey);
    if (remembered) {
      bindDownloads(remembered);
      try { await enterOffline(); return; } catch { /* Offer reconnection if device storage is unavailable. */ }
    }
    accountCard("Server unavailable", "Check your connection to " + location.host + " and try again.",
      (offline ? btn("offline-library", "Open downloads", "", "download") : "") +
      '<button type="button" class="primary" id="retry-server">Retry connection</button>' +
      '<button type="button" class="account-switch" id="choose-server">Change server</button>');
    $("#retry-server").onclick = init;
    $("#choose-server").onclick = () => showServerForm();

  }
}
if (nativeConnection) {
  new MutationObserver(scheduleBars).observe(document.body, {childList: true, subtree: true, attributes: true, attributeFilter: ["open"]});
  new MutationObserver(scheduleBars).observe(document.documentElement, {attributes: true, attributeFilter: ["data-theme"]});
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", scheduleBars);
  addEventListener("resize", scheduleBars);
}
if (location.hash.startsWith("#setup=")) {
  const token = location.hash.slice(7);
  history.replaceState(null, "", location.pathname);
  rememberServer(location.origin);
  showCredentials("", token);
} else if (location.hash === "#verify-server") {
  history.replaceState(null, "", location.pathname);
  try {
    await verifyServer(location.origin);
    rememberServer(location.origin);
    await init();
  } catch (error) { showServerForm(error.message, location.origin); }
} else if (selectedServer && selectedServer !== location.origin && !nativeConnection) {
  accountCard("Connecting to your server", selectedServer,
    '<button type="button" class="account-switch" id="choose-server">Change server</button>');
  const change = $("#choose-server");
  change.onclick = () => showServerForm();
  try {
    await verifyServer(selectedServer);
    if (change.isConnected) location.replace(selectedServer + "/#verify-server");
  } catch (error) {
    if (change.isConnected) showServerForm(error.message, selectedServer);
  }
} else if (nativeConnection && !selectedServer) showServerForm();
else await init();
document.addEventListener("visibilitychange", () => {
  clearTimeout(pollTimer);
  if (!document.hidden) poll();
});

function dragDivider(e) {
  const area = e.target.closest(".wipe");
  if (!area || e.target.matches("input")) return;
  const box = area.getBoundingClientRect();
  const value = Math.max(
    0,
    Math.min(100, (100 * (e.clientX - box.left)) / box.width),
  );
  $("#wipe").value = value;
  setWipe(value);
}
let wipeStart;
document.addEventListener("pointerdown", (e) => {
  const area = e.target.closest(".wipe");
  wipeStart = area && e.isPrimary && !isZoomed() && !e.target.matches("input") ? {area, x: e.clientX, dragging: false} : null;
});
document.addEventListener("pointermove", (e) => {
  if (!wipeStart || !e.buttons || !e.target.closest(".wipe")) return;
  if (!wipeStart.dragging && Math.abs(e.clientX - wipeStart.x) < 8) return;
  wipeStart.dragging = true;
  wipeStart.area.setPointerCapture(e.pointerId);
  dragDivider(e);
});
document.addEventListener("pointercancel", () => { wipeStart = null; });
document.addEventListener("click", (e) => {
  if (wipeStart?.dragging && wipeStart.area.contains(e.target)) e.stopImmediatePropagation();
  wipeStart = null;
}, true);
