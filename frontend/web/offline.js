// The Android app bundles this module and the reader shell. Only page downloads use the network.
const result = request => new Promise((resolve, reject) => {
  request.onsuccess = () => resolve(request.result);
  request.onerror = () => reject(request.error);
});

export class OfflineLibrary {
  constructor(username) {
    const open = indexedDB.open("tralens-downloads:" + username, 2);
    open.onupgradeneeded = event => {
      open.result.createObjectStore("library");
      if (event.oldVersion) return;
      open.result.createObjectStore("chapters", {keyPath: "id"});
      open.result.createObjectStore("pages");
    };
    this.database = result(open);
  }
  async run(stores, mode, work) {
    const db = await this.database;
    const tx = db.transaction(stores, mode);
    const done = new Promise((resolve, reject) => {
      tx.oncomplete = resolve;
      tx.onabort = () => reject(tx.error || Error("Storage operation interrupted."));
    });
    try {
      const value = await work(tx.objectStore("chapters"), stores.includes("pages") && tx.objectStore("pages"));
      await done;
      return value;
    } catch (error) {
      try { tx.abort(); } catch {}
      await done.catch(() => {});
      throw error;
    }
  }
  async cached(key, value) {
    const db = await this.database;
    const tx = db.transaction("library", value === undefined ? "readonly" : "readwrite");
    const entries = tx.objectStore("library");
    if (value === undefined) return result(entries.get(key));
    entries.put(value, key);
    await new Promise((resolve, reject) => {
      tx.oncomplete = resolve;
      tx.onabort = () => reject(tx.error);
    });
  }
  async pruneCovers(books) {
    const db = await this.database;
    const entries = db.transaction("library", "readwrite").objectStore("library");
    const retained = new Set(books.map(b => "cover:" + b.id));
    for (const key of await result(entries.getAllKeys()))
      if (key.startsWith("cover:") && !retained.has(key)) entries.delete(key);
  }
  async image(record, index) {
    const db = await this.database;
    return result(db.transaction("pages").objectStore("pages").get([record.id, index]));
  }
  list() { return this.run(["chapters"], "readonly", c => result(c.getAll())); }
  begin(record) {
    return this.run(["chapters"], "readwrite", async c => {
      const existing = await result(c.get(record.id));
      if (existing) return existing;
      const fresh = {...record, generation: crypto.randomUUID(), saved: 0, position: 0};
      c.add(fresh);
      return fresh;
    });
  }
  append(record, index, blob) {
    return this.run(["chapters", "pages"], "readwrite", async (c, p) => {
      const latest = await result(c.get(record.id));
      if (latest?.generation !== record.generation || latest.saved !== index) throw Error("Download changed. Reopen Downloads.");
      p.put(blob, [record.id, index]);
      latest.saved++;
      c.put(latest);
    });
  }
  remove(id) {
    return this.run(["chapters", "pages"], "readwrite", (c, p) => {
      p.delete(IDBKeyRange.bound([id, 0], [id, Number.MAX_SAFE_INTEGER]));
      c.delete(id);
    });
  }
}

// Resolve only visible device images, including pages in continuous reading mode.
export function displaySavedImages(root, source) {
  const images = new Map();
  function release(img) {
    const url = images.get(img);
    images.delete(img);
    if (typeof url === "string" && url.startsWith("blob:")) URL.revokeObjectURL(url);
    img.removeAttribute("src");
  }
  const visible = new IntersectionObserver(entries => {
    for (const {target: img, isIntersecting} of entries) {
      if (!isIntersecting) { release(img); continue; }
      if (images.has(img)) continue;
      const request = {};
      images.set(img, request);
      source(img.dataset.offlinePage, img.dataset.cover).then(url => {
        if (images.get(img) !== request || !img.isConnected) {
          if (url?.startsWith("blob:")) URL.revokeObjectURL(url);
          return;
        }
        images.set(img, url);
        if (url) {
          if (img.classList.contains("page-image")) img.onload = () => {
            // Retain layout when a distant continuous-mode page is unloaded.
            img.width = img.naturalWidth;
            img.height = img.naturalHeight;
          };
          img.src = url;
        }
        else if (img.classList.contains("page-image")) img.alt = "Saved page unavailable";
      }).catch(() => { if (img.isConnected) img.alt = "Saved image unavailable"; });
    }
  }, {rootMargin:"400px"});
  function visit(node, observe) {
    if (node.nodeType !== 1) return;
    const handle = img => {
      if (observe) visible.observe(img);
      else { visible.unobserve(img); release(img); }
    };
    if (node.matches("img[data-offline-page]")) handle(node);
    node.querySelectorAll("img[data-offline-page]").forEach(handle);
  }
  const observer = new MutationObserver(changes => {
    for (const change of changes) {
      change.removedNodes.forEach(node => visit(node, false));
      change.addedNodes.forEach(node => visit(node, true));
    }
  });
  observer.observe(root, {childList:true, subtree:true});
  visit(root, true);
  return () => {
    observer.disconnect();
    visible.disconnect();
    for (const img of images.keys()) release(img);
  };
}

// Download management is separate from the shared library and page reader.
export function downloads(username, {escape, notify, unauthorized, progressChanged, openSaved, icon = () => "", navigation = () => ""}) {
  const store = new OfflineLibrary(username);
  const native = window.Capacitor?.isPluginAvailable?.("ReaderDownloads") ? window.Capacitor.Plugins.ReaderDownloads : null;
  const scope = {user: username, origin: location.origin};
  let timer, previousRows = "";
  async function records() {
    const read = ++reads;
    let rows = await store.list();
    if (native && rows.length) {
      const {jobs} = await native.status(scope);
      rows = rows.map(row => {
        const job = jobs[row.generation];
        return job ? {...row, localSaved: row.saved, saved: Math.max(row.saved, job.saved), state: job.state, error: job.error} : row;
      });
    }
    // A newer read owns the buttons. The web download loop reports its own chapter.
    if (read === reads) for (const row of rows)
      if (row.id !== saving) remember(row.id, row.saved, row.urls.length, row.state === "queued");
    return rows;
  }
  const dialog = document.createElement("dialog");
  dialog.className = "offline-library";
  dialog.setAttribute("aria-label", "Downloads");
  document.body.append(dialog);
  let controller, saving, serial = 0, disposed = false, feedback = "";
  const progress = new Map();
  let reads = 0, startingUntil = 0;
  function remember(id, saved, total, running = saving === id) {
    if (disposed) return;
    const old = progress.get(id);
    if (old?.saved === saved && old.total === total && old.running === running) return;
    progress.set(id, {saved, total, running});
    const wasComplete = old?.saved > 0 && old.saved === old.total;
    const isComplete = saved > 0 && saved === total;
    progressChanged(id, wasComplete !== isComplete);
  }
  const coverVersions = new Map();
  let coversPending, cachingCovers = false;
  async function cacheCatalog(data, thumbnail) {
    await store.cached("catalog", data);
    coversPending = data.books;
    if (cachingCovers) return;
    cachingCovers = true;
    try {
      while (coversPending && !disposed) {
        const books = coversPending;
        coversPending = null;
        await store.pruneCovers(books);
        for (const book of books) {
          if (disposed || coversPending) break;
          const page = book.chapters[0]?.pages[0];
          if (!page) continue;
          const key = "cover:" + book.id, url = thumbnail(page);
          if (coverVersions.get(key) === url) continue;
          if ((await store.cached(key))?.url === url) {
            coverVersions.set(key, url);
            continue;
          }
          try {
            const response = await fetch(url);
            if (response.ok && !disposed && response.headers.get("content-type")?.startsWith("image/")) {
              await store.cached(key, {url, blob: await response.blob()});
              coverVersions.set(key, url);
            }
          } catch { /* Keep the last cover if the server goes offline. */ }
        }
      }
    } finally { cachingCovers = false; }
  }
  const assets = new Map();
  async function offlineCatalog() {
    const [snapshot, rows] = await Promise.all([store.cached("catalog"), records()]);
    const books = snapshot?.books || [];
    assets.clear();
    for (const row of rows) {
      if (!row.saved) continue;
      const book = books.find(b => b.chapters.some(c => c.id === row.id)) ||
        books.find(b => b.id === row.bookId || (!row.bookId && b.title === row.book));
      const parent = book || {id: row.bookId || row.id, title: row.book, chapters: []};
      if (!book) books.push(parent);
      let chapter = parent.chapters.find(c => c.id === row.id);
      if (!chapter) {
        chapter = {id:row.id, title:row.title, pages:[]};
        parent.chapters.push(chapter);
      }
      const metadata = new Map(chapter.pages.map(p => [p.id,p]));
      const saved = [];
      row.urls.slice(0,row.saved).forEach((path, index) => {
        const match = /^\/api\/library\/pages\/([a-zA-Z0-9_-]+)\/(translated|original)(?:\?|$)/.exec(path);
        if (!match) return;
        const id = match[1];
        assets.set(id, {row, index});
        saved.push({...metadata.get(id), id, name:metadata.get(id)?.name || "Page " + (index+1),
          ready:match[2] === "translated", status:"ready", has_text:false});
      });
      if (saved.length) {
        chapter.pages = saved;
        chapter.downloadTotal = row.urls.length;
        if (!chapter.position && row.position > 0) chapter.position = saved[row.position]?.id;
        if (!parent.position && chapter.position) parent.position = chapter.position;
      }
    }
    for (const book of books) for (const chapter of book.chapters)
      chapter.unavailable = !chapter.pages.some(p => assets.has(p.id));
    return {books, bytes:snapshot?.bytes || 0};
  }
  async function imageSource(id, cover) {
    if (cover) {
      const cached = await store.cached("cover:" + cover);
      if (cached) return URL.createObjectURL(cached.blob);
    }
    const asset = assets.get(id);
    if (!asset) return null;
    const {row, index} = asset;
    if (native && row.localSaved !== undefined && index >= row.localSaved) {
      const {path} = await native.page({...scope, generation:row.generation, index});
      return window.Capacitor.convertFileSrc(path);
    }
    const blob = await store.image(row, index);
    return blob ? URL.createObjectURL(blob) : null;
  }
  const button = (action, label, cls = "") => '<button type="button" class="' + cls + '" data-local="' + action + '">' + label + '</button>';
  function entry(r) {
    const running = r.id === saving || r.state === "queued";
    const complete = r.saved >= r.urls.length;
    return '<section class="panel" data-chapter-id="' + escape(r.id) + '"><b>' + escape(r.title) + '</b>' +
      '<small role="status">' + r.saved + ' of ' + r.urls.length + ' pages saved</small>' +
      (complete ? "" : '<progress aria-label="Pages saved" value="' + r.saved + '" max="' + r.urls.length + '"></progress>') +
      (r.originals ? '<small>' + r.originals + ' ' + (r.originals === 1 ? 'page uses' : 'pages use') + ' original artwork in this download.</small>' : '') +
      (r.error ? '<p class="error">' + escape(r.error) + '</p>' : '') +
      '<div class="actions"><button type="button" data-local="read"' + (r.saved ? '' : ' hidden') + '>' + icon("book") + 'Read offline</button>' +
      (running ? button("pause", "Pause", "text") :
        (complete ? "" : button("resume", "Resume download", "text")) +
        '<button type="button" class="icon-btn" data-local="remove" aria-label="Remove download" title="Remove download">' + icon("trash") + '</button>') +
      '</div></section>';
  }
  function errorMessage(err) {
    return err.name === "QuotaExceededError" ? "Device storage is full. Remove a download and resume." : err.message;
  }
  // Load saved progress now, and keep following Android downloads that are still running.
  const restored = records().then(schedule).catch(() => {});
  async function refresh() {
    if (disposed) return;
    if (dialog.open) return list();
    schedule(await records());
  }
  async function list() {
    const version = ++serial;
    const rows = await records();
    if (version !== serial || disposed) return;
    previousRows = JSON.stringify(rows);
    if (!dialog.open) dialog.showModal();
    const books = new Map();
    const natural = new Intl.Collator(undefined, {numeric: true});
    for (const row of [...rows].sort((a, b) => natural.compare(a.book, b.book) || natural.compare(a.title, b.title))) {
      if (!books.has(row.book)) books.set(row.book, []);
      books.get(row.book).push(row);
    }
    const top = dialog.scrollTop;
    dialog.innerHTML = '<header class="hdr"><button type="button" class="icon-btn" data-local="close" aria-label="Close" title="Close">' +
      icon("chev-l") + '</button><h1>Downloads</h1></header><div class="wrap">' +
      (feedback ? '<p role="alert" class="error">' + escape(feedback) + '</p>' : "") +
      (rows.length ? [...books].map(([book, chapters]) => '<h2 class="section-title">' + escape(book) + '</h2>' +
        chapters.map(entry).join("")).join("")
        : '<div class="blank"><span class="empty-mark">' + icon("download") + '</span><h2>Nothing saved yet</h2>' +
          '<p>No chapters saved. Open a chapter in your library and choose Save offline.</p></div>') +
      '</div>' + navigation();
    dialog.scrollTop = top;
    schedule(rows);
  }
  function schedule(rows) {
    clearTimeout(timer);
    // Android reports "paused" until its service has started, so keep checking briefly after a start.
    if (native && !disposed && !document.hidden && rows.some(r => r.saved < r.urls.length &&
        (dialog.open || r.state === "queued" || Date.now() < startingUntil)))
      timer = setTimeout(() => sync().catch(err => notify(errorMessage(err))), 1200);
  }
  async function sync() {
    if (!native || disposed || document.hidden) return;
    const version = serial;
    const rows = await records();
    if (version !== serial || disposed) return;
    if (dialog.open && JSON.stringify(rows) !== previousRows) return list();
    schedule(rows);
  }
  function visibility() {
    if (document.hidden) clearTimeout(timer);
    else sync().catch(err => notify(errorMessage(err)));
  }
  document.addEventListener("visibilitychange", visibility);
  async function save(record) {
    await restored;
    if (disposed) return;
    const previous = progress.get(record.id);
    if (controller || previous?.running || (previous && previous.saved === previous.total)) { await list(); return; }
    if (native) {
      navigator.storage?.persist?.().catch(() => {});
      feedback = "";
      const row = await store.begin(record);
      if (row.saved < row.urls.length) {
        await native.start({...scope, generation: row.generation, title: row.title, urls: row.urls, offset: row.saved});
        startingUntil = Date.now() + 5000;
      }
      await refresh();
      return;
    }
    const abort = new AbortController();
    feedback = "";
    controller = abort;
    saving = record.id;
    remember(record.id, previous?.saved ?? 0, previous?.total ?? record.urls.length);
    try {
      navigator.storage?.persist?.().catch(() => {});
      const row = await store.begin(record);
      remember(row.id, row.saved, row.urls.length);
      if (dialog.open) await list();
      for (let i = row.saved; i < row.urls.length; i++) {
        const response = await fetch(row.urls[i], {signal: abort.signal, redirect: "error"});
        if (response.status === 401) { unauthorized(); return; }
        if (!response.ok || !response.headers.get("Content-Type")?.startsWith("image/")) throw Error("Page unavailable. Reconnect and resume the download.");
        const blob = await response.blob();
        if (!blob.size) throw Error("Empty page. Resume to try again.");
        abort.signal.throwIfAborted();
        await store.append(row, i, blob);
        remember(row.id, i + 1, row.urls.length);
        const status = dialog.querySelector('[data-chapter-id="' + row.id + '"] [role=status]');
        if (status) {
          status.textContent = (i+1) + " of " + row.urls.length + " pages saved";
          status.closest("section").querySelector('[data-local="read"]').hidden = false;
        }
      }
      if (!disposed) notify("Chapter saved for offline reading.");
    } catch (err) {
      if (!abort.signal.aborted && !disposed) {
        feedback = err instanceof TypeError ? "Download interrupted. Reconnect and tap Resume." : errorMessage(err);
        if (!dialog.open) notify(feedback);
      }
    } finally {
      controller = saving = null;
      const last = progress.get(record.id);
      if (last) remember(record.id, last.saved, last.total);
      if (!disposed && dialog.open) await list();
    }
  }
  function back() {
    if (!dialog.open) return false;
    dialog.close();
    return true;
  }
  dialog.oncancel = e => { e.preventDefault(); back(); };
  dialog.onclose = () => { if (location.hash === "#downloads") history.replaceState(null, "", "#library"); clearTimeout(timer); ++serial; sync().catch(err => notify(errorMessage(err))); };
  dialog.onclick = async e => {
    // The bottom navigation leaves this screen; its links then change the page as usual.
    if (e.target.closest(".nav a")) { dialog.close(); return; }
    const cmd = e.target.closest("[data-local]")?.dataset.local;
    if (!cmd) return;
    const id = e.target.closest("[data-chapter-id]")?.dataset.chapterId;
    try {
      if (cmd === "close") dialog.close();
      if (cmd === "list") await list();
      if (cmd === "read") {
        dialog.close();
        await openSaved(id);
      }
      if (cmd === "pause" || cmd === "remove") {
        const row = (await store.list()).find(r => r.id === id);
        if (cmd === "remove" && (!row || !window.confirm("Remove the offline copy of " + row.title + " from this device?"))) return;
        if (native && row) await native.change({...scope, generation: row.generation, remove: cmd === "remove"});
        if (cmd === "pause") controller?.abort();
        if (cmd === "remove") {
          await store.remove(id);
          ++reads;
          progress.delete(id);
          if (!disposed) progressChanged(id, true);
        }
        feedback = "";
        await list();
      }
      if (cmd === "resume") { const row = (await records()).find(r => r.id === id); if (row) await save(row); }
    } catch (err) { notify(errorMessage(err)); }
  };
  return {list, save, back, cacheCatalog, offlineCatalog, imageSource, progress: id => progress.get(id), isOpen: () => dialog.open,
    dispose() { document.removeEventListener("visibilitychange", visibility); clearTimeout(timer); disposed = true; ++serial; controller?.abort(); dialog.remove(); store.database.then(db => db.close(), () => {}); }};
}
