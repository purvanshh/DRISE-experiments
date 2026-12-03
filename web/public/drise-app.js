// The live parser on the landing page: word boxes on both windows, the document list,
// uploads and re-runs against /api/parse (a Next.js route that forwards to the FastAPI service).
// The two sample documents open on results saved from the live API, so the window is never empty
// while the server wakes up; "Parse again" sends them for real.

const MAX_BYTES = 4 * 1024 * 1024;
const TYPES = ["image/png", "image/jpeg", "image/tiff", "application/pdf"];
const SLOW_MS = 8000;

const FLAG_TEXT = {
  line_items_total_mismatch: "The line items don't add up to the total.",
  "missing_required_field:date": "No date was found.",
  "missing_required_field:invoice_number": "No invoice number was found.",
  "missing_required_field:total_amount": "No total was found.",
};

const docs = {
  receipt: { name: "receipt.png", src: "/samples/receipt.png", alt: "The coffee receipt from Northside Coffee, Harbour Street, Leith", saved: "/samples/receipt.json" },
  invoice: { name: "invoice.png", src: "/samples/invoice.png", alt: "The invoice from Halden Print Works to Ferngate Studio", saved: "/samples/invoice.json" },
};
const results = {};
let current = "receipt";

// ---------- word boxes ----------

function drawBoxes(page, tokens) {
  page.querySelectorAll(".dr-box").forEach((b) => b.remove());
  for (const t of tokens || []) {
    if (t.page_number !== 1 || t.label === "O") continue;
    const [x0, y0, x1, y1] = t.bbox;
    const box = document.createElement("span");
    box.className = "dr-box";
    if (t.label.endsWith("KEY")) box.dataset.k = "";
    box.title = `${t.text}: ${t.label.endsWith("KEY") ? "label" : "value"}, ${Math.round(t.confidence * 100)}%`;
    box.style.cssText = `left:${x0 / 10}%;top:${y0 / 10}%;width:${(x1 - x0) / 10}%;height:${(y1 - y0) / 10}%`;
    page.append(box);
  }
}

async function loadJSON(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${res.status}`);
  return res.json();
}

// ---------- rendering the open document ----------

const el = (tag, attrs = {}, text) => {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return node;
};

function fieldLabel(key, field) {
  const source = field && typeof field === "object" ? field.source_key : "";
  if (source && !source.startsWith("heuristic")) return source.replace(/:\s*$/, "");
  return key.replaceAll("_", " ").replace(/^./, (c) => c.toUpperCase());
}

function show(value) {
  if (value === null || value === undefined || value === "") return "none";
  if (typeof value === "number") return Number.isInteger(value) ? String(value) : value.toFixed(2);
  return String(value);
}

function renderResult(out, data) {
  const panels = Object.fromEntries([...out.querySelectorAll("[data-panel]")].map((p) => [p.dataset.panel, p]));
  out.querySelector(".dr-status")?.remove();
  Object.values(panels).forEach((p) => p.replaceChildren());
  const doc = data.document || {};
  const seen = new Set();

  const dl = el("dl", { class: "dr-rows" });
  for (const [key, raw] of Object.entries(doc)) {
    if (key.startsWith("_") || key === "line_items") continue;
    const f = raw && typeof raw === "object" && "value" in raw ? raw : { value: raw };
    if (f.value === null || f.value === undefined) continue;
    const label = fieldLabel(key, f);
    if (seen.has(`${label}${f.value}`)) continue;
    seen.add(`${label}${f.value}`);
    const row = el("div");
    row.append(el("dt", {}, label));
    const dd = el("dd", {}, show(f.value));
    if (f.valid === false) dd.append(el("span", { class: "dr-flag" }, "check"));
    row.append(dd, el("dd", { class: "dr-conf" }, f.confidence !== undefined ? `${Math.round(f.confidence * 100)}%` : ""));
    dl.append(row);
  }
  panels.fields.append(dl.children.length ? dl : el("p", { class: "dr-status" }, "No fields were found on this page."));

  const items = doc.line_items && Array.isArray(doc.line_items.value) ? doc.line_items.value : [];
  if (items.length) {
    const table = el("table", { class: "dr-items" });
    const head = el("tr");
    head.append(el("th", {}, "Item"), el("th", {}, "Qty"), el("th", {}, "Price"));
    table.append(head);
    for (const it of items) {
      const tr = el("tr");
      tr.append(el("td", {}, show(it.description ?? it.item)), el("td", {}, show(it.quantity)), el("td", {}, show(it.unit_price ?? it.price)));
      table.append(tr);
    }
    panels.items.append(table);
  } else {
    panels.items.append(el("p", { class: "dr-status" }, "No line items were found."));
  }

  const flags = (doc._constraint_flags || []).map((f) => FLAG_TEXT[f] || f.replaceAll("_", " "));
  if (flags.length) {
    const ul = el("ul", { class: "dr-checks" });
    flags.forEach((t) => ul.append(el("li", {}, t)));
    panels.checks.append(ul);
  } else {
    panels.checks.append(el("p", { class: "dr-status" }, "Every check passed."));
  }

  const { debug, ...rest } = data;
  panels.json.append(el("pre", { class: "dr-json" }, JSON.stringify(rest, null, 2)));

  const tabs = out.closest(".dr-open__out").querySelectorAll("[data-tab]");
  const counts = { fields: dl.children.length, items: items.length, checks: flags.length };
  tabs.forEach((t) => {
    const base = { fields: "Fields", items: "Line items", checks: "Checks", json: "JSON" }[t.dataset.tab];
    t.textContent = counts[t.dataset.tab] ? `${base} ${counts[t.dataset.tab]}` : base;
  });
}

function setStatus(out, text, tone) {
  out.querySelectorAll("[data-panel]").forEach((p) => p.replaceChildren());
  out.querySelector(".dr-status")?.remove();
  out.prepend(el("p", { class: "dr-status", ...(tone ? { "data-tone": tone } : {}) }, text));
}

function initTabs(root) {
  const tabs = [...root.querySelectorAll("[data-tab]")];
  const select = (tab, focus) => {
    tabs.forEach((t) => {
      const on = t === tab;
      t.setAttribute("aria-selected", String(on));
      t.tabIndex = on ? 0 : -1;
      root.querySelector(`[data-panel="${t.dataset.tab}"]`).hidden = !on;
    });
    if (focus) tab.focus();
  };
  tabs.forEach((t, i) => {
    t.addEventListener("click", () => select(t));
    t.addEventListener("keydown", (e) => {
      const step = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
      if (step) select(tabs[(i + step + tabs.length) % tabs.length], true);
    });
  });
}

// ---------- the app ----------

function initApp(app) {
  const list = app.querySelector("[data-docs]");
  const view = app.querySelector("[data-view]");
  const img = view.querySelector("img");
  const out = app.querySelector("[data-out]");
  const nameEl = app.querySelector("[data-name]");
  const timeEl = app.querySelector("[data-time]");
  const boxes = app.querySelector("[data-boxes]");
  const rerun = app.querySelector("[data-rerun]");
  const input = app.querySelector("[data-file]");
  const drop = app.querySelector("[data-drop]");
  let busy = false;
  initTabs(app);

  const chipFor = (id) => list.querySelector(`[data-doc="${id}"] [data-chip]`);

  function open(id) {
    current = id;
    const d = docs[id];
    list.querySelectorAll(".dr-doc").forEach((b) => b.setAttribute("aria-current", String(b.dataset.doc === id)));
    nameEl.textContent = d.name;
    if (d.src) {
      img.hidden = false;
      img.src = d.src;
      img.alt = d.alt;
      view.querySelector(".dr-pdf")?.remove();
    } else {
      img.hidden = true;
      view.querySelector(".dr-pdf")?.remove();
      view.append(el("p", { class: "dr-status dr-pdf" }, "A PDF has no preview here; its fields are on the right."));
    }
    const r = results[id];
    view.querySelectorAll(".dr-box").forEach((b) => b.remove());
    if (r?.data) {
      timeEl.textContent = `${(r.data.metadata.processing_time_ms / 1000).toFixed(1)} s`;
      renderResult(out, r.data);
      if (d.src) drawBoxes(view, r.data.debug?.tokens);
    } else if (r?.error) {
      timeEl.textContent = "Failed";
      setStatus(out, r.error, "bad");
    } else {
      timeEl.textContent = "Reading";
      setStatus(out, "Reading the page: OCR first, then the model, then the checks.");
    }
  }

  async function parse(id, file) {
    if (busy) return;
    busy = true;
    rerun.disabled = true;
    results[id] = null;
    chipFor(id).textContent = "Reading";
    if (current === id) open(id);
    const slow = setTimeout(() => {
      if (current === id && !results[id]) setStatus(out, "The server was asleep and is loading its models. The first request after a quiet spell takes up to a minute.");
    }, SLOW_MS);
    try {
      const body = new FormData();
      body.append("file", file, file.name);
      const res = await fetch("/api/parse", { method: "POST", body });
      const data = await res.json().catch(() => ({}));
      results[id] = res.ok ? { data } : { error: data.error || `The parser answered ${res.status}.` };
    } catch {
      results[id] = { error: "Could not reach the parser. Check your connection and try again." };
    } finally {
      clearTimeout(slow);
      busy = false;
      rerun.disabled = false;
      chipFor(id).textContent = results[id]?.data ? "Parsed" : "Failed";
      if (current === id) open(id);
    }
  }

  function addFile(file) {
    if (!file) return;
    if (!TYPES.includes(file.type)) return setStatus(out, "That file type can't be read. Use a PDF, PNG, JPEG or TIFF.", "bad");
    if (file.size > MAX_BYTES) return setStatus(out, "That file is over 4 MB. Try a smaller scan or photo.", "bad");
    const id = `upload-${Date.now()}`;
    const isImage = file.type.startsWith("image/") && file.type !== "image/tiff";
    docs[id] = { name: file.name, src: isImage ? URL.createObjectURL(file) : "", alt: `Your upload, ${file.name}` };
    const li = el("li");
    const btn = el("button", { class: "dr-doc", type: "button", "data-doc": id });
    const thumb = isImage ? el("img", { class: "dr-doc__thumb", src: docs[id].src, alt: "", width: "40", height: "40" }) : el("span", { class: "dr-doc__thumb" });
    const text = el("span");
    text.append(el("span", { class: "dr-doc__name" }, file.name), el("span", { class: "dr-doc__sub" }, `${Math.max(1, Math.round(file.size / 1024))} KB, your file`));
    btn.append(thumb, text, el("span", { class: "ui-chip ui-chip--plain", "data-chip": "" }, "Reading"));
    li.append(btn);
    list.prepend(li);
    docs[id].file = file;
    open(id);
    parse(id, file);
  }

  list.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-doc]");
    if (btn) open(btn.dataset.doc);
  });
  boxes.addEventListener("change", () => (view.dataset.boxes = boxes.checked ? "on" : "off"));
  rerun.addEventListener("click", async () => {
    const d = docs[current];
    const file = d.file || new File([await (await fetch(d.src)).blob()], d.name, { type: "image/png" });
    parse(current, file);
  });
  input.addEventListener("change", () => {
    addFile(input.files?.[0]);
    input.value = "";
  });
  drop.addEventListener("dragover", (e) => {
    e.preventDefault();
    drop.dataset.over = "";
  });
  drop.addEventListener("dragleave", () => delete drop.dataset.over);
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    delete drop.dataset.over;
    addFile(e.dataTransfer.files?.[0]);
  });

  // Saved results for the two documents, so both open at once.
  Promise.all(
    ["receipt", "invoice"].map(async (id) => {
      try {
        results[id] = { data: await loadJSON(docs[id].saved) };
      } catch {
        results[id] = null;
      }
    }),
  ).then(() => open(current));

  // Wake the parser while the visitor reads the page; it scales to zero when idle.
  fetch("/api/health").catch(() => {});
}

// ---------- boot ----------

document.querySelectorAll(".dr-page[data-tokens]").forEach(async (page) => {
  try {
    const data = await loadJSON(page.dataset.tokens);
    drawBoxes(page, data.debug?.tokens);
  } catch {
    /* the page still shows the document without boxes */
  }
});

const app = document.querySelector("[data-app]");
if (app) initApp(app);
