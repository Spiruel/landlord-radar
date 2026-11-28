/*
 * Landlord Radar register collector.
 *
 * Runs on a council's Metastreet /public-register page, as a Chrome extension
 * content script (runs on every page load) or as a bookmarklet (runs when clicked).
 *
 * It never submits a search or follows a link itself. The register asks Google
 * reCAPTCHA for a token on every search and every page of results; you press
 * Search or Next each time. The collector only reads what the page shows:
 *   - saves the results on screen (deduplicated),
 *   - works out which postcode district the page was for and whether more pages follow,
 *   - fills in the next district (or focuses the Next link) so Enter does the next step,
 *   - exports everything as one file for scripts/ingest_inbox.py.
 */
(function () {
  "use strict";
  var VERSION = "1.0.0";
  var REGS = typeof MSC_REGISTERS !== "undefined" ? MSC_REGISTERS : (window.MSC_REGISTERS || {});
  var host = location.hostname.toLowerCase();
  var reg = REGS[host] || null;
  var KEY = "msc:" + (reg ? reg.home : host);
  var PC = /\b[A-Z]{1,2}\d[A-Z\d]?\s*\d[A-Z]{2}\b/i;
  var hasChromeStore = typeof chrome !== "undefined" && chrome.storage && chrome.storage.local;

  // ------------------------------------------------------------------ storage
  function load() {
    return new Promise(function (res) {
      if (hasChromeStore) chrome.storage.local.get(KEY, function (v) { res(v[KEY] || null); });
      else { try { res(JSON.parse(localStorage.getItem(KEY))); } catch (e) { res(null); } }
    });
  }
  function save(st) {
    return new Promise(function (res, rej) {
      if (hasChromeStore) chrome.storage.local.set({ [KEY]: st }, function () {
        if (chrome.runtime && chrome.runtime.lastError) rej(chrome.runtime.lastError); else res();
      });
      else { try { localStorage.setItem(KEY, JSON.stringify(st)); res(); } catch (e) { rej(e); } }
    });
  }
  function fresh() {
    var ds = {};
    (reg ? reg.districts : []).forEach(function (d) { ds[d] = { status: "todo" }; });
    return { format: "register-collector/1", host: reg ? reg.home : host, council: reg ? reg.council : null,
             started_at: new Date().toISOString(), districts: ds, records: {}, samples: [] };
  }

  // ------------------------------------------------------------------ helpers
  function norm(q) { return String(q || "").toUpperCase().replace(/\s+/g, " ").trim(); }
  function textOf(el) {
    if (!el) return "";
    return String(el.innerText || el.textContent || "").replace(/[ \t ]+/g, " ").replace(/\s*\n\s*/g, "\n").trim();
  }
  function hash(s) { // FNV-1a
    var h = 0x811c9dc5;
    for (var i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 0x01000193) >>> 0; }
    return h.toString(36);
  }
  function cleanUrl(u) {
    try {
      var x = new URL(u);
      Array.from(x.searchParams.keys()).forEach(function (k) { if (/recaptcha|token/i.test(k)) x.searchParams.delete(k); });
      return x.toString();
    } catch (e) { return u; }
  }
  function slug(s) { return String(s || "").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, ""); }

  var root = document.getElementById("main-content") || document.querySelector("main") || document.body;
  var form = document.querySelector('form[name="search"]');
  var input = document.querySelector('#search_query, input[name="search[query]"]');

  function excluded(el) {
    return (form && form.contains(el)) ||
      !!el.closest("header,footer,nav,script,style,noscript,[data-js-pagination],.pagination,[role=navigation],.cookie,.cookies,#cookie-banner");
  }

  // Label/value pairs inside one result, from whichever markup the site uses.
  function pairsOf(el) {
    var out = {};
    function put(k, v) {
      k = String(k || "").replace(/\s+/g, " ").replace(/:\s*$/, "").trim();
      v = String(v || "").replace(/\s+/g, " ").trim();
      if (k && v && k.length <= 60 && v.length <= 500 && !(k in out) && k !== v) out[k] = v;
    }
    el.querySelectorAll("dt").forEach(function (dt) {
      var dd = dt.nextElementSibling;
      if (dd && dd.tagName === "DD") put(textOf(dt), textOf(dd));
    });
    el.querySelectorAll("tr").forEach(function (tr) {
      var cells = Array.from(tr.children);
      if (cells.length === 2 && cells[0].tagName === "TH") put(textOf(cells[0]), textOf(cells[1]));
    });
    el.querySelectorAll('[class*="label"],[class*="key"],[class*="heading"],strong,b,label,th').forEach(function (l) {
      var k = textOf(l);
      if (!k || k.length > 60 || PC.test(k)) return;
      var sib = l.nextElementSibling, v = "";
      if (sib && !sib.matches('[class*="label"],[class*="key"],strong,b,label')) v = textOf(sib);
      else if (l.parentElement && l.parentElement !== el) v = textOf(l.parentElement).replace(k, "");
      put(k, v);
    });
    textOf(el).split("\n").forEach(function (line) {
      var m = line.match(/^([A-Za-z][A-Za-z0-9 ()\/'&.-]{1,55}?)\s*:\s*(.+)$/);
      if (m) put(m[1], m[2]);
    });
    return out;
  }

  function mkRecord(el, pairs, text) {
    var head = el.querySelector("h1,h2,h3,h4,h5,h6,legend,caption,.card-title,.title");
    var links = Array.from(el.querySelectorAll("a[href]")).map(function (a) { return a.href; })
      .filter(function (h) { return !/^javascript:/i.test(h); }).slice(0, 5);
    return { text: (text || textOf(el)).slice(0, 1500), pairs: pairs || pairsOf(el), title: textOf(head).slice(0, 300), links: links };
  }

  // Results laid out as a table with one licence per row.
  function fromTables() {
    var recs = [], container = null;
    root.querySelectorAll("table").forEach(function (t) {
      if (excluded(t)) return;
      var rows = Array.from(t.querySelectorAll("tr"));
      if (!rows.length) return;
      // A two-column th/td table is one record's details, not a list.
      var vertical = rows.every(function (r) { return r.children.length === 2 && r.children[0].tagName === "TH"; });
      if (vertical) return;
      var heads = Array.from(t.querySelectorAll("thead th, thead td")).map(textOf);
      var body = Array.from(t.querySelectorAll("tbody tr"));
      if (!heads.length && rows[0].querySelector("th")) { heads = Array.from(rows[0].children).map(textOf); body = rows.slice(1); }
      if (!body.length) body = rows.slice(heads.length ? 1 : 0);
      body.forEach(function (tr) {
        var cells = Array.from(tr.children).filter(function (c) { return /^T[DH]$/.test(c.tagName); });
        if (!cells.length || cells.every(function (c) { return c.tagName === "TH"; })) return;
        var pairs = {};
        cells.forEach(function (c, i) { pairs[heads[i] || "column " + (i + 1)] = textOf(c); });
        var text = cells.map(textOf).join("\n");
        if (!text.trim()) return;
        recs.push(mkRecord(tr, pairs, text));
        container = t;
      });
    });
    return { recs: recs, container: container };
  }

  // Results laid out as repeated blocks (cards, list items): find the repeated
  // element that holds the most postcodes on the page.
  function fromBlocks() {
    var hits = [];
    var walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    var n;
    while ((n = walker.nextNode())) {
      if (PC.test(n.nodeValue) && n.parentElement && !excluded(n.parentElement)) hits.push(n.parentElement);
    }
    if (!hits.length) return { recs: [], container: null };
    function sig(el) { return el.tagName + "." + Array.from(el.classList).sort().join("."); }
    var groups = new Map(); // "depth|sig" -> {parent, sig, depth, hits:Set}
    hits.forEach(function (h, hi) {
      var a = h, depth = 0;
      while (a && a !== root && a.parentElement) {
        var par = a.parentElement, s = sig(a);
        var same = Array.from(par.children).filter(function (c) { return sig(c) === s; });
        if (same.length >= 2 && same.filter(function (c) { return PC.test(textOf(c)); }).length >= 2) {
          var gk = s + "@" + (groups.size + 0);
          // key on parent identity + signature
          var found = null;
          groups.forEach(function (g) { if (g.parent === par && g.sig === s) found = g; });
          if (!found) { found = { parent: par, sig: s, depth: depth, hits: new Set() }; groups.set(gk, found); }
          found.hits.add(hi);
        }
        a = par; depth++;
      }
    });
    var best = null;
    groups.forEach(function (g) {
      if (!best || g.hits.size > best.hits.size || (g.hits.size === best.hits.size && g.depth < best.depth)) best = g;
    });
    if (best) {
      var items = Array.from(best.parent.children).filter(function (c) { return sig(c) === best.sig && textOf(c); });
      return { recs: items.map(function (el) { return mkRecord(el); }), container: best.parent };
    }
    // A single result: take the nearest card-like block around the postcode.
    var h0 = hits[0];
    var card = h0.closest('article,li,tr,section,[class*="card"],[class*="result"],[class*="licen"],[class*="item"],[class*="panel"],[class*="box"],[class*="property"]');
    if (!card || card === root || (form && card.contains(form))) {
      card = h0;
      while (card.parentElement && card.parentElement !== root && !(form && card.parentElement.contains(form))) card = card.parentElement;
    }
    return { recs: [mkRecord(card)], container: card };
  }

  function extract() {
    var t = fromTables();
    return t.recs.length ? t : fromBlocks();
  }

  function pageInfo() {
    var url = new URL(location.href), q = null, page = 1;
    url.searchParams.forEach(function (v, k) {
      if (/query/i.test(k)) q = v;
      if (/(^|\[)page(\]|$)/i.test(k) && /^\d+$/.test(v)) page = parseInt(v, 10);
    });
    var pag = document.querySelector("[data-js-pagination], .pagination, nav[aria-label*=agination]");
    var next = null;
    if (pag) {
      next = Array.from(pag.querySelectorAll("a")).find(function (a) {
        return a.rel === "next" || /next|›|»|&gt;|>/i.test(textOf(a) + " " + (a.getAttribute("aria-label") || ""));
      }) || null;
      if (next && (next.classList.contains("disabled") || next.getAttribute("aria-disabled") === "true")) next = null;
    }
    if (!next) next = document.querySelector('a[rel="next"]');
    var body = "";
    Array.from(root.children).forEach(function (c) { if (!excluded(c)) body += "\n" + textOf(c); });
    // Only a short line that reads like a result count ("Showing 1 to 25 of 312 results",
    // "312 results found"), never numbers inside the results themselves.
    var total = null, NOUN = "(?:results?|records?|matches|propert(?:y|ies)|licen[cs]es?)";
    var countRes = [
      new RegExp("^(?:showing|displaying)\\b.*?\\bof\\s+(\\d[\\d,]*)(?:\\s+" + NOUN + ")?\\.?$", "i"),
      new RegExp("^(?:there (?:are|were)\\s+|we found\\s+|found\\s+|showing\\s+(?:all\\s+)?)?(\\d[\\d,]*)\\s+" + NOUN + "(?:\\s+(?:found|returned|matched?|match your search)\\w*)?\\.?$", "i"),
      new RegExp("^your search (?:returned|found|matched)\\s+(\\d[\\d,]*)\\s+" + NOUN + "\\.?$", "i"),
    ];
    body.split("\n").some(function (line) {
      line = line.trim();
      if (line.length > 90) return false;
      for (var i = 0; i < countRes.length; i++) {
        var mm = line.match(countRes[i]);
        if (mm) { total = parseInt(mm[1].replace(/,/g, ""), 10); return true; }
      }
      return false;
    });
    return {
      q: q, page: page, next: next, total: total,
      none: /no (?:matching )?(?:results|records|properties|licen[cs]es)|nothing (?:was )?found|did not (?:return|match)|\b0 results/i.test(body),
      capped: /too many|refine your search|more specific|narrow (?:your|the) search|limited to|maximum of \d+|first \d+ results/i.test(body),
    };
  }

  // ------------------------------------------------------------------ panel
  var panel, msgEl, statsEl, listEl;
  function ui() {
    var old = document.getElementById("msc-panel-host");
    if (old) old.remove();
    var hostEl = document.createElement("div");
    hostEl.id = "msc-panel-host";
    hostEl.style.cssText = "position:fixed;z-index:2147483647;right:12px;bottom:12px;max-width:calc(100vw - 24px)";
    var sh = hostEl.attachShadow({ mode: "open" });
    sh.innerHTML =
      '<style>' +
      '.p{font:13px/1.4 system-ui,-apple-system,Segoe UI,sans-serif;background:#fff;color:#111;border:2px solid #1d4ed8;border-radius:10px;box-shadow:0 6px 24px rgba(0,0,0,.25);width:340px;max-width:100%;padding:10px 12px}' +
      '.h{font-weight:700;margin:0 0 4px;display:flex;justify-content:space-between;gap:8px}.m{margin:6px 0;padding:6px 8px;background:#eff6ff;border-radius:6px}' +
      '.m.w{background:#fef3c7}.m.e{background:#fee2e2}.s{color:#444;font-size:12px}.b{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px}' +
      'button{font:inherit;font-size:12px;padding:5px 9px;border-radius:6px;border:1px solid #94a3b8;background:#f8fafc;cursor:pointer}' +
      'button.pr{background:#1d4ed8;color:#fff;border-color:#1d4ed8}.l{max-height:180px;overflow:auto;margin-top:6px;font-size:12px;display:none}' +
      '.l.o{display:block}.l span{display:inline-block;margin:1px 3px 1px 0;padding:1px 5px;border-radius:4px;background:#e2e8f0}' +
      '.l .done{background:#bbf7d0}.l .partial,.l .capped{background:#fde68a}.l .unparsed,.l .skipped{background:#fecaca}.x{border:0;background:none;font-size:15px;padding:0 2px}' +
      '</style>' +
      '<div class="p"><div class="h"><span>Register collector</span><button class="x" title="Hide">×</button></div>' +
      '<div class="s st"></div><div class="m msg"></div>' +
      '<div class="b"><button class="pr dl">Download file</button><button class="ls">Districts</button>' +
      '<button class="sk">Skip district</button><button class="rs">Start again</button></div><div class="l"></div></div>';
    document.documentElement.appendChild(hostEl);
    panel = sh;
    msgEl = sh.querySelector(".msg");
    statsEl = sh.querySelector(".st");
    listEl = sh.querySelector(".l");
    sh.querySelector(".x").onclick = function () { hostEl.remove(); };
    sh.querySelector(".ls").onclick = function () { listEl.classList.toggle("o"); };
    return sh;
  }
  function say(text, kind) { msgEl.className = "m msg" + (kind ? " " + kind : ""); msgEl.textContent = text; }

  function summary(st) {
    var ds = st.districts, keys = Object.keys(ds).filter(function (k) { return !ds[k].extra; });
    var done = keys.filter(function (k) {
      if (ds[k].status === "done") return true;
      if (ds[k].status !== "capped") return false;
      var subs = Object.keys(ds).filter(function (s) { return s.indexOf(k + " ") === 0 && ds[s].extra === "sector"; });
      return subs.length && subs.every(function (s) { return ds[s].status === "done"; });
    });
    return { total: keys.length, done: done.length, records: Object.keys(st.records).length };
  }
  function render(st) {
    var s = summary(st);
    statsEl.textContent = (st.council || "Unknown council (" + host + ")") + " · districts " + s.done + "/" + s.total +
      " · " + s.records + " licences saved";
    listEl.innerHTML = "";
    Object.keys(st.districts).forEach(function (k) {
      var d = st.districts[k], sp = document.createElement("span");
      sp.className = d.status;
      sp.textContent = k + (d.found != null ? " (" + d.found + ")" : "");
      sp.title = d.status;
      listEl.appendChild(sp);
    });
  }
  function nextTodo(st) {
    return Object.keys(st.districts).find(function (k) { return st.districts[k].status === "todo"; }) || null;
  }
  function download(st) {
    var out = Object.assign({}, st, {
      records: Object.keys(st.records).map(function (k) { return st.records[k]; }),
      exported_at: new Date().toISOString(), collector_version: VERSION, page_url: location.origin + location.pathname,
    });
    var blob = new Blob([JSON.stringify(out)], { type: "application/json" });
    var a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "register-collector-" + slug(st.host) + "-" + new Date().toISOString().slice(0, 10) + ".json";
    document.body.appendChild(a);
    a.click();
    setTimeout(function () { URL.revokeObjectURL(a.href); a.remove(); }, 2000);
  }

  // ------------------------------------------------------------------ main
  function main() {
    ui();
    if (!form || !input) {
      say("This isn't a register search page. Open the council's /public-register page.", "e");
      return;
    }
    load().then(function (st) {
      st = st || fresh();
      if (reg && !st.council) st.council = reg.council;
      var info = pageInfo(), added = 0, note = "", kind = "";
      var now = new Date().toISOString();

      if (info.q) {
        var key = norm(info.q), d = st.districts[key];
        if (!d) d = st.districts[key] = { status: "todo", extra: true };
        var ex = info.none ? { recs: [], container: null } : extract();
        ex.recs.forEach(function (r) {
          var h = hash(r.text);
          if (!st.records[h]) { r.q = key; r.page = info.page; r.captured_at = now; st.records[h] = r; added++; }
        });
        d.pages = d.pages || {};
        d.pages[info.page] = ex.recs.length;
        d.searched_at = d.searched_at || now;
        d.last_url = cleanUrl(location.href);
        if (info.total != null) d.total = info.total;
        d.found = Object.keys(st.records).filter(function (h) { return st.records[h].q === key; }).length;
        if (!ex.recs.length && !info.none) {
          d.status = "unparsed";
          if (st.samples.length < 6) st.samples.push({ q: key, url: d.last_url, html: root.innerHTML.slice(0, 60000) });
          note = "Couldn't read any results on this page. A copy is saved in the file for Claude to look at. " +
                 "Carry on with the next district.";
          kind = "e";
        } else {
          if (ex.container && st.samples.length < 3) st.samples.push({ q: key, url: d.last_url, html: ex.container.outerHTML.slice(0, 40000) });
          var short = d.total != null && !info.next && d.found < d.total;
          if (info.next) d.status = "partial";
          else if (info.capped || short) {
            d.status = "capped";
            if (!/\s/.test(key) && d.extra !== true) {
              for (var i = 0; i <= 9; i++) {
                var sk = key + " " + i;
                if (!st.districts[sk]) st.districts[sk] = { status: "todo", extra: "sector" };
              }
              note = key + " has more results than the site shows at once, so its sectors (" + key + " 0 to " + key + " 9) were added. ";
              kind = "w";
            }
          } else d.status = "done";
          note = "Saved " + added + " new from " + key + (info.page > 1 ? " page " + info.page : "") + ". " + note;
        }
      }

      save(st).then(function () {
        render(st);
        if (info.next) {
          info.next.focus();
          info.next.style.outline = "4px solid #f59e0b";
          info.next.scrollIntoView({ block: "center" });
          say(note + "More pages: press Enter or click the highlighted Next.", kind);
          return;
        }
        var nt = nextTodo(st);
        if (nt) {
          input.value = nt;
          input.focus();
          say(note + "Next district " + nt + " is filled in: press Enter (or click Search).", kind);
        } else {
          var s = summary(st);
          say(note + (s.done === s.total
            ? "All " + s.total + " districts done. Click Download file and drop it in data/inbox (or leave it in Downloads)."
            : "No districts left to search, but " + (s.total - s.done) + " aren't complete (open Districts). Click Download file when finished."),
            s.done === s.total ? "" : "w");
        }
      }).catch(function (e) {
        render(st);
        say("Couldn't save (" + e + "). Storage may be full: click Download file now, then Start again.", "e");
      });

      panel.querySelector(".dl").onclick = function () { download(st); };
      panel.querySelector(".sk").onclick = function () {
        var k = info.q && st.districts[norm(info.q)] && st.districts[norm(info.q)].status !== "done" ? norm(info.q) : nextTodo(st);
        if (!k) return;
        st.districts[k].status = "skipped";
        save(st).then(function () {
          render(st);
          var nt = nextTodo(st);
          if (nt) { input.value = nt; input.focus(); }
          say("Skipped " + k + " (the file will show it as incomplete)." + (nt ? " Next: " + nt + "." : ""), "w");
        });
      };
      var armed = false;
      panel.querySelector(".rs").onclick = function (ev) {
        if (!armed) { armed = true; ev.target.textContent = "Click again to wipe"; setTimeout(function () { armed = false; ev.target.textContent = "Start again"; }, 4000); return; }
        st = fresh();
        save(st).then(function () { render(st); input.value = nextTodo(st) || ""; say("Started again. Press Enter to search " + input.value + ".", ""); });
      };
    });
  }

  if (!reg && !/\/public-register/.test(location.pathname)) {
    ui();
    say("Open a council's Metastreet /public-register page first.", "e");
    return;
  }
  main();
})();
