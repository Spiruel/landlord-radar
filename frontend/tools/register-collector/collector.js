/*
 * Landlord Radar register collector.
 *
 * Runs on a council's register search page: Metastreet (/public-register) or a
 * Tascomi licensing portal (/registers/index.html?fa=licence_register). As a Chrome
 * extension it runs on every page load and sends what it saves to the Register desk
 * on this computer (backend/scripts/register_desk.py); as a bookmarklet it runs when
 * clicked and you download the file yourself.
 *
 * It never submits a search or follows a result link. These registers check that a
 * person is searching (Google reCAPTCHA on Metastreet, an AWS bot check on Tascomi),
 * so you press Search or Next each time, and solve any challenge the site shows.
 * Everything else is done for you: the results on screen are saved and
 * deduplicated, the next postcode district (and licence type) is filled in, progress
 * is tracked, and when a council is complete it goes to the desk to be loaded and
 * the next council opens.
 */
(function () {
  "use strict";
  if (typeof window.__mscCleanup === "function") {
    try { window.__mscCleanup(); } catch (e) {}
  }
  var cleanups = [];
  function onCleanup(fn) { cleanups.push(fn); }
  window.__mscCleanup = function () {
    while (cleanups.length) {
      try { cleanups.pop()(); } catch (e) {}
    }
  };
  var VERSION = "1.3.2";
  var REGS = typeof MSC_REGISTERS !== "undefined" ? MSC_REGISTERS : (window.MSC_REGISTERS || {});
  var host = location.hostname.toLowerCase();
  var reg = REGS[host] || null;
  var MODE = reg && reg.kind === "tascomi" ? "tascomi" : "metastreet";
  var KEY = "msc:" + (reg ? reg.home : host);
  var PC = /\b[A-Z]{1,2}\d[A-Z\d]?\s*\d[A-Z]{2}\b/i;
  var hasChromeStore = typeof chrome !== "undefined" && chrome.storage && chrome.storage.local;
  var hasRuntime = typeof chrome !== "undefined" && chrome.runtime && chrome.runtime.sendMessage && chrome.runtime.id;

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
    if (MODE === "metastreet") (reg ? reg.districts : []).forEach(function (d) { ds[d] = { status: "todo" }; });
    return { format: "register-collector/1", kind: MODE, host: reg ? reg.home : host, council: reg ? reg.council : null,
             started_at: new Date().toISOString(), districts: ds, types: [], records: {}, samples: [] };
  }
  function exportObj(st) {
    return Object.assign({}, st, {
      records: Object.keys(st.records).map(function (k) { return st.records[k]; }),
      exported_at: new Date().toISOString(), collector_version: VERSION, page_url: location.origin + location.pathname,
    });
  }
  function desk(msg) {
    return new Promise(function (res) {
      if (!hasRuntime) return res(null);
      try { chrome.runtime.sendMessage(msg, function (r) { void chrome.runtime.lastError; res(r || null); }); }
      catch (e) { res(null); }
    });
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
  function visible(el) { return !!(el && (el.offsetWidth || el.offsetHeight || el.getClientRects().length)); }
  function labelFor(el) {
    var l = el.id ? document.querySelector('label[for="' + (window.CSS && CSS.escape ? CSS.escape(el.id) : el.id) + '"]') : null;
    return textOf(l || el.closest("label"));
  }
  function setValue(el, v) {
    var proto = el.tagName === "SELECT" ? HTMLSelectElement.prototype : HTMLInputElement.prototype;
    var setter = Object.getOwnPropertyDescriptor(proto, "value").set;
    setter.call(el, v);
    el.dispatchEvent(new Event("input", { bubbles: true }));
    el.dispatchEvent(new Event("change", { bubbles: true }));
  }

  function getRoot() { return document.getElementById("main-content") || document.querySelector("main") || document.body; }
  function getForm() { return MODE === "metastreet" ? document.querySelector('form[name="search"]') : null; }
  function getInput() { return MODE === "metastreet" ? document.querySelector('#search_query, input[name="search[query]"]') : null; }

  function excluded(el) {
    var f = getForm();
    return (f && f.contains(el)) || (el.closest && el.closest("#msc-panel-host")) ||
      !!(el.closest && el.closest("header,footer,nav,script,style,noscript,[data-js-pagination],.pagination,.dataTables_paginate,[role=navigation],.cookie,.cookies,#cookie-banner"));
  }

  // ------------------------------------------------------------------ extraction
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

  function tableRowSig(t) {
    var body = Array.from(t.querySelectorAll("tbody tr"));
    if (!body.length) {
      var rows = Array.from(t.querySelectorAll("tr"));
      var hasHead = rows.length && rows[0].querySelector("th");
      body = hasHead ? rows.slice(1) : rows;
    }
    return hash(body.map(textOf).join("\n"));
  }

  function fromTables(scope, prevSigs) {
    var recs = [], container = null;
    var rootEl = scope || getRoot();
    if (!rootEl) return { recs: recs, container: container };
    rootEl.querySelectorAll("table").forEach(function (t) {
      if (excluded(t)) return;
      if (prevSigs && prevSigs.has(t) && prevSigs.get(t) === tableRowSig(t)) return;
      var rows = Array.from(t.querySelectorAll("tr"));
      if (!rows.length) return;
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
        cells.forEach(function (c, i) { var k = heads[i] || "column " + (i + 1); if (!(k in pairs)) pairs[k] = textOf(c); });
        var text = cells.map(textOf).join("\n");
        if (!text.replace(/\s/g, "")) return;
        recs.push(mkRecord(tr, pairs, text));
        container = t;
      });
    });
    return { recs: recs, container: container };
  }

  function fromBlocks() {
    var r = getRoot(), f = getForm();
    if (!r) return { recs: [], container: null };
    var hits = [];
    var walker = document.createTreeWalker(r, NodeFilter.SHOW_TEXT);
    var n;
    while ((n = walker.nextNode())) {
      if (PC.test(n.nodeValue) && n.parentElement && !excluded(n.parentElement)) hits.push(n.parentElement);
    }
    if (!hits.length) return { recs: [], container: null };
    function sig(el) { return el.tagName + "." + Array.from(el.classList).sort().join("."); }
    var groups = [];
    hits.forEach(function (h, hi) {
      var a = h, depth = 0;
      while (a && a !== r && a.parentElement) {
        var par = a.parentElement, s = sig(a);
        var same = Array.from(par.children).filter(function (c) { return sig(c) === s; });
        if (same.length >= 2 && same.filter(function (c) { return PC.test(textOf(c)); }).length >= 2) {
          var g = groups.find(function (x) { return x.parent === par && x.sig === s; });
          if (!g) { g = { parent: par, sig: s, depth: depth, hits: new Set() }; groups.push(g); }
          g.hits.add(hi);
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
    var h0 = hits[0];
    var card = h0.closest('article,li,tr,section,[class*="card"],[class*="result"],[class*="licen"],[class*="item"],[class*="panel"],[class*="box"],[class*="property"]');
    if (!card || card === r || (f && card.contains(f))) {
      card = h0;
      while (card.parentElement && card.parentElement !== r && !(f && card.parentElement.contains(f))) card = card.parentElement;
    }
    return { recs: [mkRecord(card)], container: card };
  }

  function extract() {
    var t = fromTables();
    return t.recs.length ? t : fromBlocks();
  }

  function bodyText() {
    var r = getRoot(), out = "";
    if (!r) return out;
    Array.from(r.children).forEach(function (c) { if (!excluded(c)) out += "\n" + textOf(c); });
    return out;
  }
  function noticeText() {
    var out = [], seen = new Set();
    function collect(rootEl) {
      if (!rootEl) return;
      var w = document.createTreeWalker(rootEl, NodeFilter.SHOW_TEXT);
      var n;
      while ((n = w.nextNode())) {
        var p = n.parentElement;
        if (!p || (p.closest && p.closest("#msc-panel-host,header,footer,nav,script,style,noscript,.cookie,.cookies,#cookie-banner"))) continue;
        var block = p.closest ? (p.closest("p,div,li,td,th,span,h1,h2,h3,h4,h5,h6,section,article,aside") || p) : p;
        if (seen.has(block)) continue;
        seen.add(block);
        var txt = textOf(p);
        if (txt) out.push(txt);
      }
    }
    collect(getRoot());
    if (!out.length && document.body && document.body !== getRoot()) collect(document.body);
    return out.join("\n");
  }
  var NONE_RE = /no (?:matching )?(?:results|records|properties|licen[cs]es)|nothing (?:was )?found|did not (?:return|match)|\b0 results/i;

  // ------------------------------------------------------------------ pagination
  function isControlDisabled(el) {
    if (!el || !visible(el) || el.disabled) return true;
    if (el.classList && el.classList.contains("disabled")) return true;
    if (el.getAttribute && el.getAttribute("aria-disabled") === "true") return true;
    if (el.closest && el.closest(".disabled, [aria-disabled='true']")) return true;
    if (el.tagName === "A") {
      var href = (el.getAttribute("href") || "").trim();
      if (!href || href === "#" || /^javascript:\s*(?:void\s*\(?0\)?|;|$)/i.test(href)) return true;
    }
    return false;
  }

  function findPagContainers(scope) {
    var rootEl = scope || document;
    var f = getForm();
    var seen = new Set(), out = [];
    var groups = [
      "[data-js-pagination], .pagination, .dataTables_paginate",
      'nav[aria-label*="agination" i], [role="navigation"]'
    ];
    groups.forEach(function (sel) {
      Array.from(rootEl.querySelectorAll(sel)).forEach(function (el) {
        if (seen.has(el) || !visible(el)) return;
        if (el.closest && el.closest("#msc-panel-host")) return;
        if (f && (f === el || f.contains(el))) return;
        seen.add(el);
        out.push(el);
      });
    });
    return out;
  }

  function detectPageAndTotal(url, containers) {
    var page = 1, totalPages = null, fromUrl = false;
    url.searchParams.forEach(function (v, k) {
      if (/(^|\[)(page|p|pg|page_?num(ber)?)(\]|$)/i.test(k) && /^\d+$/.test(v)) {
        page = parseInt(v, 10);
        fromUrl = true;
      }
    });
    if (!fromUrl) {
      var pm = url.pathname.match(/\/(?:page|public-register)\/(\d+)(?:\/|$)/i);
      if (pm) { page = parseInt(pm[1], 10); fromUrl = true; }
    }
    (containers || []).forEach(function (c) {
      var txt = textOf(c);
      var m = txt.match(/\bpage\s+(\d+)(?:\s+of\s+(\d+))?\b/i);
      if (m) {
        if (page === 1) page = parseInt(m[1], 10);
        if (m[2] && totalPages == null) totalPages = parseInt(m[2], 10);
      }
      if (page === 1) {
        var cur = c.querySelector('[aria-current="page"], .active, .current');
        var ct = textOf(cur);
        if (/^\d+$/.test(ct)) page = parseInt(ct, 10);
      }
    });
    if (page === 1) {
      var pt = document.querySelector(".pagination-page-text");
      if (pt && visible(pt)) {
        var ptm = textOf(pt).match(/\bpage\s+(\d+)(?:\s+of\s+(\d+))?\b/i);
        if (ptm) {
          page = parseInt(ptm[1], 10);
          if (ptm[2] && totalPages == null) totalPages = parseInt(ptm[2], 10);
        }
      }
    }
    return { page: page, totalPages: totalPages };
  }

  function controlLabel(el) {
    return [
      el.tagName === "INPUT" ? (el.value || "") : textOf(el),
      el.getAttribute ? (el.getAttribute("aria-label") || "") : "",
      el.getAttribute ? (el.getAttribute("title") || "") : ""
    ].join(" ").replace(/\s+/g, " ").trim();
  }

  function hrefTargetsPage(el, targetPage) {
    var dp = el.getAttribute && el.getAttribute("data-page");
    if (dp != null && String(dp).trim() === String(targetPage)) return true;
    var href = el.tagName === "A" ? (el.getAttribute("href") || "") : "";
    if (!href) return false;
    try {
      var u = new URL(href, location.href);
      var hit = false;
      u.searchParams.forEach(function (v, k) {
        if (/(^|\[)(page|p|pg|page_?num(ber)?)(\]|$)/i.test(k) && v === String(targetPage)) hit = true;
      });
      if (hit) return true;
      var pm = u.pathname.match(/\/(?:page|public-register)\/(\d+)(?:\/|$)/i);
      if (pm && parseInt(pm[1], 10) === targetPage) return true;
    } catch (e) {}
    return false;
  }

  function validPagControl(el) {
    if (isControlDisabled(el)) return false;
    if (el.closest && el.closest("#msc-panel-host")) return false;
    var f = getForm();
    if (f && f.contains(el)) return false;
    return true;
  }

  function findNextControl(scope, currentPage) {
    var containers = findPagContainers(scope);
    var nextStr = String((currentPage || 1) + 1);
    var i, controls;
    for (i = 0; i < containers.length; i++) {
      controls = Array.from(containers[i].querySelectorAll('a, button, input[type="button"], input[type="submit"]')).filter(validPagControl);
      var explicit = controls.find(function (el) {
        return el.matches('a[rel="next"], .pagination-link-next, .paginate_button.next, a.next, button.next') ||
          (el.parentElement && el.parentElement.matches && el.parentElement.matches("li.next"));
      });
      if (explicit) return explicit;
      var byText = controls.find(function (el) {
        var meta = (controlLabel(el) + " " + (el.className || "")).trim();
        if (/\b(prev|previous|back|first|last)\b/i.test(meta)) return false;
        return /\bnext\b|›|»|→|>/i.test(controlLabel(el)) || /\bnext\b/i.test(String(el.className || ""));
      });
      if (byText) return byText;
      var numbered = controls.find(function (el) {
        var txt = (el.tagName === "INPUT" ? (el.value || "") : textOf(el)).trim();
        return txt === nextStr || hrefTargetsPage(el, (currentPage || 1) + 1);
      });
      if (numbered) return numbered;
    }
    var relNext = document.querySelector('a[rel="next"]');
    return relNext && validPagControl(relNext) ? relNext : null;
  }

  function isPaginationLoading() {
    var r = getRoot();
    if (!r) return false;
    var lazy = r.querySelector("#lazyLoadPropertiesPagination");
    if (lazy && visible(lazy) && !lazy.querySelector("a, button")) return true;
    var sk = r.querySelector(".skeleton-pagination");
    if (sk && visible(sk)) return true;
    return false;
  }

  // ------------------------------------------------------------------ progress
  var INWARD_LETTERS = "ABDEFGHJLNPQRSTUWXYZ";
  function splitKey(k) { var i = k.indexOf(" · "); return i < 0 ? [k, ""] : [k.slice(0, i), k.slice(i + 3)]; }
  function childPrefixes(prefix) {
    var p = norm(prefix), i, out = [];
    if (/^[A-Z]{1,2}\d[A-Z\d]?$/.test(p)) {
      for (i = 0; i <= 9; i++) out.push(p + " " + i);
      return out;
    }
    if (/^[A-Z]{1,2}\d[A-Z\d]?\s+\d$/.test(p) || /^[A-Z]{1,2}\d[A-Z\d]?\s+\d[A-Z]$/.test(p)) {
      for (i = 0; i < INWARD_LETTERS.length; i++) out.push(p + INWARD_LETTERS.charAt(i));
      return out;
    }
    return out;
  }
  function directChildren(ds, key) {
    var p = splitKey(key), subs = [], seen = new Set();
    childPrefixes(p[0]).forEach(function (cp) {
      var sk = cp + (p[1] ? " · " + p[1] : "");
      if (ds[sk] && ds[sk].extra === "sector" && !seen.has(sk)) { seen.add(sk); subs.push(sk); }
    });
    Object.keys(ds).forEach(function (sk) {
      if (ds[sk] && ds[sk].parent === key && !seen.has(sk)) { seen.add(sk); subs.push(sk); }
    });
    return subs;
  }
  function isCovered(ds, key, seen) {
    if (!ds[key] || seen.has(key)) return false;
    seen.add(key);
    if (ds[key].status === "done") return true;
    if (ds[key].status !== "capped") return false;
    var subs = directChildren(ds, key);
    return subs.length > 0 && subs.every(function (s) { return isCovered(ds, s, seen); });
  }
  function summary(st) {
    var ds = st.districts, keys = Object.keys(ds).filter(function (k) { return !ds[k].extra; });
    var done = keys.filter(function (k) { return isCovered(ds, k, new Set()); });
    return { total: keys.length, done: done.length, records: Object.keys(st.records).length,
             complete: keys.length > 0 && done.length === keys.length };
  }
  function nextTodo(st) {
    return Object.keys(st.districts).find(function (k) { return st.districts[k].status === "todo"; }) || null;
  }
  function addSubPrefixes(st, key) {
    var p = splitKey(key);
    var children = childPrefixes(p[0]);
    if (!children.length) return false;
    children.forEach(function (cp) {
      var sk = cp + (p[1] ? " · " + p[1] : "");
      if (!st.districts[sk]) st.districts[sk] = { status: "todo", extra: "sector", parent: key };
    });
    return true;
  }
  function repairCapped(st) {
    var changed = false;
    Object.keys(st.districts).forEach(function (k) {
      var d = st.districts[k];
      if (d && d.status === "capped" && directChildren(st.districts, k).length === 0) {
        if (addSubPrefixes(st, k)) changed = true;
      }
    });
    return changed;
  }
  function storeRecords(st, key, page, recs) {
    var now = new Date().toISOString(), added = 0;
    recs.forEach(function (r) {
      var h = hash(r.text);
      if (!st.records[h]) { r.q = key; r.page = page; r.captured_at = now; st.records[h] = r; added++; }
    });
    var d = st.districts[key];
    d.found = Object.keys(st.records).filter(function (h) { return st.records[h].q === key; }).length;
    d.searched_at = d.searched_at || now;
    return added;
  }

  // ------------------------------------------------------------------ panel
  var panel, msgEl, statsEl, expEl, listEl, deskEl;
  function ui() {
    var old = document.getElementById("msc-panel-host");
    if (old) old.remove();
    var hostEl = document.createElement("div");
    hostEl.id = "msc-panel-host";
    hostEl.style.cssText = "position:fixed;z-index:2147483647;right:12px;bottom:12px;max-width:calc(100vw - 24px)";
    var sh = hostEl.attachShadow({ mode: "open" });
    sh.innerHTML =
      '<style>' +
      '.p{font:13px/1.4 system-ui,-apple-system,Segoe UI,sans-serif;background:#fff;color:#111;border:2px solid #1d4ed8;border-radius:10px;box-shadow:0 6px 24px rgba(0,0,0,.25);width:350px;max-width:100%;padding:10px 12px}' +
      '.h{font-weight:700;margin:0 0 4px;display:flex;justify-content:space-between;gap:8px}.m{margin:6px 0;padding:6px 8px;background:#eff6ff;border-radius:6px}' +
      '.m.w{background:#fef3c7}.m.e{background:#fee2e2}.m.ok{background:#dcfce7}.s{color:#444;font-size:12px}.d{color:#555;font-size:12px}' +
      '.b{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px}' +
      'button{font:inherit;font-size:12px;padding:5px 9px;border-radius:6px;border:1px solid #94a3b8;background:#f8fafc;cursor:pointer}' +
      'button.pr{background:#1d4ed8;color:#fff;border-color:#1d4ed8}.l{max-height:180px;overflow:auto;margin-top:6px;font-size:12px;display:none}' +
      '.l.o{display:block}.l span{display:inline-block;margin:1px 3px 1px 0;padding:1px 5px;border-radius:4px;background:#e2e8f0}' +
      '.l .done{background:#bbf7d0}.l .partial,.l .capped{background:#fde68a}.l .unparsed,.l .skipped{background:#fecaca}.x{border:0;background:none;font-size:15px;padding:0 2px}' +
      '</style>' +
      '<div class="p"><div class="h"><span>Register collector v' + VERSION + '</span><button class="x" title="Hide">×</button></div>' +
      '<div class="s st"></div><div class="s exp"></div><div class="m msg"></div><div class="d dk"></div>' +
      '<div class="b"><button class="pr dl">Download file</button><button class="nx" style="display:none">Next council →</button>' +
      '<button class="ls">Districts</button><button class="sk">Skip</button><button class="rs">Start again</button></div><div class="l"></div></div>';
    document.documentElement.appendChild(hostEl);
    panel = sh;
    msgEl = sh.querySelector(".msg");
    statsEl = sh.querySelector(".st");
    expEl = sh.querySelector(".exp");
    listEl = sh.querySelector(".l");
    deskEl = sh.querySelector(".dk");
    sh.querySelector(".x").onclick = function () { hostEl.remove(); };
    sh.querySelector(".ls").onclick = function () { listEl.classList.toggle("o"); };
    return sh;
  }
  function say(text, kind) { msgEl.className = "m msg" + (kind ? " " + kind : ""); msgEl.textContent = text; }
  function render(st) {
    var s = summary(st);
    statsEl.textContent = (st.council || "Unknown council (" + host + ")") + " · " + (MODE === "tascomi" ? "searches " : "districts ") +
      s.done + "/" + s.total + " · " + s.records + " licences saved";
    var exp = reg && reg.expected_hmos != null ? reg.expected_hmos : null;
    var mand = reg && reg.official_licensed != null ? reg.official_licensed : null;
    if (exp != null || mand != null) {
      expEl.style.display = "";
      expEl.textContent = (exp != null ? "Expected: ~" + Number(exp).toLocaleString("en-GB") + " HMOs" : "") +
        (mand != null ? (exp != null ? " (" : "Mandatory licensed: ") + Number(mand).toLocaleString("en-GB") + (exp != null ? " mandatory licensed)" : "") : "") +
        " · LAHS/StatsWales 2024-25";
    } else {
      expEl.textContent = "";
      expEl.style.display = "none";
    }
    listEl.innerHTML = "";
    Object.keys(st.districts).forEach(function (k) {
      var d = st.districts[k], sp = document.createElement("span");
      sp.className = d.status;
      sp.textContent = k + (d.found != null ? " (" + d.found + ")" : "");
      sp.title = d.status;
      listEl.appendChild(sp);
    });
  }
  function download(st) {
    var blob = new Blob([JSON.stringify(exportObj(st))], { type: "application/json" });
    var a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "register-collector-" + slug(st.host) + "-" + new Date().toISOString().slice(0, 10) + ".json";
    document.body.appendChild(a);
    a.click();
    setTimeout(function () { URL.revokeObjectURL(a.href); a.remove(); }, 2000);
  }

  // Send progress to the desk; when the council is complete, open the next one.
  var leaving = null;
  function goNext(st, auto) {
    desk({ type: "next", host: st.host }).then(function (r) {
      if (!r || !r.ok) { deskEl.textContent = "Register desk isn't running (start it with scripts/register_desk.py)."; return; }
      if (!r.next) { say("Every council in the desk's list is complete. Nothing left to collect.", "ok"); return; }
      var secs = auto ? 5 : 0;
      function tick() {
        if (leaving === "stay") return;
        if (secs <= 0) { location.href = r.next.url; return; }
        say("Opening " + r.next.council + " in " + secs + "s… (click Stay here to remain)", "ok");
        secs--; leaving = setTimeout(tick, 1000);
      }
      if (auto) {
        var nx = panel.querySelector(".nx");
        nx.style.display = ""; nx.textContent = "Stay here";
        nx.onclick = function () { clearTimeout(leaving); leaving = "stay"; nx.textContent = "Next council →"; nx.onclick = function () { location.href = r.next.url; }; say("Staying. Click Next council when ready.", ""); };
      }
      tick();
    });
  }
  function sync(st, justCompleted) {
    if (!hasRuntime) { deskEl.textContent = ""; return; }
    desk({ type: "capture", capture: exportObj(st) }).then(function (r) {
      if (!r) { deskEl.textContent = ""; return; }
      if (r.offline) { deskEl.textContent = "Register desk not running: progress is kept here; Download file still works."; return; }
      if (!r.ok) { deskEl.textContent = "Desk refused the file: " + (r.error || "unknown error"); return; }
      deskEl.textContent = r.complete
        ? "Desk: council complete ✓ " + (r.ingest ? "(" + r.ingest + ")" : "")
        : "Desk: progress saved ✓ (" + (r.gaps || 0) + " still to do)";
      var nx = panel.querySelector(".nx");
      if (r.complete) {
        nx.style.display = "";
        nx.onclick = function () { goNext(st, false); };
        if (justCompleted) goNext(st, true);
      }
    });
  }

  function wireButtons(getSt, setSt, prefill, currentKey, onReset) {
    panel.querySelector(".dl").onclick = function () { download(getSt()); };
    panel.querySelector(".sk").onclick = function () {
      var st = getSt();
      var ck = currentKey();
      var k = ck && st.districts[ck] && st.districts[ck].status !== "done" ? ck : nextTodo(st);
      if (!k) return;
      st.districts[k].status = "skipped";
      if (onReset) onReset();
      save(st).then(function () { render(st); var nt = prefill(st); say("Skipped " + k + " (the council stays incomplete)." + (nt ? " Next: " + nt + "." : ""), "w"); });
    };
    var armed = false, armTimer = null;
    onCleanup(function () { clearTimeout(armTimer); });
    panel.querySelector(".rs").onclick = function (ev) {
      if (!armed) {
        armed = true; ev.target.textContent = "Click again to wipe";
        armTimer = setTimeout(function () { armed = false; ev.target.textContent = "Start again"; }, 4000);
        return;
      }
      armed = false; clearTimeout(armTimer); ev.target.textContent = "Start again";
      var st = fresh();
      setSt(st);
      if (onReset) onReset();
      save(st).then(function () { render(st); var nt = prefill(st); say("Started again." + (nt ? " Press Enter to search " + nt + "." : ""), ""); });
    };
  }

  // ------------------------------------------------------------------ Metastreet
  var ACTIVE_KEY = "msc:active:" + (reg ? reg.home : host);
  function getActiveQ() { try { return sessionStorage.getItem(ACTIVE_KEY) || ""; } catch (e) { return ""; } }
  function setActiveQ(v) { try { if (v) sessionStorage.setItem(ACTIVE_KEY, v); else sessionStorage.removeItem(ACTIVE_KEY); } catch (e) {} }

  function pageInfo(activeQuery) {
    var url = new URL(location.href), q = null;
    url.searchParams.forEach(function (v, k) {
      if (/query/i.test(k) && v.trim()) q = v;
    });
    if (!q) {
      url.searchParams.forEach(function (v, k) {
        if (/^(q|postcode|search|term)$/i.test(k) && v.trim()) q = v;
      });
    }
    var r = getRoot();
    var containers = findPagContainers(r);
    var pt = detectPageAndTotal(url, containers);
    var page = pt.page, totalPages = pt.totalPages;
    var next = findNextControl(r, page);
    var body = bodyText();
    var notice = noticeText();
    var scanText = notice ? body + "\n" + notice : body;
    var none = NONE_RE.test(scanText);
    var pagLoading = isPaginationLoading();
    var ex = none ? { recs: [], container: null } : extract();
    if (!q) {
      var hasResults = page > 1 || containers.length > 0 || pagLoading || ex.recs.length > 0 || none;
      if (hasResults) {
        var inp = getInput();
        var attrQ = inp ? inp.getAttribute("value") : null;
        if (attrQ && attrQ.trim()) q = attrQ.trim();
        else if (activeQuery) q = activeQuery;
      }
    }
    var total = null, shownCap = null, NOUN = "(?:results?|records?|matches|propert(?:y|ies)|licen[cs]es?)";
    var countRes = [
      new RegExp("(?:showing|displaying)\\b[^\\n.]{0,60}\\bof\\s+(\\d[\\d,]*)(?:\\s+" + NOUN + ")?\\b", "i"),
      new RegExp("(?:there (?:are|were)\\s+|we found\\s+|found\\s+|showing\\s+(?:all\\s+)?)?(\\d[\\d,]*)\\s+" + NOUN + "(?:\\s+(?:found|returned|matched?|match your search)\\w*)?\\b", "i"),
      new RegExp("your search (?:returned|found|matched)\\s+(\\d[\\d,]*)\\s+" + NOUN + "\\b", "i"),
    ];
    scanText.split("\n").some(function (line) {
      line = line.trim();
      if (!line || line.length > 300) return false;
      for (var i = 0; i < countRes.length; i++) {
        var mm = line.match(countRes[i]);
        if (mm) { total = parseInt(mm[1].replace(/,/g, ""), 10); return true; }
      }
      return false;
    });
    var capMatch = scanText.match(/only the first\s+(\d[\d,]*)\b|\bfirst\s+(\d[\d,]*)\s+results?\b/i);
    if (capMatch) shownCap = parseInt((capMatch[1] || capMatch[2]).replace(/,/g, ""), 10);
    var v2 = document.querySelector("[data-js-recaptcha-v2-container]");
    return {
      q: q, page: page, totalPages: totalPages, next: next, total: total, none: none, pagLoading: pagLoading, ex: ex,
      capped: /too many|refine your search|enter a more specific|narrow (?:your|the) search|limited to|maximum of \d+|only the first \d+|first \d+ results/i.test(scanText) ||
        (total != null && shownCap != null && total > shownCap),
      challenge: !!(v2 && visible(v2)),
    };
  }

  function needsHrefToken(nextEl) {
    if (!nextEl || nextEl.tagName !== "A") return false;
    if (!nextEl.closest || !nextEl.closest("[data-js-pagination]")) return false;
    var f = getForm();
    var act = f ? f.querySelector('input[type="hidden"][data-js-recaptcha-action]') : null;
    var paramName = act ? act.getAttribute("name") : null;
    if (!paramName) return false;
    try {
      var u = new URL(nextEl.getAttribute("href") || nextEl.href, location.href);
      return !u.searchParams.get(paramName);
    } catch (e) { return false; }
  }

  function runMetastreet() {
    if (!getForm() || !getInput()) { say("This isn't a register search page. Open the council's /public-register page.", "e"); return; }
    var cancelled = false;
    var lastSig = null, lastUrl = location.href, lastInfo = null;
    var hrefWaitObs = null, hrefWaitTimer = null, lazyTimer = null, procTimer = null, urlPoll = null;
    function clearWaits() {
      if (hrefWaitObs) { hrefWaitObs.disconnect(); hrefWaitObs = null; }
      clearTimeout(hrefWaitTimer); hrefWaitTimer = null;
      clearTimeout(lazyTimer); lazyTimer = null;
    }
    onCleanup(function () {
      cancelled = true;
      clearWaits();
      clearTimeout(procTimer);
      clearInterval(urlPoll);
    });

    load().then(function (st) {
      if (cancelled) return;
      st = st || fresh();
      if (reg && !st.council) st.council = reg.council;
      repairCapped(st);

      function prefill(s) {
        var inp = getInput();
        var nt = nextTodo(s);
        if (nt && inp) { inp.value = nt; inp.focus(); }
        return nt;
      }

      function focusNext(el, msg, k) {
        if (cancelled || !el || !document.contains(el)) return;
        el.focus();
        el.style.outline = "4px solid #f59e0b";
        if (el.scrollIntoView) el.scrollIntoView({ block: "center" });
        say(msg, k);
      }

      function process() {
        if (cancelled) return;
        if (!getForm() || !getInput()) return;
        var activeQ = getActiveQ();
        var info = pageInfo(activeQ);
        var ex = info.ex;
        var firstH = ex.recs.length ? hash(ex.recs[0].text) : "";
        var lastH = ex.recs.length ? hash(ex.recs[ex.recs.length - 1].text) : "";
        var nextId = info.next ? cleanUrl(info.next.getAttribute("href") || controlLabel(info.next)) : "";
        var curSig = [
          cleanUrl(location.href), info.page, info.q || "", ex.recs.length, firstH, lastH,
          info.next ? 1 : 0, nextId, info.challenge ? 1 : 0, info.none ? 1 : 0, info.pagLoading ? 1 : 0,
          info.capped ? 1 : 0, info.total == null ? "" : info.total
        ].join("|");
        if (curSig === lastSig) return;
        lastSig = curSig;
        lastUrl = location.href;
        lastInfo = info;
        clearWaits();

        var before = summary(st).complete;
        var added = 0, note = "", kind = "", justCapped = false;
        if (info.q) {
          var key = norm(info.q), d = st.districts[key];
          if (!d) d = st.districts[key] = { status: "todo", extra: true };
          added = storeRecords(st, key, info.page, ex.recs);
          d.pages = d.pages || {};
          d.pages[info.page] = ex.recs.length;
          d.last_url = cleanUrl(location.href);
          if (info.total != null) d.total = info.total;
          var canSplit = childPrefixes(splitKey(key)[0]).length > 0;
          if (info.capped && canSplit) {
            d.status = "capped";
            setActiveQ("");
            addSubPrefixes(st, key);
            justCapped = true;
            note = key + " has too many results" + (info.total ? " (" + info.total.toLocaleString("en-GB") + " total; site caps what's shown)" : "") + ", so narrower prefixes were added. ";
            kind = "w";
            note = "Saved " + added + " new from " + key + (info.page > 1 ? " page " + info.page : "") + ". " + note;
          } else if (!ex.recs.length && !info.none) {
            d.status = "unparsed";
            if (st.samples.length < 6) {
              var rEl = getRoot();
              st.samples.push({ q: key, url: d.last_url, html: (rEl ? rEl.innerHTML : "").slice(0, 60000) });
            }
            note = "Couldn't read any results on this page; a copy is kept for Claude to look at. Carry on. ";
            kind = "e";
          } else {
            if (ex.container && st.samples.length < 3) st.samples.push({ q: key, url: d.last_url, html: ex.container.outerHTML.slice(0, 40000) });
            var seenRows = Object.keys(d.pages || {}).reduce(function (acc, p) { return acc + (d.pages[p] || 0); }, 0);
            var short = d.total != null && !info.next && seenRows < d.total && d.found < d.total;
            if (info.pagLoading && !info.next) {
              if (d.status !== "done") d.status = "partial";
              setActiveQ(key);
            } else if (info.next || (info.totalPages && info.page < info.totalPages)) {
              d.status = "partial";
              setActiveQ(key);
            } else if (info.capped || short) {
              d.status = "capped";
              setActiveQ("");
              if (canSplit && addSubPrefixes(st, key)) {
                note = key + " has more results than the site shows at once, so narrower prefixes were added. ";
                kind = "w";
              }
            } else {
              d.status = "done";
              setActiveQ("");
            }
            note = "Saved " + added + " new from " + key + (info.page > 1 ? " page " + info.page : "") + ". " + note;
          }
        }

        save(st).then(function () {
          if (cancelled) return;
          render(st);
          var now = summary(st);
          sync(st, now.complete && !before);
          if (info.challenge) {
            say(note + "The site wants a check: tick \"I'm not a robot\" (and any pictures), then press Search.", "w");
            prefill(st);
            return;
          }
          if (info.pagLoading && !info.next && !justCapped) {
            say(note + "Waiting for pagination to load…", kind);
            lazyTimer = setTimeout(function () { if (!cancelled && curSig === lastSig) process(); }, 2500);
            return;
          }
          if (info.next && !justCapped) {
            var nextMsg = note + "More pages: press Enter or click the highlighted Next.";
            if (needsHrefToken(info.next)) {
              say(note + "Waiting for Next link to finish loading…", kind);
              var targetEl = info.next;
              var finishedWait = false;
              function finishHrefWait() {
                if (finishedWait) return;
                finishedWait = true;
                if (hrefWaitObs) { hrefWaitObs.disconnect(); hrefWaitObs = null; }
                clearTimeout(hrefWaitTimer); hrefWaitTimer = null;
                if (!cancelled && curSig === lastSig) focusNext(targetEl, nextMsg, kind);
              }
              hrefWaitObs = new MutationObserver(function () {
                if (!needsHrefToken(targetEl)) finishHrefWait();
              });
              hrefWaitObs.observe(targetEl, { attributes: true, attributeFilter: ["href"] });
              hrefWaitTimer = setTimeout(finishHrefWait, 3000);
            } else {
              focusNext(info.next, nextMsg, kind);
            }
            return;
          }
          var nt = prefill(st);
          if (nt) say(note + "Next " + nt + " is filled in: press Enter.", kind);
          else say(note + (now.complete
            ? "All " + now.total + " districts done." + (hasRuntime ? "" : " Click Download file and run scripts/ingest_inbox.py.")
            : (now.total - now.done) + " districts aren't complete (open Districts)."), now.complete ? "ok" : "w");
        }).catch(function (e) {
          if (cancelled) return;
          render(st);
          say("Couldn't save (" + e + "). Storage may be full: click Download file now, then Start again.", "e");
        });
      }

      function scheduleProcess() {
        if (cancelled) return;
        clearTimeout(procTimer);
        procTimer = setTimeout(process, 250);
      }

      var bodyObs = new MutationObserver(function (muts) {
        if (cancelled) return;
        var relevant = muts.some(function (m) {
          var t = m.target;
          return t && !(t.closest && t.closest("#msc-panel-host"));
        });
        if (relevant) scheduleProcess();
      });
      if (document.body) bodyObs.observe(document.body, { childList: true, subtree: true });
      onCleanup(function () { bodyObs.disconnect(); });

      function onPop() { scheduleProcess(); }
      window.addEventListener("popstate", onPop);
      onCleanup(function () { window.removeEventListener("popstate", onPop); });

      urlPoll = setInterval(function () {
        if (!cancelled && location.href !== lastUrl) {
          lastUrl = location.href;
          scheduleProcess();
        }
      }, 350);

      function onPagClick(e) {
        var t = e.target;
        if (!t || (t.closest && t.closest("#msc-panel-host"))) return;
        var ctrl = t.closest ? t.closest('a, button, input[type="button"], input[type="submit"]') : null;
        if (!ctrl) return;
        var isPag = (lastInfo && ctrl === lastInfo.next) ||
          !!(ctrl.closest && ctrl.closest('[data-js-pagination], .pagination, .dataTables_paginate, nav[aria-label*="agination" i]'));
        if (isPag && !isControlDisabled(ctrl)) {
          if (lastInfo && lastInfo.q) setActiveQ(norm(lastInfo.q));
          say("Loading next page…", "");
        }
      }
      document.addEventListener("click", onPagClick, true);
      onCleanup(function () { document.removeEventListener("click", onPagClick, true); });

      wireButtons(
        function () { return st; },
        function (s) { st = s; },
        prefill,
        function () { return lastInfo && lastInfo.q ? norm(lastInfo.q) : null; },
        function () { lastSig = null; lastInfo = null; clearWaits(); setActiveQ(""); }
      );
      process();
    });
  }

  // ------------------------------------------------------------------ Tascomi
  function tascomiEls() {
    var inputs = Array.from(document.querySelectorAll('input[type="text"],input[type="search"],input:not([type])')).filter(visible);
    var pc = inputs.find(function (i) { return /post\s*code/i.test(i.name + " " + i.id + " " + (i.placeholder || "") + " " + labelFor(i)); }) || null;
    var sels = Array.from(document.querySelectorAll("select")).filter(visible);
    var sel = sels.find(function (s) { return /licen[cs]e.?type/i.test(s.name + " " + s.id + " " + labelFor(s)); }) ||
      sels.find(function (s) { return /type/i.test(s.name + " " + s.id + " " + labelFor(s)); }) || null;
    // The search button nearest the postcode box ("Find" on Liverpool's portal).
    var btn = null, a = pc;
    while (a && !btn) {
      btn = Array.from(a.querySelectorAll ? a.querySelectorAll('button,input[type="submit"],input[type="button"],a.button,a.btn') : []).find(isSearchBtn) || null;
      a = a.parentElement;
    }
    return { pc: pc, sel: sel, btn: btn };
  }
  function isSearchBtn(b) {
    if (!b || !visible(b)) return false;
    var t = (b.textContent || "") + " " + (b.value || "") + " " + (b.name || "") + " " + (b.id || "");
    return /search|find/i.test(t) && !/clear|reset|details/i.test(t);
  }
  function typeOptions(sel) {
    if (!sel) return [];
    return Array.from(sel.options).map(function (o) { return o.text.trim(); }).filter(function (t) {
      return t && /hmo|licen|selective|additional|mandatory|257/i.test(t) && !/^(please|select|choose|all|any)\b/i.test(t);
    });
  }
  function searchValue(d) {
    // "L1" would also match L10-L19; a trailing space keeps it to L1.
    var longer = (reg ? reg.districts : []).some(function (o) { return o !== d && o.indexOf(d) === 0 && /\d/.test(o.charAt(d.length)); });
    return longer ? d + " " : d;
  }

  function runTascomi() {
    var els = tascomiEls();
    function fresh_els() { var e = tascomiEls(); if (e.pc) els = e; return els; } // the portal redraws the form after each search
    if (!els.pc) { say("Can't find the postcode box on this page. Open the licence register search (" + (reg ? reg.url : "") + ").", "e"); return; }
    var cancelled = false, timer = null;
    onCleanup(function () { cancelled = true; clearTimeout(timer); });

    load().then(function (st) {
      if (cancelled) return;
      st = st || fresh();
      repairCapped(st);
      if (!st.types || !st.types.length) st.types = (reg && reg.types && reg.types.length) ? reg.types.slice() : typeOptions(els.sel);
      if (els.sel && !st.types.length) { say("Couldn't find the licence type list on this page.", "e"); return; }
      var types = st.types.length ? st.types : [""];
      (reg ? reg.districts : []).forEach(function (d) {
        types.forEach(function (t) {
          var k = d + (t ? " · " + t : "");
          if (!st.districts[k]) st.districts[k] = { status: "todo" };
        });
      });
      var pending = null, active = null, prevSigs = new WeakMap(), before = summary(st).complete;
      var FAIL_RE = /gateway|time-?d? ?out|\b50[234]\b|error (?:has )?occurred|something went wrong|try again later/i;

      function snapshotTables() {
        document.querySelectorAll("table").forEach(function (t) { prevSigs.set(t, tableRowSig(t)); });
      }
      function prefill(s) {
        var nt = nextTodo(s);
        if (!nt) return null;
        fresh_els();
        var p = splitKey(nt);
        setValue(els.pc, searchValue(p[0]));
        if (els.sel && p[1]) {
          var opt = Array.from(els.sel.options).find(function (o) { return o.text.trim() === p[1]; });
          if (opt) setValue(els.sel, opt.value);
        }
        (els.btn || els.pc).focus();
        return nt;
      }
      function currentKey() {
        fresh_els();
        var t = els.sel && els.sel.selectedOptions[0] ? els.sel.selectedOptions[0].text.trim() : "";
        return norm(els.pc.value) + (t && st.types.length ? " · " + t : "");
      }
      function started() {
        if (pending && Date.now() - pending.at < 1500) return; // one press, several events
        // Results already on screen belong to the previous search.
        active = null;
        snapshotTables();
        pending = { key: currentKey(), page: 1, at: Date.now(), added: "", isPage: false };
        if (!st.districts[pending.key]) st.districts[pending.key] = { status: "todo", extra: true };
        say("Searching " + pending.key + "… this portal can take up to a minute.", "");
      }
      function isPagControl(el) {
        if (!active || !el || (el.closest && el.closest("#msc-panel-host")) || isSearchBtn(el)) return false;
        if (isControlDisabled(el)) return false;
        if (el === findNextControl(document.body, active.page)) return true;
        return !!(el.closest && el.closest('[data-js-pagination], .pagination, .dataTables_paginate, nav[aria-label*="agination" i]'));
      }
      function pagStarted() {
        if (!active) return;
        if (pending && Date.now() - pending.at < 600) return;
        snapshotTables();
        var nextPage = (active.page || 1) + 1;
        pending = { key: active.key, page: nextPage, at: Date.now(), added: "", isPage: true };
        say("Loading " + active.key + " page " + nextPage + "…", "");
        clearTimeout(timer);
        timer = setTimeout(finish, 450);
      }

      function onDocClick(e) {
        var b = e.target && e.target.closest && e.target.closest('button,input[type="submit"],input[type="button"],a');
        if (!b || (b.closest && b.closest("#msc-panel-host"))) return;
        if (isSearchBtn(b)) { started(); return; }
        if (isPagControl(b)) pagStarted();
      }
      function onDocSubmit() { started(); }
      function onDocKeydown(e) {
        if (e.key !== "Enter") return;
        if (e.target === fresh_els().pc) { started(); return; }
        var b = e.target && e.target.closest && e.target.closest('button,input[type="submit"],input[type="button"],a');
        if (b && isPagControl(b)) pagStarted();
      }
      document.addEventListener("click", onDocClick, true);
      document.addEventListener("submit", onDocSubmit, true);
      document.addEventListener("keydown", onDocKeydown, true);
      onCleanup(function () {
        document.removeEventListener("click", onDocClick, true);
        document.removeEventListener("submit", onDocSubmit, true);
        document.removeEventListener("keydown", onDocKeydown, true);
      });

      function finish() {
        if (cancelled || !pending) return;
        var ex = fromTables(document.body, prevSigs); // only tables added or changed since the search/page began
        var none = !ex.recs.length && NONE_RE.test(pending.added);
        var failed = !ex.recs.length && FAIL_RE.test(pending.added);
        if (!ex.recs.length && !none && !failed) return; // still loading
        var key = pending.key, pageNum = pending.page || 1, d = st.districts[key];
        pending = null;
        var added = storeRecords(st, key, pageNum, ex.recs), note, kind = "";
        d.pages = d.pages || {};
        d.pages[pageNum] = ex.recs.length;
        var nextCtrl = null;
        if (failed) {
          active = null;
          d.status = "capped";
          note = key + " timed out on the council's side (too many licences in one search), so narrower prefixes were added. ";
          if (d.extra !== true) addSubPrefixes(st, key);
          kind = "w";
        } else if (none) {
          active = null;
          d.status = "done";
          note = "Saved " + added + " new from " + key + " (no licences). ";
        } else {
          if (ex.container && st.samples.length < 3) st.samples.push({ q: key, url: location.href, html: ex.container.outerHTML.slice(0, 40000) });
          nextCtrl = findNextControl(document.body, pageNum);
          if (nextCtrl) {
            active = { key: key, page: pageNum };
            d.status = "partial";
          } else {
            active = null;
            d.status = "done";
          }
          note = "Saved " + added + " new from " + key + (pageNum > 1 ? " page " + pageNum : "") + ". ";
        }
        save(st).then(function () {
          if (cancelled) return;
          render(st);
          var now = summary(st);
          sync(st, now.complete && !before);
          before = now.complete;
          if (nextCtrl && document.contains(nextCtrl)) {
            nextCtrl.focus();
            nextCtrl.style.outline = "4px solid #f59e0b";
            if (nextCtrl.scrollIntoView) nextCtrl.scrollIntoView({ block: "center" });
            say(note + "More pages: press Enter or click the highlighted Next.", kind);
            return;
          }
          var nt = prefill(st);
          say(note + (nt ? "Next " + nt + " is filled in: press Enter (or click the search button)."
            : (now.complete ? "All searches done." : (now.total - now.done) + " searches aren't complete (open Districts).")), nt ? kind : (now.complete ? "ok" : "w"));
        });
      }
      var obs = new MutationObserver(function (muts) {
        if (cancelled || !pending) return;
        var touched = false;
        muts.forEach(function (m) {
          if (m.target && m.target.closest && m.target.closest("#msc-panel-host")) return;
          touched = true;
          m.addedNodes.forEach(function (n) {
            if (n.nodeType === 1 && !(n.closest && n.closest("#msc-panel-host"))) pending.added += "\n" + textOf(n).slice(0, 4000);
            else if (n.nodeType === 3) pending.added += " " + n.nodeValue;
          });
          if (m.type === "characterData" && m.target && m.target.nodeValue) pending.added += " " + m.target.nodeValue;
        });
        if (!touched) return;
        clearTimeout(timer);
        timer = setTimeout(finish, 900);
      });
      if (document.body) obs.observe(document.body, { childList: true, subtree: true, characterData: true });
      onCleanup(function () { obs.disconnect(); });

      save(st).then(function () {
        if (cancelled) return;
        render(st);
        sync(st, false);
        var nt = prefill(st);
        var s = summary(st);
        say(nt ? "Next " + nt + " is filled in: press Enter (or click the search button). Each search can take up to a minute."
          : (s.complete ? "All searches done." : "Nothing left to search, but some searches aren't complete."), nt ? "" : (s.complete ? "ok" : "w"));
      });
      wireButtons(
        function () { return st; },
        function (s) { st = s; },
        prefill,
        function () { return pending ? pending.key : (active ? active.key : null); },
        function () { pending = null; active = null; prevSigs = new WeakMap(); }
      );
    });
  }

  // ------------------------------------------------------------------ start
  ui();
  if (!reg && !/\/public-register/.test(location.pathname)) {
    say("Open a council's register search page first (see the Register desk or the admin page).", "e");
    return;
  }
  if (MODE === "tascomi") runTascomi(); else runMetastreet();
})();
