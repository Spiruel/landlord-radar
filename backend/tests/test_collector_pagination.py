"""Automated JS tests for multi-page pagination in frontend/tools/register-collector.

Runs the real registers.js + collector.js scripts inside Node against an in-memory
DOM + chrome.storage.local + MutationObserver harness (zero network access).
"""

import os
import pathlib
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
REGISTERS_JS = ROOT / "frontend" / "tools" / "register-collector" / "registers.js"
COLLECTOR_JS = ROOT / "frontend" / "tools" / "register-collector" / "collector.js"

NODE_HARNESS = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const registersSrc = fs.readFileSync(process.env.REGISTERS_JS, "utf8");
const collectorSrc = fs.readFileSync(process.env.COLLECTOR_JS, "utf8");

// Minimal in-memory DOM + CSS selector + MutationObserver + HTML parser harness.
function splitTopLevel(str, sep) {
  const out = [];
  let cur = "", depthParen = 0, depthBracket = 0, quote = null;
  for (let i = 0; i < str.length; i++) {
    const ch = str[i];
    if (quote) {
      cur += ch;
      if (ch === quote && str[i - 1] !== "\\") quote = null;
      continue;
    }
    if (ch === '"' || ch === "'") { quote = ch; cur += ch; continue; }
    if (ch === "(") depthParen++;
    else if (ch === ")") depthParen = Math.max(0, depthParen - 1);
    else if (ch === "[") depthBracket++;
    else if (ch === "]") depthBracket = Math.max(0, depthBracket - 1);
    if (ch === sep && depthParen === 0 && depthBracket === 0) {
      out.push(cur.trim());
      cur = "";
    } else {
      cur += ch;
    }
  }
  if (cur.trim()) out.push(cur.trim());
  return out;
}

function tokenizeCompound(compound) {
  const tokens = [];
  let i = 0;
  while (i < compound.length) {
    if (compound[i] === "#") {
      i++;
      const m = compound.slice(i).match(/^[A-Za-z0-9_-]+/);
      tokens.push({ type: "id", value: m[0] });
      i += m[0].length;
    } else if (compound[i] === ".") {
      i++;
      const m = compound.slice(i).match(/^[A-Za-z0-9_-]+/);
      tokens.push({ type: "class", value: m[0] });
      i += m[0].length;
    } else if (compound[i] === "[") {
      const end = compound.indexOf("]", i);
      const inside = compound.slice(i + 1, end).trim();
      const am = inside.match(/^([^\s=~*^$|]+)\s*(?:([*^$|~]?=)\s*(?:"([^"]*)"|'([^']*)'|([^\s\]]+))(?:\s+(i))?)?$/i);
      tokens.push({
        type: "attr",
        name: am[1].toLowerCase(),
        op: am[2] || null,
        value: am[3] ?? am[4] ?? am[5] ?? null,
        ci: Boolean(am[6]),
      });
      i = end + 1;
    } else if (compound.slice(i, i + 5) === ":not(") {
      let d = 1, j = i + 5;
      while (j < compound.length && d > 0) {
        if (compound[j] === "(") d++;
        else if (compound[j] === ")") d--;
        j++;
      }
      tokens.push({ type: "not", sel: compound.slice(i + 5, j - 1) });
      i = j;
    } else {
      const m = compound.slice(i).match(/^[A-Za-z0-9_*-]+/);
      if (m) {
        tokens.push({ type: "tag", value: m[0].toLowerCase() });
        i += m[0].length;
      } else {
        i++;
      }
    }
  }
  return tokens;
}

function matchCompound(el, compound) {
  if (!el || el.nodeType !== 1) return false;
  const tokens = tokenizeCompound(compound);
  for (const tok of tokens) {
    if (tok.type === "tag") {
      if (tok.value !== "*" && el.tagName.toLowerCase() !== tok.value) return false;
    } else if (tok.type === "id") {
      if (el.id !== tok.value) return false;
    } else if (tok.type === "class") {
      if (!el.classList.contains(tok.value)) return false;
    } else if (tok.type === "not") {
      if (matchesSelector(el, tok.sel)) return false;
    } else if (tok.type === "attr") {
      const has = el._attrs.has(tok.name);
      if (!tok.op) { if (!has) return false; continue; }
      if (!has) return false;
      let actual = String(el._attrs.get(tok.name) ?? "");
      let want = String(tok.value ?? "");
      if (tok.ci) { actual = actual.toLowerCase(); want = want.toLowerCase(); }
      if (tok.op === "=" && actual !== want) return false;
      if (tok.op === "*=" && !actual.includes(want)) return false;
      if (tok.op === "^=" && !actual.startsWith(want)) return false;
      if (tok.op === "$=" && !actual.endsWith(want)) return false;
      if (tok.op === "~=" && !actual.split(/\s+/).includes(want)) return false;
    }
  }
  return true;
}

function parseComplexSelector(sel) {
  // Split combinators ('>' or whitespace) outside [] and ().
  const parts = [];
  let cur = "", depthP = 0, depthB = 0, q = null;
  for (let i = 0; i < sel.length; i++) {
    const ch = sel[i];
    if (q) { cur += ch; if (ch === q) q = null; continue; }
    if (ch === '"' || ch === "'") { q = ch; cur += ch; continue; }
    if (ch === "(") depthP++;
    else if (ch === ")") depthP = Math.max(0, depthP - 1);
    else if (ch === "[") depthB++;
    else if (ch === "]") depthB = Math.max(0, depthB - 1);
    if (depthP === 0 && depthB === 0 && (ch === ">" || /\s/.test(ch))) {
      if (cur) { parts.push(cur); cur = ""; }
      if (ch === ">") parts.push(">");
      else if (parts.length && parts[parts.length - 1] !== ">" && parts[parts.length - 1] !== " ") parts.push(" ");
    } else {
      cur += ch;
    }
  }
  if (cur) parts.push(cur);
  // Collapse ' ' around '>'
  const clean = [];
  for (const p of parts) {
    if (p === " " && (clean[clean.length - 1] === ">" || !clean.length)) continue;
    if (p === ">" && clean[clean.length - 1] === " ") clean.pop();
    clean.push(p);
  }
  if (clean[clean.length - 1] === " ") clean.pop();
  return clean;
}

function matchComplex(el, parts, idx) {
  if (idx < 0) return true;
  if (!el || el.nodeType !== 1) return false;
  if (!matchCompound(el, parts[idx])) return false;
  if (idx === 0) return true;
  const comb = parts[idx - 1];
  if (comb === ">") return matchComplex(el.parentElement, parts, idx - 2);
  let anc = el.parentElement;
  while (anc) {
    if (matchComplex(anc, parts, idx - 2)) return true;
    anc = anc.parentElement;
  }
  return false;
}

function matchesSelector(el, selector) {
  if (!el || el.nodeType !== 1) return false;
  for (const single of splitTopLevel(selector, ",")) {
    const parts = parseComplexSelector(single);
    if (parts.length && matchComplex(el, parts, parts.length - 1)) return true;
  }
  return false;
}

function parseHTML(doc, html) {
  const nodes = [];
  const stack = [];
  const VOID = new Set(["area","base","br","col","embed","hr","img","input","link","meta","param","source","track","wbr"]);
  const tagRe = /<!--[\s\S]*?-->|<\/([A-Za-z0-9-]+)\s*>|<([A-Za-z0-9-]+)((?:\s+[^\s=/>]+(?:\s*=\s*(?:"[^"]*"|'[^']*'|[^\s"'>]+))?)*)\s*(\/?)>/g;
  let last = 0, m;
  function appendParsed(node) {
    if (stack.length) stack[stack.length - 1]._appendRaw(node);
    else nodes.push(node);
  }
  while ((m = tagRe.exec(html)) !== null) {
    if (m.index > last) {
      const txt = html.slice(last, m.index).replace(/&amp;/g, "&").replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&quot;/g, '"');
      if (txt) appendParsed(new FakeText(doc, txt));
    }
    last = tagRe.lastIndex;
    if (m[0].startsWith("<!--")) continue;
    if (m[1]) {
      const closeTag = m[1].toLowerCase();
      for (let k = stack.length - 1; k >= 0; k--) {
        if (stack[k].tagName.toLowerCase() === closeTag) { stack.length = k; break; }
      }
      continue;
    }
    const tag = m[2].toLowerCase();
    const attrs = m[3] || "";
    const selfClose = Boolean(m[4]) || VOID.has(tag);
    const el = doc.createElement(tag);
    const attrRe = /([^\s=/>]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'>]+)))?/g;
    let am;
    while ((am = attrRe.exec(attrs)) !== null) {
      const k = am[1].toLowerCase();
      const v = (am[2] ?? am[3] ?? am[4] ?? "").replace(/&amp;/g, "&").replace(/&quot;/g, '"');
      el._setAttrRaw(k, v);
    }
    appendParsed(el);
    if (!selfClose && tag !== "style" && tag !== "script") stack.push(el);
    else if (!selfClose && (tag === "style" || tag === "script")) {
      const endTagRe = new RegExp(`</${tag}\\s*>`, "i");
      const rest = html.slice(last);
      const em = endTagRe.exec(rest);
      if (em) {
        if (em.index > 0) el._appendRaw(new FakeText(doc, rest.slice(0, em.index)));
        last += em.index + em[0].length;
        tagRe.lastIndex = last;
      }
    }
  }
  if (last < html.length) {
    const txt = html.slice(last);
    if (txt) appendParsed(new FakeText(doc, txt));
  }
  return nodes;
}

class FakeNode {
  constructor(doc, nodeType) {
    this.ownerDocument = doc;
    this.nodeType = nodeType;
    this.parentNode = null;
    this.childNodes = [];
  }
  get parentElement() { return this.parentNode && this.parentNode.nodeType === 1 ? this.parentNode : null; }
  get nextElementSibling() {
    if (!this.parentNode) return null;
    const ch = this.parentNode.children;
    const i = ch.indexOf(this);
    return i >= 0 && i + 1 < ch.length ? ch[i + 1] : null;
  }
  get nextSibling() {
    if (!this.parentNode) return null;
    const ch = this.parentNode.childNodes;
    const i = ch.indexOf(this);
    return i >= 0 && i + 1 < ch.length ? ch[i + 1] : null;
  }
  get children() { return this.childNodes.filter((n) => n.nodeType === 1); }
  get firstChild() { return this.childNodes[0] || null; }
  remove() {
    if (!this.parentNode) return;
    const p = this.parentNode;
    const idx = p.childNodes.indexOf(this);
    if (idx >= 0) p.childNodes.splice(idx, 1);
    this.parentNode = null;
    p._notify({ type: "childList", target: p, addedNodes: [], removedNodes: [this] });
  }
  _appendRaw(node) {
    node.parentNode = this;
    this.childNodes.push(node);
    return node;
  }
  appendChild(node) {
    if (node.parentNode) node.remove();
    node.parentNode = this;
    this.childNodes.push(node);
    this._notify({ type: "childList", target: this, addedNodes: [node], removedNodes: [] });
    return node;
  }
  insertBefore(node, ref) {
    if (!ref) return this.appendChild(node);
    if (node.parentNode) node.remove();
    const idx = this.childNodes.indexOf(ref);
    if (idx < 0) return this.appendChild(node);
    node.parentNode = this;
    this.childNodes.splice(idx, 0, node);
    this._notify({ type: "childList", target: this, addedNodes: [node], removedNodes: [] });
    return node;
  }
  contains(other) {
    let cur = other;
    while (cur) { if (cur === this) return true; cur = cur.parentNode; }
    return false;
  }
  _notify(rec) {
    this.ownerDocument._dispatchMutation(rec);
  }
}

class FakeText extends FakeNode {
  constructor(doc, value) {
    super(doc, 3);
    this._val = String(value);
  }
  get nodeValue() { return this._val; }
  set nodeValue(v) {
    this._val = String(v);
    this._notify({ type: "characterData", target: this, addedNodes: [], removedNodes: [] });
  }
  get textContent() { return this._val; }
}

class FakeElement extends FakeNode {
  constructor(doc, tagName) {
    super(doc, 1);
    this.tagName = tagName.toUpperCase();
    this._attrs = new Map();
    this.style = { cssText: "", display: "", outline: "" };
    this.shadowRoot = null;
    this._listeners = new Map();
    this._propValue = null;
    this._selectedIdx = 0;
    const self = this;
    this.classList = {
      contains: (c) => self._classNames().includes(c),
      add: (...cs) => {
        const s = new Set(self._classNames());
        cs.forEach((c) => s.add(c));
        self._setAttrRaw("class", Array.from(s).join(" "));
      },
      remove: (...cs) => {
        const drop = new Set(cs);
        self._setAttrRaw("class", self._classNames().filter((c) => !drop.has(c)).join(" "));
      },
      toggle: (c, force) => {
        const has = self._classNames().includes(c);
        const on = force !== undefined ? force : !has;
        if (on) self.classList.add(c); else self.classList.remove(c);
        return on;
      },
      [Symbol.iterator]: function* () { yield* self._classNames(); },
    };
  }
  _classNames() {
    return (this._attrs.get("class") || "").split(/\s+/).filter(Boolean);
  }
  _setAttrRaw(k, v) {
    k = k.toLowerCase();
    this._attrs.set(k, String(v));
  }
  setAttribute(k, v) {
    k = k.toLowerCase();
    this._attrs.set(k, String(v));
    this._notify({ type: "attributes", target: this, attributeName: k, addedNodes: [], removedNodes: [] });
  }
  getAttribute(k) {
    k = k.toLowerCase();
    return this._attrs.has(k) ? this._attrs.get(k) : null;
  }
  hasAttribute(k) { return this._attrs.has(k.toLowerCase()); }
  get id() { return this._attrs.get("id") || ""; }
  set id(v) { this.setAttribute("id", v); }
  get className() { return this._attrs.get("class") || ""; }
  set className(v) { this.setAttribute("class", v); }
  get name() { return this._attrs.get("name") || ""; }
  get rel() { return this._attrs.get("rel") || ""; }
  get type() { return this._attrs.get("type") || ""; }
  get placeholder() { return this._attrs.get("placeholder") || ""; }
  get disabled() { return this._attrs.has("disabled"); }
  set disabled(v) { if (v) this.setAttribute("disabled", ""); else { this._attrs.delete("disabled"); } }
  get href() {
    const raw = this._attrs.get("href");
    if (raw == null) return "";
    if (/^[a-z]+:/i.test(raw)) return raw;
    try { return new URL(raw, this.ownerDocument._win.location.href).toString(); } catch { return raw; }
  }
  set href(v) { this.setAttribute("href", v); }
  get value() {
    if (this.tagName === "SELECT") {
      const opt = this.options[this._selectedIdx];
      return opt ? opt.value : "";
    }
    return this._propValue !== null ? this._propValue : (this._attrs.get("value") || "");
  }
  set value(v) {
    if (this.tagName === "SELECT") {
      const opts = this.options;
      const idx = opts.findIndex((o) => o.value === String(v));
      if (idx >= 0) this._selectedIdx = idx;
      return;
    }
    this._propValue = String(v);
  }
  get options() { return this.querySelectorAll("option"); }
  get selectedOptions() {
    const opts = this.options;
    return opts[this._selectedIdx] ? [opts[this._selectedIdx]] : [];
  }
  get text() { return this.textContent; }
  get textContent() {
    return this.childNodes.map((n) => n.textContent).join("");
  }
  set textContent(v) {
    const removed = this.childNodes.slice();
    this.childNodes = [];
    const t = new FakeText(this.ownerDocument, v);
    t.parentNode = this;
    this.childNodes.push(t);
    this._notify({ type: "childList", target: this, addedNodes: [t], removedNodes: removed });
  }
  get innerText() {
    if (this.nodeType === 3) return this._val;
    const tag = this.tagName;
    const parts = this.childNodes.map((n) => n.nodeType === 3 ? n._val : n.innerText);
    const joined = parts.join("");
    if (tag === "BR") return "\n";
    if (["TR","DIV","P","LI","DT","DD","SECTION","ARTICLE","H1","H2","H3","H4","H5","H6"].includes(tag)) return joined + "\n";
    if (tag === "TD" || tag === "TH") return joined + " ";
    return joined;
  }
  get innerHTML() {
    return this.childNodes.map((n) => n.nodeType === 3 ? n._val : n.outerHTML).join("");
  }
  set innerHTML(html) {
    const removed = this.childNodes.slice();
    this.childNodes = [];
    const parsed = parseHTML(this.ownerDocument, String(html));
    parsed.forEach((n) => { n.parentNode = this; this.childNodes.push(n); });
    this._notify({ type: "childList", target: this, addedNodes: parsed, removedNodes: removed });
  }
  get outerHTML() {
    const attrs = Array.from(this._attrs.entries()).map(([k, v]) => ` ${k}="${v}"`).join("");
    return `<${this.tagName.toLowerCase()}${attrs}>${this.innerHTML}</${this.tagName.toLowerCase()}>`;
  }
  get offsetWidth() { return this.style.display === "none" || this.classList.contains("hidden") ? 0 : 100; }
  get offsetHeight() { return this.offsetWidth ? 20 : 0; }
  getClientRects() { return this.offsetWidth ? [{ width: 100, height: 20 }] : []; }
  focus() { this.ownerDocument.activeElement = this; }
  scrollIntoView() {}
  attachShadow() {
    const sr = new FakeElement(this.ownerDocument, "shadow-root");
    this.shadowRoot = sr;
    return sr;
  }
  matches(sel) { return matchesSelector(this, sel); }
  closest(sel) {
    let cur = this;
    while (cur && cur.nodeType === 1) {
      if (matchesSelector(cur, sel)) return cur;
      cur = cur.parentElement;
    }
    return null;
  }
  querySelectorAll(sel) {
    const out = [];
    function walk(node) {
      for (const ch of node.children) {
        if (matchesSelector(ch, sel)) out.push(ch);
        walk(ch);
      }
    }
    walk(this);
    return out;
  }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
  addEventListener(ev, fn, cap) {
    const key = ev + ":" + (cap ? "1" : "0");
    if (!this._listeners.has(key)) this._listeners.set(key, []);
    this._listeners.get(key).push(fn);
  }
  removeEventListener(ev, fn, cap) {
    const key = ev + ":" + (cap ? "1" : "0");
    const arr = this._listeners.get(key) || [];
    this._listeners.set(key, arr.filter((f) => f !== fn));
  }
  dispatchEvent(ev) {
    ev.target = ev.target || this;
    const chain = [];
    let cur = this;
    while (cur) { chain.push(cur); cur = cur.parentNode; }
    chain.push(this.ownerDocument);
    for (let i = chain.length - 1; i >= 0; i--) {
      const fns = (chain[i]._listeners && chain[i]._listeners.get(ev.type + ":1")) || [];
      fns.slice().forEach((f) => f(ev));
    }
    for (let i = 0; i < chain.length; i++) {
      const fns = (chain[i]._listeners && chain[i]._listeners.get(ev.type + ":0")) || [];
      fns.slice().forEach((f) => f(ev));
      if (!ev.bubbles) break;
    }
  }
  click() {
    if (this.onclick) this.onclick({ target: this });
    this.dispatchEvent({ type: "click", bubbles: true, target: this });
  }
}

class FakeHTMLInputElement extends FakeElement {}
class FakeHTMLSelectElement extends FakeElement {}
Object.defineProperty(FakeHTMLInputElement.prototype, "value", Object.getOwnPropertyDescriptor(FakeElement.prototype, "value"));
Object.defineProperty(FakeHTMLSelectElement.prototype, "value", Object.getOwnPropertyDescriptor(FakeElement.prototype, "value"));

class FakeDocument {
  constructor(win) {
    this._win = win;
    this._listeners = new Map();
    this._observers = new Set();
    this.activeElement = null;
    this.documentElement = new FakeElement(this, "html");
    this.head = new FakeElement(this, "head");
    this.body = new FakeElement(this, "body");
    this.documentElement._appendRaw(this.head);
    this.documentElement._appendRaw(this.body);
  }
  createElement(tag) {
    tag = String(tag).toLowerCase();
    if (tag === "input") return new FakeHTMLInputElement(this, tag);
    if (tag === "select") return new FakeHTMLSelectElement(this, tag);
    return new FakeElement(this, tag);
  }
  getElementById(id) {
    return this.documentElement.querySelector("#" + id);
  }
  querySelector(sel) { return this.documentElement.querySelector(sel); }
  querySelectorAll(sel) { return this.documentElement.querySelectorAll(sel); }
  contains(el) { return this.documentElement.contains(el); }
  createTreeWalker(root) {
    const texts = [];
    function walk(node) {
      for (const ch of node.childNodes) {
        if (ch.nodeType === 3) texts.push(ch);
        else walk(ch);
      }
    }
    walk(root);
    let idx = 0;
    return { nextNode: () => (idx < texts.length ? texts[idx++] : null) };
  }
  addEventListener(ev, fn, cap) {
    const key = ev + ":" + (cap ? "1" : "0");
    if (!this._listeners.has(key)) this._listeners.set(key, []);
    this._listeners.get(key).push(fn);
  }
  removeEventListener(ev, fn, cap) {
    const key = ev + ":" + (cap ? "1" : "0");
    const arr = this._listeners.get(key) || [];
    this._listeners.set(key, arr.filter((f) => f !== fn));
  }
  _dispatchMutation(rec) {
    for (const obs of this._observers) {
      if (!obs._target) continue;
      if (!obs._target.contains(rec.target)) continue;
      if (rec.type === "attributes" && !obs._opts.attributes) continue;
      if (rec.type === "attributes" && obs._opts.attributeFilter && !obs._opts.attributeFilter.includes(rec.attributeName)) continue;
      if (rec.type === "childList" && !obs._opts.childList) continue;
      if (rec.type === "characterData" && !obs._opts.characterData) continue;
      obs._queue.push(rec);
      if (!obs._scheduled) {
        obs._scheduled = true;
        queueMicrotask(() => {
          obs._scheduled = false;
          const batch = obs._queue.splice(0);
          if (batch.length && obs._active) obs._cb(batch);
        });
      }
    }
  }
}

function makeEnv(startUrl, storeInit = {}, sessInit = {}) {
  const storageData = JSON.parse(JSON.stringify(storeInit));
  const sessData = new Map(Object.entries(sessInit));
  let curUrl = new URL(startUrl);
  const winListeners = new Map();
  const doc = new FakeDocument(null);
  const win = {
    location: {
      get href() { return curUrl.toString(); },
      set href(v) { curUrl = new URL(v, curUrl.toString()); },
      get hostname() { return curUrl.hostname; },
      get pathname() { return curUrl.pathname; },
      get origin() { return curUrl.origin; },
      get search() { return curUrl.search; },
    },
    addEventListener: (ev, fn) => {
      if (!winListeners.has(ev)) winListeners.set(ev, []);
      winListeners.get(ev).push(fn);
    },
    removeEventListener: (ev, fn) => {
      if (winListeners.has(ev)) winListeners.set(ev, winListeners.get(ev).filter((f) => f !== fn));
    },
    dispatchEvent: (ev) => { (winListeners.get(ev.type) || []).slice().forEach((f) => f(ev)); },
  };
  doc._win = win;

  class MutationObserver {
    constructor(cb) { this._cb = cb; this._queue = []; this._active = false; this._scheduled = false; }
    observe(target, opts) {
      this._target = target; this._opts = opts || {}; this._active = true;
      doc._observers.add(this);
    }
    disconnect() { this._active = false; doc._observers.delete(this); this._queue = []; }
  }

  const sandbox = {
    window: win,
    document: doc,
    location: win.location,
    URL,
    NodeFilter: { SHOW_TEXT: 4 },
    MutationObserver,
    HTMLInputElement: FakeHTMLInputElement,
    HTMLSelectElement: FakeHTMLSelectElement,
    Event: class Event { constructor(t, o = {}) { this.type = t; this.bubbles = Boolean(o.bubbles); } },
    Blob: class Blob { constructor(p) { this.parts = p; } },
    CSS: { escape: (s) => String(s) },
    sessionStorage: {
      getItem: (k) => (sessData.has(k) ? sessData.get(k) : null),
      setItem: (k, v) => sessData.set(k, String(v)),
      removeItem: (k) => sessData.delete(k),
    },
    localStorage: { getItem: () => null, setItem: () => {} },
    chrome: {
      storage: {
        local: {
          get: (k, cb) => setTimeout(() => {
            const v = storageData[k] !== undefined ? JSON.parse(JSON.stringify(storageData[k])) : undefined;
            cb({ [k]: v });
          }, 0),
          set: (obj, cb) => setTimeout(() => {
            Object.assign(storageData, JSON.parse(JSON.stringify(obj)));
            cb();
          }, 0),
        },
      },
      runtime: { id: "ext-id", sendMessage: (_m, cb) => cb({ ok: true, gaps: 1 }) },
    },
    setTimeout, clearTimeout, setInterval, clearInterval,
    Date, Math, Object, Array, String, Number, Boolean, Set, WeakMap, Map, RegExp, Promise, JSON, console,
  };
  sandbox.window = win;
  win.HTMLInputElement = FakeHTMLInputElement;
  win.HTMLSelectElement = FakeHTMLSelectElement;

  return {
    doc, win, storageData, sessData,
    setUrl: (u) => { curUrl = new URL(u, curUrl.toString()); },
    run: () => {
      const ctx = vm.createContext(sandbox);
      vm.runInContext(registersSrc, ctx);
      vm.runInContext(collectorSrc, ctx);
      return sandbox;
    },
    panelText: () => doc.getElementById("msc-panel-host").shadowRoot.querySelector(".msg").textContent,
    panelStats: () => doc.getElementById("msc-panel-host").shadowRoot.querySelector(".st").textContent,
    panelExpected: () => doc.getElementById("msc-panel-host").shadowRoot.querySelector(".exp").textContent,
    cleanup: () => { if (typeof sandbox.window.__mscCleanup === "function") sandbox.window.__mscCleanup(); },
  };
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function waitUntil(pred, timeout = 2500) {
  const end = Date.now() + timeout;
  while (Date.now() < end) {
    if (pred()) return;
    await sleep(30);
  }
  throw new Error("Timed out waiting for condition");
}

function metaHtml(q, rows, pagHtml, opts = {}) {
  const cards = rows.map(([addr, lic]) => `
    <div class="result-card">
      <h3>${addr}</h3>
      <dl><dt>Licence number</dt><dd>${lic}</dd></dl>
    </div>`).join("");
  return `
    <main id="main-content">
      <form name="search" method="get" data-ignore-ajaxcom="">
        <input type="text" id="search_query" name="search[query]" value="${opts.inputVal ?? q}" />
        ${opts.recapName ? `<input type="hidden" name="${opts.recapName}" data-js-recaptcha-action="public_register" />` : ""}
        <button type="submit">Search</button>
      </form>
      ${opts.summary ? `<p>${opts.summary}</p>` : ""}
      <div class="results">${cards}</div>
      ${pagHtml || ""}
    </main>`;
}

// 1. Metastreet full-reload multi-page flow (pages 1 -> 2 -> 3 -> prefill B2)
async function testMetastreetFullReload() {
  let env = makeEnv("https://birmingham.metastreet.co.uk/public-register?search%5Bquery%5D=B1");
  env.doc.body.innerHTML = metaHtml("B1", [["1 High St, B1 1AA", "L1"], ["2 High St, B1 1AA", "L2"]],
    `<nav data-js-pagination><a class="button" rel="next" href="/public-register?search%5Bquery%5D=B1&page=2">Next</a></nav>`);
  env.run();
  await waitUntil(() => (env.storageData["msc:birmingham.metastreet.co.uk"]?.districts?.B1?.pages?.[1] === 2));
  let st = env.storageData["msc:birmingham.metastreet.co.uk"];
  assert.strictEqual(st.districts.B1.status, "partial");
  assert.match(env.panelText(), /More pages/);
  assert.strictEqual(env.doc.activeElement.getAttribute("rel"), "next");
  assert.strictEqual(env.doc.getElementById("search_query").value, "B1");
  env.cleanup();

  // Page 2 reload (keeping previous chrome storage + sessionStorage)
  env = makeEnv("https://birmingham.metastreet.co.uk/public-register?search%5Bquery%5D=B1&page=2", env.storageData);
  env.doc.body.innerHTML = metaHtml("B1", [["3 High St, B1 2BB", "L3"]],
    `<div class="pagination"><a class="pagination-link pagination-link-next" href="/public-register?search%5Bquery%5D=B1&page=3">Next page</a></div>`);
  env.run();
  await waitUntil(() => (env.storageData["msc:birmingham.metastreet.co.uk"]?.districts?.B1?.pages?.[2] === 1));
  st = env.storageData["msc:birmingham.metastreet.co.uk"];
  assert.strictEqual(st.districts.B1.status, "partial");
  assert.strictEqual(Object.keys(st.records).length, 3);
  env.cleanup();

  // Page 3 reload (last page, disabled Prev only)
  env = makeEnv("https://birmingham.metastreet.co.uk/public-register?search%5Bquery%5D=B1&page=3", env.storageData);
  env.doc.body.innerHTML = metaHtml("B1", [["4 High St, B1 3CC", "L4"]],
    `<div class="pagination"><a class="button" href="/public-register?page=2">Previous</a></div>`);
  env.run();
  await waitUntil(() => (env.storageData["msc:birmingham.metastreet.co.uk"]?.districts?.B1?.status === "done"));
  st = env.storageData["msc:birmingham.metastreet.co.uk"];
  assert.strictEqual(Object.keys(st.records).length, 4);
  assert.strictEqual(env.doc.getElementById("search_query").value, "B2");
  assert.match(env.panelText(), /Next B2/);
  env.cleanup();
}

// 2. Metastreet AjaxCom in-place SPA pagination (content_script never reloads)
async function testMetastreetAjaxComSpa() {
  const env = makeEnv("https://birmingham.metastreet.co.uk/public-register?search%5Bquery%5D=B1");
  env.doc.body.innerHTML = metaHtml("B1", [["10 Spa Rd, B1 1AA", "S1"]],
    `<div data-js-pagination><a class="button" rel="next" href="/public-register?search%5Bquery%5D=B1&page=2">Next</a></div>`);
  env.run();
  await waitUntil(() => env.storageData["msc:birmingham.metastreet.co.uk"]?.districts?.B1?.status === "partial");

  // Simulate user clicking Next -> AjaxCom intercepts, updates location & replaces #main-content in place
  const next1 = env.doc.querySelector('a[rel="next"]');
  next1.click();
  env.setUrl("https://birmingham.metastreet.co.uk/public-register?search%5Bquery%5D=B1&page=2");
  env.doc.getElementById("main-content").innerHTML = `
      <form name="search" method="get" data-ignore-ajaxcom="">
        <input type="text" id="search_query" name="search[query]" value="B1" />
        <button type="submit">Search</button>
      </form>
      <div class="results"><div class="result-card"><h3>20 Spa Rd, B1 1AB</h3><dl><dt>Licence number</dt><dd>S2</dd></dl></div></div>
      <div data-js-pagination><button class="next">Next ›</button></div>`;
  await waitUntil(() => env.storageData["msc:birmingham.metastreet.co.uk"]?.districts?.B1?.pages?.[2] === 1);
  assert.strictEqual(env.storageData["msc:birmingham.metastreet.co.uk"].districts.B1.status, "partial");
  assert.strictEqual(env.doc.activeElement.tagName, "BUTTON");

  // Click button Next -> page 3 (last page) replaces #main-content cleanly
  env.doc.querySelector("button.next").click();
  env.setUrl("https://birmingham.metastreet.co.uk/public-register?search%5Bquery%5D=B1&page=3");
  env.doc.getElementById("main-content").innerHTML = `
      <form name="search" method="get" data-ignore-ajaxcom="">
        <input type="text" id="search_query" name="search[query]" value="B1" />
        <button type="submit">Search</button>
      </form>
      <div class="results"><div class="result-card"><h3>30 Spa Rd, B1 1AC</h3><dl><dt>Licence number</dt><dd>S3</dd></dl></div></div>
      <div data-js-pagination><a class="button disabled" href="#">Next</a></div>`;
  await waitUntil(() => env.storageData["msc:birmingham.metastreet.co.uk"]?.districts?.B1?.status === "done");
  assert.strictEqual(Object.keys(env.storageData["msc:birmingham.metastreet.co.uk"].records).length, 3);
  // New #search_query element gets B2 filled in!
  assert.strictEqual(env.doc.getElementById("search_query").value, "B2");
  env.cleanup();
}

// 3. Metastreet lazy skeleton pagination & async reCAPTCHA href token attachment
async function testMetastreetLazyAndHrefToken() {
  const env = makeEnv("https://birmingham.metastreet.co.uk/public-register?search%5Bquery%5D=B1");
  env.doc.body.innerHTML = metaHtml("B1", [["1 Lazy Rd, B1 1AA", "LZ1"]],
    `<div id="lazyLoadPropertiesPagination"><div class="skeleton-pagination">Loading…</div></div>`,
    { recapName: "search[recaptcha][recaptchaV3]" });
  env.run();
  await waitUntil(() => /Waiting for pagination to load/.test(env.panelText()));
  assert.strictEqual(env.storageData["msc:birmingham.metastreet.co.uk"].districts.B1.status, "partial");

  // Lazy pagination arrives WITHOUT token param on href yet
  const lazy = env.doc.getElementById("lazyLoadPropertiesPagination");
  lazy.innerHTML = `<div data-js-pagination><a class="button" href="/public-register?search%5Bquery%5D=B1&page=2">Next</a></div>`;
  await waitUntil(() => /Waiting for Next link to finish loading/.test(env.panelText()));
  assert.notStrictEqual(env.doc.activeElement, lazy.querySelector("a.button"));

  // Site's recaptcha script populates href query param asynchronously -> Next is highlighted & focused
  lazy.querySelector("a.button").setAttribute("href", "/public-register?search%5Bquery%5D=B1&page=2&search%5Brecaptcha%5D%5BrecaptchaV3%5D=tok123");
  await waitUntil(() => /More pages/.test(env.panelText()));
  assert.strictEqual(env.doc.activeElement, lazy.querySelector("a.button"));
  env.cleanup();
}

// 4. Metastreet URL/markup variations & duplicate rows across pages
async function testMetastreetVariationsAndDuplicates() {
  // Page 1 has 2 records, total says 3 results
  let env = makeEnv("https://birmingham.metastreet.co.uk/public-register?search%5Bquery%5D=B1");
  env.doc.body.innerHTML = metaHtml("B1", [["1 Dup Rd, B1 1AA", "D1"], ["2 Dup Rd, B1 1AB", "D2"]],
    `<nav aria-label="Pagination"><ul class="pagination"><li class="active"><span>1</span></li><li><a href="/public-register/2">2</a></li></ul><span class="pagination-page-text">Page 1 of 2</span></nav>`,
    { summary: "Showing 1 to 2 of 3 results" });
  env.run();
  await waitUntil(() => env.storageData["msc:birmingham.metastreet.co.uk"]?.districts?.B1?.status === "partial");
  const activeKey = env.sessData.get("msc:active:birmingham.metastreet.co.uk");
  assert.strictEqual(activeKey, "B1");
  env.cleanup();

  // Page 2 drops query param completely from URL (/public-register/2), repeats "2 Dup Rd" + adds "3 Dup Rd",
  // and has a disabled li.disabled Next link. Must still recover q="B1" via sessionStorage (even with input value="") and mark done (not capped)!
  env = makeEnv("https://birmingham.metastreet.co.uk/public-register/2", env.storageData, { "msc:active:birmingham.metastreet.co.uk": activeKey });
  env.doc.body.innerHTML = metaHtml("", [["2 Dup Rd, B1 1AB", "D2"], ["3 Dup Rd, B1 1AC", "D3"]],
    `<nav aria-label="Pagination"><ul class="pagination"><li class="next disabled"><a href="/public-register/3">Next</a></li></ul><span class="pagination-page-text">Page 2 of 2</span></nav>`,
    { inputVal: "", summary: "Showing 3 of 3 results" });
  env.run();
  await waitUntil(() => env.storageData["msc:birmingham.metastreet.co.uk"]?.districts?.B1?.status === "done");
  let st = env.storageData["msc:birmingham.metastreet.co.uk"];
  assert.strictEqual(st.districts.B1.pages[2], 2);
  assert.strictEqual(st.districts.B1.found, 3);
  assert.strictEqual(Object.keys(st.records).length, 3);
  env.cleanup();

  // Also check input.getAttribute("value") query fallback when sessionStorage is empty
  env = makeEnv("https://birmingham.metastreet.co.uk/public-register?page=2", {});
  env.doc.body.innerHTML = metaHtml("", [["9 Attr Rd, B1 9ZZ", "A9"]],
    `<div data-js-pagination><a class="button" href="/public-register?page=3">Next</a></div>`,
    { inputVal: "B1" });
  env.run();
  await waitUntil(() => env.storageData["msc:birmingham.metastreet.co.uk"]?.districts?.B1?.pages?.[2] === 1);
  assert.strictEqual(env.storageData["msc:birmingham.metastreet.co.uk"].districts.B1.status, "partial");

  // Check "Start again" two-click wipe clears progress and prefills B1
  const rsBtn = env.doc.getElementById("msc-panel-host").shadowRoot.querySelector(".rs");
  rsBtn.click();
  rsBtn.click();
  await waitUntil(() => env.storageData["msc:birmingham.metastreet.co.uk"]?.districts?.B1?.status === "todo");
  assert.strictEqual(Object.keys(env.storageData["msc:birmingham.metastreet.co.uk"].records).length, 0);
  env.cleanup();
}

// 5. Tascomi single-page AND multi-page in-place DataTables pagination
async function testTascomiPagination() {
  const env = makeEnv("https://lar.liverpool.gov.uk/registers/index.html?fa=licence_register");
  env.doc.body.innerHTML = `
    <div id="search-box">
      <label for="pc">Postcode</label><input id="pc" name="licence_register_postcode" type="text" />
      <label for="lt">Licence Type</label>
      <select id="lt" name="licence_register_licence_type">
        <option value="67">HMO Licence</option>
        <option value="69">Selective Licensing</option>
      </select>
      <button id="find-btn" type="button">Find</button>
    </div>
    <div id="results-area"></div>`;
  env.run();
  await waitUntil(() => /Next L1 · HMO Licence/.test(env.panelText()));
  assert.strictEqual(env.doc.getElementById("pc").value, "L1 ");

  // User clicks Find -> table page 1 + DataTables next button appear
  env.doc.getElementById("find-btn").click();
  env.doc.getElementById("results-area").innerHTML = `
    <table id="res-tbl">
      <thead><tr><th>Licence Number</th><th>Property address</th></tr></thead>
      <tbody><tr><td>1001</td><td>1 Bold St, Liverpool L1 4DN</td></tr></tbody>
    </table>
    <div class="dataTables_paginate"><button class="paginate_button next">Next</button></div>`;

  await waitUntil(() => env.storageData["msc:lar.liverpool.gov.uk"]?.districts?.["L1 · HMO Licence"]?.status === "partial");
  let st = env.storageData["msc:lar.liverpool.gov.uk"];
  assert.strictEqual(st.districts["L1 · HMO Licence"].pages[1], 1);
  assert.strictEqual(env.doc.getElementById("pc").value, "L1 "); // did NOT jump to L2 yet!
  assert.strictEqual(env.doc.activeElement.textContent, "Next");

  // User clicks Next -> same <table>'s <tbody> mutates in-place for page 2 (no Next left)
  env.doc.querySelector(".paginate_button.next").click();
  env.doc.querySelector("#res-tbl tbody").innerHTML = `<tr><td>1002</td><td>2 Bold St, Liverpool L1 4DN</td></tr>`;
  env.doc.querySelector(".dataTables_paginate").innerHTML = `<button class="paginate_button next disabled" disabled>Next</button>`;

  await waitUntil(() => env.storageData["msc:lar.liverpool.gov.uk"]?.districts?.["L1 · HMO Licence"]?.status === "done");
  st = env.storageData["msc:lar.liverpool.gov.uk"];
  assert.strictEqual(st.districts["L1 · HMO Licence"].pages[2], 1);
  assert.strictEqual(st.districts["L1 · HMO Licence"].found, 2);
  assert.strictEqual(env.doc.getElementById("pc").value, "L1 "); // Next search is L1 · Selective Licensing
  assert.match(env.panelText(), /L1 · Selective Licensing/);

  // Single-page search (no pagination controls) works as before
  env.doc.getElementById("find-btn").click();
  env.doc.getElementById("results-area").innerHTML = `
    <table id="res-tbl-2">
      <thead><tr><th>Licence Number</th><th>Property address</th></tr></thead>
      <tbody><tr><td>2001</td><td>5 Church St, Liverpool L1 1EE</td></tr></tbody>
    </table>`;
  await waitUntil(() => env.storageData["msc:lar.liverpool.gov.uk"]?.districts?.["L1 · Selective Licensing"]?.status === "done");
  assert.strictEqual(env.doc.getElementById("pc").value, "L2 ");
  env.cleanup();
}

// 6. Southwark capped sector (SE1 7 -> "Only the first 750 are shown") short-circuits Next & splits recursively
async function testSouthwarkCappedSectorRecursiveSplit() {
  const letters = "ABDEFGHJLNPQRSTUWXYZ";
  const initialStore = {
    "msc:southwark.metastreet.co.uk": {
      format: "register-collector/1",
      kind: "metastreet",
      host: "southwark.metastreet.co.uk",
      council: "Southwark",
      districts: {
        SE1: { status: "capped" },
        "SE1 0": { status: "done", extra: "sector", parent: "SE1" },
        "SE1 1": { status: "done", extra: "sector", parent: "SE1" },
        "SE1 2": { status: "done", extra: "sector", parent: "SE1" },
        "SE1 3": { status: "done", extra: "sector", parent: "SE1" },
        "SE1 4": { status: "done", extra: "sector", parent: "SE1" },
        "SE1 5": { status: "done", extra: "sector", parent: "SE1" },
        "SE1 6": { status: "done", extra: "sector", parent: "SE1" },
        "SE1 7": { status: "todo", extra: "sector", parent: "SE1" },
        "SE1 8": { status: "done", extra: "sector", parent: "SE1" },
        "SE1 9": { status: "done", extra: "sector", parent: "SE1" },
        SE4: { status: "todo" },
      },
      types: [],
      records: {},
      samples: [],
    },
  };

  let env = makeEnv(
    "https://southwark.metastreet.co.uk/public-register?search%5Bquery%5D=SE1%207",
    initialStore
  );
  env.doc.body.innerHTML = metaHtml(
    "SE1 7",
    [["10 Borough High St, SE1 7AA", "SW1"]],
    `<div data-js-pagination><a class="button" rel="next" href="/public-register?search%5Bquery%5D=SE1%207&page=2">Next</a></div>`,
    { summary: "There are 3259 results. Only the first 750 are shown. Enter a more specific or full postcode to narrow your search." }
  );
  env.run();
  await waitUntil(() => env.storageData["msc:southwark.metastreet.co.uk"]?.districts?.["SE1 7"]?.status === "capped");

  let st = env.storageData["msc:southwark.metastreet.co.uk"];
  // Must add all 20 valid inward letters and NOT waste clicks highlighting Next!
  assert.strictEqual(st.districts["SE1 7A"].status, "todo");
  assert.strictEqual(st.districts["SE1 7Z"].status, "todo");
  assert.strictEqual(st.districts["SE1 7C"], undefined);
  assert.strictEqual(env.doc.getElementById("search_query").value, "SE4");
  assert.notStrictEqual(env.doc.activeElement, env.doc.querySelector('a[rel="next"]'));
  assert.match(env.panelText(), /narrower prefixes were added/);
  assert.match(env.panelExpected(), /~5,032 HMOs/);
  assert.match(env.panelExpected(), /669 mandatory licensed/);
  env.cleanup();

  // Check repairCapped() auto-expands an already-saved stuck SE1 7 entry on reload
  const stuckStore = {
    "msc:southwark.metastreet.co.uk": {
      format: "register-collector/1",
      kind: "metastreet",
      host: "southwark.metastreet.co.uk",
      council: "Southwark",
      districts: {
        SE1: { status: "capped" },
        "SE1 7": { status: "capped", extra: "sector" },
      },
      types: [],
      records: {},
      samples: [],
    },
  };
  env = makeEnv("https://southwark.metastreet.co.uk/public-register", stuckStore);
  env.doc.body.innerHTML = `<main id="main-content"><form name="search"><input id="search_query" name="search[query]" /></form></main>`;
  env.run();
  await waitUntil(() => env.storageData["msc:southwark.metastreet.co.uk"]?.districts?.["SE1 7A"]?.status === "todo");
  st = env.storageData["msc:southwark.metastreet.co.uk"];
  for (const ch of letters) assert.strictEqual(st.districts["SE1 7" + ch].status, "todo");
  assert.strictEqual(env.doc.getElementById("search_query").value, "SE1 7A");
  env.cleanup();

  // Check 3rd-level split (SE1 7G capped -> SE1 7GA..7GZ) & summary completeness once leaves are done
  const lvl2Store = {
    "msc:southwark.metastreet.co.uk": {
      format: "register-collector/1",
      kind: "metastreet",
      host: "southwark.metastreet.co.uk",
      council: "Southwark",
      districts: {
        SE1: { status: "capped" },
        ...Object.fromEntries(Array.from({ length: 10 }, (_, i) => [`SE1 ${i}`, { status: i === 7 ? "capped" : "done", extra: "sector", parent: "SE1" }])),
        ...Object.fromEntries(Array.from(letters).map((ch) => [`SE1 7${ch}`, { status: "done", extra: "sector", parent: "SE1 7" }])),
      },
      types: [],
      records: {},
      samples: [],
    },
  };
  lvl2Store["msc:southwark.metastreet.co.uk"].districts["SE1 7G"].status = "todo";
  env = makeEnv(
    "https://southwark.metastreet.co.uk/public-register?search%5Bquery%5D=SE1%207G",
    lvl2Store
  );
  env.doc.body.innerHTML = metaHtml(
    "SE1 7G",
    [["1 London Bridge, SE1 7GA", "SW2"]],
    `<div data-js-pagination><a class="button" rel="next" href="/public-register?search%5Bquery%5D=SE1%207G&page=2">Next</a></div>`,
    { summary: "There are 950 results. Only the first 750 are shown." }
  );
  env.run();
  await waitUntil(() => env.storageData["msc:southwark.metastreet.co.uk"]?.districts?.["SE1 7G"]?.status === "capped");
  st = env.storageData["msc:southwark.metastreet.co.uk"];
  assert.strictEqual(st.districts["SE1 7GA"].status, "todo");
  assert.strictEqual(st.districts["SE1 7GZ"].status, "todo");
  assert.match(env.panelStats(), /districts 0\/1/); // SE1 not yet complete while 7GA..7GZ are todo
  env.cleanup();

  // Complete all 7GA..7GZ leaves and reload: summary now reports 1/1 districts done!
  for (const ch of letters) st.districts["SE1 7G" + ch].status = "done";
  env = makeEnv("https://southwark.metastreet.co.uk/public-register", { "msc:southwark.metastreet.co.uk": st });
  env.doc.body.innerHTML = `<main id="main-content"><form name="search"><input id="search_query" name="search[query]" /></form></main>`;
  env.run();
  await waitUntil(() => /districts 1\/1/.test(env.panelStats()));
  assert.match(env.panelText(), /All 1 districts done/);
  env.cleanup();
}

// 7. SE14 cap banner inside <form> (>90 chars) and async cap banner injection
async function testSouthwarkCapInsideFormAndAsyncBanner() {
  const capBanner = "There are 1287 results. Only the first 750 are shown. Enter a more specific or full postcode to narrow your search.";
  const se14Store = () => ({
    "msc:southwark.metastreet.co.uk": {
      format: "register-collector/1",
      kind: "metastreet",
      host: "southwark.metastreet.co.uk",
      council: "Southwark",
      districts: { SE14: { status: "todo" } },
      types: [],
      records: {},
      samples: [],
    },
  });

  // Case A: Banner rendered INSIDE <form name="search"> as a single >90-char paragraph
  let env = makeEnv("https://southwark.metastreet.co.uk/public-register?search%5Bquery%5D=SE14", se14Store());
  env.doc.body.innerHTML = `
    <main id="main-content">
      <form name="search">
        <input id="search_query" name="search[query]" value="SE14" />
        <button type="submit">Search</button>
        <p class="cap-warning">${capBanner}</p>
      </form>
      <table><thead><tr><th>Address</th><th>Licence</th></tr></thead>
      <tbody><tr><td>10 New Cross Rd, SE14 5AA</td><td>SW14</td></tr></tbody></table>
      <div data-js-pagination><a class="button" rel="next" href="/public-register?search%5Bquery%5D=SE14&page=2">Next</a></div>
    </main>`;
  env.run();
  await waitUntil(() => env.storageData["msc:southwark.metastreet.co.uk"]?.districts?.["SE14"]?.status === "capped");
  let st = env.storageData["msc:southwark.metastreet.co.uk"];
  assert.strictEqual(st.districts["SE14"].total, 1287);
  assert.strictEqual(st.districts["SE14 0"].status, "todo");
  assert.strictEqual(st.districts["SE14 9"].status, "todo");
  assert.strictEqual(env.doc.getElementById("search_query").value, "SE14 0");
  env.cleanup();

  // Case B: Initial results render without cap banner, then async update inserts cap banner
  env = makeEnv("https://southwark.metastreet.co.uk/public-register?search%5Bquery%5D=SE14", se14Store());
  env.doc.body.innerHTML = metaHtml(
    "SE14",
    [["10 New Cross Rd, SE14 5AA", "SW14"]],
    `<div data-js-pagination><a class="button" rel="next" href="/public-register?search%5Bquery%5D=SE14&page=2">Next</a></div>`,
    { summary: "" }
  );
  env.run();
  await waitUntil(() => env.storageData["msc:southwark.metastreet.co.uk"]?.districts?.["SE14"]?.status === "partial");
  const p = env.doc.createElement("p");
  p.textContent = capBanner;
  env.doc.querySelector("form[name='search']").appendChild(p);
  await waitUntil(() => env.storageData["msc:southwark.metastreet.co.uk"]?.districts?.["SE14"]?.status === "capped");
  st = env.storageData["msc:southwark.metastreet.co.uk"];
  assert.strictEqual(st.districts["SE14"].total, 1287);
  assert.strictEqual(st.districts["SE14 0"].status, "todo");
  assert.strictEqual(env.doc.getElementById("search_query").value, "SE14 0");
  env.cleanup();
}

(async () => {
  await testMetastreetFullReload();
  await testMetastreetAjaxComSpa();
  await testMetastreetLazyAndHrefToken();
  await testMetastreetVariationsAndDuplicates();
  await testTascomiPagination();
  await testSouthwarkCappedSectorRecursiveSplit();
  await testSouthwarkCapInsideFormAndAsyncBanner();
  console.log("ALL_PAGINATION_TESTS_OK");
})().catch((e) => {
  console.error(e);
  process.exit(1);
});
"""


def test_register_collector_multipage_pagination(tmp_path):
    script = tmp_path / "run_pagination_tests.js"
    script.write_text(NODE_HARNESS, encoding="utf-8")
    proc = subprocess.run(
        ["node", str(script)],
        env={"PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
             "REGISTERS_JS": str(REGISTERS_JS),
             "COLLECTOR_JS": str(COLLECTOR_JS)},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "ALL_PAGINATION_TESTS_OK" in proc.stdout
