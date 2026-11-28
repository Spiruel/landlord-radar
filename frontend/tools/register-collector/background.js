// Relays the collector's saved results to the Register desk running on this computer
// (backend/scripts/register_desk.py). Content scripts can't reach it from the council's
// page (its security policy blocks other addresses), so the extension does it here.
const DESK = "http://127.0.0.1:8790";

async function call(path, body) {
  const res = await fetch(DESK + path, body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`desk replied ${res.status}`);
  return res.json();
}

chrome.runtime.onMessage.addListener((msg, _sender, reply) => {
  if (msg && msg.type === "capture") {
    call("/api/capture", msg.capture).then(reply).catch((e) => reply({ ok: false, offline: true, error: String(e) }));
    return true;
  }
  if (msg && msg.type === "next") {
    call("/api/next?after=" + encodeURIComponent(msg.host || "")).then(reply).catch((e) => reply({ ok: false, offline: true, error: String(e) }));
    return true;
  }
  return false;
});
