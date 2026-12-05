// Every data request the site makes goes through here.
//
// The data is published as a small static API under ./api/v1/ (written by
// backend/src/landlord_radar/site_api.py): an index (stats, registers, rule catalogue),
// the alerts, a lean list of held-back properties, one file per held-back property, and
// each council's register a postcode district at a time. Pages fetch only what they
// show. Responses are cached for the life of the page; the index and lists revalidate
// so a new deploy shows at once.
(function () {
  const BASE = "./api/v1/";
  const cache = new Map();

  function get(path, { revalidate = false } = {}) {
    if (!cache.has(path)) {
      const p = fetch(BASE + path, revalidate ? { cache: "no-cache" } : {})
        .then((r) => {
          if (!r.ok) throw new Error(`HTTP ${r.status}`);
          return r.json();
        })
        .catch((err) => { cache.delete(path); throw err; });
      cache.set(path, p);
    }
    return cache.get(path);
  }

  // table_path on a register is "api/v1/registers/<council>/index.json".
  function registerDir(reg) {
    const tp = String((reg && reg.table_path) || "");
    const m = tp.match(/^api\/v1\/(registers\/[a-z0-9-]+)\/index\.json$/);
    if (!m) throw new Error("No register table for this council");
    return `${m[1]}/`;
  }

  window.LRApi = {
    index: () => get("index.json", { revalidate: true }),
    alerts: () => get("alerts.json", { revalidate: true }).then((d) => d.properties || []),
    heldBackList: () => get("held-back/index.json", { revalidate: true }).then((d) => d.properties || []),
    heldBack: (listingId) => {
      if (!/^[A-Za-z0-9_.-]+$/.test(String(listingId))) return Promise.reject(new Error("Bad id"));
      return get(`held-back/${listingId}.json`);
    },
    // The site as one object, shaped as the old data.json was, minus the held-back detail.
    site: () => Promise.all([window.LRApi.index(), window.LRApi.alerts(), window.LRApi.heldBackList()])
      .then(([index, properties, heldBack]) => ({
        ...index,
        properties,
        // The list rows carry the Street View status as `sv`; the helpers read sv_verification.
        held_back: heldBack.map((h) => (h.sv ? { ...h, sv_verification: h.sv } : h)),
      })),
    registerIndex: (reg) => {
      try { return get(registerDir(reg) + "index.json"); } catch (e) { return Promise.reject(e); }
    },
    registerDistrict: (reg, district) => {
      try { return get(`${registerDir(reg)}${String(district).toLowerCase()}.json`); } catch (e) { return Promise.reject(e); }
    },
    audits: () => fetch("./audits.json", { cache: "no-cache" }).then((r) => {
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      return r.json();
    }),
  };
})();
