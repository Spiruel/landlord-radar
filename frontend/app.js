(function () {
  "use strict";

  const WATCHLIST_KEY = "lr_saved_watchlist_v2";
  const THEME_KEY = "lr_theme_v2";

  const TIER_ORDER = {
    likely_illegal: 3,
    high_priority: 2,
    needs_review: 1,
    downgraded: 0,
  };

  const TIER_COLORS = {
    likely_illegal: "#b91c1c",
    high_priority: "#b45309",
    needs_review: "#1d4ed8",
    downgraded: "#64748b",
  };

  const state = {
    data: null,
    view: "properties",
    tier: "ALL",
    search: "",
    council: "ALL",
    rule: "ALL",
    sortBy: "illegal_first",
    savedOnly: false,
    selectedId: null,
    selectedAgent: null,
    savedSet: loadSavedSet(),
  };

  function loadSavedSet() {
    try {
      const raw = localStorage.getItem(WATCHLIST_KEY);
      return raw ? new Set(JSON.parse(raw).map(String)) : new Set();
    } catch {
      return new Set();
    }
  }

  function saveWatchlist() {
    try {
      localStorage.setItem(WATCHLIST_KEY, JSON.stringify(Array.from(state.savedSet)));
    } catch {}
  }

  function esc(str) {
    return String(str == null ? "" : str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function daysBetween(isoDateStr) {
    if (!isoDateStr) return null;
    const clean = String(isoDateStr).slice(0, 10);
    const t = Date.parse(clean + "T00:00:00Z");
    if (Number.isNaN(t)) return null;
    const now = new Date();
    const todayUtc = Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate());
    return Math.max(0, Math.round((todayUtc - t) / 86400000));
  }

  function fmtDate(isoDateStr) {
    if (!isoDateStr) return "Not recorded";
    const clean = String(isoDateStr).slice(0, 10);
    const d = new Date(clean + "T00:00:00Z");
    if (Number.isNaN(d.getTime())) return clean;
    return d.toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
  }

  function openrentUrl(p) {
    if (p.url) return p.url;
    const num = String(p.listing_id || "").replace(/^openrent-/, "");
    return `https://www.openrent.co.uk/${num}`;
  }

  function pct(val) {
    return `${Math.round((Number(val) || 0) * 100)}%`;
  }

  // Theme initialization — preserve original light civic theme by default
  const themeBtn = document.getElementById("btn-theme");
  function applyTheme(theme) {
    if (theme === "dark") {
      document.documentElement.setAttribute("data-theme", "dark");
      themeBtn.textContent = "Light Theme";
    } else {
      document.documentElement.removeAttribute("data-theme");
      themeBtn.textContent = "Dark Theme";
    }
    try { localStorage.setItem(THEME_KEY, theme); } catch {}
  }
  applyTheme((() => {
    try { return localStorage.getItem(THEME_KEY) || "light"; } catch { return "light"; }
  })());
  themeBtn.addEventListener("click", () => {
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    applyTheme(isDark ? "light" : "dark");
  });

  // Map setup — original OpenStreetMap tiles
  const map = L.map("map", { zoomControl: true }).setView([53.1, -1.7], 6);
  L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 19,
    attribution: "&copy; OpenStreetMap contributors",
  }).addTo(map);

  const markerLayer = L.layerGroup().addTo(map);
  const arcLayer = L.layerGroup().addTo(map);
  let markerById = {};

  function getFilteredProperties() {
    const props = (state.data && state.data.properties) || [];
    const q = state.search.trim().toLowerCase();

    const filtered = props.filter((p) => {
      if (state.tier !== "ALL" && p.verdict_tier !== state.tier) return false;
      if (state.council !== "ALL" && p.council !== state.council) return false;
      if (state.rule !== "ALL" && !(p.flag_kinds || []).includes(state.rule)) return false;
      if (state.savedOnly && !state.savedSet.has(p.listing_id)) return false;
      if (q) {
        const svAddr = (p.sv_verification && p.sv_verification.sv_reverse_address) || "";
        const hay = `${p.address} ${p.determined_address || ""} ${p.determined_postcode || ""} ${svAddr} ${p.agent_name} ${p.council} ${p.listing_id}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    filtered.sort((a, b) => {
      if (state.sortBy === "freshest") {
        const ageA = a.register_age_days == null ? 9999 : a.register_age_days;
        const ageB = b.register_age_days == null ? 9999 : b.register_age_days;
        if (ageA !== ageB) return ageA - ageB;
      } else if (state.sortBy === "rent_desc") {
        return (b.rent_pcm || 0) - (a.rent_pcm || 0);
      } else if (state.sortBy === "bedrooms_desc") {
        return (b.bedrooms || 0) - (a.bedrooms || 0);
      } else if (state.sortBy === "portfolio_desc") {
        const byAgent = state.portfolioCounts || {};
        const diff = (byAgent[b.agent_name] || 1) - (byAgent[a.agent_name] || 1);
        if (diff !== 0) return diff;
      }
      const tierDiff = (TIER_ORDER[b.verdict_tier] || 0) - (TIER_ORDER[a.verdict_tier] || 0);
      if (tierDiff !== 0) return tierDiff;
      if ((b.p_statutory || 0) !== (a.p_statutory || 0)) return (b.p_statutory || 0) - (a.p_statutory || 0);
      return (b.p_calibrated || 0) - (a.p_calibrated || 0);
    });

    return filtered;
  }

  function renderTierCounts() {
    const counts = (state.data && state.data.stats && state.data.stats.tier_counts) || {};
    const total = (state.data && state.data.properties && state.data.properties.length) || 0;
    document.getElementById("cnt-all").textContent = total;
    document.getElementById("cnt-illegal").textContent = counts.likely_illegal || 0;
    document.getElementById("cnt-priority").textContent = counts.high_priority || 0;
    document.getElementById("cnt-review").textContent = counts.needs_review || 0;
    document.getElementById("cnt-downgraded").textContent = counts.downgraded || 0;
  }

  function renderFreshnessPill() {
    const auditIso = (state.data && state.data.stats && state.data.stats.calibration_summary && state.data.stats.calibration_summary.audit_date) || "2026-11-17";
    const days = daysBetween(auditIso);
    const totalAudited = (state.data && state.data.stats && state.data.stats.total_listings_audited) || 0;
    const pill = document.getElementById("audit-freshness-pill");
    const ago = days === 0 ? "today" : `${days}d ago`;
    pill.textContent = `${totalAudited.toLocaleString("en-GB")} adverts audited · Detected ${fmtDate(auditIso)} (${ago})`;
  }

  function renderPropertiesView() {
    const list = getFilteredProperties();
    document.getElementById("filtered-count").textContent = `${list.length} ${list.length === 1 ? "property" : "properties"}`;

    const listEl = document.getElementById("property-list");
    listEl.innerHTML = "";
    markerLayer.clearLayers();
    markerById = {};

    if (!list.length) {
      listEl.innerHTML = `<div class="loading-state">No properties match your current filters. Try resetting or switching tiers.</div>`;
      return;
    }

    const frag = document.createDocumentFragment();

    list.forEach((p) => {
      const tier = p.verdict_tier || "needs_review";
      const color = TIER_COLORS[tier] || "#1d4ed8";
      const marker = L.circleMarker([p.lat, p.lng], {
        radius: tier === "likely_illegal" ? 7.5 : tier === "high_priority" ? 6.5 : 5.5,
        color: "#ffffff",
        weight: 1.5,
        fillColor: color,
        fillOpacity: tier === "downgraded" ? 0.5 : 0.9,
      }).addTo(markerLayer);

      const dispAddr = p.determined_address || p.address;
      marker.bindPopup(
        `<div style="font-size:12px;line-height:1.4;">
          <strong>${esc(dispAddr)}</strong><br>
          <span>${esc(p.verdict_label)} (${pct(p.p_calibrated)}) · ${esc(p.council)}</span><br>
          <a href="#" onclick="event.preventDefault();window.__selectProp('${esc(p.listing_id)}',false);">Inspect dossier →</a>
        </div>`
      );
      marker.on("click", () => selectProperty(p.listing_id, false, true));
      markerById[p.listing_id] = marker;

      const card = document.createElement("div");
      card.className = `prop-card tier-${tier}${state.selectedId === p.listing_id ? " selected" : ""}`;

      const chips = (p.calibrated_flags || []).slice(0, 3).map((f) => {
        if (f.status === "paused") {
          return `<span class="chip missing">${esc(f.label)} (Paused)</span>`;
        }
        return `<span class="chip ${f.category === "statutory" ? "statutory" : "indicative"}">${esc(f.label)}</span>`;
      }).join("");
      const refutedChip = (p.refuted_flags || []).length > 0 && (p.calibrated_flags || []).length === 0
        ? `<span class="chip refuted">Cleared by verification</span>`
        : "";

      const portCount = (state.portfolioCounts && state.portfolioCounts[p.agent_name]) || 1;
      const detectedDays = daysBetween(p.detected_at);
      const regBadgeCls = p.register_status || "missing";
      const regText = p.register_snapshot_date
        ? `Register: ${fmtDate(p.register_snapshot_date)}`
        : "Register: none indexed";

      card.innerHTML = `
        <div class="card-top">
          <div>
            <div class="card-title">${esc(dispAddr)}</div>
            <div class="card-sub">${esc(p.council)} · ${esc(p.determined_postcode || p.postcode_outward || "")}</div>
          </div>
          <span class="verdict-badge verdict-${tier}">${esc(p.verdict_label)} · ${pct(p.p_calibrated)}</span>
        </div>
        <div class="card-facts">
          <span><strong>${p.rent_pcm ? "£" + Math.round(p.rent_pcm) + "/mo" : "Rent N/A"}</strong></span>
          <span>${p.bedrooms ? p.bedrooms + " beds" : "Room let"}</span>
          <span>Landlord: <strong>${esc(p.agent_name)}</strong>${portCount > 1 ? ` (${portCount})` : ""}</span>
        </div>
        <div class="chips-row">${chips}${refutedChip}</div>
        <div class="card-time">
          <span>Detected ${fmtDate(p.detected_at)} (${detectedDays}d ago)</span>
          <span class="chip ${regBadgeCls}">${esc(regText)}</span>
        </div>
      `;

      card.addEventListener("click", () => selectProperty(p.listing_id, true, true));
      frag.appendChild(card);
    });

    listEl.appendChild(frag);
    drawSelectedPortfolioArcs();
  }

  function drawSelectedPortfolioArcs() {
    arcLayer.clearLayers();
    if (!state.selectedAgent || state.selectedAgent === "Unattributed Agent") return;
    const props = ((state.data && state.data.properties) || []).filter(
      (p) => p.agent_name === state.selectedAgent && p.lat && p.lng
    );
    if (props.length < 2) return;
    for (let i = 1; i < props.length; i++) {
      L.polyline([[props[0].lat, props[0].lng], [props[i].lat, props[i].lng]], {
        color: "#7e22ce",
        weight: 1.8,
        dashArray: "4 4",
        opacity: 0.75,
      }).addTo(arcLayer);
    }
  }

  function renderDossier(p) {
    const panel = document.getElementById("dossier-panel");
    const tier = p.verdict_tier || "needs_review";
    const dispAddr = p.determined_address || p.address;
    const isSaved = state.savedSet.has(p.listing_id);
    const numId = String(p.listing_id || "").replace(/^openrent-/, "");
    const openrentLink = openrentUrl(p);
    const catalog = (state.data && state.data.rule_catalog) || {};

    const detectedDays = daysBetween(p.detected_at);
    const regDaysToday = daysBetween(p.register_snapshot_date);

    // 1. Rules broken (active + cleared)
    const activeRulesHtml = (p.calibrated_flags || []).map((f) => {
      const meta = catalog[f.kind] || {};
      const isPaused = f.status === "paused";
      const cls = isPaused ? "cleared" : (f.category === "indicative" ? "indicative" : "");
      const chipCls = isPaused ? "missing" : (f.category === "statutory" ? "statutory" : "indicative");
      const badgeTxt = isPaused ? "Paused (Register)" : `${f.category === "statutory" ? "Statutory Breach" : "Indicative Signal"} · ${pct(f.p_joint)}`;
      return `
        <div class="rule-card ${cls}">
          <div class="rule-card-head">
            <span>${esc(f.label)}</span>
            <span class="chip ${chipCls}">${badgeTxt}</span>
          </div>
          <div class="rule-statute">${esc(f.statute)}</div>
          <div class="rule-desc">${esc(isPaused && f.refuted_reason ? f.refuted_reason : (meta.plain_desc || ""))}</div>
        </div>
      `;
    }).join("");

    const clearedRulesHtml = (p.refuted_flags || []).map((rf) => `
      <div class="rule-card cleared">
        <div class="rule-card-head">
          <span>${esc(rf.title || rf.kind)}</span>
          <span class="chip refuted">${esc(rf.badge || "Cleared")}</span>
        </div>
        <div class="rule-desc">${esc(rf.reason || "")}</div>
      </div>
    `).join("");

    // 2. Time-of-detection & post-detection caveat
    const regStatusLabel = {
      fresh: "Fresh (≤30d at audit)",
      aging: "Aging (31–90d at audit)",
      old: "Old (91–180d at audit)",
      stale: "Stale (>180d — licence flags paused)",
      missing: "No register indexed",
    }[p.register_status] || "Unknown";

    const caveatHtml = detectedDays > 0
      ? `<div class="freshness-caveat"><strong>Elapsed-time caveat:</strong> ${detectedDays} days have passed since this property was flagged on ${fmtDate(p.detected_at)}. A landlord may have registered an HMO licence or EPC exemption since then — check the live Council HMO Register and PRS Exemptions links below before acting.</div>`
      : "";

    // 3. Official links (2x2 grid)
    const regUrl = p.council_register_url || "https://www.gov.uk/search-local-council";
    const epcUrl = p.epc_url || p.epc_search_url || "https://www.gov.uk/find-energy-certificate";
    const prsUrl = p.prs_exemptions_url || "https://www.view-energy-efficiency-exemptions.service.gov.uk/";

    // 4. Collapsed fine details: How this was worked out
    const probRows = (p.calibrated_flags || []).map((f) => `
      <tr>
        <td>${esc(f.label)}</td>
        <td>${pct(f.p_identity)}</td>
        <td>${pct(f.p_breach)}</td>
        <td>${pct(f.freshness_factor)}</td>
        <td><strong>${pct(f.p_joint)}</strong></td>
      </tr>
    `).join("");

    const evListHtml = (p.evidence || []).map((e) => `<li>${esc(e)}</li>`).join("");

    // 5. Collapsed fine details: Street View verification
    const sv = p.sv_verification;
    let svBadge = "Not checked";
    let svBadgeCls = "missing";
    if (sv) {
      if (sv.status === "confirmed_match") { svBadge = "Confirmed Match"; svBadgeCls = "fresh"; }
      else if (sv.status === "refuted_wrong_uprn") { svBadge = "Wrong Door Refuted"; svBadgeCls = "stale"; }
      else if (sv.status === "ambiguous_terrace") { svBadge = "Ambiguous Terrace"; svBadgeCls = "aging"; }
      else if (sv.status === "ray_confirmed_no_exterior_photo") { svBadge = "Interior Photos Only"; svBadgeCls = "missing"; }
    }

    let svBodyHtml = `<p>No automated Google Street View check has been run on this listing yet.</p>`;
    if (sv) {
      const imgs = [];
      if (sv.openrent_img_rel) imgs.push({ src: `./${sv.openrent_img_rel}`, label: "OpenRent Photo" });
      if (sv.sv_target_img_rel) imgs.push({ src: `./${sv.sv_target_img_rel}`, label: `Target SV (${sv.sv_reverse_address || "Door"})` });
      if (sv.sv_contrast_img_rel) imgs.push({ src: `./${sv.sv_contrast_img_rel}`, label: "Neighbour Control" });

      const galleryHtml = imgs.length
        ? `<div class="sv-gallery">${imgs.map((im) => `
            <div class="sv-thumb" onclick="window.__openLightbox('${esc(im.src)}','${esc(im.label)}')">
              <img src="${esc(im.src)}" alt="${esc(im.label)}" loading="lazy">
              <span>${esc(im.label)}</span>
            </div>`).join("")}</div>`
        : "";

      svBodyHtml = `
        <div><strong>Status:</strong> ${esc(sv.status)} ${sv.verified_at ? `(checked ${fmtDate(sv.verified_at)})` : ""}</div>
        <div><strong>Camera ray target:</strong> ${esc(sv.sv_reverse_address || "Unknown")} · Lateral offset: ${sv.ray_lateral_offset_m != null ? sv.ray_lateral_offset_m + "m" : "N/A"} · Forward: ${sv.ray_forward_dist_m != null ? sv.ray_forward_dist_m + "m" : "N/A"}</div>
        ${sv.target_similarity != null ? `<div><strong>Vision similarity:</strong> Target ${(sv.target_similarity * 100).toFixed(1)}% vs Neighbour ${sv.contrast_similarity != null ? (sv.contrast_similarity * 100).toFixed(1) + "%" : "N/A"} (margin ${sv.contrast_margin != null ? (sv.contrast_margin * 100).toFixed(1) + " pts" : "N/A"})</div>` : ""}
        ${sv.rejected_epc_address ? `<div><strong>Address protection:</strong> Wrong EPC match (<code>${esc(sv.rejected_epc_address)}</code>) was cleared after Street View refutation.</div>` : ""}
        ${galleryHtml}
        ${sv.evidence_summary ? `<div style="font-size:0.71rem;color:var(--text-2);">${esc(sv.evidence_summary)}</div>` : ""}
      `;
    }

    // 6. Tenant rights & RRO estimate
    const monthly = Number(p.rent_pcm) || 0;
    const annualRro = monthly ? `£${Math.round(monthly * 12).toLocaleString("en-GB")}` : "up to 12 months' rent";

    panel.innerHTML = `
      <div class="dossier-header">
        <div>
          <h2>${esc(dispAddr)}</h2>
          <div class="dossier-subtitle">${esc(p.council)} · Postcode <strong>${esc(p.determined_postcode || p.postcode_outward || "N/A")}</strong> · ${p.bedrooms || "?"} beds · ${monthly ? "£" + Math.round(monthly) + "/mo" : "Rent N/A"}</div>
        </div>
        <div style="display:flex;gap:5px;flex-shrink:0;">
          <button type="button" class="btn btn-sm ${isSaved ? "active" : ""}" onclick="window.__toggleSave('${esc(p.listing_id)}')">${isSaved ? "★ Saved" : "☆ Save"}</button>
          <button type="button" class="btn btn-sm" onclick="window.__copyShareLink('${esc(p.listing_id)}')">Share</button>
        </div>
      </div>

      <div class="verdict-callout tier-${tier}">
        <div class="verdict-callout-top">
          <span>${esc(p.verdict_label)}</span>
          <span>Statutory: ${pct(p.p_statutory)} · Overall: ${pct(p.p_calibrated)}</span>
        </div>
        <p>${esc((state.data.tier_meta && state.data.tier_meta[tier] && state.data.tier_meta[tier].detail) || "")}</p>
      </div>

      <div class="section-block">
        <span class="section-label">Rules Broken &amp; Findings</span>
        ${activeRulesHtml || `<div class="rule-card cleared"><div class="rule-card-head"><span>No active unrefuted rules remain</span></div><div class="rule-desc">Original door-level flags were cleared or paused due to verification or stale register data.</div></div>`}
        ${clearedRulesHtml}
      </div>

      <div class="section-block">
        <span class="section-label">When Found &amp; Evidence Freshness</span>
        <div class="freshness-box">
          <div class="freshness-grid">
            <div>
              <div class="freshness-label">Found / Flagged On</div>
              <div class="freshness-val">${fmtDate(p.detected_at)} (${detectedDays}d ago)</div>
            </div>
            <div>
              <div class="freshness-label">Council Register Snapshot</div>
              <div class="freshness-val">${p.register_snapshot_date ? `${fmtDate(p.register_snapshot_date)} (${regDaysToday}d old today)` : "Not indexed"}</div>
            </div>
            <div>
              <div class="freshness-label">Register Survival Weight</div>
              <div class="freshness-val">${esc(regStatusLabel)} (${pct(p.freshness_factor)})</div>
            </div>
            <div>
              <div class="freshness-label">Landlord / Agent</div>
              <div class="freshness-val">${esc(p.agent_name)}</div>
            </div>
          </div>
          ${caveatHtml}
        </div>
      </div>

      <div class="section-block">
        <span class="section-label">Check Official Records Directly</span>
        <div class="verify-grid">
          <a class="verify-link" href="${esc(openrentLink)}" target="_blank" rel="noopener">
            <strong>OpenRent Listing #${esc(numId)} ↗</strong>
            <span>Original advert, photos &amp; rent</span>
          </a>
          <a class="verify-link" href="${esc(epcUrl)}" target="_blank" rel="noopener">
            <strong>Official EPC (${esc(p.epc_current_band ? "Band " + p.epc_current_band : (p.determined_postcode || p.postcode_outward || "Search"))}) ↗</strong>
            <span>${esc(p.epc_address || p.epc_match_label || "Search GOV.UK register")}</span>
          </a>
          <a class="verify-link" href="${esc(prsUrl)}" target="_blank" rel="noopener">
            <strong>GOV.UK PRS Exemptions ↗</strong>
            <span>Check if F/G exemption registered</span>
          </a>
          <a class="verify-link" href="${esc(regUrl)}" target="_blank" rel="noopener">
            <strong>${esc(p.council === "Unresolved" ? "Find Council Register" : p.council + " HMO Register")} ↗</strong>
            <span>Verify if licensed since ${fmtDate(p.register_snapshot_date || p.detected_at)}</span>
          </a>
        </div>
      </div>

      <details class="expand-box">
        <summary>
          <span>How This Was Worked Out (Evidence &amp; Calibration)</span>
          <span class="chip">${pct(p.p_calibrated)} calibrated</span>
        </summary>
        <div class="expand-body">
          ${p.street_alternative_note ? `<div><strong>Street-level building sweep:</strong> ${esc(p.street_alternative_note)}</div>` : ""}
          ${probRows ? `
            <table class="prob-table">
              <thead><tr><th>Rule</th><th>p_id</th><th>p_breach</th><th>S(Δt)</th><th>p_joint</th></tr></thead>
              <tbody>${probRows}</tbody>
            </table>
          ` : ""}
          ${p.evasion_signals && p.evasion_signals.length ? `<div><strong>Shadow HMO Evasion Signals (${p.evasion_score}/100):</strong><ul class="ev-list">${p.evasion_signals.map((s) => `<li>${esc(s)}</li>`).join("")}</ul></div>` : ""}
          ${evListHtml ? `<div><strong>Audit Evidence Log:</strong><ul class="ev-list">${evListHtml}</ul></div>` : ""}
          <div style="font-size:0.68rem;color:var(--text-2);">ID: <code>${esc(p.listing_id)}</code> · Coords: ${p.lat}, ${p.lng} · Uncertainty radius: ±${p.uncertainty_radius_m || "?"}m</div>
        </div>
      </details>

      <details class="expand-box">
        <summary>
          <span>Street View &amp; Exterior Check (Fine Detail)</span>
          <span class="chip ${svBadgeCls}">${esc(svBadge)}</span>
        </summary>
        <div class="expand-body">${svBodyHtml}</div>
      </details>

      <details class="expand-box">
        <summary>
          <span>Tenant Rights &amp; Draft Council Report</span>
          <span class="chip fresh">RRO: ${esc(annualRro)}</span>
        </summary>
        <div class="expand-body">
          <p>Tenants in an unlicensed HMO can apply for a <strong>Rent Repayment Order</strong> of up to 12 months' rent (estimated <strong>${esc(annualRro)}</strong>/yr here). Landlords cannot serve a valid Section 21 no-fault eviction notice while unlicensed, and councils may issue civil penalties up to £30,000.</p>
          <div>
            <button type="button" class="btn primary btn-sm" onclick="window.__openReportModal('${esc(p.listing_id)}')">Draft Council Enforcement Report</button>
          </div>
        </div>
      </details>
    `;
  }

  function selectProperty(listingId, flyTo, switchMobile) {
    const p = ((state.data && state.data.properties) || []).find((x) => x.listing_id === listingId);
    if (!p) return;
    state.selectedId = listingId;
    state.selectedAgent = p.agent_name && p.agent_name !== "Unattributed Agent" ? p.agent_name : null;
    updateUrlParams(p.listing_id, state.selectedAgent);

    if (flyTo && state.view === "properties") {
      map.flyTo([p.lat, p.lng], Math.max(map.getZoom(), 16), { duration: 0.55 });
      setTimeout(() => {
        if (markerById[p.listing_id]) markerById[p.listing_id].openPopup();
      }, 420);
    }

    renderDossier(p);
    renderPropertiesView();
    if (switchMobile && window.innerWidth <= 860) {
      setMobileTab("dossier");
    }
  }

  function updateUrlParams(listingId, agentName) {
    try {
      const url = new URL(window.location.href);
      if (listingId) url.searchParams.set("listing", listingId);
      else url.searchParams.delete("listing");
      if (agentName && agentName !== "Unattributed Agent") url.searchParams.set("landlord", agentName);
      else url.searchParams.delete("landlord");
      window.history.replaceState({}, "", url.toString());
    } catch {}
  }

  function renderLandlordsView() {
    const landlords = (state.data && state.data.landlords) || [];
    const bench = (state.data && state.data.stats && state.data.stats.landlord_benchmarks) || {};
    const kpiEl = document.getElementById("landlord-kpis");
    kpiEl.innerHTML = `
      <div class="kpi-box"><strong>${bench.total_repeat_landlords || landlords.length}</strong>Repeat Landlords</div>
      <div class="kpi-box"><strong>${bench.total_portfolio_properties || 0}</strong>Portfolio Homes</div>
      <div class="kpi-box"><strong>£${((bench.total_annual_rro || 0) / 1e6).toFixed(1)}M</strong>Annual RRO Exposure</div>
    `;

    const q = (document.getElementById("input-landlord-search").value || "").trim().toLowerCase();
    const multiOnly = document.getElementById("chk-multi-council").checked;
    const filtered = landlords.filter((l) => {
      if (multiOnly && !l.is_multi_council) return false;
      if (q) {
        const hay = `${l.agent_name} ${(l.councils || []).join(" ")}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    const grid = document.getElementById("landlords-grid");
    grid.innerHTML = filtered.map((l) => `
      <div class="landlord-card">
        <div class="card-top">
          <div>
            <div class="card-title">${esc(l.agent_name)}</div>
            <div class="card-sub">${l.n_properties} properties · ${l.n_streets} streets · ${(l.councils || []).length} council(s)</div>
          </div>
          ${l.n_likely_illegal > 0 ? `<span class="verdict-badge verdict-likely_illegal">${l.n_likely_illegal} Likely Illegal</span>` : `<span class="verdict-badge verdict-needs_review">${l.n_properties} Flagged</span>`}
        </div>
        <div class="chips-row" style="margin-top:8px;">
          ${l.is_multi_council ? `<span class="chip purple">Cross-Council (${Math.round(l.max_span_km || 0)} km)</span>` : ""}
          <span class="chip">£${Math.round(l.annual_rent_roll || 0).toLocaleString("en-GB")}/yr roll</span>
          <span class="chip">${l.avg_bedrooms || "?"} avg beds</span>
        </div>
        <div class="card-sub" style="margin-top:7px;">Councils: ${esc((l.councils || []).join(", "))}</div>
        <div style="margin-top:10px;">
          <button type="button" class="btn btn-sm" onclick="window.__filterLandlord('${esc(l.agent_name)}')">View Properties on Map →</button>
        </div>
      </div>
    `).join("") || `<div class="loading-state">No repeat landlords match this filter.</div>`;
  }

  function renderCouncilsView() {
    const regs = (state.data && state.data.registers) || [];
    const fois = (state.data && state.data.foi_requests) || [];

    document.getElementById("registers-list").innerHTML = regs.map((r) => {
      const ageToday = daysBetween(r.snapshot_date);
      const stale = ageToday != null && ageToday > 180;
      return `
        <div class="row-card">
          <div>
            <strong>${esc(r.council)}</strong>
            <div class="card-sub">Snapshot: ${fmtDate(r.snapshot_date)} (${ageToday}d old today) · ${(r.n_licences || 0).toLocaleString("en-GB")} licences</div>
          </div>
          <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;">
            <span class="chip ${stale ? "stale" : "fresh"}">${stale ? "Paused (>180d)" : "Active"}</span>
            ${r.register_url ? `<a class="btn btn-xs" href="${esc(r.register_url)}" target="_blank" rel="noopener">Register ↗</a>` : ""}
            <button type="button" class="btn btn-xs" onclick="window.__filterCouncil('${esc(r.council)}')">Filter</button>
          </div>
        </div>
      `;
    }).join("");

    document.getElementById("foi-list").innerHTML = fois.map((f) => `
      <div class="row-card">
        <div>
          <strong>${esc(f.council)}</strong>
          <div class="card-sub">
            <a href="${esc(f.url)}" target="_blank" rel="noopener">${esc(f.wdtk_request_slug)} ↗</a>
            ${f.reference ? ` · Ref: <code>${esc(f.reference)}</code>` : ""}
            ${f.note ? ` · ${esc(f.note)}` : ""}
          </div>
        </div>
        <span class="chip ${f.status === "responded" || f.status === "successful" ? "fresh" : f.status === "overdue" || f.status === "refused" ? "statutory" : "aging"}">${esc(String(f.status).toUpperCase())}</span>
      </div>
    `).join("");
  }

  function populateSelects() {
    const props = (state.data && state.data.properties) || [];
    const councils = Array.from(new Set(props.map((p) => p.council).filter(Boolean))).sort();
    const cSel = document.getElementById("select-council");
    councils.forEach((c) => {
      const opt = document.createElement("option");
      opt.value = c;
      opt.textContent = c;
      cSel.appendChild(opt);
    });

    const catalog = (state.data && state.data.rule_catalog) || {};
    const rSel = document.getElementById("select-rule");
    Object.entries(catalog).forEach(([k, meta]) => {
      const opt = document.createElement("option");
      opt.value = k;
      opt.textContent = meta.label;
      rSel.appendChild(opt);
    });
  }

  function populateMethodAudit() {
    const cal = (state.data && state.data.stats && state.data.stats.calibration_summary) || {};
    const sv = (state.data && state.data.stats && state.data.stats.sv_stats) || {};
    const tiers = (state.data && state.data.stats && state.data.stats.tier_counts) || {};
    const box = document.getElementById("calibration-audit-box");
    const hist = (cal.histogram || []).map((b) => `<span class="chip">${b.range}: ${b.count}</span>`).join(" ");
    box.innerHTML = `
      <div><strong>Audit Snapshot (${fmtDate(cal.audit_date)}):</strong> ${tiers.likely_illegal || 0} Likely Illegal · ${tiers.high_priority || 0} High Priority · ${tiers.needs_review || 0} Needs Check · ${tiers.downgraded || 0} Downgraded</div>
      <div style="margin-top:5px;"><strong>Verification Fixes Applied:</strong> ${cal.sv_refutations_fixed || 0} Street View UPRN refutations corrected · ${cal.stale_or_missing_register_count || 0} properties on stale/missing registers paused · ${sv.checked || 0} Street View ray checks (${sv.exterior_compared || 0} exterior photo comparisons).</div>
      <div class="chips-row" style="margin-top:7px;">${hist}</div>
    `;
  }

  function switchView(viewName) {
    state.view = viewName;
    document.querySelectorAll(".nav-tab").forEach((btn) => btn.classList.toggle("active", btn.dataset.view === viewName));
    document.getElementById("view-properties").classList.toggle("hidden", viewName !== "properties");
    document.getElementById("view-landlords").classList.toggle("hidden", viewName !== "landlords");
    document.getElementById("view-councils").classList.toggle("hidden", viewName !== "councils");
    document.getElementById("mobile-nav").classList.toggle("hidden", viewName !== "properties");
    if (viewName === "properties") {
      setTimeout(() => map.invalidateSize(), 60);
    }
  }

  function setMobileTab(tabName) {
    const ws = document.getElementById("view-properties");
    ws.setAttribute("data-mobile-tab", tabName);
    document.querySelectorAll(".mobile-tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.mobile === tabName));
    if (tabName === "map") setTimeout(() => map.invalidateSize(), 60);
  }

  // Global helpers for inline handlers
  window.__selectProp = (id, fly) => selectProperty(id, fly, true);
  window.__toggleSave = (id) => {
    if (state.savedSet.has(id)) state.savedSet.delete(id);
    else state.savedSet.add(id);
    saveWatchlist();
    const p = (state.data.properties || []).find((x) => x.listing_id === id);
    if (p && state.selectedId === id) renderDossier(p);
    renderPropertiesView();
  };
  window.__copyShareLink = (id) => {
    const p = (state.data.properties || []).find((x) => x.listing_id === id);
    if (!p) return;
    updateUrlParams(p.listing_id, p.agent_name);
    if (navigator.clipboard) navigator.clipboard.writeText(window.location.href).catch(() => {});
  };
  window.__filterLandlord = (name) => {
    state.search = name;
    state.tier = "ALL";
    document.getElementById("input-search").value = name;
    document.querySelectorAll(".tier-pill").forEach((b) => b.classList.toggle("active", b.dataset.tier === "ALL"));
    switchView("properties");
    renderPropertiesView();
  };
  window.__filterCouncil = (council) => {
    state.council = council;
    document.getElementById("select-council").value = council;
    switchView("properties");
    renderPropertiesView();
  };
  window.__openLightbox = (src, caption) => {
    document.getElementById("lightbox-img").src = src;
    document.getElementById("lightbox-caption").textContent = caption;
    document.getElementById("modal-lightbox").classList.add("open");
  };
  window.__openReportModal = (id) => {
    const p = (state.data.properties || []).find((x) => x.listing_id === id);
    if (!p) return;
    const rules = (p.calibrated_flags || []).map((f) => `- ${f.label} (${f.statute}) [Calibrated certainty: ${pct(f.p_joint)}]`).join("\n");
    const txt = [
      `Subject: Suspected Unlicensed / Non-Compliant Rental Property — ${p.determined_address || p.address} (${p.council})`,
      "",
      "Dear Private Sector Housing Team,",
      "",
      "I am reporting a rental advert identified via public-register cross-checking for your verification:",
      `- OpenRent Advert: ${openrentUrl(p)} (ID: ${p.listing_id})`,
      `- Advertised Location: ${p.determined_address || p.address} (${p.determined_postcode || p.postcode_outward || ""})`,
      `- Landlord / Agent Name: ${p.agent_name}`,
      `- Advertised Size & Rent: ${p.bedrooms || "?"} bedrooms, £${p.rent_pcm || "?"}/month`,
      `- Detected On: ${fmtDate(p.detected_at)} (${daysBetween(p.detected_at)} days ago)`,
      `- Council Register Snapshot Checked: ${fmtDate(p.register_snapshot_date)}`,
      "",
      "Rules Flagged:",
      rules || "- See attached verification notes.",
      "",
      "Note: Time has elapsed since detection; please confirm against your live register whether a licence or exemption has since been granted.",
    ].join("\n");
    document.getElementById("report-textarea").value = txt;
    document.getElementById("btn-email-report").href = `mailto:?subject=${encodeURIComponent("Suspected Unlicensed Rental: " + (p.determined_address || p.address))}&body=${encodeURIComponent(txt)}`;
    document.getElementById("modal-report").classList.add("open");
  };

  // Event Listeners
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });
  document.querySelectorAll(".mobile-tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => setMobileTab(btn.dataset.mobile));
  });
  document.querySelectorAll(".tier-pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      state.tier = pill.dataset.tier;
      document.querySelectorAll(".tier-pill").forEach((x) => x.classList.toggle("active", x === pill));
      renderPropertiesView();
    });
  });

  document.getElementById("input-search").addEventListener("input", (e) => { state.search = e.target.value; renderPropertiesView(); });
  document.getElementById("select-council").addEventListener("change", (e) => { state.council = e.target.value; renderPropertiesView(); });
  document.getElementById("select-rule").addEventListener("change", (e) => { state.rule = e.target.value; renderPropertiesView(); });
  document.getElementById("select-sort").addEventListener("change", (e) => { state.sortBy = e.target.value; renderPropertiesView(); });
  document.getElementById("chk-saved-only").addEventListener("change", (e) => { state.savedOnly = e.target.checked; renderPropertiesView(); });

  document.getElementById("btn-reset-filters").addEventListener("click", () => {
    state.tier = "ALL";
    state.search = "";
    state.council = "ALL";
    state.rule = "ALL";
    state.sortBy = "illegal_first";
    state.savedOnly = false;
    document.getElementById("input-search").value = "";
    document.getElementById("select-council").value = "ALL";
    document.getElementById("select-rule").value = "ALL";
    document.getElementById("select-sort").value = "illegal_first";
    document.getElementById("chk-saved-only").checked = false;
    document.querySelectorAll(".tier-pill").forEach((b) => b.classList.toggle("active", b.dataset.tier === "ALL"));
    renderPropertiesView();
  });

  document.getElementById("btn-export-csv").addEventListener("click", () => {
    const list = getFilteredProperties();
    const header = ["listing_id", "verdict_tier", "p_statutory", "p_calibrated", "address", "council", "bedrooms", "rent_pcm", "agent_name", "detected_at", "register_snapshot_date", "flags", "url"];
    const rows = [header.join(",")].concat(list.map((p) => [
      p.listing_id, p.verdict_tier, p.p_statutory, p.p_calibrated,
      `"${String(p.determined_address || p.address).replace(/"/g, '""')}"`,
      `"${String(p.council).replace(/"/g, '""')}"`,
      p.bedrooms || "", p.rent_pcm || "",
      `"${String(p.agent_name).replace(/"/g, '""')}"`,
      p.detected_at, p.register_snapshot_date || "",
      `"${(p.flag_kinds || []).join(";")}"`,
      openrentUrl(p),
    ].join(",")));
    const blob = new Blob([rows.join("\n")], { type: "text/csv;charset=utf-8;" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "landlord-radar-filtered.csv";
    a.click();
  });

  document.getElementById("btn-locate-me").addEventListener("click", () => {
    if (!navigator.geolocation) return;
    navigator.geolocation.getCurrentPosition((pos) => {
      map.flyTo([pos.coords.latitude, pos.coords.longitude], 13, { duration: 0.6 });
    });
  });

  document.getElementById("input-landlord-search").addEventListener("input", renderLandlordsView);
  document.getElementById("chk-multi-council").addEventListener("change", renderLandlordsView);

  // Modals
  document.getElementById("btn-open-method").addEventListener("click", () => document.getElementById("modal-method").classList.add("open"));
  document.getElementById("btn-close-method").addEventListener("click", () => document.getElementById("modal-method").classList.remove("open"));
  document.getElementById("btn-close-report").addEventListener("click", () => document.getElementById("modal-report").classList.remove("open"));
  document.getElementById("btn-close-lightbox").addEventListener("click", () => document.getElementById("modal-lightbox").classList.remove("open"));
  document.getElementById("btn-copy-report").addEventListener("click", () => {
    const txt = document.getElementById("report-textarea").value;
    if (navigator.clipboard) navigator.clipboard.writeText(txt).catch(() => {});
  });
  document.getElementById("btn-dismiss-banner").addEventListener("click", () => document.getElementById("deep-link-banner").classList.add("hidden"));

  // Load data.json and bootstrap
  fetch("./data.json")
    .then((r) => {
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      return r.json();
    })
    .then((data) => {
      state.data = data;
      state.portfolioCounts = {};
      (data.properties || []).forEach((p) => {
        if (p.agent_name && p.agent_name !== "Unattributed Agent") {
          state.portfolioCounts[p.agent_name] = (state.portfolioCounts[p.agent_name] || 0) + 1;
        }
      });

      renderFreshnessPill();
      renderTierCounts();
      populateSelects();
      populateMethodAudit();
      renderLandlordsView();
      renderCouncilsView();

      const params = new URLSearchParams(window.location.search);
      const qListing = params.get("listing");
      const qLandlord = params.get("landlord");

      let matched = null;
      if (qListing) {
        matched = (data.properties || []).find((p) => p.listing_id === qListing);
        if (!matched) {
          const banner = document.getElementById("deep-link-banner");
          document.getElementById("deep-link-banner-text").textContent =
            `Listing ${qListing}${qLandlord ? ` (${qLandlord})` : ""} is no longer in the latest audit (${fmtDate(data.generated_at)}) — it may have been removed or resolved. Showing highest-priority illegal properties first.`;
          banner.classList.remove("hidden");
        }
      }

      if (!matched && qLandlord) {
        const byLandlord = (data.properties || []).find((p) => p.agent_name === qLandlord);
        if (byLandlord) {
          state.search = qLandlord;
          document.getElementById("input-search").value = qLandlord;
          matched = byLandlord;
        }
      }

      if (!matched && (data.properties || []).length > 0) {
        matched = data.properties[0];
      }

      if (matched) {
        state.selectedId = matched.listing_id;
        state.selectedAgent = matched.agent_name !== "Unattributed Agent" ? matched.agent_name : null;
        renderDossier(matched);
      }
      renderPropertiesView();
    })
    .catch((err) => {
      document.getElementById("property-list").innerHTML = `<div class="loading-state">Failed to load audit data (${esc(err.message)}).</div>`;
    });
})();
