(function () {
  "use strict";

  const WATCHLIST_KEY = "lr_saved_watchlist_v2";
  const THEME_KEY = "lr_theme_v2";
  const TUTORIAL_COOKIE = "lr_tutorial_dismissed";

  const ALLOWED_TIERS = new Set(["definitely_illegal", "likely_illegal", "high_priority"]);

  const TIER_ORDER = {
    definitely_illegal: 4,
    likely_illegal: 3,
    high_priority: 2,
  };

  const TIER_COLORS = {
    definitely_illegal: "#991b1b",
    likely_illegal: "#b91c1c",
    high_priority: "#b45309",
  };

  const TIER_PLAIN_LABELS = {
    definitely_illegal: "Definitely Illegal",
    likely_illegal: "Likely Illegal",
    high_priority: "High Priority",
  };

  const VIDEO_EXPLAINER_GRAPHICS = [
    {
      src: "./video_graphics/step2_street_zero_legal_doors.jpg",
      title: "1. Zero Legal Doors Anywhere on the Street",
      caption: "OpenRent hides door numbers. We check every house on the street — if zero houses hold a valid HMO licence for that size, any door advertised is unlicensed.",
    },
    {
      src: "./video_graphics/step3_street_benefit_of_doubt.jpg",
      title: "2. Benefit of the Doubt When a Licensed House Exists",
      caption: "If even one house on the street holds a matching HMO licence, we match the advert there and keep the landlord off the public alert list to avoid false accusations.",
    },
    {
      src: "./video_graphics/step4_two_part_certainty.jpg",
      title: "3. Splitting House Identity From Rule Breach",
      caption: "Confidence multiplies how sure we are which house it is (p_identity) by how strong the rule breach is (p_breach) — weak or unclear addresses never appear here.",
    },
    {
      src: "./video_graphics/step5_streetview_verification.jpg",
      title: "4. Pinning Down Exact Doors via Street View",
      caption: "Where exterior photos exist, Street View camera rays compare the target house frontage against a neighbour control to confirm or clear a specific door.",
    },
    {
      src: "./video_graphics/step1_open_data_checks.jpg",
      title: "5. Three Public Open-Data Checks",
      caption: "Adverts are checked against GOV.UK EPC energy grades (F/G), council HMO licence registers, and EPC room counts vs the 6.51 m² legal bedroom minimum.",
    },
  ];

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
    tutStep: 0,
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

  function hasTutorialDismissed() {
    return document.cookie.split(";").some((p) => p.trim().startsWith(`${TUTORIAL_COOKIE}=1`));
  }

  function setTutorialDismissed() {
    document.cookie = `${TUTORIAL_COOKIE}=1; max-age=31536000; path=/; SameSite=Lax`;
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

  // Keep only non-refuted High Priority / Likely Illegal / Definitely Illegal properties.
  function isPublicAlertProperty(p) {
    if (!ALLOWED_TIERS.has(p.verdict_tier)) return false;
    const activeFlags = p.calibrated_flags || [];
    if (activeFlags.length === 0) return false;
    const sv = p.sv_verification || {};
    if (sv.status === "refuted_wrong_uprn" && (p.p_statutory || 0) < 0.50) {
      return false;
    }
    return true;
  }

  function renderVideoGraphicsGrid(items, compact) {
    const cls = compact ? "video-gallery-compact" : "video-gallery-grid";
    return `<div class="${cls}">${items.map((fig) => `
      <figure class="video-fig-card" onclick="window.__openLightbox('${esc(fig.src)}','${esc(fig.title + " — " + fig.caption)}')">
        <img src="${esc(fig.src)}" alt="${esc(fig.title)}" loading="lazy">
        <figcaption class="video-fig-caption">
          <strong>${esc(fig.title)}</strong>
          <span>${esc(fig.caption)}</span>
        </figcaption>
      </figure>
    `).join("")}</div>`;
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

  // Step-through Tutorial Splash Screen (Landsat-style)
  const TUTORIAL_SLIDES = [
    {
      title: "Welcome to Landlord Radar",
      lead: "Inspect High Priority and Likely Illegal shared rentals flagged across England using public council registers and energy certificates.",
      graphic: `
        <div class="tut-schematic-row">
          <div><strong>LANDLORD RADAR</strong><div class="card-sub">Public Register &amp; EPC Cross-Check</div></div>
          <div style="display:flex;gap:5px;flex-wrap:wrap;">
            <span class="verdict-badge verdict-likely_illegal">Likely Illegal</span>
            <span class="verdict-badge verdict-high_priority">High Priority</span>
          </div>
        </div>`,
      items: [
        ["Strong leads only", "Downgraded, cleared, refuted, and low-confidence listings have been removed so only High Priority and Likely Illegal alerts remain."],
        ["Illegal properties first", "Large shared homes with zero licensed houses anywhere on their street are automatically ranked at the top."],
        ["Re-open anytime", "Click Quick Tour in the top bar whenever you want to revisit this walkthrough."],
      ],
    },
    {
      title: "1. Browse & Filter Alerts",
      lead: "Use the status tabs, council filter, and search box to narrow down alerts or explore them on the interactive map.",
      graphic: `
        <div class="tut-schematic-row">
          <span class="verdict-badge verdict-likely_illegal">Likely Illegal</span>
          <span class="verdict-badge verdict-high_priority">High Priority</span>
          <span class="chip">Search street, postcode, alias…</span>
        </div>`,
      items: [
        ["Switch between tiers", "Filter between All Flagged, Likely Illegal, and High Priority alerts, or inspect one council area at a time."],
        ["Saved shortlist", "Star any property to track it in your personal Saved (★) shortlist in your browser."],
        ["Privacy-safe aliases", "Landlord names on the public site are replaced with anonymous two-word aliases (such as Warm Fallow)."],
      ],
    },
    {
      title: "2. How This Was Worked Out (Address Uncertainty)",
      lead: "Because OpenRent hides exact door numbers, we check every building on the street before flagging — so no innocent house is accused by mistake.",
      graphic: `
        <div class="tut-img-row">
          <img src="./video_graphics/step2_street_zero_legal_doors.jpg" alt="Zero legal doors on street explainer diagram">
          <img src="./video_graphics/step3_street_benefit_of_doubt.jpg" alt="Benefit of the doubt explainer diagram">
        </div>`,
      items: [
        ["Test every door on the street", "If even one building holds a matching HMO licence, the advert gets the benefit of the doubt and stays off this list."],
        ["Two separate scores", "Every flag multiplies address certainty (which house?) by rule strength (is it breaking the law?)."],
        ["Interactive diagrams", "Open 'How This Was Worked Out' in the header or inside any property for the full explainer visuals."],
      ],
    },
    {
      title: "3. Check Dates & Verify Yourself",
      lead: "Licensing changes over time — always check the date an alert was made and confirm against live official records.",
      graphic: `
        <div class="tut-schematic-row">
          <span class="chip aging">Classified: 17 Nov 2026</span>
          <span class="chip fresh">OpenRent ↗</span>
          <span class="chip fresh">Official EPC ↗</span>
          <span class="chip fresh">HMO Register ↗</span>
        </div>`,
      items: [
        ["Decision & evidence dates", "Every property states the exact date it was classified alongside the council register export date."],
        ["Elapsed-time caveat", "If days have passed since the snapshot date, a landlord may have gained a licence or EPC exemption since."],
        ["Check it yourself", "Direct links open the OpenRent advert, GOV.UK EPC record, PRS Exemptions Register, and council HMO register."],
      ],
    },
    {
      title: "4. Repeat Landlords & Council Coverage",
      lead: "Spot anonymised operators running multiple high-priority homes and see how much of England & Wales currently has indexed HMO registers.",
      graphic: `
        <div class="tut-schematic-row">
          <span class="chip purple">Multi-Property Aliases</span>
          <span class="chip fresh">318 E&amp;W Authorities</span>
          <span class="chip aging">180-Day Freshness Limit</span>
        </div>`,
      items: [
        ["Repeat Landlords tab", "Find anonymised landlord aliases linked to 2+ Likely Illegal or High Priority homes and trace them on the map."],
        ["Council Registers tab", "See every indexed council HMO register, its exact snapshot age, and national coverage across 318 housing authorities in England & Wales."],
        ["Draft a council email", "Inside any property view, generate a ready-to-send housing enforcement report in one click."],
      ],
    },
  ];

  function renderTutorialStep() {
    const slide = TUTORIAL_SLIDES[state.tutStep];
    document.getElementById("tut-title").textContent = slide.title;
    document.getElementById("tut-lead").textContent = slide.lead;
    document.getElementById("tut-graphic").innerHTML = slide.graphic;
    document.getElementById("tut-items").innerHTML = slide.items
      .map(([lbl, det]) => `<div class="tut-item"><strong>${esc(lbl)}</strong><span>${esc(det)}</span></div>`)
      .join("");
    document.getElementById("tut-counter").textContent = `${state.tutStep + 1} / ${TUTORIAL_SLIDES.length}`;
    document.getElementById("btn-tut-prev").disabled = state.tutStep === 0;
    const nextBtn = document.getElementById("btn-tut-next");
    nextBtn.textContent = state.tutStep === TUTORIAL_SLIDES.length - 1 ? "Finish" : "Next ›";
  }

  function openTutorial() {
    state.tutStep = 0;
    renderTutorialStep();
    document.getElementById("modal-tutorial").classList.add("open");
  }

  function closeTutorial(persistDismiss) {
    if (persistDismiss) setTutorialDismissed();
    document.getElementById("modal-tutorial").classList.remove("open");
  }

  document.getElementById("btn-open-tutorial").addEventListener("click", openTutorial);
  document.getElementById("btn-close-tutorial").addEventListener("click", () => closeTutorial(false));
  document.getElementById("btn-tut-later").addEventListener("click", () => closeTutorial(false));
  document.getElementById("btn-tut-dont-show").addEventListener("click", () => closeTutorial(true));
  document.getElementById("modal-tutorial").addEventListener("click", (e) => {
    if (e.target === e.currentTarget) closeTutorial(false);
  });
  document.getElementById("btn-tut-prev").addEventListener("click", () => {
    if (state.tutStep > 0) {
      state.tutStep -= 1;
      renderTutorialStep();
    }
  });
  document.getElementById("btn-tut-next").addEventListener("click", () => {
    if (state.tutStep >= TUTORIAL_SLIDES.length - 1) {
      closeTutorial(true);
    } else {
      state.tutStep += 1;
      renderTutorialStep();
    }
  });
  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      document.getElementById("modal-lightbox").classList.remove("open");
      document.getElementById("modal-method").classList.remove("open");
      document.getElementById("modal-report").classList.remove("open");
      closeTutorial(false);
      return;
    }
    const tutOpen = document.getElementById("modal-tutorial").classList.contains("open");
    if (!tutOpen) return;
    if (e.key === "ArrowRight" && state.tutStep < TUTORIAL_SLIDES.length - 1) {
      state.tutStep += 1;
      renderTutorialStep();
    } else if (e.key === "ArrowLeft" && state.tutStep > 0) {
      state.tutStep -= 1;
      renderTutorialStep();
    }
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
        const svAddr = p.sv_refutation_fixed ? "" : ((p.sv_verification && p.sv_verification.sv_reverse_address) || "");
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
    const props = (state.data && state.data.properties) || [];
    const counts = { likely_illegal: 0, high_priority: 0 };
    props.forEach((p) => {
      counts[p.verdict_tier] = (counts[p.verdict_tier] || 0) + 1;
    });
    document.getElementById("cnt-all").textContent = props.length;
    document.getElementById("cnt-illegal").textContent = (counts.definitely_illegal || 0) + (counts.likely_illegal || 0);
    document.getElementById("cnt-priority").textContent = counts.high_priority || 0;
  }

  function renderFreshnessPill() {
    const auditIso = (state.data && state.data.stats && state.data.stats.calibration_summary && state.data.stats.calibration_summary.audit_date) || "2026-11-17";
    const days = daysBetween(auditIso);
    const activeCount = (state.data && state.data.properties && state.data.properties.length) || 0;
    const pill = document.getElementById("audit-freshness-pill");
    const ago = days === 0 ? "today" : `${days}d ago`;
    pill.textContent = `${activeCount} high-confidence alerts · Checked ${fmtDate(auditIso)} (${ago})`;
  }

  function renderEmptyDossier() {
    const panel = document.getElementById("dossier-panel");
    panel.innerHTML = `
      <div class="dossier-empty" style="text-align:left;margin:0;padding:12px 4px;">
        <h3>Pick a property to inspect</h3>
        <p style="margin-bottom:10px;">Only <strong>High Priority</strong> and <strong>Likely Illegal</strong> properties are shown; downgraded, cleared, and refuted items are excluded. Click any card or map pin to see full evidence dates and check it yourself.</p>
        <div class="section-block" style="margin-top:10px;">
          <span class="section-label">How This Was Worked Out (Explainer Visuals)</span>
          ${renderVideoGraphicsGrid(VIDEO_EXPLAINER_GRAPHICS.slice(0, 4), true)}
        </div>
      </div>
    `;
  }

  function renderPropertiesView() {
    const list = getFilteredProperties();
    document.getElementById("filtered-count").textContent = `${list.length} ${list.length === 1 ? "property" : "properties"}`;

    const listEl = document.getElementById("property-list");
    listEl.innerHTML = "";
    markerLayer.clearLayers();
    markerById = {};

    if (!list.length) {
      listEl.innerHTML = `<div class="loading-state">No alerts match your current filters. Try clicking Reset or choosing another council.</div>`;
      return;
    }

    const frag = document.createDocumentFragment();

    list.forEach((p) => {
      const tier = p.verdict_tier || "high_priority";
      const tierLabel = TIER_PLAIN_LABELS[tier] || p.verdict_label;
      const color = TIER_COLORS[tier] || "#b45309";
      const marker = L.circleMarker([p.lat, p.lng], {
        radius: tier === "likely_illegal" || tier === "definitely_illegal" ? 7.5 : 6.5,
        color: "#ffffff",
        weight: 1.5,
        fillColor: color,
        fillOpacity: 0.92,
      }).addTo(markerLayer);

      const dispAddr = p.determined_address || p.address;
      marker.bindPopup(
        `<div style="font-size:12px;line-height:1.4;">
          <strong>${esc(dispAddr)}</strong><br>
          <span>${esc(tierLabel)} (${pct(p.p_calibrated)}) · ${esc(p.council)}</span><br>
          <a href="#" onclick="event.preventDefault();window.__selectProp('${esc(p.listing_id)}',false);">Open details →</a>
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

      const portCount = (state.portfolioCounts && state.portfolioCounts[p.agent_name]) || 1;
      const detectedDays = daysBetween(p.detected_at);
      const regBadgeCls = p.register_status || "missing";
      const regText = p.register_snapshot_date
        ? `Register: ${fmtDate(p.register_snapshot_date)}`
        : "No register snapshot";

      card.innerHTML = `
        <div class="card-top">
          <div>
            <div class="card-title">${esc(dispAddr)}</div>
            <div class="card-sub">${esc(p.council)} · ${esc(p.determined_postcode || p.postcode_outward || "")}</div>
          </div>
          <span class="verdict-badge verdict-${tier}">${esc(tierLabel)} · ${pct(p.p_calibrated)}</span>
        </div>
        <div class="card-facts">
          <span><strong>${p.rent_pcm ? "£" + Math.round(p.rent_pcm) + "/mo" : "Rent N/A"}</strong></span>
          <span>${p.bedrooms ? p.bedrooms + " beds" : "Room let"}</span>
          <span>Alias: <strong>${esc(p.agent_name)}</strong>${portCount > 1 ? ` (${portCount})` : ""}</span>
        </div>
        <div class="chips-row">${chips}</div>
        <div class="card-time">
          <span>${tier === "likely_illegal" ? "Classified" : "Flagged"} ${fmtDate(p.detected_at)} (${detectedDays}d ago)</span>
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
    const tier = p.verdict_tier || "high_priority";
    const tierLabel = TIER_PLAIN_LABELS[tier] || p.verdict_label;
    const dispAddr = p.determined_address || p.address;
    const isSaved = state.savedSet.has(p.listing_id);
    const numId = String(p.listing_id || "").replace(/^openrent-/, "");
    const openrentLink = openrentUrl(p);
    const catalog = (state.data && state.data.rule_catalog) || {};

    const detectedDays = daysBetween(p.detected_at);
    const regDaysToday = daysBetween(p.register_snapshot_date);
    const sv = p.sv_verification;
    const svDateStr = sv && sv.verified_at ? `${fmtDate(sv.verified_at)} (${daysBetween(sv.verified_at)}d ago)` : null;

    // 1. How this was worked out (plain-English active issue cards — zero refuted items shown)
    const activeRulesHtml = (p.calibrated_flags || []).map((f) => {
      const meta = catalog[f.kind] || {};
      const isPaused = f.status === "paused";
      const cls = isPaused ? "cleared" : (f.category === "indicative" ? "indicative" : "");
      const chipCls = isPaused ? "missing" : (f.category === "statutory" ? "statutory" : "indicative");
      const badgeTxt = isPaused
        ? "Paused (old/missing register)"
        : `${f.category === "statutory" ? "Likely Law Breach" : "Warning Sign"} · ${pct(f.p_joint)} confident`;
      return `
        <div class="rule-card ${cls}">
          <div class="rule-card-head">
            <span>${esc(f.label)}</span>
            <span class="chip ${chipCls}">${badgeTxt}</span>
          </div>
          <div class="rule-desc">${esc(isPaused && f.refuted_reason ? f.refuted_reason : (meta.plain_desc || ""))}</div>
          <div class="rule-statute">Rule: ${esc(f.statute)}</div>
        </div>
      `;
    }).join("");

    // 2. When this was checked & what date the evidence is from
    const regStatusLabel = {
      fresh: "Up to date when checked",
      aging: "Slightly aged when checked",
      old: "Older snapshot (3–6 months)",
      stale: "Too old (>180 days — licence checks paused)",
      missing: "No register loaded for this area",
    }[p.register_status] || "Unknown";

    const classifiedVerb = tier === "likely_illegal" || tier === "definitely_illegal"
      ? `Classified as ${tierLabel} on`
      : "Flagged High Priority on";

    const evidenceDatesLine = [
      `Evidence & rules checked ${fmtDate(p.detected_at)}`,
      p.register_snapshot_date ? `Council register from ${fmtDate(p.register_snapshot_date)}` : "No council register",
      svDateStr ? `Street View checked ${fmtDate(sv.verified_at)}` : null,
    ].filter(Boolean).join(" · ");

    const caveatHtml = detectedDays > 0
      ? `<div class="freshness-caveat"><strong>Check for changes since ${fmtDate(p.detected_at)}:</strong> ${detectedDays} days have passed since this evidence was checked. A landlord may have registered an HMO licence or EPC exemption since — use <strong>Check It Yourself</strong> below to confirm live records.</div>`
      : "";

    // 3. Check It Yourself (2x2 links)
    const regUrl = p.council_register_url || "https://www.gov.uk/search-local-council";
    const epcUrl = (p.sv_refutation_fixed ? p.epc_search_url : (p.epc_url || p.epc_search_url)) || "https://www.gov.uk/find-energy-certificate";
    const prsUrl = p.prs_exemptions_url || "https://www.view-energy-efficiency-exemptions.service.gov.uk/";
    const epcSub = (!p.sv_refutation_fixed && (p.epc_address || p.epc_match_label))
      ? (p.epc_address || p.epc_match_label)
      : "Search energy certificates on GOV.UK";

    // 4. Collapsed fine detail: Full Evidence & Confidence Scores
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

    // 5. Collapsed fine detail: Street View Door Check
    let svBadge = "Not checked";
    let svBadgeCls = "missing";
    let svBodyHtml = `<p>No Google Street View check has been run on this advert yet.</p>`;
    if (sv) {
      if (sv.status === "confirmed_match") {
        svBadge = "Door Confirmed";
        svBadgeCls = "fresh";
      } else if (sv.status === "refuted_wrong_uprn") {
        svBadge = "Street-Wide Rule Applies";
        svBadgeCls = "aging";
      } else if (sv.status === "ambiguous_terrace") {
        svBadge = "Similar Terrace Houses";
        svBadgeCls = "aging";
      } else if (sv.status === "ray_confirmed_no_exterior_photo") {
        svBadge = "Indoor Photos Only";
        svBadgeCls = "missing";
      }

      if (sv.status === "refuted_wrong_uprn") {
        svBodyHtml = `<p>Street View ruled out the initial candidate door number, so the address reverted strictly to street level (<strong>${esc(dispAddr)}</strong>). The active flag still applies because every building on this street lacks an HMO licence.</p>`;
      } else {
        const imgs = [];
        if (sv.openrent_img_rel) imgs.push({ src: `./${sv.openrent_img_rel}`, label: "OpenRent Photo" });
        if (sv.sv_target_img_rel) imgs.push({ src: `./${sv.sv_target_img_rel}`, label: `Street View (${sv.sv_reverse_address || "Target"})` });
        if (sv.sv_contrast_img_rel) imgs.push({ src: `./${sv.sv_contrast_img_rel}`, label: "Neighbour House" });

        const galleryHtml = imgs.length
          ? `<div class="sv-gallery">${imgs.map((im) => `
              <div class="sv-thumb" onclick="window.__openLightbox('${esc(im.src)}','${esc(im.label)}')">
                <img src="${esc(im.src)}" alt="${esc(im.label)}" loading="lazy">
                <span>${esc(im.label)}</span>
              </div>`).join("")}</div>`
          : "";

        svBodyHtml = `
          <div><strong>Check result:</strong> ${esc(svBadge)} ${svDateStr ? `(checked ${esc(svDateStr)})` : ""}</div>
          <div><strong>Street View direction:</strong> ${esc(sv.sv_reverse_address || "Unknown")} · Distance from camera line: ${sv.ray_lateral_offset_m != null ? sv.ray_lateral_offset_m + "m" : "N/A"}</div>
          ${sv.target_similarity != null ? `<div><strong>Photo match score:</strong> Target ${(sv.target_similarity * 100).toFixed(1)}% vs Neighbour ${sv.contrast_similarity != null ? (sv.contrast_similarity * 100).toFixed(1) + "%" : "N/A"}</div>` : ""}
          ${galleryHtml}
          ${sv.evidence_summary ? `<div style="font-size:0.71rem;color:var(--text-2);">${esc(sv.evidence_summary)}</div>` : ""}
        `;
      }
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
          <span>${esc(tierLabel)}</span>
          <span>${pct(p.p_calibrated)} confident</span>
        </div>
        <p>${esc((state.data.tier_meta && state.data.tier_meta[tier] && state.data.tier_meta[tier].detail) || "")}</p>
        <div class="verdict-date-note">${classifiedVerb} ${fmtDate(p.detected_at)} (${detectedDays} days ago) · ${esc(evidenceDatesLine)}</div>
      </div>

      <div class="section-block">
        <span class="section-label">How This Was Worked Out</span>
        ${activeRulesHtml}
        <details class="expand-box">
          <summary>
            <span>Visual Guide: How Street-Wide Address Uncertainty Works</span>
            <span class="chip">Diagrams</span>
          </summary>
          <div class="expand-body">
            <p>When an advert hides its door number, we check every building on the street first so we never accuse an innocent house or landlord. Click any diagram to enlarge:</p>
            ${renderVideoGraphicsGrid(VIDEO_EXPLAINER_GRAPHICS.slice(0, 3), true)}
          </div>
        </details>
      </div>

      <div class="section-block">
        <span class="section-label">When This Was Checked</span>
        <div class="freshness-box">
          <div class="freshness-grid">
            <div>
              <div class="freshness-label">${tier === "likely_illegal" ? "Classified Illegal On" : "Flagged High Priority On"}</div>
              <div class="freshness-val">${fmtDate(p.detected_at)} (${detectedDays}d ago)</div>
            </div>
            <div>
              <div class="freshness-label">Council Register Date</div>
              <div class="freshness-val">${p.register_snapshot_date ? `${fmtDate(p.register_snapshot_date)} (${regDaysToday}d old today)` : "Not indexed"}</div>
            </div>
            <div>
              <div class="freshness-label">Evidence Freshness</div>
              <div class="freshness-val">${esc(regStatusLabel)}</div>
            </div>
            <div>
              <div class="freshness-label">Landlord Alias (Public)</div>
              <div class="freshness-val">${esc(p.agent_name)}</div>
            </div>
          </div>
          ${caveatHtml}
        </div>
      </div>

      <div class="section-block">
        <span class="section-label">Check It Yourself</span>
        <div class="verify-grid">
          <a class="verify-link" href="${esc(openrentLink)}" target="_blank" rel="noopener">
            <strong>OpenRent Advert #${esc(numId)} ↗</strong>
            <span>See original advert, photos &amp; rent</span>
          </a>
          <a class="verify-link" href="${esc(epcUrl)}" target="_blank" rel="noopener">
            <strong>Official EPC (${esc(!p.sv_refutation_fixed && p.epc_current_band ? "Band " + p.epc_current_band : (p.determined_postcode || p.postcode_outward || "Search"))}) ↗</strong>
            <span>${esc(epcSub)}</span>
          </a>
          <a class="verify-link" href="${esc(prsUrl)}" target="_blank" rel="noopener">
            <strong>EPC Exemptions Register ↗</strong>
            <span>Check if an F/G exemption was registered</span>
          </a>
          <a class="verify-link" href="${esc(regUrl)}" target="_blank" rel="noopener">
            <strong>${esc(p.council === "Unresolved" ? "Find Council Register" : p.council + " HMO Register")} ↗</strong>
            <span>Check if licensed since ${fmtDate(p.register_snapshot_date || p.detected_at)}</span>
          </a>
        </div>
      </div>

      <details class="expand-box">
        <summary>
          <span>Detailed Evidence &amp; Scores</span>
          <span class="chip">${pct(p.p_calibrated)} overall</span>
        </summary>
        <div class="expand-body">
          ${p.street_alternative_note ? `<div><strong>Street-wide house check:</strong> ${esc(p.street_alternative_note)}</div>` : ""}
          ${probRows ? `
            <table class="prob-table">
              <thead><tr><th>Issue</th><th>Right House</th><th>Breach Odds</th><th>Freshness</th><th>Combined</th></tr></thead>
              <tbody>${probRows}</tbody>
            </table>
          ` : ""}
          ${p.evasion_signals && p.evasion_signals.length ? `<div><strong>Hidden-HMO clues (${p.evasion_score}/100):</strong><ul class="ev-list">${p.evasion_signals.map((s) => `<li>${esc(s)}</li>`).join("")}</ul></div>` : ""}
          ${evListHtml ? `<div><strong>Full check notes:</strong><ul class="ev-list">${evListHtml}</ul></div>` : ""}
          <div style="font-size:0.68rem;color:var(--text-2);">ID: <code>${esc(p.listing_id)}</code> · Coords: ${p.lat}, ${p.lng} · Pin accuracy: ±${p.uncertainty_radius_m || "?"}m</div>
        </div>
      </details>

      <details class="expand-box">
        <summary>
          <span>Street View Door Check (Fine Detail)</span>
          <span class="chip ${svBadgeCls}">${esc(svBadge)}</span>
        </summary>
        <div class="expand-body">${svBodyHtml}</div>
      </details>

      <details class="expand-box">
        <summary>
          <span>Tenant Rights &amp; Report to Council</span>
          <span class="chip fresh">Up to ${esc(annualRro)} rent back</span>
        </summary>
        <div class="expand-body">
          <p>Tenants in an unlicensed HMO can claim back up to 12 months' rent through a <strong>Rent Repayment Order</strong> (about <strong>${esc(annualRro)}</strong>/yr here). Landlords cannot use a Section 21 no-fault eviction while unlicensed, and councils can fine up to £30,000.</p>
          <div>
            <button type="button" class="btn primary btn-sm" onclick="window.__openReportModal('${esc(p.listing_id)}')">Draft Email to Council</button>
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
    const propsByAgent = {};
    ((state.data && state.data.properties) || []).forEach((p) => {
      if (p.agent_name && p.agent_name !== "Unattributed Agent") {
        (propsByAgent[p.agent_name] = propsByAgent[p.agent_name] || []).push(p);
      }
    });

    const landlords = ((state.data && state.data.landlords) || [])
      .map((l) => {
        const active = propsByAgent[l.agent_name] || [];
        return {
          ...l,
          n_properties: active.length,
          n_likely_illegal: active.filter((x) => x.verdict_tier === "likely_illegal" || x.verdict_tier === "definitely_illegal").length,
          n_high_priority: active.filter((x) => x.verdict_tier === "high_priority").length,
          councils: Array.from(new Set(active.map((x) => x.council).filter((c) => c && c !== "Unresolved"))).sort(),
        };
      })
      .filter((l) => l.n_properties >= 2)
      .sort((a, b) => (b.n_likely_illegal - a.n_likely_illegal) || (b.n_high_priority - a.n_high_priority) || (b.n_properties - a.n_properties));

    const totalRoll = landlords.reduce((acc, l) => acc + (Number(l.annual_rent_roll) || 0), 0);
    document.getElementById("landlord-kpis").innerHTML = `
      <div class="kpi-box"><strong>${landlords.length}</strong>Repeat Aliases</div>
      <div class="kpi-box"><strong>${landlords.reduce((acc, l) => acc + l.n_properties, 0)}</strong>Flagged Homes</div>
      <div class="kpi-box"><strong>£${(totalRoll / 1e3).toFixed(0)}k</strong>Annual Rent Roll</div>
    `;

    const q = (document.getElementById("input-landlord-search").value || "").trim().toLowerCase();
    const multiOnly = document.getElementById("chk-multi-council").checked;
    const filtered = landlords.filter((l) => {
      if (multiOnly && l.councils.length < 2) return false;
      if (q) {
        const hay = `${l.agent_name} ${l.councils.join(" ")}`.toLowerCase();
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
            <div class="card-sub">${l.n_properties} alerts · ${l.n_streets} streets · ${l.councils.length} council(s)</div>
          </div>
          ${l.n_likely_illegal > 0 ? `<span class="verdict-badge verdict-likely_illegal">${l.n_likely_illegal} Likely Illegal</span>` : `<span class="verdict-badge verdict-high_priority">${l.n_high_priority} High Priority</span>`}
        </div>
        <div class="chips-row" style="margin-top:8px;">
          ${l.councils.length >= 2 ? `<span class="chip purple">Cross-Council (${Math.round(l.max_span_km || 0)} km)</span>` : ""}
          <span class="chip">£${Math.round(l.annual_rent_roll || 0).toLocaleString("en-GB")}/yr roll</span>
          <span class="chip">${l.avg_bedrooms || "?"} avg beds</span>
        </div>
        <div class="card-sub" style="margin-top:7px;">Councils: ${esc(l.councils.join(", "))}</div>
        <div style="margin-top:10px;">
          <button type="button" class="btn btn-sm" onclick="window.__filterLandlord('${esc(l.agent_name)}')">Show on Map →</button>
        </div>
      </div>
    `).join("") || `<div class="loading-state">No repeat landlord aliases match this filter.</div>`;
  }

  function renderCouncilsView() {
    const regs = (state.data && state.data.registers) || [];
    const cov = (state.data && state.data.stats && state.data.stats.authority_coverage) || {};
    const totalEw = Number(cov.total_ew_authorities || 318);
    const engTotal = Number(cov.england_housing_authorities || 296);
    const walesTotal = Number(cov.wales_housing_authorities || 22);

    let activeToday = 0;
    let staleToday = 0;
    let totalLicences = 0;
    const regHtml = regs.map((r) => {
      const ageToday = daysBetween(r.snapshot_date);
      const stale = ageToday != null && ageToday > 180;
      if (stale) staleToday += 1;
      else activeToday += 1;
      totalLicences += Number(r.n_licences || 0);
      return `
        <div class="row-card">
          <div>
            <strong>${esc(r.council)}</strong>
            <div class="card-sub">Export date: ${fmtDate(r.snapshot_date)} (${ageToday}d old today) · ${(r.n_licences || 0).toLocaleString("en-GB")} licences</div>
          </div>
          <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;">
            <span class="chip ${stale ? "stale" : "fresh"}">${stale ? "Paused (>180d)" : "Active"}</span>
            ${r.register_url ? `<a class="btn btn-xs" href="${esc(r.register_url)}" target="_blank" rel="noopener">Register ↗</a>` : ""}
            <button type="button" class="btn btn-xs" onclick="window.__filterCouncil('${esc(r.council)}')">Filter</button>
          </div>
        </div>
      `;
    }).join("");

    const covPct = ((regs.length / Math.max(1, totalEw)) * 100).toFixed(1);
    const activeBarPct = ((activeToday / Math.max(1, totalEw)) * 100).toFixed(2);
    const staleBarPct = ((staleToday / Math.max(1, totalEw)) * 100).toFixed(2);

    document.getElementById("coverage-kpis").innerHTML = `
      <div class="kpi-box"><strong>${regs.length} / ${totalEw}</strong>Authorities Indexed (${covPct}%)</div>
      <div class="kpi-box"><strong>${activeToday}</strong>Active (&le;180d today)</div>
      <div class="kpi-box"><strong>${staleToday}</strong>Stale (&gt;180d today)</div>
      <div class="kpi-box"><strong>${totalLicences.toLocaleString("en-GB")}</strong>Licences Indexed</div>
    `;

    document.getElementById("coverage-banner").innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
        <strong>England &amp; Wales Local Housing Authority Coverage: ${regs.length} of ${totalEw} authorities (${covPct}%)</strong>
        <span class="card-sub">${engTotal} English districts/unitaries + ${walesTotal} Welsh authorities</span>
      </div>
      <div class="coverage-bar-track" aria-label="Indexed HMO register coverage">
        <div class="coverage-bar-active" style="width:${activeBarPct}%"></div>
        <div class="coverage-bar-stale" style="width:${staleBarPct}%"></div>
      </div>
      <div class="card-sub">
        Green: ${activeToday} active registers within 180 days · Amber: ${staleToday} stale registers paused today (&gt;180 days) · Remainder (${totalEw - regs.length} authorities): not yet indexed.
      </div>
    `;

    document.getElementById("registers-list").innerHTML = regHtml || `<div class="loading-state">No HMO registers indexed.</div>`;

    const unindexed = cov.unindexed_councils_in_audit || [];
    document.getElementById("missing-councils-list").innerHTML = unindexed.map((c) => `
      <div class="row-card">
        <div>
          <strong>${esc(c)}</strong>
          <div class="card-sub">No HMO register snapshot indexed yet — only non-licence checks (e.g. EPC Band F/G) can trigger alerts here.</div>
        </div>
        <span class="chip missing">Not Indexed</span>
      </div>
    `).join("") || `<div class="loading-state">All audited councils have an indexed register.</div>`;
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

  function populateMethodSection() {
    const props = (state.data && state.data.properties) || [];
    const stats = (state.data && state.data.stats) || {};
    const cal = stats.calibration_summary || {};
    const counts = { likely_illegal: 0, high_priority: 0 };
    props.forEach((p) => { counts[p.verdict_tier] = (counts[p.verdict_tier] || 0) + 1; });

    document.getElementById("method-video-gallery").innerHTML = renderVideoGraphicsGrid(VIDEO_EXPLAINER_GRAPHICS, false);
    document.getElementById("calibration-audit-box").innerHTML = `
      <div><strong>Active Audit (${fmtDate(cal.audit_date)}):</strong> ${counts.likely_illegal} Likely Illegal · ${counts.high_priority} High Priority (${props.length} properties shown; ${stats.excluded_low_or_refuted || 0} refuted, cleared, or low-confidence items excluded).</div>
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
    const rules = (p.calibrated_flags || []).map((f) => `- ${f.label} (${f.statute}) [${pct(f.p_joint)} confident]`).join("\n");
    const txt = [
      `Subject: Suspected Unlicensed / Non-Compliant Rental Property — ${p.determined_address || p.address} (${p.council})`,
      "",
      "Dear Private Sector Housing Team,",
      "",
      "I am reporting a rental advert identified via public-register cross-checking for your verification:",
      `- OpenRent Advert: ${openrentUrl(p)} (ID: ${p.listing_id})`,
      `- Advertised Location: ${p.determined_address || p.address} (${p.determined_postcode || p.postcode_outward || ""})`,
      `- Public Reference Alias: ${p.agent_name}`,
      `- Advertised Size & Rent: ${p.bedrooms || "?"} bedrooms, £${p.rent_pcm || "?"}/month`,
      `- Date Classified / Flagged: ${fmtDate(p.detected_at)} (${daysBetween(p.detected_at)} days ago)`,
      `- Council Register Snapshot Checked: ${fmtDate(p.register_snapshot_date)}`,
      "",
      "How This Was Worked Out:",
      rules || "- See attached verification notes.",
      "",
      "Note: Time has elapsed since the check date; please confirm against your live register whether a licence or exemption has since been granted.",
    ].join("\n");
    document.getElementById("report-textarea").value = txt;
    document.getElementById("btn-email-report").href = `mailto:?subject=${encodeURIComponent("Suspected Unlicensed Rental: " + (p.determined_address || p.address))}&body=${encodeURIComponent(txt)}`;
    document.getElementById("modal-report").classList.add("open");
  };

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

  document.getElementById("btn-locate-me").addEventListener("click", () => {
    if (!navigator.geolocation) return;
    navigator.geolocation.getCurrentPosition((pos) => {
      map.flyTo([pos.coords.latitude, pos.coords.longitude], 13, { duration: 0.6 });
    });
  });

  document.getElementById("input-landlord-search").addEventListener("input", renderLandlordsView);
  document.getElementById("chk-multi-council").addEventListener("change", renderLandlordsView);

  document.getElementById("btn-open-method").addEventListener("click", () => document.getElementById("modal-method").classList.add("open"));
  document.getElementById("btn-close-method").addEventListener("click", () => document.getElementById("modal-method").classList.remove("open"));
  document.getElementById("btn-close-report").addEventListener("click", () => document.getElementById("modal-report").classList.remove("open"));
  document.getElementById("btn-close-lightbox").addEventListener("click", () => document.getElementById("modal-lightbox").classList.remove("open"));
  document.getElementById("modal-lightbox").addEventListener("click", (e) => {
    if (e.target === e.currentTarget) document.getElementById("modal-lightbox").classList.remove("open");
  });
  document.getElementById("modal-method").addEventListener("click", (e) => {
    if (e.target === e.currentTarget) document.getElementById("modal-method").classList.remove("open");
  });
  document.getElementById("btn-copy-report").addEventListener("click", () => {
    const txt = document.getElementById("report-textarea").value;
    if (navigator.clipboard) navigator.clipboard.writeText(txt).catch(() => {});
  });
  document.getElementById("btn-dismiss-banner").addEventListener("click", () => document.getElementById("deep-link-banner").classList.add("hidden"));

  // Load sanitised public data.json, filter strictly to High Priority / Likely Illegal, and bootstrap
  fetch("./data.json")
    .then((r) => {
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      return r.json();
    })
    .then((data) => {
      const rawProps = data.properties || [];
      const activeProps = rawProps.filter((p) => isPublicAlertProperty(p));
      data.properties = activeProps;
      state.data = data;

      state.portfolioCounts = {};
      activeProps.forEach((p) => {
        if (p.agent_name && p.agent_name !== "Unattributed Agent") {
          state.portfolioCounts[p.agent_name] = (state.portfolioCounts[p.agent_name] || 0) + 1;
        }
      });

      renderFreshnessPill();
      renderTierCounts();
      populateSelects();
      populateMethodSection();
      renderLandlordsView();
      renderCouncilsView();

      const params = new URLSearchParams(window.location.search);
      const qListing = params.get("listing");
      const qLandlord = params.get("landlord");

      let matched = null;
      if (qListing) {
        matched = activeProps.find((p) => p.listing_id === qListing);
        if (!matched) {
          const banner = document.getElementById("deep-link-banner");
          document.getElementById("deep-link-banner-text").textContent =
            `Listing ${qListing} is not in the active High Priority / Likely Illegal feed (cleared, refuted, or low-confidence listings are removed). Showing active Likely Illegal alerts first.`;
          banner.classList.remove("hidden");
        }
      }

      if (!matched && qLandlord) {
        const byLandlord = activeProps.find((p) => p.agent_name === qLandlord);
        if (byLandlord) {
          state.search = qLandlord;
          document.getElementById("input-search").value = qLandlord;
          matched = byLandlord;
        }
      }

      if (matched) {
        state.selectedId = matched.listing_id;
        state.selectedAgent = matched.agent_name !== "Unattributed Agent" ? matched.agent_name : null;
        renderDossier(matched);
      } else {
        renderEmptyDossier();
        if (activeProps.length > 0) {
          // Select top alert on map highlight while keeping the visual "How This Was Worked Out" explainer immediately visible on first view.
          state.selectedId = null;
        }
      }
      renderPropertiesView();

      if (!hasTutorialDismissed()) {
        openTutorial();
      }
    })
    .catch((err) => {
      document.getElementById("property-list").innerHTML = `<div class="loading-state">Failed to load audit data (${esc(err.message)}).</div>`;
    });
})();
