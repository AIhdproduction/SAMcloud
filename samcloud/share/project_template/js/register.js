// SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
/* SAMcloud project share: shared register bar */
(function () {
  "use strict";

  const currentScript = document.currentScript || document.querySelector('script[src$="register.js"]');
  const root = (currentScript && currentScript.getAttribute("data-root")) || "";
  const activeView = (currentScript && currentScript.getAttribute("data-view")) || "";

  const t = SAMLanguage.texts({
    de: {
      overview: "Übersicht",
      dxf: "Plan (DXF)",
      pc: "Punktwolke",
      ifc: "IFC-Modell",
      splat: "Foto-3D (Splat)",
      dxf_short: "DXF",
      pc_short: "Punkte",
      ifc_short: "IFC",
      splat_short: "Splat",
      dxf_desc: "Grundriss/Lageplan von oben",
      pc_desc: "Klassifizierte Punktwolke",
      ifc_desc: "BIM-Modell mit Kategorien",
      splat_desc: "Fotorealistisch durch das Projekt gehen. Visualisierung, keine Vermessungsdaten.",
      points: "Punkte",
      level: "Ebene",
      project: "Projekt"
    },
    en: {
      overview: "Overview",
      dxf: "Plan (DXF)",
      pc: "Point cloud",
      ifc: "IFC model",
      splat: "Photo 3D (splat)",
      dxf_short: "DXF",
      pc_short: "Points",
      ifc_short: "IFC",
      splat_short: "Splat",
      dxf_desc: "Plan view from above",
      pc_desc: "Classified point cloud",
      ifc_desc: "BIM model with categories",
      splat_desc: "Walk through the project photo-realistically. Visualisation, not survey data.",
      points: "points",
      level: "Level",
      project: "Project"
    }
  });

  const icons = {
    dxf: '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="3" width="18" height="18" rx="2"/><path d="M3 9h18"/><path d="M9 21V9"/><path d="M14 14l3 3m0-3l-3 3"/></svg>',
    pc: '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><circle cx="6" cy="6" r="1.5" fill="currentColor"/><circle cx="12" cy="5" r="1.5" fill="currentColor"/><circle cx="18" cy="7" r="1.5" fill="currentColor"/><circle cx="8" cy="12" r="1.5" fill="currentColor"/><circle cx="14" cy="11" r="1.5" fill="currentColor"/><circle cx="19" cy="14" r="1.5" fill="currentColor"/><circle cx="5" cy="17" r="1.5" fill="currentColor"/><circle cx="11" cy="18" r="1.5" fill="currentColor"/><circle cx="17" cy="19" r="1.5" fill="currentColor"/></svg>',
    ifc: '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3l9 4.5v9L12 21l-9-4.5v-9L12 3z"/><path d="M12 12l9-4.5"/><path d="M12 12v9"/><path d="M12 12L3 7.5"/></svg>',
    splat: '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><ellipse cx="9" cy="9" rx="6" ry="3.5" transform="rotate(-35 9 9)"/><ellipse cx="16" cy="13" rx="5" ry="3" transform="rotate(30 16 13)"/><ellipse cx="9" cy="18" rx="4" ry="2.2"/></svg>'
  };

  function pageOf(viewKey, lvl) {
    const lvlQuery = lvl ? "?level=" + encodeURIComponent(lvl) : "";
    return { dxf: "dxf.html" + lvlQuery, pc: "pc/index.html", ifc: "ifc.html" + lvlQuery, splat: "splat/index.html" }[viewKey];
  }

  function getStoredLevel() {
    try {
      return sessionStorage.getItem("samcloud_share_level");
    } catch (_e) {
      return null;
    }
  }

  function setStoredLevel(lvl) {
    try {
      if (lvl) {
        sessionStorage.setItem("samcloud_share_level", lvl);
      }
    } catch (_e) {}
  }

  let currentLevel = null;
  const urlParams = new URLSearchParams(window.location.search);
  const paramLevel = urlParams.get("level");
  if (paramLevel) {
    currentLevel = paramLevel;
    setStoredLevel(paramLevel);
  } else {
    currentLevel = getStoredLevel();
  }

  let navElement = null;
  let lastRegH = 0;
  let inResizeDispatch = false;

  function updateRegHeight() {
    if (!navElement) return;
    const h = navElement.getBoundingClientRect().height;
    if (h > 0) {
      const rounded = Math.round(h);
      const changed = rounded !== lastRegH;
      lastRegH = rounded;
      document.documentElement.style.setProperty("--reg-h", rounded + "px");
      // Viewers measure their stage before the bar height settles: tell them once per real change.
      if (changed && !inResizeDispatch) {
        inResizeDispatch = true;
        try { window.dispatchEvent(new Event("resize")); } finally { inResizeDispatch = false; }
      }
    }
  }

  function updateSegmentLinks(lvl) {
    if (!navElement) return;
    currentLevel = lvl || currentLevel;
    if (currentLevel) setStoredLevel(currentLevel);
    navElement.querySelectorAll(".reg-segment").forEach(function (link) { link.href = root + pageOf(link.dataset.key, currentLevel); });
  }

  function buildBar(project) {
    if (navElement) return;

    if (!document.body) return;
    document.body.classList.add("has-register");

    const nav = document.createElement("nav");
    nav.className = "sam-bar reg-bar";
    navElement = nav;

    // Home link
    const homeLink = SAMHeader.brand(root + "index.html");
    homeLink.classList.add("reg-home");
    SAMLanguage.bind(function () {
      homeLink.setAttribute("aria-label", t("overview"));
      homeLink.title = t("overview");
    });
    nav.appendChild(homeLink);

    // Segments container
    const segments = document.createElement("div");
    segments.className = "reg-segments";

    const views = (project && Array.isArray(project.views) && project.views.length)
      ? project.views
      : ["dxf", "pc", "ifc"];

    for (const viewKey of views) {
      const page = pageOf(viewKey, currentLevel);
      if (!page) continue;

      const seg = document.createElement("a");
      seg.className = "reg-segment" + (activeView === viewKey ? " is-active" : "");
      seg.dataset.key = viewKey;
      if (activeView === viewKey) {
        seg.setAttribute("aria-current", "page");
      }
      seg.href = root + page;
      seg.innerHTML = icons[viewKey];

      const spanFull = document.createElement("span");
      spanFull.className = "reg-full";

      const spanShort = document.createElement("span");
      spanShort.className = "reg-short";
      SAMLanguage.bind(function () {
        spanFull.textContent = t(viewKey);
        spanShort.textContent = t(viewKey + "_short");
      });

      seg.appendChild(spanFull);
      seg.appendChild(spanShort);
      segments.appendChild(seg);
    }
    nav.appendChild(segments);

    // Project name on the right
    const titleDiv = document.createElement("div");
    titleDiv.className = "reg-project-name";
    const projName = (project && project.name) || "";
    titleDiv.textContent = projName;
    titleDiv.title = projName;
    nav.appendChild(titleDiv);
    nav.appendChild(SAMLanguage.createSwitch());
    nav.appendChild(SAMHeader.github());

    // Insert as FIRST child of <body>
    if (document.body.firstChild) {
      document.body.insertBefore(nav, document.body.firstChild);
    } else {
      document.body.appendChild(nav);
    }

    updateRegHeight();
    window.addEventListener("resize", updateRegHeight);
    window.addEventListener("orientationchange", function () {
      setTimeout(updateRegHeight, 150);
    });

    // Notify window resize after DOM layout
    requestAnimationFrame(function () {
      updateRegHeight();
      window.dispatchEvent(new Event("resize"));
    });
  }

  function run() {
    const projectUrl = root + "data/project.json";

    fetch(projectUrl, { cache: "no-store" })
      .then(function (res) {
        if (!res.ok) throw new Error("HTTP " + res.status);
        return res.json();
      })
      .then(function (project) {
        if (!currentLevel) {
          if (project && project.default_level) {
            currentLevel = project.default_level;
          } else if (project && Array.isArray(project.levels) && project.levels[0]) {
            currentLevel = project.levels[0].key;
          }
          if (currentLevel) setStoredLevel(currentLevel);
        }

        buildBar(project);

        window.SAMShare = {
          project: project,
          t: t,
          icons: icons,
          pageOf: pageOf,
          root: root,
          level: currentLevel,
          setLevel: function (lvl) {
            currentLevel = lvl;
            window.SAMShare.level = lvl;
            updateSegmentLinks(lvl);
          }
        };

        window.dispatchEvent(new CustomEvent("samshare:project", { detail: project }));
      })
      .catch(function () {
        const fallbackProject = {
          name: "",
          views: ["dxf", "pc", "ifc"]
        };

        buildBar(fallbackProject);

        window.SAMShare = {
          project: fallbackProject,
          t: t,
          icons: icons,
          pageOf: pageOf,
          root: root,
          level: currentLevel,
          setLevel: function (lvl) {
            currentLevel = lvl;
            window.SAMShare.level = lvl;
            updateSegmentLinks(lvl);
          }
        };

        window.dispatchEvent(new CustomEvent("samshare:project", { detail: fallbackProject }));
      });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", run);
  } else {
    run();
  }
})();
