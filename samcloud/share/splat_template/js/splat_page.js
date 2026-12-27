// SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
/* Splat page of a share: the app's splat viewer (samcloud/viewer/splat_viewer, copied unchanged) below the header of the shares. */
(function () {
  "use strict";
  const frame = document.getElementById("splat-frame");
  const t = SAMLanguage.texts({
    de: { splats: "Splats" },
    en: { splats: "splats" }
  });
  frame.addEventListener("load", () => {
    // The viewer follows the "storage" event of the language choice; sent by hand it also works when the browser blocks the storage.
    SAMLanguage.bind(() => frame.contentWindow.dispatchEvent(new StorageEvent("storage", { key: "samcloud_share_language", newValue: SAMLanguage.current })));
    frame.focus();  // keys move the view at once
  }, { once: true });
  frame.src = `viewer/index.html?embed=1&base=../data&lang=${SAMLanguage.current}`;

  fetch("data/share.json").then(response => (response.ok ? response.json() : Promise.reject(new Error(response.status)))).then(share => {
    document.getElementById("project-name").textContent = share.project_name;
    document.title = `${share.project_name} – SAMcloud`;
    SAMLanguage.bind(() => {
      document.getElementById("project-meta").textContent = `${share.created_at}${share.splats ? ` · ${SAMLanguage.number(share.splats)} ${t("splats")}` : ""}`;
    });
    document.getElementById("licence-note").hidden = share.non_commercial !== true;
  }).catch(() => { /* only the title is missing */ });
})();
