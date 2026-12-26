// SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
/* Language of every share page (German / English), chosen by the visitor. Load it as a plain script before the page's own scripts.
   Copy of samcloud/share/viewer_template/js/language.js for the self-contained splat viewer; the only difference: ?lang=de|en wins at the start.
   Start language: ?lang=, else the visitor's last choice, else <html lang>.

   Fixed texts of a page:  <button data-de="Einpassen" data-en="Fit"></button>, also data-title-de/-en and data-label-de/-en (aria-label)
   Texts of a script:      const t = SAMLanguage.texts({ de: {...}, en: {...} }); t("key", { value })
   Texts of the data:      SAMLanguage.data(item, "label") reads item.label_i18n = { de, en }, else item.label
   Everything drawn by a script: SAMLanguage.bind(() => { ... }) runs now and after every change
   The switch itself:      <div data-language-switch></div> or SAMLanguage.createSwitch(); pages with register.js have it in the bar */
(function () {
  "use strict";
  const LANGUAGES = { de: { name: "Deutsch", locale: "de-CH" }, en: { name: "English", locale: "en-US" } };
  const KEY = "samcloud_share_language";
  const known = code => (Object.keys(LANGUAGES).includes(code) ? code : null);
  const listeners = [];

  /* Blocked storage: the window name survives the way from page to page in the same tab. */
  function stored() {
    let code = null;
    try { code = localStorage.getItem(KEY); } catch (_error) { /* blocked */ }
    return known(code) || known(window.name.replace(KEY + "=", ""));
  }
  function store(code) {
    try { localStorage.setItem(KEY, code); } catch (_error) { window.name = KEY + "=" + code; }
  }

  let current = known(new URLSearchParams(location.search).get("lang")) || stored() || known(document.documentElement.lang) || "de";

  function bind(listener) {
    listeners.push(listener);
    listener();
  }
  function use(code) {
    if (!known(code) || code === current) return;
    current = code;
    listeners.forEach(listener => listener());
  }

  function translatePage() {
    document.documentElement.lang = current;
    for (const node of document.querySelectorAll("[data-de]")) node.textContent = node.getAttribute("data-" + current);
    for (const node of document.querySelectorAll("[data-title-de]")) node.title = node.getAttribute("data-title-" + current);
    for (const node of document.querySelectorAll("[data-label-de]")) node.setAttribute("aria-label", node.getAttribute("data-label-" + current));
  }

  function createSwitch(group = document.createElement("div")) {
    group.classList.add("language-switch");
    group.setAttribute("role", "group");
    const buttons = Object.keys(LANGUAGES).map(code => {
      const button = document.createElement("button");
      button.type = "button";
      button.lang = code;
      button.textContent = code.toUpperCase();
      button.title = LANGUAGES[code].name;
      button.setAttribute("aria-label", `${code.toUpperCase()} – ${LANGUAGES[code].name}`);
      button.addEventListener("click", () => { store(code); use(code); });
      group.append(button);
      return button;
    });
    bind(() => {
      group.setAttribute("aria-label", current === "de" ? "Sprache" : "Language");
      for (const button of buttons) button.setAttribute("aria-pressed", String(button.lang === current));
    });
    return group;
  }

  window.SAMLanguage = {
    get current() { return current; },
    bind,
    createSwitch,
    texts: table => (key, values = {}) => String(table[current][key] ?? key).replace(/\{(\w+)\}/g, (match, name) => String(values[name] ?? match)),
    data: (item, field) => (item[field + "_i18n"] || {})[current] ?? item[field],
    number: (value, options) => Number(value || 0).toLocaleString(LANGUAGES[current].locale, options),
  };

  bind(translatePage);
  document.querySelectorAll("[data-language-switch]").forEach(node => createSwitch(node));
  // other frames and tabs of the share, and a page that comes back from the browser's history
  window.addEventListener("storage", event => { if (event.key === KEY) use(event.newValue); });
  window.addEventListener("pageshow", event => { if (event.persisted) use(stored()); });
})();
