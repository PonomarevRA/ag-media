/** Autonyms stay readable even when the surrounding interface is in an unfamiliar language. */
export function languageName(locale) {
  const canonical = Intl.getCanonicalLocales(locale)[0];
  if (!canonical) throw new TypeError("A language tag is required");
  if (canonical === "en") return "English";
  if (canonical === "ru") return "Русский";
  try {
    return (
      new Intl.DisplayNames([canonical], { type: "language" }).of(canonical) ||
      canonical
    );
  } catch {
    return canonical;
  }
}

/** Supply a decorative icon without changing the native control's accessible name. */
export function createLanguageGlobe(document) {
  const globe = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  globe.setAttribute("viewBox", "0 0 24 24");
  globe.setAttribute("aria-hidden", "true");
  globe.setAttribute("focusable", "false");
  const path = document.createElementNS(globe.namespaceURI, "path");
  path.setAttribute(
    "d",
    "M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0ZM3 12h18M12 3c4 5 4 13 0 18-4-5-4-13 0-18Z",
  );
  globe.append(path);
  return globe;
}
