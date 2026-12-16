import { createLanguageGlobe, languageName } from "./language-switcher-core.js";

/** Canonicalize a host-supplied BCP 47 tag before comparing it to enabled choices. */
function localeTag(value) {
  if (typeof value !== "string" || !value || value.length > 80)
    throw new TypeError("Expected a language tag");
  return Intl.getCanonicalLocales(value)[0];
}

/** Restrict visible and accessible labels to short nonempty text. */
function literal(value) {
  if (typeof value !== "string" || !value.trim() || value.length > 180)
    throw new TypeError("Expected a language label");
  return value.trim();
}

/**
 * Compact globe for a window toolbar. The native select owns keyboard and popup
 * handling. The host owns translations, persistence and recovery on save failure.
 */
export function createHeaderLanguageSwitcher({
  document = globalThis.document,
  value,
  languages,
  label,
  names = {},
  onChange,
} = {}) {
  if (!Array.isArray(languages) || !languages.length || languages.length > 32)
    throw new RangeError("Expected 1–32 enabled languages");
  if (onChange !== undefined && typeof onChange !== "function")
    throw new TypeError("Expected a language change callback");

  const choices = new Map();
  for (const language of languages) {
    const tag = localeTag(language);
    if (choices.has(tag)) throw new TypeError("Duplicate language");
    const name = Object.hasOwn(names, tag)
      ? literal(names[tag])
      : languageName(tag);
    choices.set(tag, name);
  }

  const element = document.createElement("span");
  const select = document.createElement("select");
  element.className = "ag-header-language";
  select.className = "ag-header-language__select";
  select.disabled = choices.size === 1;
  for (const [tag, name] of choices) {
    const option = document.createElement("option");
    option.value = tag;
    option.textContent = name;
    option.lang = tag;
    option.dir = "auto";
    select.append(option);
  }
  element.append(createLanguageGlobe(document), select);
  let current;
  let caption;
  let disposed = false;

  /** Sync from host state without firing a user change or replacing the focused node. */
  function setValue(next, nextLabel = caption) {
    if (disposed) return;
    const tag = localeTag(next);
    if (!choices.has(tag)) throw new RangeError("Language is not enabled");
    caption = nextLabel === undefined ? undefined : literal(nextLabel);
    const title =
      caption ??
      (tag.split("-")[0] === "ru" ? "Язык интерфейса" : "Interface language");
    current = tag;
    element.lang = tag;
    select.value = tag;
    select.setAttribute("aria-label", title);
    select.title = title + " · " + choices.get(tag);
  }

  /** Notify once per actual selection, keeping stale or forged values out of the host. */
  function change() {
    if (select.disabled || !choices.has(select.value)) {
      select.value = current;
      return;
    }
    if (select.value === current) return;
    setValue(select.value);
    onChange?.(current);
  }

  setValue(value, label);
  select.addEventListener("change", change);
  return {
    element,
    select,
    get value() {
      return current;
    },
    setValue,
    dispose() {
      disposed = true;
      select.removeEventListener("change", change);
      onChange = undefined;
    },
  };
}
