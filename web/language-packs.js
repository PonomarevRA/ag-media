import english from "./messages-en.js";

const endpoint = "/api/interface-language";
const preference = "voice-studio:interface-language";
const tagPattern = /^[a-z]{2,3}(?:-[A-Z][a-z]{3})?(?:-(?:[A-Z]{2}|\d{3}))?$/;
const limit = 1024 * 1024;
const invalid = "Проверьте код языка, название и словарь messages.";

/** Keep the numbered arguments of a sentence even when their order changes. */
function placeholders(message) {
  return (message.match(/\{\d+\}/g) || []).sort().join(" ");
}

/** Validate both imported files and saved data before using tags in Intl or labels in the shell. */
export function parsePack(data, translate = key => key) {
  const {locale, name, messages} = data || {};
  if (locale === "en" || locale === "ru") throw new Error(translate("Укажите новый код языка вместо en или ru."));
  if (typeof locale !== "string" || !tagPattern.test(locale) || Intl.getCanonicalLocales(locale)[0] !== locale ||
      typeof name !== "string" || !name.trim() || [...name].length > 60 || /[\p{Cc}\p{Bidi_Control}]/u.test(name) ||
      !messages || typeof messages !== "object" || Array.isArray(messages) || Object.keys(messages).length > 6000) {
    throw new Error(translate(invalid));
  }
  const known = Object.create(null);
  let unknown = 0;
  for (const [key, value] of Object.entries(messages)) {
    if (["__proto__", "prototype", "constructor"].includes(key) || !key.trim() || [...key].length > 1000 ||
        typeof value !== "string" || !value.trim() || [...value].length > 2000) throw new Error(translate(invalid));
    if (!Object.hasOwn(english, key)) {
      unknown++;
      continue;
    }
    if (placeholders(key) !== placeholders(value)) {
      throw new Error(translate("Проверьте параметры перевода для «{0}».", key));
    }
    known[key] = value;
  }
  if (!Object.keys(known).length) throw new Error(translate("В переводе нет известных строк."));
  return {pack: {locale, name: name.trim(), messages: known}, unknown};
}

/** Read the Studio profile once, before constructing any localized modules. */
export async function readLanguages() {
  const state = {locale: null, packs: new Map(), connected: false};
  if (typeof window === "undefined" || !window.document) return state;
  try {
    const response = await fetch(endpoint, {cache: "no-store", signal: AbortSignal.timeout(3500)});
    if (!response.ok) return state;
    const data = await response.json();
    if (!Array.isArray(data.packs)) return state;
    state.connected = true;
    state.locale = data.locale;
    for (const record of data.packs.slice(0, 10)) {
      try {
        const {pack} = parsePack(record);
        state.packs.set(pack.locale, pack);
      } catch {
        // An obsolete pack must not disable switching back to a built-in language.
      }
    }
  } catch {
    // Standalone HTML previews and older local servers can still switch the built-in locales.
  }
  return state;
}

/** A deliberate URL or Studio preference outranks the first browser language. */
export function resolveLocale(state, host) {
  if (!host) return "ru";
  const available = tag => tag === "ru" || tag === "en" || state.packs.has(tag);
  const explicit = new URLSearchParams(host.location.search).get("ui");
  if (available(explicit)) return explicit;
  if (available(state.locale)) return state.locale;
  // A connected profile with no explicit preference follows the system even on a reused port.
  try {
    const saved = !state.connected && host.localStorage.getItem(preference);
    if (available(saved)) return saved;
  } catch {
    // The native WebView may restrict origin storage.
  }
  const language = host.navigator?.language;
  if (!language) return "ru";
  if (available(language)) return language;
  const base = language.split("-")[0].toLowerCase();
  return available(base) ? base : "en";
}

/** Save one explicit change, leaving all other installed translations untouched. */
export async function updateLanguage(action) {
  const response = await fetch(endpoint, {
    method: "POST", headers: {"Content-Type": "application/json", "X-Voice-Studio": "1"},
    body: JSON.stringify(action), signal: AbortSignal.timeout(8000),
  });
  if (!response.ok) throw new Error("Language preference rejected");
}

/** Keep the fallback preference in sync even on servers without the pack API. */
export function rememberLanguage(locale) {
  try {
    if (locale) window.localStorage.setItem(preference, locale);
    else window.localStorage.removeItem(preference);
  } catch {
    // URL selection remains available when storage is disabled.
  }
}

/** Indent for translators unless whitespace alone would prevent importing the file again. */
export function packFile(pack) {
  const options = {type: "application/json"};
  const formatted = new Blob([JSON.stringify(pack, null, 2)], options);
  return formatted.size <= limit ? formatted : new Blob([JSON.stringify(pack)], options);
}

/** Export plain data only. The template uses English hints and requires an explicit locale. */
export function downloadPack(pack = {locale: "", name: "", messages: english}) {
  const file = packFile(pack);
  const link = document.createElement("a");
  link.href = URL.createObjectURL(file);
  link.download = "ag-media-" + (pack.locale || "template") + ".json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

/** Decode a bounded UTF-8 file without interpreting its contents as markup. */
export async function readPack(file, translate) {
  if (!file || file.size > limit) throw new Error(translate("Выберите JSON до 1 МиБ."));
  let record;
  try {
    record = JSON.parse(new TextDecoder("utf-8", {fatal:true}).decode(await file.arrayBuffer()));
  } catch {
    throw new Error(translate("Проверьте формат JSON."));
  }
  return parsePack(record, translate);
}
