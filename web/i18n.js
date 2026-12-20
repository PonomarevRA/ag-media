import {createHeaderLanguageSwitcher} from "./vendor/header-language-switcher.js";
import english from "./messages-en.js";

import {readLanguages, resolveLocale, rememberLanguage, updateLanguage} from "./language-packs.js";
import {mountLanguagePanel} from "./language-panel.js";

const state = await readLanguages();
export const uiLocale = resolveLocale(state, globalThis.window);
export const builtInLocale = uiLocale === "ru" ? "ru" : "en";
const languageNames = typeof Intl.DisplayNames === "function"
  ? new Intl.DisplayNames([uiLocale], {type: "language", fallback: "code"}) : null;
const languageOrder = new Intl.Collator(uiLocale);

/** Label Whisper codes in the UI locale, including its historical code for Javanese. */
export function whisperLanguageName(code) {
  if (code === "auto") return uiText("Автоопределение");
  const name = languageNames?.of(code === "jw" ? "jv" : code) ?? code;
  return name.charAt(0).toLocaleUpperCase(uiLocale) + name.slice(1);
}

/** Keep automatic recognition first and alphabetize the remaining choices. */
export function whisperLanguageChoices(codes) {
  return [...codes].sort((left, right) => {
    if (left === "auto" || right === "auto") return Number(right === "auto") - Number(left === "auto");
    return languageOrder.compare(whisperLanguageName(left), whisperLanguageName(right));
  });
}

/** Translate an interface message without treating data as a translation key. */
export function textFor(locale, key, ...values) {
  const pack = state.packs.get(locale);
  const fallback = locale !== "ru" && Object.hasOwn(english, key) ? english[key] : key;
  const message = pack?.messages[key] ?? fallback;
  return message.replace(/\{(\d+)\}/g, (match, index) => Number(index) < values.length ? values[index] : match);
}

/** Format an ordinary message or a template literal in the active interface locale. */
export function uiText(message, ...values) {
  if (typeof message === "string") return textFor(uiLocale, message, ...values);
  const key = message.map((part, index) => (index ? "{" + (index - 1) + "}" : "") + part).join("");
  return textFor(uiLocale, key, ...values);
}

/** Translate studio diagnostics and preserve the original when it has no catalog entry. */
export function apiText(message) {
  if (!message || uiLocale === "ru") return message;
  const unavailable = /^Локальная модель (.+) недоступна\.$/.exec(message);
  if (unavailable) return textFor(uiLocale, "Локальная модель {0} недоступна.", unavailable[1]);
  const speechServer = /^Локальный сервер синтеза вернул HTTP (\d{3})\.$/.exec(message);
  if (speechServer) return textFor(uiLocale, "Локальный сервер синтеза вернул HTTP {0}.", speechServer[1]);
  const count = /^Размечено говорящих: (\d+) из (\d+)\. Проверь метки\.$/.exec(message);
  if (count) return `${count[1]} of ${count[2]} speakers labeled. Review the labels.`;
  const size = /^Размер файла должен быть не больше (\d+) МиБ\.$/.exec(message);
  if (size) return `The file cannot exceed ${size[1]} MiB.`;
  return textFor(uiLocale, message);
}

/** Translate the initial HTML before recordings, transcripts or filenames reach the DOM. */
function translateStaticLabels(document) {
  const roots = [document.body, ...[...document.querySelectorAll("template")].map(node => node.content)];
  const attrs = ["aria-label", "aria-description", "title", "placeholder", "alt", "label"];
  for (const root of roots) {
    const labels = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    while (labels.nextNode()) {
      const node = labels.currentNode;
      if (node.parentElement?.closest("script,style,textarea,[data-endonym]")) continue;
      const key = node.data.trim().replace(/\s+/g, " ");
      const translated = textFor(uiLocale, key);
      if (translated !== key) node.data = node.data.replace(/\S[\s\S]*\S|\S/u, () => translated);
    }
    for (const node of root.querySelectorAll(attrs.map(attr => "[" + attr + "]").join(","))) {
      for (const attr of attrs) {
        if (node.hasAttribute(attr)) node.setAttribute(attr, textFor(uiLocale, node.getAttribute(attr)));
      }
    }
  }
}

/** Install the independent presentation setting and preserve the current route on changes. */
export function installInterfaceLocale(document, hasUnsavedWork = () => false) {
  document.documentElement.lang = uiLocale;
  const locale = new Intl.Locale(uiLocale);
  const hints = locale.getTextInfo?.() ?? locale.textInfo;
  const rtl = ["Arab", "Hebr", "Thaa", "Syrc", "Nkoo", "Adlm"].includes(locale.maximize().script);
  document.documentElement.dir = hints?.direction ?? (rtl ? "rtl" : "ltr");
  if (uiLocale !== "ru") translateStaticLabels(document);
  const select = document.getElementById("interface-language");
  const error = document.getElementById("language-error");
  const host = document.getElementById("header-language");
  let header;
  let saving = false;

  /** Keep both native controls synchronized without reloading the draft on import. */
  function populate() {
    const names = {ru: "Русский", en: "English"};
    for (const pack of state.packs.values()) names[pack.locale] = pack.name;
    select.replaceChildren();
    for (const [locale, name] of Object.entries(names)) {
      const option = new Option(name, locale);
      option.lang = locale;
      option.dir = "auto";
      select.append(option);
    }
    select.value = uiLocale;
    header?.dispose();
    header = createHeaderLanguageSwitcher({value: uiLocale, languages: Object.keys(names),
      label: uiText("Язык интерфейса").trim().slice(0, 180), names, onChange: change});
    host.replaceChildren(header.element);
  }

  /** Never leave the two selectors pointing at a cancelled or rejected change. */
  function restore() {
    select.value = uiLocale;
    header.setValue(uiLocale);
  }

  /** Confirm a destructive refresh before changing any preference or active translation. */
  function mayReload() {
    return !hasUnsavedWork() || window.confirm(uiText("Смена языка перезагрузит страницу. Несохранённая работа будет потеряна. Продолжить?"));
  }

  /** Await the profile write before navigation so that desktop restarts see the new value. */
  async function save(action) {
    if (saving || select.disabled) return false;
    saving = true;
    if (error) error.hidden = true;
    try {
      if (state.connected) await updateLanguage(action);
      return true;
    } catch {
      if (error) {
        error.textContent = uiText("Не удалось сохранить язык. Повторите попытку.");
        error.hidden = false;
      }
      return false;
    } finally {
      saving = false;
    }
  }

  /** Replace only the presentation query, preserving speech, media and section. */
  function navigate(locale) {
    const url = new URL(window.location.href);
    if (locale) url.searchParams.set("ui", locale);
    else url.searchParams.delete("ui");
    rememberLanguage(locale);
    // Replacing a URL with the same fragment only scrolls in Chromium.
    if (url.href === window.location.href) window.location.reload();
    else window.location.replace(url.href);
  }

  /** A user selection is the only action that sets the persistent language preference. */
  async function change(locale) {
    restore();
    if (select.disabled || saving || !locale || locale === uiLocale || !mayReload()) return;
    if (await save({locale})) navigate(locale);
  }

  /** Only removing or replacing the currently displayed pack requires rebuilding the page. */
  async function apply(action, locale) {
    if (locale === uiLocale && !mayReload()) return false;
    if (!state.connected || !await save(action)) return false;
    if (action.install) state.packs.set(locale, action.install);
    else state.packs.delete(locale);
    if (locale === uiLocale) {
      navigate(action.remove ? null : locale);
      return false;
    }
    populate();
    return true;
  }

  populate();
  select.addEventListener("change", () => change(select.value));
  mountLanguagePanel(document, state, uiText, {apply});
  return {get select() { return header.select; }};
}
