import {uiText} from "./i18n.js";

/** Validate the line format here. The server owns word boundaries and replacement order. */
export function parsePronunciation(raw) {
  const rules = [];
  for (const [index, rawLine] of raw.split(/\r?\n/).entries()) {
    const line = rawLine.trim();
    if (!line) continue;
    if (rules.length >= 50) throw new Error(uiText("Оставь не больше 50 замен."));
    const separator = line.indexOf("=");
    const from = line.slice(0, separator).trim();
    const to = line.slice(separator + 1).trim();
    if (separator <= 0 || !from || !to) {
      throw new Error(uiText`Строка ${index + 1}. Укажи замену в формате «API = эй пи ай».`);
    }
    if ([...from].length > 64 || [...to].length > 100) {
      throw new Error(uiText`Строка ${index + 1}. До 64 символов слева и до 100 справа.`);
    }
    rules.push({from, to});
  }
  return rules;
}

/** Keep the rules per language and mode. Never persist the opt-in or the text being spoken. */
export function mountPronunciation(find, request, onChange) {
  const enabled = find("pronunciation-enabled");
  const editor = find("pronunciation-rules");
  const storageNotice = find("pronunciation-storage");
  const button = find("pronunciation-preview");
  const status = find("pronunciation-status");
  const output = find("pronunciation-output");
  const text = find("test-text");
  let key = "";
  let scope = "";
  const listeners = new Set();
  let lastText = "";
  let revision = 0;
  let pending = false;
  let rules = [];
  let error = "";

  /** Ignore a delayed preview if either the source text or its dictionary has changed. */
  function invalidate() {
    revision++;
    pending = false;
    lastText = text.value;
    output.hidden = true;
    output.textContent = "";
    status.textContent = "";
  }

  /** Parse only on dictionary edits, not on background job updates. */
  function readRules() {
    invalidate();
    rules = [];
    error = "";
    try {
      rules = parsePronunciation(editor.value);
    } catch (problem) {
      error = problem.message;
      status.textContent = error;
    }
    editor.setAttribute("aria-invalid", String(Boolean(error)));
  }

  /** Switching languages or entering the demo always requires an explicit new opt-in. */
  function setScope(language, demo) {
    scope = "voice-studio:pronunciation:" + (demo ? "demo:" : "studio:");
    const next = scope + language;
    if (next === key) return;
    key = next;
    enabled.checked = false;
    storageNotice.hidden = true;
    try {
      editor.value = localStorage.getItem(key) || "";
    } catch {
      editor.value = "";
      storageNotice.hidden = false;
    }
    readRules();
    for (const listener of listeners) listener();
  }

  /** Dubbing reads only saved rules from the target language, independently of synthesis consent. */
  function savedFor(language) {
    if (!scope) return [];
    try {
      return parsePronunciation(localStorage.getItem(scope + language) || "");
    } catch {
      return [];
    }
  }

  editor.oninput = () => {
    readRules();
    try {
      if (editor.value.trim()) localStorage.setItem(key, editor.value);
      else localStorage.removeItem(key);
      storageNotice.hidden = true;
    } catch {
      storageNotice.hidden = false;
    }
    for (const listener of listeners) listener();
    onChange();
  };
  enabled.onchange = onChange;
  button.onclick = async () => {
    invalidate();
    const token = revision;
    pending = true;
    button.disabled = true;
    status.textContent = uiText("Проверяем замены…");
    try {
      const result = await request("pronunciation-preview", {text: text.value, pronunciation: rules});
      if (token !== revision) return;
      output.textContent = result.spokenText;
      output.hidden = false;
      status.textContent = uiText`Замен в тексте: ${result.matches}`;
    } catch (problem) {
      if (token === revision) status.textContent = problem.message;
    } finally {
      if (token === revision) {
        pending = false;
        onChange();
      }
    }
  };

  /** Omit the dictionary entirely unless the current session explicitly enabled valid rules. */
  function selection() {
    if (!enabled.checked) return {};
    if (error || !rules.length) return {missing: error || uiText("Добавь хотя бы одну замену.")};
    return {pronunciation: rules};
  }

  /** Keep preview and validation feedback correct even after choosing a history sample. */
  function sync(working) {
    if (lastText !== text.value) invalidate();
    editor.disabled = enabled.disabled = working || !key;
    button.disabled = working || pending || !rules.length || !text.value.trim();
    find("pronunciation-active").hidden = !enabled.checked;
    if (error) status.textContent = error;
    return selection().missing;
  }
  return {setScope, selection, sync, savedFor, onSaved: listener => listeners.add(listener)};
}
