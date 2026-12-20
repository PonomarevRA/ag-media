import {downloadPack, readPack} from "./language-packs.js";
import english from "./messages-en.js";

/** Manage translations as local data. Installation leaves the current language unchanged. */
export function mountLanguagePanel(document, state, t, controls) {
  const find = id => document.getElementById(id);
  const panel = find("language-packs");
  if (!panel) return;
  const file = find("language-file");
  const status = find("language-status");
  const list = find("language-list");
  const add = find("language-add");
  const total = Object.keys(english).length;
  find("language-template").onclick = () => downloadPack();
  add.onclick = () => file.click();

  /** Make every action unambiguous for keyboard and screen reader users. */
  function action(label, pack, run) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = t(label);
    button.setAttribute("aria-label", t(label) + " · " + pack.name);
    button.onclick = run;
    return button;
  }

  /** Keep the active locale and its download available even when the pack limit is reached. */
  function render() {
    list.replaceChildren();
    add.disabled = !state.connected;
    if (!state.connected) status.textContent = t("Управление пакетами доступно при подключении к Studio.");
    for (const pack of state.packs.values()) {
      const row = document.createElement("li");
      const title = document.createElement("strong");
      title.lang = pack.locale;
      title.dir = "auto";
      title.textContent = pack.name + " · " + pack.locale;
      const coverage = document.createElement("small");
      // An untouched English template is a fallback, not a translated catalog.
      let translated = 0;
      for (const [key, value] of Object.entries(pack.messages)) {
        if (value !== english[key]) translated++;
      }
      coverage.textContent = t("Переведено строк: {0} из {1}.", translated, total);
      row.append(title, coverage, action("Скачать пакет", pack, () => downloadPack(pack)),
        action("Удалить пакет", pack, () => remove(pack)));
      list.append(row);
    }
  }

  /** Ask before deleting a translation, independently of the unsaved-work guard. */
  async function remove(pack) {
    if (!window.confirm(t("Удалить пакет «{0}»?", pack.name))) return;
    if (await controls.apply({remove: pack.locale}, pack.locale)) {
      render();
      status.textContent = t("Пакет удалён.");
      add.focus();
    }
  }

  /** Validate and confirm a replacement before updating the persistent Studio profile. */
  async function install() {
    const chosen = file.files[0];
    file.value = "";
    if (!chosen) return;
    status.textContent = t("Загружаем пакет…");
    let result;
    try {
      result = await readPack(chosen, t);
    } catch (error) {
      status.textContent = error.message;
      return;
    }
    const {pack, unknown} = result;
    const existing = state.packs.get(pack.locale);
    status.textContent = "";
    if (!existing && state.packs.size >= 10) {
      status.textContent = t("Установлено пакетов: {0} из 10.", state.packs.size);
      return;
    }
    if (existing && !window.confirm(t("Заменить пакет «{0}»?", existing.name))) return;
    if (!await controls.apply({install: pack}, pack.locale)) return;
    render();
    status.textContent = t("Пакет добавлен. Выберите язык интерфейса выше.");
    if (unknown) status.textContent += " " + t("Неизвестных строк: {0}.", unknown);
    find("interface-language").focus({preventScroll: true});
  }
  file.addEventListener("change", install);
  render();
}
