import {uiLocale, uiText} from "./i18n.js";

const dates = new Intl.DateTimeFormat(uiLocale, {dateStyle: "medium", timeStyle: "short"});
const titles = {trial: uiText("Пробы"), full: uiText("Полный текст"),
  comparison: uiText("Сравнение"), audition: uiText("Сравнение вслепую")};

/** Identify models from the current library without adding names or scripts to saved history. */
function describe(item, jobs, data) {
  const names = [];
  for (const id of item.ids) {
    const {externalTts, model} = jobs.get(id);
    if (externalTts) names.push([externalTts.model, externalTts.voice].filter(Boolean).join(" · "));
    else names.push(data.modelNames?.[model] || data.engines?.[model]?.name || model);
  }
  // Two takes by one model can still have distinct votes.
  const labels = [];
  for (const [i, name] of names.entries()) {
    const repeated = names.indexOf(name) !== names.lastIndexOf(name);
    labels.push(repeated ? name + " " + item.ids[i].slice(0, 6) : name);
  }
  let choice = labels[item.ids.indexOf(item.winner)];
  if (item.winner === "all") choice = uiText("Все подходят");
  if (item.winner === "none") choice = uiText("Ни один");
  const models = labels.join(" · ");
  return choice ? uiText("Выбор") + " · " + choice + " — " + models : models;
}

/**
 * Mount workspace history in a details element and keep blind rounds anonymous.
 * @param {HTMLDetailsElement} root Summary and an empty container for saved comparisons.
 * @param {object} options Current Studio state, request helper, reopen and error callbacks.
 * @returns {object} Hooks for library refreshes, saving a decision and masking identities.
 */
export function mountListeningHistory(root, {state, request, reopen, reportError}) {
  const list = root.querySelector("div");
  const summary = root.querySelector("summary");
  summary.setAttribute("aria-live", "polite");
  let scope;
  let masked = false;
  let writes = Promise.resolve();

  /** Discard old responses even after switching back to the same language. */
  function current(target) {
    return target && target === scope && target.language === state.language && target.demo === state.data.demo;
  }

  /** Render one saved comparison as plain text with separate restore and removal actions. */
  function entry(item) {
    const target = scope;
    const row = document.createElement("div");
    row.className = "listen-entry";
    const open = document.createElement("button");
    open.className = "listen-reopen";
    open.type = "button";
    const title = document.createElement("strong");
    title.textContent = titles[item.kind] + " · " + dates.format(new Date(item.createdAt));
    const detail = document.createElement("small");
    detail.textContent = describe(item, scope.jobs, state.data);
    open.append(title, detail);
    open.onclick = () => {
      if (current(target) && !masked) reopen(item);
    };
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "listen-remove";
    remove.textContent = uiText("Убрать из истории");
    remove.onclick = () => {
      if (current(target) && !masked) return change({remove: item.id});
    };
    row.append(open, remove);
    return row;
  }

  /** Keep focus through state polling and remove names from the DOM during blind listening. */
  function render() {
    const visible = masked ? [] : scope.items.filter(item => item.ids.every(id => scope.jobs.has(id)));
    root.hidden = !visible.length;
    let label = uiText("История сравнений") + " · " + visible.length;
    if (scope.saved && !masked) label += " · " + uiText("Сохранено");
    if (summary.textContent !== label) summary.textContent = label;
    if (visible.length === scope.rendered?.length && visible.every((item, i) => item === scope.rendered[i])) return;
    scope.rendered = visible;
    list.replaceChildren(...visible.map(entry));
  }

  /** Clear the confirmation when the listener inspects or closes the list. */
  function clearConfirmation() {
    if (!scope?.saved) return;
    scope.saved = false;
    render();
  }
  root.ontoggle = clearConfirmation;

  /** Reject an incomplete response before replacing the last known good history. */
  async function requestItems(target, payload) {
    const {items} = await request("listening-history", payload, {language: target.language});
    if (!Array.isArray(items)) throw new TypeError("Missing history items");
    return items;
  }

  /** A delayed load must never overwrite a more recent successful vote or removal. */
  async function load(target) {
    const revision = ++target.revision;
    await writes;
    if (!current(target) || revision !== target.revision) return;
    try {
      const items = await requestItems(target);
      if (!current(target) || revision !== target.revision) return;
      target.items = items;
      render();
    } catch {
      if (current(target) && revision === target.revision) reportError(uiText("Не удалось загрузить историю сравнений."));
    }
  }

  /** Serialize mutations in click order and keep each bound to the language at click time. */
  function change(payload) {
    const target = scope;
    writes = writes.then(async () => {
      try {
        const items = await requestItems(target, payload);
        if (!current(target)) return;
        target.revision++;
        target.items = items;
        target.saved = !payload.remove;
        render();
        if (!payload.remove) list.scrollTop = 0;
      } catch {
        if (!current(target)) return;
        clearConfirmation();
        reportError(payload.remove ? uiText("Не удалось удалить сравнение.") : uiText("Не удалось сохранить сравнение."));
      }
    });
    return writes;
  }

  return {
    /** Load once on entry and again when restoring previously archived results. */
    sync(reset = false) {
      const {language, data} = state;
      const changed = reset || !scope || !current(scope);
      if (changed) {
        scope = {language, demo: data.demo, items: [], revision: 0};
        root.open = false;
      }
      const archived = data.voiceArchive?.results || 0;
      const restored = archived < scope.archived;
      scope.archived = archived;
      scope.jobs = new Map();
      for (const job of data.jobs) {
        if (job.kind === "synthesis" && job.status === "done") scope.jobs.set(job.id, job);
      }
      render();
      if (changed || restored) return load(scope);
    },

    /** Snapshot only the allowed metadata so a later round cannot change a pending save. */
    save({ids, kind, winner = null, position, matched}) {
      if (!current(scope)) {
        reportError(uiText("Не удалось сохранить сравнение."));
        return;
      }
      return change({ids: [...ids], kind, winner, position, matched});
    },

    /** Hide saved decisions even if their response arrives while a blind round is open. */
    blind(value) {
      masked = value;
      if (scope) render();
    },
  };
}
