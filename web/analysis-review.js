import {uiText} from "./i18n.js";
import {attachStudioIcon} from "./studio-icons.js";
import {
  buildSearchIndex, NOTE_LIMIT, reviewDuration, reviewEdits, reviewTimecode, searchAnalysis, SEARCH_LIMIT,
} from "./analysis-review-model.js";

const kinds = {speech: "Речь", text: "Текст на кадре", object: "Предметы"};

function make(tag, value) {
  const node = document.createElement(tag);
  if (value !== undefined) node.textContent = value;
  return node;
}

function button(label, action) {
  const control = make("button", label);
  control.type = "button";
  if (action) control.addEventListener("click", action);
  return control;
}

/** Reuse the studio modal style and the browser's focus restoration and Escape action. */
function dialog(id, title) {
  const root = make("dialog");
  root.id = id;
  root.className = "mcp-dialog analysis-review-dialog";
  const header = make("header");
  header.className = "analysis-review-header";
  const heading = make("h2", title);
  heading.id = id + "-title";
  root.setAttribute("aria-labelledby", heading.id);
  const close = button("×", () => root.close());
  close.setAttribute("aria-label", uiText("Закрыть"));
  header.append(heading, close);
  root.append(header);
  document.body.append(root);
  return root;
}

function labelled(label, field) {
  const wrapper = make("label");
  wrapper.append(make("span", label), field);
  return wrapper;
}

function statusLine() {
  const status = make("p");
  status.className = "muted";
  status.setAttribute("role", "status");
  return status;
}

function pageList() {
  const list = make("ol");
  list.className = "analysis-review-results";
  return list;
}

/** Show compact time labels and retain the full precision for hover. */
function timestamp(ms, endMs) {
  const isRange = endMs > ms;
  const label = reviewTimecode(ms, true) + (isRange ? "–" + reviewTimecode(endMs, true) : "");
  const time = make("time", label);
  time.title = reviewTimecode(ms) + (isRange ? " – " + reviewTimecode(endMs) : "");
  return time;
}

function diffValue(label, tag, text) {
  const cell = make("div");
  const heading = make("strong", label);
  const value = make("p");
  value.dir = "auto";
  value.append(make(tag, text));
  cell.append(heading, value);
  return cell;
}

/** Render the search only while it is open and refresh the time index once per analysis revision. */
function mountSearch(trigger, view, go) {
  const root = dialog("analysis-search", uiText("Поиск по анализу"));
  const query = make("input");
  query.type = "search";
  query.maxLength = 300;
  query.autofocus = true;
  const status = statusLine();
  const list = pageList();
  const filters = make("div");
  filters.className = "analysis-search-filters";
  filters.setAttribute("role", "group");
  filters.setAttribute("aria-label", uiText("Источник совпадений"));
  const pages = make("div");
  pages.className = "analysis-search-pages";
  const previous = button(uiText("Предыдущая страница"), () => page(-1));
  const next = button(uiText("Следующая страница"), () => page(1));
  pages.append(previous, next);
  let kind = "";
  let offset = 0;
  let inputRevision = null;
  let index = [];
  let first;

  for (const [key, name] of Object.entries({"": "Все", ...kinds})) {
    const choice = button(uiText(name), () => {
      kind = key;
      offset = 0;
      render();
    });
    choice.dataset.source = key;
    filters.append(choice);
  }

  /** Start keyboard traversal at the first visible hit, even on the final page. */
  function page(direction) {
    offset = Math.max(0, offset + direction * SEARCH_LIMIT);
    render();
    list.querySelector("button")?.focus();
  }

  /** Refresh results without replacing the field or jumping on a partial report update. */
  function render() {
    if (!root.open) return;
    const revision = view.revision();
    if (revision !== inputRevision) {
      inputRevision = revision;
      index = buildSearchIndex(view.current());
    }
    for (const choice of filters.children) {
      choice.setAttribute("aria-pressed", String(choice.dataset.source === kind));
    }
    let result = searchAnalysis(index, query.value, {kind, offset});
    if (offset && offset >= result.total) {
      offset = 0;
      result = searchAnalysis(index, query.value, {kind});
    }
    pages.hidden = result.total <= SEARCH_LIMIT;
    previous.disabled = offset === 0;
    next.disabled = offset + result.items.length >= result.total;
    list.start = offset + 1;
    list.replaceChildren();
    first = result.items[0];
    for (const item of result.items) {
      const li = make("li");
      const resultButton = button("", () => go(root, item, trigger));
      resultButton.className = "analysis-review-result";
      resultButton.append(timestamp(item.timeMs, item.endMs), make("small", uiText(kinds[item.kind])), make("span", item.text));
      li.append(resultButton);
      list.append(li);
    }
    const shown = offset ? (offset + 1) + "–" + (offset + result.items.length) : result.items.length;
    if (result.total) status.textContent = uiText`Показано ${shown} из ${result.total}`;
    else status.textContent = query.value.trim() ? uiText("Совпадений нет.") : "";
  }

  function open() {
    if (!root.open) root.showModal();
    query.focus();
    render();
  }

  function reset() {
    root.close();
    query.value = "";
    kind = "";
    offset = 0;
    list.replaceChildren();
    first = undefined;
    index = [];
    inputRevision = null;
  }

  query.addEventListener("input", () => {
    offset = 0;
    render();
  });
  query.addEventListener("keydown", event => {
    if (event.isComposing) return;
    // A native search field otherwise consumes Escape and leaves the modal over the video.
    if (event.key === "Escape") {
      event.preventDefault();
      event.stopPropagation();
      root.close();
      return;
    }
    if (!first) return;
    if (event.key === "Enter") {
      event.preventDefault();
      go(root, first, trigger);
    }
    if (event.key === "ArrowDown") {
      event.preventDefault();
      list.querySelector("button")?.focus();
    }
  });
  root.append(labelled(uiText("Речь, текст на кадре или предмет"), query), filters, status, pages, list);
  trigger.addEventListener("click", open);
  return {open, render, reset, root};
}

/** Display source-scoped notes and one before/after proposal with explicitly approved batch application. */
function mountReview(trigger, count, view, go) {
  const root = dialog("analysis-review", uiText("Заметки и правки"));
  const status = statusLine();
  const noteStatus = statusLine();
  const notesHeader = make("h3", uiText("Заметки на интервалах"));
  const notesList = pageList();
  const draftHeader = make("h3", uiText("Пакет правок"));
  const diffList = pageList();
  const empty = make("p");
  empty.className = "muted";
  const form = make("form");
  const interval = make("div");
  interval.className = "analysis-review-interval";
  const start = make("input");
  const end = make("input");
  for (const field of [start, end]) {
    field.type = "number";
    field.min = "0";
    field.step = ".001";
    field.required = true;
  }
  const noteText = make("textarea");
  noteText.rows = 2;
  noteText.maxLength = 600;
  noteText.required = true;
  const saveNote = button(uiText("Добавить заметку"));
  saveNote.type = "submit";

  let notes = [];
  let draft = null;
  let applied = null;
  let running = false;
  let sourceGeneration = 0;

  function state({offset = 0} = {}) {
    const report = view.current();
    if (!report) throw new Error(uiText("Открой результат анализа."));
    return {
      revision: view.revision(), sourceDigest: report.sourceDigest ?? null, materialId: report.id ?? null,
      materialRevision: report.revision ?? null, durationMs: reviewDuration(report),
      analysisComplete: report.analysisComplete !== false,
      notes: notes.slice(offset, offset + 10), noteCount: notes.length,
      nextOffset: offset + 10 < notes.length ? offset + 10 : null,
      proposal: draft && {revision: draft.revision, count: draft.edits.length,
        startsMs: draft.edits.map(edit => edit.startMs), stale: draft.revision !== view.revision()},
    };
  }

  function requireRevision(revision) {
    const source = state();
    if (source.revision !== revision) throw new Error(uiText("Результат анализа обновился. Прочитай текущую версию."));
    return source;
  }

  function addNote({revision, startMs, endMs, text}, author) {
    const source = requireRevision(revision);
    const noteText = text.trim();
    if (!Number.isSafeInteger(startMs) || !Number.isSafeInteger(endMs) ||
        startMs < 0 || endMs <= startMs || endMs > source.durationMs || !noteText || noteText.length > 600) {
      throw new Error(uiText("Укажи интервал в пределах источника и текст заметки."));
    }
    if (notes.length >= NOTE_LIMIT) throw new Error(uiText("Достигнут предел заметок для источника."));
    const note = {startMs, endMs, text: noteText, author};
    notes = [...notes, note].sort((left, right) => left.startMs - right.startMs);
    render();
    return note;
  }

  function propose({revision, edits}) {
    const source = requireRevision(revision);
    if (!source.analysisComplete) throw new Error(uiText("Дождись окончания анализа."));
    if (running || draft) throw new Error(uiText("Сначала заверши проверку открытого пакета."));
    const changes = reviewEdits(view.current().segments, edits);
    if (!changes) throw new Error(uiText("Проверь таймкоды, исходный текст и новые формулировки."));
    draft = {revision, edits: changes};
    status.textContent = "";
    render();
    return {revision, count: changes.length};
  }

  function render() {
    const draftStale = draft && draft.revision !== view.revision();
    apply.disabled = running || Boolean(draftStale);
    apply.hidden = !draft;
    discard.disabled = running;
    discard.hidden = !draft;
    undo.disabled = running || Boolean(applied && applied.revision !== view.revision());
    undo.hidden = !applied;
    const label = draft ? uiText`Проверка · ${draft.edits.length}` : uiText("Проверка анализа");
    trigger.setAttribute("aria-label", label);
    trigger.dataset.hint = label;
    count.textContent = draft?.edits.length ?? "";
    count.hidden = !draft;
    if (!root.open) return;
    const duration = reviewDuration(view.current());
    start.max = end.max = String(duration / 1000);
    saveNote.disabled = notes.length >= NOTE_LIMIT || !duration;
    notesList.replaceChildren();
    for (const note of notes) {
      const li = make("li");
      const open = button("", () => go(root, {kind: "note", timeMs: note.startMs, endMs: note.endMs, text: note.text}, trigger));
      open.className = "analysis-review-result";
      open.append(timestamp(note.startMs, note.endMs), make("small", uiText(note.author)), make("span", note.text));
      li.append(open);
      notesList.append(li);
    }
    diffList.replaceChildren();
    for (const edit of draft?.edits ?? []) {
      const li = make("li");
      const open = button("", () => go(root, {kind: "speech", timeMs: edit.startMs, endMs: edit.endMs, text: edit.before}, trigger));
      open.className = "analysis-review-time-button";
      const time = timestamp(edit.startMs, edit.endMs);
      open.title = time.title;
      open.append(time);
      const diff = make("div");
      diff.className = "analysis-review-diff";
      diff.append(diffValue(uiText("Было"), "del", edit.before), diffValue(uiText("Стало"), "ins", edit.text));
      li.append(open, diff);
      diffList.append(li);
    }
    empty.textContent = draftStale ? uiText("Расшифровка обновилась. Запроси новый пакет.")
      : applied && undo.disabled && !running ? uiText("После пакета появились новые изменения.")
      : !draft && !applied ? uiText("Нет предложенных правок.") : "";
    empty.hidden = !empty.textContent;
  }

  async function complete(undoing) {
    const batch = undoing ? applied : draft;
    if (!batch || running || batch.revision !== view.revision()) return;
    const generation = sourceGeneration;
    const starts = new Set(batch.edits.map(edit => edit.startMs));
    const originals = undoing ? batch.originals :
      new Map(view.current().segments.filter(cue => starts.has(cue.startMs)).map(cue => [cue.startMs, cue]));
    running = true;
    status.textContent = "";
    render();
    let committed = false;
    try {
      const accepted = await view.apply(batch.edits, undoing ? originals : undefined);
      if (generation !== sourceGeneration || !accepted) return;
      if (undoing) {
        applied = null;
      } else {
        draft = null;
        const edits = batch.edits.map(edit => ({startMs: edit.startMs, before: edit.text, text: edit.before}));
        applied = {revision: view.revision(), edits, originals};
      }
      committed = true;
      status.textContent = undoing ? uiText("Пакет отменён.") : uiText`Применено правок: ${batch.edits.length}`;
    } catch (error) {
      if (generation === sourceGeneration) status.textContent = error.message;
    } finally {
      if (generation === sourceGeneration) {
        running = false;
        render();
        if (committed && root.open) {
          const next = undoing ? root.querySelector(".analysis-review-header button") : undo;
          next.focus({preventScroll: true});
        }
      }
    }
  }

  function open() {
    if (!root.open) root.showModal();
    const duration = reviewDuration(view.current());
    // An existing draft owns its timecodes even after changing the video selection.
    if (!noteText.value) {
      const here = Math.max(0, Math.min(view.position(), duration - 1));
      const region = view.range?.();
      const useRegion = region && region.endMs <= duration;
      start.value = String((useRegion ? region.startMs : here) / 1000);
      end.value = String((useRegion ? region.endMs : Math.min(duration, here + 1000)) / 1000);
    }
    render();
  }

  function reset() {
    sourceGeneration++;
    notes = [];
    draft = applied = null;
    running = false;
    root.close();
    form.reset();
    status.textContent = noteStatus.textContent = "";
    render();
  }

  form.addEventListener("submit", event => {
    event.preventDefault();
    try {
      addNote({revision: view.revision(), startMs: Math.round(start.valueAsNumber * 1000),
        endMs: Math.round(end.valueAsNumber * 1000), text: noteText.value}, "Пользователь");
      noteText.value = "";
      noteStatus.textContent = uiText("Заметка добавлена.");
    } catch (error) {
      noteStatus.textContent = error.message;
    }
  });
  const apply = button(uiText("Применить пакет"), () => complete(false));
  apply.className = "primary";
  const undo = button(uiText("Отменить пакет"), () => complete(true));
  const discard = button(uiText("Отклонить пакет"), () => {
    draft = null;
    status.textContent = uiText("Пакет отклонён.");
    render();
    root.querySelector(".analysis-review-header button").focus();
  });
  const actions = make("div");
  actions.className = "analysis-review-actions";
  actions.append(apply, discard, undo);
  interval.append(labelled(uiText("С начала, с"), start), labelled(uiText("До, с"), end));
  form.append(interval, labelled(uiText("Заметка"), noteText), saveNote, noteStatus);
  root.append(draftHeader, empty, diffList, actions, status, notesHeader, form, notesList);
  trigger.addEventListener("click", open);
  return {render, reset, state, root, addNote: args => addNote(args, "Агент"), propose};
}

/** Create a compact toolbar action while keeping its name and tooltip accessible. */
function reviewIcon(id, icon, label) {
  const control = button();
  control.id = id;
  control.className = "editor-icon editor-compact-action";
  control.dataset.icon = icon;
  control.dataset.hint = label;
  control.setAttribute("aria-label", label);
  control.setAttribute("aria-haspopup", "dialog");
  attachStudioIcon(control);
  return control;
}

/** Connect the search and review dialogs to the single analysis source and selection command. */
export function mountAnalysisReview(find, view) {
  if (!document.getElementById("analysis-review-style")) {
    const style = make("link");
    style.id = "analysis-review-style";
    style.rel = "stylesheet";
    style.href = "/analysis-review.css";
    document.head.append(style);
  }
  const toolbar = make("div");
  toolbar.className = "analysis-review-tools";
  toolbar.hidden = true;
  const searchButton = reviewIcon("analysis-search-open", "search", uiText("Поиск по анализу"));
  searchButton.setAttribute("aria-keyshortcuts", "Control+k Meta+k");
  searchButton.setAttribute("aria-haspopup", "dialog");
  const reviewButton = reviewIcon("analysis-review-open", "clipboard-check", uiText("Проверка анализа"));
  const count = make("span");
  count.className = "analysis-review-count";
  count.setAttribute("aria-hidden", "true");
  count.hidden = true;
  reviewButton.append(count);
  toolbar.append(searchButton, reviewButton);
  const monitor = find("editor-monitor-title").parentElement;
  const inspector = find("editor-inspector-title").parentElement;
  const preview = find("media-preview");
  const inspectorToggle = find("editor-inspector-toggle");
  const statistics = find("media-statistics");
  function placeToolbar() {
    const parent = preview.hidden ? inspector : monitor;
    if (toolbar.parentElement !== parent) parent.insertBefore(toolbar, preview.hidden ? statistics : inspectorToggle);
  }
  placeToolbar();
  preview.addEventListener("loadedmetadata", placeToolbar);
  preview.addEventListener("emptied", placeToolbar);

  function go(root, item, trigger) {
    root.close();
    view.select(item, trigger);
  }

  const search = mountSearch(searchButton, view, go);
  const review = mountReview(reviewButton, count, view, go);
  document.addEventListener("keydown", event => {
    if (!view.enabled() || toolbar.hidden || event.defaultPrevented || event.repeat || event.shiftKey || event.altKey
        || !(event.ctrlKey || event.metaKey) || event.key.toLowerCase() !== "k") return;
    const modal = document.querySelector("dialog[open]");
    if (modal && modal !== search.root) return;
    event.preventDefault();
    search.open();
  });
  return {
    reset() {
      toolbar.hidden = true;
      search.reset();
      review.reset();
    },
    update() {
      placeToolbar();
      toolbar.hidden = !view.current();
      search.render();
      review.render();
    },
    close() {
      search.root.close();
      review.root.close();
    },
    state: review.state,
    note: review.addNote,
    propose: review.propose,
  };
}
