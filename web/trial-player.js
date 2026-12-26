import {apiText, uiLocale, uiText} from "./i18n.js";
import {mountListening} from "./listening.js";

const statuses = {queued: uiText("В очереди"), running: uiText("В работе"),
  done: uiText("Готово"), failed: uiText("Ошибка")};

/**
 * Build a trial control with plain text, including model names returned by the server.
 * @param {string} tag HTML element name.
 * @param {string} [className] Optional panel style.
 * @param {string} [text] Localized label.
 * @returns {HTMLElement} Detached control that cannot accidentally submit a form.
 */
function element(tag, className = "", text = "") {
  const node = document.createElement(tag);
  node.className = className;
  node.textContent = text;
  if (tag === "button") node.type = "button";
  return node;
}

/**
 * Show one run of the synthesis preview, independent of the six-track deck.
 * @param {HTMLElement} root Section owned by this panel.
 * @param {object} options Host callbacks. useTake receives the job or null and may veto selection with false.
 * @returns {object} Controls to update the run, pause playback or clear the panel.
 */
export function mountTrialPlayer(root, {processTake, useTake, reportError, beforePlay, takeName, request, archive}) {
  const head = element("div", "trial-head");
  const count = element("span", "trial-count");
  const toggle = element("button", "trial-blind");
  const phrase = element("p", "trial-text");
  const list = element("div", "trial-list");
  count.setAttribute("role", "status");
  const heading = element("h3");
  head.append(heading, count, toggle);
  root.replaceChildren(head, phrase, list);

  let transport, group, currentKind;
  let submitted = [], rows = [], blind = false, winner = null;

  /**
   * Pause all trial clips while keeping the user's playback positions.
   */
  function stop() {
    for (const row of rows) row.audio.pause();
  }

  /**
   * Mark a winner separately from applying the model to the full script.
   * @param {object|null} job Current playable take, or null to clear the choice.
   */
  function select(job) {
    blind = false;
    const applied = useTake(job);
    winner = applied === false ? null : job?.id ?? null;
    if (transport && applied !== false) save(transport.state(), winner ?? "none");
    render();
  }

  /**
   * Allocate one stable media element for the lifetime of a job in the run.
   * @param {string} id Submitted job ID, including jobs absent from the first poll.
   * @param {object} [job] Existing snapshot when starting a blind round.
   * @returns {object} Controls and current job for this row.
   */
  function createRow(id, job) {
    const card = element("article", "trial-take");
    card.dataset.agWidth = "content";
    card.dataset.agWidthMinEm = "12";
    const meta = element("div", "trial-meta");
    const title = element("strong");
    const status = element("small");
    const audio = element("audio");
    const actions = element("div", "trial-actions");
    const choose = element("button", "trial-use");
    const process = element("button", "trial-process", uiText("Обработать копию"));
    const download = element("a", "trial-download", uiText("Скачать оригинал WAV"));
    meta.append(title, status);
    actions.append(choose, process, download);
    card.append(meta, audio, actions);
    const row = {id, job, card, title, status, audio, actions, choose, process, download};
    audio.controls = true;
    audio.preload = "metadata";
    audio.onplay = () => {
      if (audio.paused) return;
      for (const other of rows) if (other !== row) other.audio.pause();
      beforePlay();
    };
    audio.onerror = () => reportError(uiText("Не удалось воспроизвести звук."));
    choose.onclick = () => select(winner === id ? null : row.job);
    process.onclick = () => {
      stop();
      return processTake(row.job);
    };
    return row;
  }

  /**
   * Keep model-specific errors and file names hidden during blind listening.
   * @param {object} row Stable controls with the latest job snapshot.
   * @param {number} index Zero-based position in the visible order.
   */
  function renderRow(row, index) {
    const {job, id, card, audio, download} = row;
    const state = job?.status || "queued";
    const done = state === "done";
    const label = index < 26 ? String.fromCharCode(65 + index) : String(index + 1);
    let name = uiText`Вариант · ${label}`;
    if (!blind && job) name = takeName?.(job) || job.model || name;
    let detail = statuses[state];
    if (!blind && job?.error) detail += " · " + apiText(job.error);
    if (!blind && done && job.seconds) {
      detail += " · " + uiText`${job.seconds.toLocaleString(uiLocale, {maximumFractionDigits: 1})} с`;
    }
    card.dataset.status = state;
    card.classList.toggle("is-winner", winner === id);
    card.setAttribute("aria-label", name);
    row.title.textContent = name;
    row.status.textContent = detail;
    audio.hidden = row.actions.hidden = !done;
    if (!done) {
      audio.pause();
      return;
    }
    const url = `/media/${encodeURIComponent(id)}.wav`;
    if (!audio.hasAttribute("src")) audio.src = url;
    audio.setAttribute("aria-label", name);
    row.choose.textContent = winner === id ? uiText("Сбросить выбор") : uiText("Выбрать модель");
    row.choose.setAttribute("aria-label", row.choose.textContent + " · " + name);
    row.process.setAttribute("aria-label", row.process.textContent + " · " + name);
    download.setAttribute("aria-label", download.textContent + " · " + name);
    row.choose.setAttribute("aria-pressed", String(winner === id));
    row.process.hidden = download.hidden = blind;
    download.href = url;
    download.download = blind ? `${label}.wav` : `${job.model}-${id.slice(0, 8)}.wav`;
  }

  /** Archive a vote or an explicit bookmark, without including the transcript. */
  function save(checkpoint, vote = winner) {
    const ids = rows.filter(row => row.job?.status === "done").map(row => row.id);
    archive.save({...checkpoint, ids, kind: currentKind, winner: vote});
  }

  /** Keep metric requests, cursors and user volume stable across unchanged polls. */
  function syncTransport(snapshot) {
    if (!request) return;
    archive.blind(blind);
    const ready = rows.filter(row => row.job?.status === "done");
    const key = ready.map(row => row.id).join(",");
    if (group === key && !snapshot) return;
    group = key;
    const checkpoint = snapshot || transport?.state();
    transport?.destroy();
    transport = null;
    if (ready.length < 2) return;
    const toolbar = element("div", "listen-tools");
    list.before(toolbar);
    const tracks = [];
    for (const [index, row] of rows.entries()) {
      if (row.job?.status !== "done") continue;
      const host = element("div", "listen-row");
      row.audio.before(host);
      tracks.push({id: row.id, audio: row.audio, duration: row.job.seconds,
        label: String.fromCharCode(65 + index), host});
    }
    transport = mountListening({tracks, toolbar, request, save, snapshot: checkpoint});
  }

  /**
   * Update status and actions without replacing active media nodes on each poll.
   */
  function render(snapshot) {
    const ready = rows.filter(row => row.job?.status === "done").length;
    const failed = rows.filter(row => row.job?.status === "failed").length;
    let summary = uiText`Готово дорожек: ${ready} из ${rows.length}`;
    if (failed) summary += uiText` · ошибок: ${failed}`;
    if (count.textContent !== summary) count.textContent = summary;
    toggle.hidden = rows.length < 2;
    toggle.disabled = !blind && ready < 2;
    toggle.title = toggle.disabled ? uiText("Для сравнения нужны две готовые дорожки") : "";
    toggle.textContent = blind ? uiText("Раскрыть модели") : uiText("Слепое A/B");
    toggle.setAttribute("aria-pressed", String(blind));
    rows.forEach(renderRow);
    syncTransport(snapshot);
  }

  toggle.onclick = () => {
    if (toggle.disabled) return;
    stop();
    blind = !blind;
    if (blind) {
      useTake(null);
      winner = null;
      transport?.destroy();
      transport = group = null;
      // Shuffle once per round. Rebuild controls to clear identifying playback positions.
      rows = rows.map(({id, job}) => createRow(id, job));
      for (let i = rows.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [rows[i], rows[j]] = [rows[j], rows[i]];
      }
      list.replaceChildren(...rows.map(row => row.card));
    }
    render();
  };

  /**
   * Discard playback, selection and submission state when the context changes.
   */
  function clear() {
    stop();
    transport?.destroy();
    transport = group = null;
    archive?.blind(false);
    if (winner) useTake(null);
    winner = null;
    blind = false;
    submitted = [];
    rows = [];
    list.replaceChildren();
    phrase.textContent = "";
    root.hidden = true;
  }

  /**
   * Reconcile the run in submission order regardless of global job sorting.
   * @param {string[]} ids Ordered IDs from the synthesis response.
   * @param {object[]} jobs Latest Studio snapshot, including unrelated jobs.
   * @param {string} kind Distinguish a preview, a full run and linked takes.
   * @param {object} [snapshot] Optional saved listening position and level matching.
   */
  function update(ids, jobs, kind = "comparison", snapshot) {
    currentKind = kind;
    const titles = {trial: uiText("Пробы"), full: uiText("Полный текст"), comparison: uiText("Сравнение")};
    heading.textContent = titles[kind] || titles.comparison;
    if (!ids.length) return clear();
    if (ids.length !== submitted.length || ids.some((id, i) => submitted[i] !== id)) {
      clear();
      submitted = [...ids];
      rows = submitted.map(id => createRow(id));
      list.replaceChildren(...rows.map(row => row.card));
    }
    const latest = new Map(jobs.map(job => [job.id, job]));
    for (const row of rows) row.job = latest.get(row.id);
    const text = rows.find(row => row.job?.text)?.job.text || "";
    if (phrase.textContent !== text) phrase.textContent = text;
    root.hidden = false;
    if (winner && latest.get(winner)?.status !== "done") select(null);
    else render(snapshot);
  }

  /** Manual form edits supersede the winner without restoring the old model list. */
  function forgetChoice() {
    if (!winner) return;
    winner = null;
    render();
  }
  return {update, stop, clear, forgetChoice};
}
