import {uiText} from "./i18n.js";
import {mountListening} from "./listening.js";
import {mountPlayer} from "./player.js";

/**
 * Group full synthesis results by the supplied line and reference. A word retry
 * has no reliable source interval in the library response and cannot be aligned.
 */
function lineKey(job) {
  if (job?.kind !== "synthesis" || job.status !== "done" || job.variant === "word-retry") return null;
  if (!/^[a-f0-9]{32}$/.test(job.id || "") || !job.text?.trim()) return null;
  return JSON.stringify([job.text.trim(), job.comparison_id || null]);
}

/**
 * Accept an explicit group only as a whole. Never silently drop a failed,
 * missing or mismatched take from the user's selection.
 */
export function selectedTakes(byId, ids) {
  if (ids.size < 2 || ids.size > 3) return [];
  const jobs = Array.from(ids, id => byId.get(id));
  const line = lineKey(jobs[0]);
  return line && jobs.every(job => lineKey(job) === line) ? jobs : [];
}

/**
 * Pick the newest line with at least two ready results in library order.
 */
export function latestTakes(jobs) {
  const groups = new Map();
  for (const job of jobs) {
    const key = lineKey(job);
    if (!key) continue;
    if (!groups.has(key)) groups.set(key, []);
    const group = groups.get(key);
    if (group.length < 3) group.push(job);
  }
  for (const group of groups.values()) if (group.length >= 2) return group;
  return [];
}

/**
 * Assign letters once per round, independently of list order and polling.
 */
export function shuffleTakes(jobs, random = Math.random) {
  const result = [...jobs];
  for (let end = result.length - 1; end > 0; end--) {
    const index = Math.floor(random() * (end + 1));
    [result[index], result[end]] = [result[end], result[index]];
  }
  return result;
}

/**
 * Build controls with plain text so model and voice names remain inert.
 */
function node(tag, text = "", className = "") {
  const item = document.createElement(tag);
  item.textContent = text;
  item.className = className;
  if (tag === "button") item.type = "button";
  return item;
}

/**
 * Identify runs of the same model after reveal, including external voices.
 */
export function takeLabel(job) {
  const parts = [job.model, job.externalTts?.model, job.externalTts?.voice, job.variant];
  if (job.seconds) parts.push(uiText`${job.seconds.toFixed(1)} с`);
  parts.push(job.id.slice(0, 8));
  return parts.filter(Boolean).join(" · ");
}

/**
 * Freeze the vote before revealing identities. Only a single winner offers
 * a separate, explicit action to replace the current list preview.
 */
function mountVote(card, jobs, dialog, apply, record) {
  const vote = node("label", uiText("Какой дубль лучше?"), "select-field");
  const select = node("select");
  vote.append(select);
  const reveal = node("button", uiText("Показать версии"));
  const close = node("button", uiText("Закрыть"));
  const actions = node("div", "", "takes-toolbar");
  actions.append(reveal, close);
  const result = node("div", "", "dub-comparison-card");
  result.hidden = true;
  result.setAttribute("aria-live", "polite");
  card.append(vote, result, actions);
  select.append(node("option", uiText("Выбрать")));
  for (const letter of "ABC".slice(0, jobs.length)) {
    select.append(node("option", letter));
  }
  select.append(node("option", uiText("Все подходят")), node("option", uiText("Ни один")));
  reveal.disabled = true;
  select.onchange = () => { reveal.disabled = !select.selectedIndex; };
  reveal.onclick = () => {
    const winner = jobs[select.selectedIndex - 1];
    record(winner?.id || (select.selectedIndex === jobs.length + 1 ? "all" : "none"));
    result.hidden = false;
    result.append(node("p", uiText`Ваш выбор · ${select.value}`));
    for (const [index, job] of jobs.entries()) {
      result.append(node("p", `${"ABC"[index]} · ${takeLabel(job)}`));
    }
    vote.hidden = reveal.hidden = true;
    if (winner) {
      const use = node("button", uiText`Открыть ${select.value} в плеере`);
      use.onclick = () => {
        dialog.close();
        apply(winner.id);
      };
      reveal.before(use);
      use.focus();
    } else close.focus();
  };
  close.onclick = () => dialog.close();
}

/**
 * Run one private listening round. The modal isolates the named list and the
 * other experiments. It creates no per-take players and writes no jobs.
 */
function openRound(host, jobs, original, apply, listening) {
  const dialog = node("dialog", "", "take-audition");
  dialog.id = "take-audition";
  const heading = node("h3", uiText("Сравнить вслепую"));
  heading.id = "take-audition-title";
  dialog.setAttribute("aria-labelledby", heading.id);
  const card = node("div", "", "dub-comparison-card");
  card.dataset.agWidth = "fill";
  const tracks = node("div", "", "dub-comparison-tracks");
  tracks.dataset.agWidth = "fill";
  if (original) tracks.classList.add("has-reference");
  const audio = node("audio");
  audio.preload = "none";
  const loop = node("input");
  loop.type = "checkbox";
  loop.onchange = () => { audio.loop = loop.checked; };
  const repeat = node("label", "", "inline-check");
  repeat.append(loop, uiText("Повторять фрагмент"));
  const toolbar = node("div", "", "listen-tools");
  const mixed = jobs.some(job => job.profile !== jobs[0].profile ||
    job.externalTts?.voice !== jobs[0].externalTts?.voice);
  card.append(heading, node("p", jobs[0].text));
  if (mixed) card.append(node("p", uiText("Модель и голос"), "muted"));
  card.append(tracks, audio, repeat, toolbar);
  dialog.append(card);
  host.after(dialog);
  const player = mountPlayer(audio, uiText("Плеер дублей"));
  const sources = [];
  /** The original is audible but never offered as a vote or a generated take. */
  function addTrack(label, job) {
    const row = node("div", "", "listen-row");
    tracks.append(row);
    sources.push({label, id: job.id, duration: job.seconds, audio, host: row});
  }
  if (original) addTrack(uiText("Исходник"), {id: original});
  for (const [index, job] of jobs.entries()) addTrack("ABC"[index], job);
  const transport = mountListening({
    tracks: sources, toolbar, initial: original ? 1 : 0, request: listening.request,
    load(track, position) { player.setSource("/media/" + track.id + ".wav", track.duration, position); },
  });
  mountVote(card, jobs, dialog, apply, winner => {
    listening.save({...transport.state(), ids: jobs.map(job => job.id), kind: "audition", winner});
  });
  dialog.onclose = () => {
    audio.pause();
    transport.destroy();
    player.setSource(null);
    dialog.remove();
  };
  dialog.showModal();
  return dialog;
}

/**
 * Add quick and manual comparison without changing batch deletion eligibility.
 * Keep the active group stable across polling until a source disappears.
 */
export function mountAudition(find, pause, apply, report, listening) {
  const quick = node("button", uiText("Сравнить последние"));
  const manual = node("button", uiText("Сравнить вслепую"));
  const hint = node("span", uiText("Выберите 2–3 готовых дубля одной реплики."), "muted");
  quick.hidden = true;
  find("takes-select-mode").before(quick);
  find("takes-delete").before(manual, hint);
  let available = new Map();
  let sources = new Set();
  let recent = [];
  let round;
  let order = [];

  /**
   * Resolve the original only when the library still exposes that recording.
   */
  function start(jobs) {
    if (!jobs.length || round?.dialog.open) return;
    const id = jobs[0].comparison_id;
    const original = sources.has(id) && /^[a-f0-9]{32}$/.test(id) ? id : null;
    pause();
    const ids = new Set(jobs.map(job => job.id));
    const same = order.length === jobs.length && order.every(id => ids.has(id));
    if (!same) order = shuffleTakes(jobs).map(job => job.id);
    const ordered = order.map(id => available.get(id));
    const dialog = openRound(quick, ordered, original, apply, listening);
    round = {dialog, original, jobs: ordered};
    dialog.addEventListener("close", () => {
      if (round?.dialog === dialog) round = undefined;
    }, {once: true});
  }

  quick.onclick = () => start(recent);
  return {
    /**
     * A refresh may invalidate the open modal but must never reshuffle it.
     */
    update(byId, recordings, changedScope) {
      available = byId;
      sources = recordings;
      recent = latestTakes(byId.values());
      if (changedScope) order = [];
      if (!round?.dialog.open) return;
      const removed = round.jobs.some(job => lineKey(byId.get(job.id)) !== lineKey(job));
      if (changedScope || removed || (round.original && !sources.has(round.original))) {
        round.dialog.close();
        report(uiText("Сравнение закрыто. Состав дублей изменился."));
      }
    },
    /**
     * Reflect selection changes without scanning every job on each click.
     */
    sync(chosen, selecting, busy) {
      quick.hidden = selecting || !recent.length;
      quick.disabled = busy;
      const selection = selectedTakes(available, chosen);
      hint.hidden = Boolean(selection.length);
      manual.disabled = busy || !selection.length;
      manual.onclick = () => start(selection);
    }
  };
}
