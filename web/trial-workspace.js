import {uiText} from "./i18n.js";
import {synthesisEngines} from "./synthesis-setup.js";
import {mountListeningHistory} from "./listening-history.js";
import {mountTrialPlayer} from "./trial-player.js";

/** Bind the current synthesis run to the shared waveform deck without moving any server files. */
export function mountTrialWorkspace(find, {state, request, deck, processing, syncTrackChoices, modelsChanged, reportError}) {
  const panel = find("trial-panel");
  const feedback = find("trial-feedback");
  const editor = find("trial-processing");
  const comparison = find("voice-comparison");
  const home = document.createComment("Track deck in results");
  comparison.before(home);
  const sample = find("synthesis-sample");
  const owned = new Map();
  let run = {ids: []};
  let editing = "";
  let revision = 0;
  let previous = null;
  const identities = new Map();
  const archive = mountListeningHistory(find("listen-history"), {state, request, reopen, reportError});
  const player = mountTrialPlayer(panel, {
    request, archive,
    takeName, useTake, reportError, processTake: job => edit(job).catch(error => reportError(error.message)),
    beforePlay() { deck.audio.pause(); sample.pause(); },
  });
  deck.audio.addEventListener("play", () => { player.stop(); sample.pause(); });
  sample.addEventListener("play", () => { player.stop(); deck.audio.pause(); });
  find("trial-back").onclick = focus;

  /** Resolve completed output provenance once, outside the periodic full-state endpoint. */
  function checkProvider(job) {
    if (job.model === "external" || job.status !== "done" || identities.has(job.id)) return;
    const current = run;
    identities.set(job.id, null);
    request("voice-job", undefined, {id: job.id}).then(detail => {
      if (current !== run || !run.ids.includes(job.id)) return;
      identities.set(job.id, detail.actualProvider || run.providers?.[job.model] || "builtin." + job.model);
      player.update(run.ids, state.data.jobs, run.kind);
    }).catch(error => {
      if (current === run) reportError(error.message);
    });
  }

  /** Prefer a verified provider, falling back to the one captured at submission. */
  function provider(job) {
    return identities.get(job.id) || run.providers?.[job.model] || "builtin." + job.model;
  }

  /** Keep names stable when provider settings change after generation. */
  function takeName(job) {
    if (job.externalTts) return [job.externalTts.model, job.externalTts.voice].join(" · ");
    const key = provider(job);
    if (!key.startsWith("builtin.")) return key;
    const id = key.slice(8);
    return state.data.modelNames?.[id] || state.data.engines[id]?.name || id;
  }

  /** Restore the form only if the user has not changed the winning selection since then. */
  function useTake(job) {
    feedback.textContent = "";
    if (!job) {
      detach();
      if (previous && previous.applied === formKey()) {
        const ready = synthesisEngines(state.data.engines).filter(row => row.model.ready);
        state.models = new Set(previous.rows.filter(p => ready.some(r => r.id === p.id && r.key === p.key)).map(p => p.id));
        find("synthesis-compare").checked = previous.compare;
        find("external-tts-mode").value = previous.mode;
        modelsChanged();
      }
      previous = null;
      return;
    }
    const rows = synthesisEngines(state.data.engines);
    const row = rows.find(r => r.model.ready && r.id === job.model && r.key === provider(job));
    const external = job.externalTts && state.data.engines.external?.ready &&
      job.externalTts.model === find("external-tts-model").value.trim() &&
      job.externalTts.voice === find("external-tts-voice").value.trim();
    if (!row && !external) {
      previous = null;
      feedback.textContent = uiText("Настройки изменились. Проверь модель перед синтезом.");
      return false;
    }
    const mode = find("external-tts-mode");
    const compare = find("synthesis-compare");
    if (previous?.applied !== formKey()) {
      previous = {rows: rows.filter(r => state.models.has(r.id)), compare: compare.checked, mode: mode.value};
    }
    mode.value = external ? "external" : "local";
    if (row) {
      compare.checked = false;
      state.models = new Set([row.id]);
    }
    previous.applied = formKey();
    modelsChanged();
    feedback.textContent = uiText`Для полного текста выбрана модель · ${takeName(job)}`;
  }

  /** Identify explicit edits to the controls that selecting a take changes. */
  function formKey() {
    const mode = find("external-tts-mode").value;
    if (mode === "external") {
      return JSON.stringify([mode, find("external-tts-model").value, find("external-tts-voice").value]);
    }
    const keys = [];
    for (const id of state.models) keys.push([id, state.data.engines[id]?.actualProvider, state.checkpoints[id]]);
    return JSON.stringify([mode, find("synthesis-compare").checked, keys]);
  }

  /** Avoid a stale winner or a stale undo action after changing the engine by hand. */
  function syncSelection() {
    if (!previous || previous.applied === formKey()) return;
    previous = null;
    feedback.textContent = "";
    player.forgetChoice();
  }

  /** Keep manual selections intact, including a row removed and re-added by the user. */
  function releaseExcept(keep) {
    for (const [id, row] of owned) {
      if (keep.includes(id)) continue;
      owned.delete(id);
      if (deck.rows.get(id) === row) deck.select(id, "", false);
    }
    syncTrackChoices();
  }

  /** Put the same controls back in Results for old deep links and history navigation. */
  function detach() {
    revision++;
    editing = "";
    if (!editor.hidden) {
      deck.audio.pause();
      home.after(comparison);
      editor.hidden = true;
    }
  }

  /** Only move the deck for an active edit in the synthesis workspace. */
  function place(anchor) {
    const synthesis = find(anchor)?.closest("[data-voice-workspace]")?.dataset.voiceWorkspace === "synthesis";
    if (editing && synthesis && !comparison.contains(find(anchor))) {
      editor.hidden = false;
      if (!editor.contains(comparison)) editor.append(comparison);
      requestAnimationFrame(() => deck.draw());
    } else {
      detach();
    }
  }

  /** Load a take and its recorded reference together, then pin the intended EQ source. */
  async function edit(job) {
    if (processing.pending) {
      find("eq-status").scrollIntoView({block: "nearest"});
      return;
    }
    const reference = state.data.recordings.find(item => item.id === run.reference);
    const other = state.data.jobs.find(item => item.status === "done" && item.id !== job.id && run.ids.includes(item.id));
    const pair = [[job.id, takeName(job)]];
    if (reference) pair.push([reference.id, uiText("Образец")]);
    else if (other) pair.push([other.id, takeName(other)]);
    const keep = pair.map(([id]) => id);
    const manual = [...deck.rows.keys()].filter(id =>
      id !== "processed" && !keep.includes(id) && owned.get(id) !== deck.rows.get(id));
    if (manual.length + pair.length > 6) throw new Error(uiText("Освободи дорожку в разделе сравнения."));
    releaseExcept(keep);
    const ticket = ++revision;
    editing = job.id;
    sample.pause();
    deck.audio.pause();
    place("compare-title");
    comparison.open = true;
    find("trial-editor-title").focus();
    const loads = [];
    for (const [id, name] of pair) {
      if (deck.rows.has(id)) continue;
      loads.push(deck.select(id, name, true));
      owned.set(id, deck.rows.get(id));
    }
    syncTrackChoices();
    await Promise.all(loads);
    if (ticket !== revision) return;
    if (!deck.rows.get(job.id)?.samples) {
      releaseExcept([]);
      throw new Error(uiText("Аудио недоступно"));
    }
    processing.focusSource(job.id, pair[1]?.[0]);
    deck.draw();
  }

  /** Store identifiers per tab and speech language. Do not persist scripts or WAV data. */
  function storageKey() {
    return "ag-media:trials:" + state.language + ":" + state.data.demo;
  }

  /** Start a separate run without losing the other jobs in Results. */
  function begin(ids, reference, trial) {
    const providers = {};
    for (const row of synthesisEngines(state.data.engines)) providers[row.id] = row.key;
    previous = null;
    player.clear();
    detach();
    releaseExcept([]);
    identities.clear();
    run = {ids, reference, providers, kind: trial ? "trial" : "full"};
    feedback.textContent = "";
    const url = new URL(location.href);
    if (url.searchParams.has("takes")) {
      url.searchParams.delete("takes");
      history.replaceState(history.state, "", url);
    }
    rememberRun();
  }

  /** Store the current set, including explicitly opened comparisons, without saving the script. */
  function rememberRun() {
    try { sessionStorage.setItem(storageKey(), JSON.stringify(run)); }
    catch { /* A private browser can still compare the in-memory run. */ }
  }

  /** Populate a new local form from a deliberate link, never enable a service or submit. */
  function openLinked(value) {
    const linked = linkedTakes(value, state.data);
    if (!linked.ids.length) return;
    run = linked;
    rememberRun();
    const jobs = state.data.jobs.filter(job => run.ids.includes(job.id));
    if (!jobs.length || jobs[0].profile !== state.profile) return;
    const ready = synthesisEngines(state.data.engines);
    const models = new Set();
    for (const job of jobs) {
      const row = ready.find(item => item.id === job.model);
      if (!row?.model.ready || row.model.actualProvider || job.checkpoint_id) return;
      models.add(row.id);
    }
    const script = find("test-text");
    if (jobs[0].text.length > script.maxLength) return;
    script.value = jobs[0].text;
    state.models = models;
    find("synthesis-compare").checked = models.size > 1;
    modelsChanged();
  }

  /** Restore listening only. Keep drafts, synthesis choices and the current reference intact. */
  function reopen(item) {
    const jobs = state.data.jobs;
    if (processing.pending) return find("eq-status").scrollIntoView({block: "nearest"});
    if (!item.ids.every(id => jobs.some(job => job.id === id && job.status === "done"))) {
      reportError(uiText("Аудио недоступно"));
      return;
    }
    previous = null;
    player.clear();
    detach();
    releaseExcept([]);
    identities.clear();
    run = {ids: [...item.ids], kind: item.kind};
    const url = new URL(location.href);
    url.searchParams.delete("takes");
    history.replaceState(history.state, "", url);
    rememberRun();
    feedback.textContent = uiText("Сравнение открыто. Настройки синтеза сохранены.");
    player.update(run.ids, jobs, run.kind, item);
    for (const id of run.ids) checkProvider(jobs.find(job => job.id === id));
    focus();
  }

  /** Reconcile only jobs from this submission, dropping archived or deleted clips. */
  function sync(reset) {
    archive.sync(reset);
    if (reset) {
      previous = null;
      feedback.textContent = "";
      player.clear();
      detach();
      releaseExcept([]);
      identities.clear();
      run = {ids: []};
      try {
        const saved = JSON.parse(sessionStorage.getItem(storageKey()));
        if (Array.isArray(saved?.ids)) run = saved;
      } catch { /* Ignore missing or corrupt tab state. */ }
      const linked = new URLSearchParams(location.search).get("takes");
      if (linked) openLinked(linked);
    }
    if (!run.ids.length) return;
    const active = new Map(state.data.jobs.map(item => [item.id, item]));
    run.ids = run.ids.filter(id => active.has(id));
    for (const id of run.ids) checkProvider(active.get(id));
    if (editing && !run.ids.includes(editing)) {
      detach();
      releaseExcept([]);
    }
    player.update(run.ids, state.data.jobs, run.kind);
  }

  /** Focus the result without forcing a route change or scrolling an already visible panel. */
  function focus() {
    if (!panel.hidden) {
      panel.focus({preventScroll: true});
      panel.scrollIntoView({block: "nearest"});
    }
  }
  return {begin, sync, syncSelection, place, focus, stop: player.stop, save: archive.save};
}

/** Open a local comparison link using only visible synthesis jobs in this language. */
export function linkedTakes(value, data) {
  const wanted = new Set(value.split(",").slice(0, 12));
  const active = new Map(data.jobs.map(job => [job.id, job]));
  const jobs = [];
  for (const id of wanted) {
    const job = active.get(id);
    if (job?.kind === "synthesis" && job.status === "done") jobs.push(job);
  }
  const first = jobs[0];
  if (!first) return {ids: []};
  const matching = jobs.filter(job => job.text === first.text && job.profile === first.profile);
  const profile = data.profiles.find(item => item.version === first.profile);
  const reference = profile ? JSON.parse(profile.refs)[0] : undefined;
  return {ids: matching.map(job => job.id), reference};
}
