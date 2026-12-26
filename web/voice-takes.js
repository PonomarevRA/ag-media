import {mountAudition, takeLabel} from "./take-audition.js";
import {uiText} from "./i18n.js";
import {mountPlayer} from "./player.js";
import {attachStudioHint} from "./studio-icons.js";

/** Match the server's result-deletion eligibility before offering a checkbox. */
function canSelect(job) {
  return job.kind !== "training" && (job.status === "done" || job.status === "failed");
}

/** Own the current filtered selection and one playback transport for the takes list. */
export function mountVoiceTakes(find, remove, comparisonAudio, listening) {
  const list = find("jobs");
  const toggle = find("takes-select-mode");
  const batch = find("takes-batch");
  const all = find("takes-select-all");
  const count = find("takes-selected");
  const deleteButton = find("takes-delete");
  const feedback = find("takes-feedback");
  const audio = find("takes-audio");
  const nowPlaying = find("takes-player");
  const title = find("takes-playing-title");
  const player = mountPlayer(audio, uiText("Плеер дублей"));
  const chosen = new Set();
  let visibleIds = [];
  let view;
  let selecting = false;
  let busy = false;
  let currentId;
  let activeRow;
  let byId = new Map();
  let previous;
  const undo = document.createElement("button");
  undo.hidden = true;
  undo.type = "button";
  undo.textContent = uiText("Вернуть прежний выбор");
  nowPlaying.append(undo);
  const audition = mountAudition(find, () => {
    audio.pause();
    comparisonAudio.pause();
    find("dub-comparison-audio").pause();
    listening.stop();
  }, useWinner, report, listening);

  /**
   * Set the list transport without starting playback or changing the assembly.
   */
  function setTrack(job, row, name, position = 0) {
    audio.pause();
    syncPlayback();
    activeRow?.removeAttribute("data-current-track");
    activeRow = row;
    currentId = job?.id;
    activeRow?.setAttribute("data-current-track", "");
    title.textContent = name;
    nowPlaying.hidden = !job;
    player.setSource(job ? `/media/${job.id}.wav` : null, job?.seconds, position);
  }

  /**
   * Commit the winner only to the list player. Capture its prior paused
   * position so undo can also return to a state with no loaded take.
   */
  function useWinner(id) {
    const job = byId.get(id);
    const row = [...list.children].find(item => item.dataset.key === id);
    if (!row || !job) return;
    previous = {id: currentId, name: title.textContent, position: audio.currentTime};
    setTrack(job, row, takeLabel(job));
    undo.hidden = false;
    player.root.querySelector(".player-play").focus();
  }

  undo.onclick = () => {
    const job = byId.get(previous.id);
    const row = [...list.children].find(item => item.dataset.key === previous.id);
    setTrack(job, row, previous.name, previous.position);
    previous = undefined;
    undo.hidden = true;
    (row?.querySelector(".take-play") || toggle).focus();
  };

  /** Reflect the selected IDs in the actual controls after edits and background refreshes. */
  function syncSelection() {
    audition.sync(chosen, selecting, busy);
    batch.hidden = !selecting;
    list.dataset.selecting = String(selecting);
    toggle.disabled = busy || (!selecting && !visibleIds.length);
    toggle.setAttribute("aria-expanded", String(selecting));
    toggle.textContent = selecting ? uiText("Завершить выбор") : uiText("Выбрать дубли");
    all.disabled = busy || !visibleIds.length;
    all.checked = visibleIds.length > 0 && chosen.size === visibleIds.length;
    all.indeterminate = chosen.size > 0 && !all.checked;
    deleteButton.disabled = busy || !chosen.size;
    const label = uiText`Выбрано: ${chosen.size}`;
    if (count.textContent !== label) count.textContent = label;
    for (const input of list.querySelectorAll(".take-select")) {
      input.checked = chosen.has(input.value);
      input.disabled = busy;
    }
  }

  /** Clear a message when a new selection starts, or announce its removal outcome. */
  function report(message, error = false) {
    feedback.hidden = !message;
    feedback.textContent = message;
    feedback.dataset.error = String(error);
  }

  toggle.onclick = () => {
    selecting = !selecting;
    chosen.clear();
    report("");
    syncSelection();
  };
  all.onchange = () => {
    chosen.clear();
    if (all.checked) for (const id of visibleIds) chosen.add(id);
    syncSelection();
  };
  deleteButton.onclick = () => {
    if (!busy && chosen.size) remove([...chosen]);
  };

  /** Keep the row button in sync with the shared audio, including pauses from the deck. */
  function syncPlayback() {
    const button = activeRow?.querySelector(".take-play");
    if (!button) return;
    const playing = !audio.paused && !audio.ended;
    const label = playing ? uiText("Пауза") : uiText("Воспроизвести");
    button.dataset.playing = String(playing);
    button.dataset.hint = label;
    button.setAttribute("aria-label", label);
  }

  for (const event of ["play", "pause", "ended", "error"]) audio.addEventListener(event, syncPlayback);
  comparisonAudio.addEventListener("play", () => audio.pause());

  /** Toggle the selected track without creating or preloading an audio element per row. */
  async function togglePlayback(job, row, name) {
    if (currentId === job.id && !audio.paused && !audio.ended) {
      audio.pause();
      return;
    }
    comparisonAudio.pause();
    if (currentId !== job.id) {
      previous = undefined;
      undo.hidden = true;
      setTrack(job, row, name);
    }
    try {
      await audio.play();
    } catch (error) {
      if (error.name !== "AbortError" && currentId === job.id) {
        report(uiText("Не удалось начать воспроизведение."), true);
      }
    }
    syncPlayback();
  }

  return {
    /** Add a native checkbox only to rows the existing delete command can accept. */
    makeCheckbox(job, name) {
      if (!canSelect(job)) return null;
      const input = document.createElement("input");
      input.className = "take-select";
      input.type = "checkbox";
      input.value = job.id;
      input.setAttribute("aria-label", uiText`Выбрать дубль: ${name}`);
      input.onchange = () => {
        if (input.checked) chosen.add(job.id);
        else chosen.delete(job.id);
        syncSelection();
      };
      return input;
    },
    /** Add a row transport button for a stored WAV and share the real player state. */
    makePlay(job, row, name) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "take-play player-play studio-icon studio-quiet-action";
      button.setAttribute("aria-label", uiText("Воспроизвести"));
      button.setAttribute("aria-describedby", `take-title-${job.id}`);
      attachStudioHint(button);
      const symbol = document.createElement("span");
      symbol.className = "player-play-mark";
      symbol.setAttribute("aria-hidden", "true");
      button.append(symbol);
      button.onclick = () => togglePlayback(job, row, name);
      return button;
    },
    /** Reconcile the current view, discarding hidden selection and orphan playback. */
    update(jobs, scope, recordings = new Set()) {
      const changedScope = view !== scope;
      if (changedScope) {
        view = scope;
        selecting = false;
        chosen.clear();
        report("");
      }
      byId = new Map(jobs.map(job => [job.id, job]));
      audition.update(byId, recordings, changedScope);
      if (changedScope || !byId.has(currentId) || (previous?.id && !byId.has(previous.id))) {
        previous = undefined;
        undo.hidden = true;
      }
      visibleIds = jobs.filter(canSelect).map(job => job.id);
      const available = new Set(visibleIds);
      for (const id of chosen) if (!available.has(id)) chosen.delete(id);
      if (currentId) {
        activeRow = [...list.children].find(row => row.dataset.key === currentId);
        if (activeRow) {
          activeRow.setAttribute("data-current-track", "");
          syncPlayback();
        } else {
          currentId = undefined;
          player.setSource(null);
          nowPlaying.hidden = true;
        }
      }
      syncSelection();
    },
    /** Freeze selection while a write is in flight. */
    setBusy(working) {
      if (working === busy) return;
      busy = working;
      find("jobs-profile-filter").disabled = working;
      syncSelection();
    },
    report,
  };
}
