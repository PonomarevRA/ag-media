import {uiLocale, uiText} from "./i18n.js";

// Presets only fill the ordinary form. The server still verifies the origin, size and digest.
export const HUB_EXAMPLES = [
  {
    title: "Whisper Tiny Q5_1", bytes: 32152673, id: "whisper.tiny-q5-1", capability: "speech.asr",
    repo: "ggerganov/whisper.cpp", filename: "ggml-tiny-q5_1.bin",
    revision: "5359861c739e955e79d9a303bcbc70fb988958b1",
    sha256: "818710568da3ca15689e31a743197b520007872ff9576237bda97bd1b469c3d7",
  },
  {
    title: "YuNet 2023mar", bytes: 232589, id: "opencv.yunet-2023mar", capability: "vision.faces",
    repo: "opencv/face_detection_yunet", filename: "face_detection_yunet_2023mar.onnx",
    revision: "3cc26e7f1014a5ee5d74a42acee58bafc9d0a310",
    sha256: "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
  },
];

/** Read public file URLs as fields only. Never forward query parameters or credentials. */
export function hubFile(value) {
  const match = /^https:\/\/huggingface\.co\/([\w.-]+\/[\w.-]+)\/(?:blob|resolve)\/([\w.-]+)\/([\w./-]+)(?:\?download=true)?$/.exec(value.trim());
  if (!match || [...match[1].split("/"), match[2], ...match[3].split("/")].some(v => !/^[a-z0-9_]/i.test(v))) return null;
  return {repo: match[1], revision: match[2], filename: match[3]};
}

/** Offer explicit examples and URL paste while keeping the local path out of Hub requests. */
export function mountHubExamples(form, panel) {
  const fields = form.elements;
  const settings = form.querySelector("#import-fields");
  const summary = document.getElementById("hub-summary");
  const submit = form.querySelector("button[type=submit]");
  const status = document.getElementById("catalog-import-status");
  form.addEventListener("invalid", () => { settings.open = true; }, true);
  form.addEventListener("input", () => {
    summary.hidden = true;
    status.replaceChildren();
    submit.textContent = uiText("Импортировать");
    for (const item of panel.children) item.setAttribute("aria-pressed", "false");
  });
  for (const sample of HUB_EXAMPLES) {
    const {title, bytes, ...values} = sample;
    const button = document.createElement("button");
    button.type = "button";
    button.setAttribute("aria-pressed", "false");
    const kind = values.capability === "speech.asr" ? uiText("Речь") : uiText("Лица");
    const size = (bytes / 1048576).toLocaleString(uiLocale, {maximumFractionDigits: 2});
    button.textContent = kind + " · " + title + " · " + size + " " + uiText("МиБ");
    button.onclick = () => {
      fields.source.value = "hf";
      fields.source.dispatchEvent(new Event("change"));
      for (const [key, value] of Object.entries(values)) fields[key].value = value;
      settings.open = false;
      status.replaceChildren();
      for (const item of panel.children) item.setAttribute("aria-pressed", String(item === button));
      summary.hidden = false;
      summary.textContent = values.repo + " / " + values.filename;
      submit.textContent = uiText("Скачать и проверить");
      submit.focus();
    };
    panel.append(button);
  }
  fields.repo.addEventListener("paste", event => {
    const file = hubFile(event.clipboardData?.getData("text/plain") || "");
    if (!file) return;
    event.preventDefault();
    for (const [name, value] of Object.entries(file)) fields[name].value = value;
    fields.sha256.value = "";
    fields.repo.dispatchEvent(new Event("input", {bubbles: true}));
    fields.sha256.focus();
  });
}

/** Only compare current-language recognizers with an enabled adapter and available files. */
export function trialModels(providers, language) {
  return providers.filter(row => (row.capability === "speech.asr" ||
    (row.capability === "speech.asr.ru" && language === "ru")) &&
    row.enabled && row.compatible !== false && row.installed !== false &&
    (!row.languages?.length || row.languages.includes(language)));
}

/** Render actual measurements in request order, including failed runs without a fake score. */
function showResults(report, output, names) {
  for (const row of report.results) {
    const line = document.createElement("div");
    const name = document.createElement("strong");
    name.textContent = names.get(row.id) || row.id;
    line.append(name);
    if (row.status === "ok") {
      const wer = row.loss.toLocaleString(uiLocale, {style: "percent", maximumFractionDigits: 1});
      const score = document.createElement("small");
      score.textContent = uiText("Ошибки слов · {0} · {1} мс", wer, Math.round(row.medianMs));
      line.append(score);
      const words = document.createElement("span");
      words.textContent = row.transcript || uiText("Речь не распознана");
      line.append(words);
    } else line.append(" · ", uiText("Ошибка"), " · ", row.error);
    output.append(line);
  }
}

/** Capture the exact pair at submission and discard obsolete results after a scope change. */
export function mountRecognizerTrials(find, request, context) {
  const form = find("recognizer-form");
  const status = find("recognizer-status");
  const output = find("recognizer-results");
  const {first, second, recording, reference} = form.elements;
  const submit = form.querySelector("button");
  let models = [];
  let clips = [];
  let scope = "";
  let busy = false;
  let sequence = 0;

  /** Keep an edited transcript until its source changes. */
  function chooseClip() {
    reference.value = clips.find(clip => clip.id === recording.value)?.text || "";
  }

  /** Reuse the existing state snapshot. No polling or audio requests during selection. */
  function refresh(providers) {
    const {language, recordings} = context();
    models = trialModels(providers, language);
    clips = recordings.filter(clip => clip.seconds > 0 && clip.seconds <= 30);
    const previous = scope === language ? recording.value : "";
    scope = language;
    models = models.map(row => {
      const preset = HUB_EXAMPLES.find(p => p.filename === row.name && row.id === p.id && row.capability === p.capability);
      return preset ? {...row, name: preset.title} : row;
    });
    const names = models.map(row => row.name);
    for (const select of [first, second]) {
      const prior = select.value;
      select.replaceChildren(...models.map(row => {
        const unique = names.indexOf(row.name) === names.lastIndexOf(row.name);
        const option = new Option(unique ? row.name : row.name + " · " + row.id, row.id);
        option.title = row.id;
        return option;
      }));
      if (models.some(row => row.id === prior)) select.value = prior;
      else if (select === second && models.length > 1) select.selectedIndex = 1;
    }
    recording.replaceChildren(...clips.map((clip, i) =>
      new Option((i + 1) + " · " + clip.text.slice(0, 70), clip.id)));
    if (previous && clips.some(clip => clip.id === previous)) recording.value = previous;
    else chooseClip();
    invalidate();
  }

  /** Explain the next step when the selected scope cannot produce a fair pair. */
  function validate() {
    let message = "";
    if (!clips.length) message = uiText("Добавьте запись до 30 секунд на текущем языке.");
    else if (models.length < 2) message = uiText("Включите две модели распознавания в списке модов.");
    else if (first.value === second.value) message = uiText("Выберите разные модели.");
    else if (!reference.value.trim() || reference.value.length > 500) message = uiText("Проверьте текст записи · до 500 символов.");
    submit.disabled = busy || Boolean(message);
    return message;
  }

  /** Clear measurements whenever the input or catalog changes. */
  function invalidate() {
    ++sequence;
    output.replaceChildren();
    status.textContent = validate();
  }
  recording.onchange = () => { chooseClip(); invalidate(); };
  first.onchange = second.onchange = reference.oninput = invalidate;
  form.onsubmit = async event => {
    event.preventDefault();
    if (busy || validate() || scope !== context().language) return;
    const current = ++sequence;
    const candidates = [first, second].map(select => {
      const {id, capability} = models.find(model => model.id === select.value);
      return {id, capability};
    });
    const names = new Map(models.map(model => [model.id, model.name]));
    busy = true;
    submit.disabled = true;
    status.textContent = uiText("Сравниваем на одной записи…");
    output.replaceChildren();
    try {
      const result = await request("compare-recognizers", {candidates, recording: recording.value, reference: reference.value.trim()});
      if (current !== sequence || scope !== context().language) return;
      showResults(result, output, names);
      status.textContent = uiText("Меньше ошибок слов — точнее на этой записи. Время указано за один запуск.");
    } catch (error) {
      if (current === sequence) status.textContent = error.message;
    } finally {
      busy = false;
      validate();
    }
  };
  return {refresh};
}

/** Poll only while this import is pending. Late responses cannot overwrite the completion notice. */
export function watchImport(find, request, id) {
  const progress = find("catalog-import-progress");
  const notice = find("catalog-import-status");
  let watching = true;
  let timer;
  progress.hidden = false;
  progress.removeAttribute("value");
  async function update() {
    try {
      const item = await request("model-import-progress");
      if (!watching) return;
      if (item.active && item.id === id && item.received > 0) {
        const mib = bytes => (bytes / 1048576).toLocaleString(uiLocale, {maximumFractionDigits: 2});
        let label = mib(item.received);
        if (item.total > 0) {
          progress.max = item.total;
          progress.value = item.received;
          label += " / " + mib(item.total);
        }
        notice.textContent = uiText("Импортируем модель…") + " " + label + " " + uiText("МиБ");
      }
    } catch {
      // The import request owns the final status even if the progress endpoint is unavailable.
      if (watching) progress.removeAttribute("value");
    }
    if (watching) timer = setTimeout(update, 650);
  }
  timer = setTimeout(update, 350);
  return () => {
    watching = false;
    clearTimeout(timer);
    progress.hidden = true;
  };
}
