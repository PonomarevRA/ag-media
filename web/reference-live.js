import {captureAudio} from "./capture-audio.js";
import {uiText} from "./i18n.js";

/** Preview short local recognition windows while the original recorder keeps every sample. */
export function startReferencePreview(stream, language, request, panel, status, text) {
  const controller = new AbortController();
  let pending = false;
  panel.hidden = false;
  text.textContent = "";
  status.textContent = uiText("Слушаем запись…");

  /** Offer one preview at a time so slower recognition cannot accumulate a queue. */
  async function preview(blob, _offset, duration) {
    if (pending || duration < 350 || controller.signal.aborted) return;
    pending = true;
    try {
      const draft = await request("reference-live", blob, {language, signal: controller.signal});
      if (controller.signal.aborted || !draft.text) return;
      text.textContent = `${text.textContent} ${draft.text}`.trim().slice(-1200);
      status.textContent = uiText("Черновик · продолжаем слушать");
    } catch {
      if (!controller.signal.aborted) status.textContent = uiText("Пропущен черновой фрагмент. Запись продолжается.");
    } finally {
      pending = false;
    }
  }

  captureAudio("device", null, preview, () => {}, {inputStream: stream, signal: controller.signal}).catch(() => {
    if (!controller.signal.aborted) status.textContent = uiText("Предпросмотр недоступен. Запись продолжается.");
  });
  return () => {
    controller.abort();
    status.textContent = uiText("Черновик записи готов к сверке.");
  };
}
