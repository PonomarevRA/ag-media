import {uiText} from "./i18n.js";

/** Copy the displayed, letterboxed overlay into a source-aspect PNG without controls or margins. */
export function overlayCrop(width, height, sourceWidth, sourceHeight) {
  const ratio = Math.min(width / sourceWidth, height / sourceHeight);
  const w = sourceWidth * ratio, h = sourceHeight * ratio;
  return [(width - w) / 2, (height - h) / 2, w, h];
}

/** Freeze one frame. The preview and saved PNG use exactly the same pixels, even during a page load. */
export function mountEditorSnapshot(find, video) {
  const open = find("editor-snapshot");
  const dialog = find("editor-snapshot-dialog");
  const save = find("editor-snapshot-save");
  const canvas = dialog.querySelector("canvas");
  const info = dialog.querySelector("p");
  const overlay = find("media-overlay");
  const mode = find("editor-overlay-mode");
  const bare = find("editor-snapshot-bare");
  let stamp, generation = 0, layer;

  /** Cancel pending image encoding and free full-size buffers on dismissal or a new source. */
  function release() {
    generation++;
    canvas.width = canvas.height = 0;
    layer = undefined;
  }

  /** Avoid exporting stale images while the native player is seeking. */
  function availability() {
    open.hidden = video.hidden || !video.videoWidth;
    open.disabled = video.seeking || video.readyState < 2;
    if (dialog.open && (video.seeking || open.hidden)) dialog.close();
  }

  /** Compose the same decoded source and the overlay captured on dialog open. */
  function preview() {
    const ctx = canvas.getContext("2d");
    const show = layer && !bare.checked;
    const label = show ? mode.selectedOptions[0].textContent : uiText("Оригинал");
    save.disabled = false;
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    if (show) {
      const crop = overlayCrop(layer.width, layer.height, canvas.width, canvas.height);
      ctx.drawImage(layer, ...crop, 0, 0, canvas.width, canvas.height);
    }
    info.textContent = label + " · " + canvas.width + " × " + canvas.height + " · " + stamp + " ms";
  }

  open.onclick = () => {
    if (open.disabled || !video.videoWidth) return;
    video.pause();
    stamp = Math.round(video.currentTime * 1000);
    const scale = Math.min(1, 4096 / Math.max(video.videoWidth, video.videoHeight));
    canvas.width = Math.max(1, Math.round(video.videoWidth * scale));
    canvas.height = Math.max(1, Math.round(video.videoHeight * scale));
    if (!overlay.hidden && overlay.width && overlay.height) {
      layer = document.createElement("canvas");
      layer.width = overlay.width;
      layer.height = overlay.height;
      layer.getContext("2d").drawImage(overlay, 0, 0);
    }
    bare.checked = !layer;
    bare.disabled = !layer;
    preview();
    dialog.showModal();
  };
  bare.onchange = preview;
  save.onclick = () => {
    const expected = ++generation;
    const name = "ag-media-" + stamp + "-" + (bare.checked ? "original" : mode.value) + ".png";
    save.disabled = bare.disabled = true;
    canvas.toBlob(blob => {
      if (generation !== expected || !dialog.open) return;
      save.disabled = false;
      bare.disabled = !layer;
      if (!blob) { info.textContent = uiText("Не удалось сохранить снимок"); return; }
      const link = document.createElement("a");
      link.href = URL.createObjectURL(blob);
      link.download = name;
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 30000);
    }, "image/png");
  };
  for (const event of ["loadeddata", "seeking", "seeked", "emptied", "error"]) video.addEventListener(event, availability);
  dialog.addEventListener("close", release);
  availability();
}
