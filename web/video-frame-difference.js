import {uiLocale, uiText} from "./i18n.js";

// Suppress small codec and rounding changes. This is a pixel comparison, not motion tracking.
const CHANNEL_DELTA = 24;

/** Mark a freshly cleared RGBA buffer. Neither source pixel array is modified. */
export function markFrameDifferences(before, after, mask, width) {
  let changed = 0;
  for (let i = 0; i < before.length; i += 4) {
    const delta = Math.max(Math.abs(before[i] - after[i]), Math.abs(before[i + 1] - after[i + 1]),
      Math.abs(before[i + 2] - after[i + 2]));
    if (delta < CHANNEL_DELTA) continue;
    mask[i + 3] = 88;
    changed++;
  }
  const stride = width * 4;
  // Trace the inside of each changed region so a small difference survives thumbnail scaling.
  for (let alpha = 3; alpha < mask.length; alpha += 4) {
    if (!mask[alpha]) continue;
    const column = alpha % stride;
    const edge = (column > 3 && !mask[alpha - 4]) || (column + 4 < stride && !mask[alpha + 4]) ||
      (alpha >= stride && !mask[alpha - stride]) || (alpha + stride < mask.length && !mask[alpha + stride]);
    mask[alpha - 3] = 255;
    mask[alpha - 2] = edge ? 222 : 65;
    mask[alpha - 1] = edge ? 65 : 78;
    if (edge) mask[alpha] = 255;
  }
  return changed;
}

/** Read pixels only when the user replaces a still. Keep a single mask for both views. */
export function mountFrameDifference(find) {
  const mask = find("media-reference-mask");
  const toggle = find("media-reference-highlight");
  const largeToggle = find("media-reference-view-highlight");
  const status = find("media-reference-difference");
  const percent = new Intl.NumberFormat(uiLocale, {style: "percent", maximumFractionDigits: 1});

  /** Clear old pixels even if the next pair cannot be read. */
  function clear() {
    mask.hidden = true;
    mask.width = mask.height = 1;
    toggle.disabled = largeToggle.disabled = true;
    status.textContent = "";
    status.hidden = true;
  }

  /** Keep the source pair usable for different resolutions or a restricted canvas. */
  function compare(before, after) {
    clear();
    status.hidden = false;
    const {width, height} = before;
    if (width !== after.width || height !== after.height) {
      status.textContent = uiText("Размеры кадров различаются. Подсветка недоступна.");
      return;
    }
    let count;
    try {
      const left = before.getContext("2d").getImageData(0, 0, width, height);
      const right = after.getContext("2d").getImageData(0, 0, width, height);
      mask.width = width;
      mask.height = height;
      const context = mask.getContext("2d");
      const pixels = context.createImageData(width, height);
      count = markFrameDifferences(left.data, right.data, pixels.data, width);
      context.putImageData(pixels, 0, 0);
    } catch {
      status.textContent = uiText("Не удалось прочитать пиксели для сравнения.");
      return;
    }
    if (!count) {
      status.textContent = uiText("Заметных различий нет");
      return;
    }
    const ratio = count / (width * height);
    const value = ratio < .001 ? "< " + percent.format(.001) : percent.format(ratio);
    status.textContent = uiText`Изменилось пикселей · ${value}`;
    toggle.disabled = largeToggle.disabled = false;
    mask.hidden = !toggle.checked;
  }

  /** The full-size copy is redrawn from the untouched second frame on each toggle. */
  function paintLarge(context, source) {
    context.drawImage(source, 0, 0);
    if (!mask.hidden) context.drawImage(mask, 0, 0);
  }
  /** The dialog has its own controls because the main disclosure is inert while it is open. */
  function openViewer() {
    largeToggle.checked = toggle.checked;
    find("media-reference-view-difference").textContent = status.textContent;
  }
  toggle.addEventListener("change", () => { mask.hidden = toggle.disabled || !toggle.checked; });
  largeToggle.addEventListener("change", () => {
    toggle.checked = largeToggle.checked;
    mask.hidden = toggle.disabled || !toggle.checked;
    const image = find("media-reference-view").querySelector("figure:last-child canvas");
    if (image) paintLarge(image.getContext("2d"), find("media-reference-after-frame"));
  });
  return {clear, compare, paintLarge, openViewer};
}
