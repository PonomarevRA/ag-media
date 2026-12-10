import {uiText} from "./i18n.js";

const labels = {
  "graphic-ui": "Компоненты интерфейса",
  repeated_tile: "Плитка",
  tile_label: "Буква или число",
  pictogram: "Значок",
  avatar: "Аватар",
  avatar_caption: "Подпись аватара",
};

/** Describe the visible component, without guessing a character identity from the picture. */
export function uiComponentLabel(row) {
  const title = uiText(labels[row.panelType ?? row.role] ?? row.panelType ?? row.label ?? "");
  if (row.text) return [title, row.text].filter(Boolean).join(" · ");
  if (row.role === "pictogram" && Number.isInteger(row.shapeGroup)) {
    return uiText`Значок ${row.shapeGroup}`;
  }
  return title;
}
