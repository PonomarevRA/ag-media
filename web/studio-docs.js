import {uiText} from "./i18n.js";

/** Open the bundled offline wiki without unmounting the current workbench. */
export function mountStudioDocs(find) {
  const dialog = find("studio-docs");
  const back = find("studio-docs-back");
  const status = find("studio-docs-status");
  const frame = find("studio-docs-frame");
  const image = find("studio-docs-image");
  const link = find("wiki-link");
  const history = [];
  let returnFocus;
  let loadDeadline;
  const palette = {paper: "background", surface: "surface", ink: "ink", muted: "muted",
    line: "line", accent: "accent", selected: "surface-alt"};

  function syncTheme() {
    const page = frame.contentDocument?.documentElement;
    if (!page) return;
    const root = document.documentElement;
    const theme = getComputedStyle(root);
    page.style.colorScheme = root.dataset.colorMode;
    page.style.fontFamily = theme.fontFamily;
    page.style.fontSize = theme.fontSize;
    for (const [name, source] of Object.entries(palette)) {
      page.style.setProperty("--" + name, theme.getPropertyValue("--" + source));
    }
  }

  /** Load either a wiki article or its diagram, with recovery controls above both. */
  function showEntry() {
    const {url, imageLabel} = history.at(-1);
    back.disabled = history.length < 2;
    frame.hidden = image.hidden = true;
    status.hidden = false;
    status.textContent = uiText("Загрузка документации…");
    clearTimeout(loadDeadline);
    loadDeadline = setTimeout(showError, 6000);
    if (imageLabel === undefined) {
      if (frame.src === url.href && frame.contentDocument?.URL.split("#")[0] === url.href) onArticleLoad();
      else frame.src = url.href;
    } else {
      image.alt = imageLabel;
      image.src = url.href;
      if (image.complete && image.naturalWidth) showContent(image);
    }
  }

  function showError() {
    clearTimeout(loadDeadline);
    status.textContent = uiText("Не удалось открыть страницу документации.");
  }

  function showContent(content) {
    clearTimeout(loadDeadline);
    status.hidden = true;
    content.hidden = false;
  }

  /** Keep document and diagram navigation inside the viewer. */
  function onArticleClick(event) {
    const anchor = event.target.closest("a[href]");
    if (!anchor) return;
    const url = new URL(anchor.href);
    if (url.origin === location.origin && url.href.startsWith(frame.contentDocument.URL.split("#")[0] + "#")) return;
    event.preventDefault();
    if (url.origin !== location.origin) return;
    if (url.pathname === "/" && url.searchParams.has("ui")) {
      dialog.close();
    } else if (url.pathname.startsWith("/wiki/") && url.href !== history.at(-1).url.href) {
      const imageLabel = anchor.querySelector("img")?.alt;
      history.push({url, imageLabel});
      showEntry();
    }
  }

  /** Bind the newly loaded document and keep its display in sync with the studio. */
  function onArticleLoad() {
    const entry = history.at(-1);
    if (!dialog.open || !entry || entry.imageLabel !== undefined) return;
    const page = frame.contentDocument;
    if (page?.URL.split("#")[0] !== entry.url.href || !page.querySelector(".wiki-layout")) return;
    page.addEventListener("click", onArticleClick);
    page.addEventListener("keydown", closeOnEscape);
    syncTheme();
    showContent(frame);
  }

  function closeOnEscape(event) {
    if (event.key === "Escape" && dialog.open) {
      event.preventDefault();
      dialog.close();
    }
  }

  frame.addEventListener("load", onArticleLoad);
  image.addEventListener("load", () => {
    if (dialog.open && history.at(-1)?.imageLabel !== undefined) showContent(image);
  });
  image.addEventListener("error", () => {
    if (dialog.open && history.at(-1)?.imageLabel !== undefined) showError();
  });
  back.addEventListener("click", () => {
    if (history.length < 2) return;
    history.pop();
    showEntry();
    if (back.disabled) dialog.querySelector("[autofocus]").focus();
  });
  document.addEventListener("studio-design-change", syncTheme);
  dialog.addEventListener("close", () => {
    clearTimeout(loadDeadline);
    returnFocus?.focus();
  });
  link.addEventListener("click", event => {
    event.preventDefault();
    if (dialog.open) return;
    const drawer = find("mobile-navigation");
    returnFocus = drawer.open ? find("nav-open") : link;
    if (drawer.open) drawer.close();
    dialog.showModal();
    history.length = 0;
    history.push({url: new URL(link.href)});
    showEntry();
  });
}
