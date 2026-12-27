"""Serve the Studio shell, bundled wiki and ephemeral preview files."""

from urllib.parse import parse_qs

from voice_studio.app.scroll_previews import MARKDOWN_PATH, PREVIEW_PATH, ScrollPreviews
from voice_studio.app.static_assets import STATIC
from voice_studio.app.wiki_assets import wiki_asset
from voice_studio.synthesis.engines import ROOT


def serve_asset(handler, url, load_wiki=wiki_asset):
    """
    Serve a recognized GET url from a validated handler, returning False on a miss.

    Restrict the relaxed wiki policy to the HTML response supplied by load_wiki.
    """
    if url.path in {"/wiki", "/wiki/"}:
        locale = parse_qs(url.query).get("ui", ["ru"])[0]
        handler.send_response(302)
        handler.send_header("Location", "/wiki/Home.html" if locale == "en" else "/wiki/Home-ru.html")
        handler.send_header("Content-Length", "0")
        handler.end_headers()
    elif url.path.startswith("/wiki/"):
        locale = parse_qs(url.query).get("ui", ["ru"])[0]
        asset = load_wiki(url.path, locale)
        if asset:
            handler._wiki_document = asset[1].startswith("text/html")
            try:
                handler.file(*asset)
            finally:
                handler._wiki_document = False
        else:
            handler.reply(404, {"error": "Страница документации не найдена."})
    elif url.path in STATIC:
        name, mime = STATIC[url.path]
        handler.file(ROOT / "web" / name, mime)
    elif url.path == "/api/shot-background" or url.path.startswith("/api/shot-background-image/"):
        from voice_studio.app.shot_backgrounds import serve_background
        serve_background(handler, url)
    elif markdown := MARKDOWN_PATH.fullmatch(url.path):
        path = handler.server.scroll_previews.path(markdown[1], int(markdown[2]), markdown=True)
        if path is None:
            handler.reply(404, {"error": "Файл Markdown недоступен."})
        else:
            handler.file(path, "text/markdown; charset=utf-8", attachment="scroll-analysis.md")
    elif preview := PREVIEW_PATH.fullmatch(url.path):
        image = handler.server.scroll_previews.read(preview[1], int(preview[2]))
        if image is None:
            handler.reply(404, {"error": "Временная склейка недоступна."})
        else:
            handler.send_response(200)
            handler.send_header("Content-Type", "image/png")
            handler.send_header("Content-Length", str(len(image)))
            handler.end_headers()
            handler.wfile.write(image)
    else:
        return False
    return True
