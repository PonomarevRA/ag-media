# Native distributions

The desktop hosts start their own loopback service on an owned socket. They never
attach to the development service on port 8766. macOS uses real AppKit menus,
window controls and an NSToolbar around WKWebView. Linux uses GTK3 native window
controls and WebKit2GTK 4.1. Windows has a separate WinForms/WebView2 host; see
[WINDOWS-DISTRIBUTION.md](WINDOWS-DISTRIBUTION.md).

## What is included

The macOS app includes a relocatable CPython interpreter, installed core packages,
application source, web assets and the wiki. It runs from an unrelated working
directory without a development checkout, virtual environment or another AG app.
The Linux `.deb` vendors the core Python packages and declares its required
system Python 3.12+, GTK3, Python GI, WebKit2GTK 4.1 and xdg-utils dependencies.
Linux packages target the build runner's architecture and Python ABI; the package
dependency constrains the system interpreter to that minor version.

No model weights, recordings, caches, FFmpeg binaries or private engine environments
are bundled. The current Homebrew FFmpeg build is not redistributed. Optional
Whisper, synthesis, OCR and other model providers require separately provisioned,
compatible runtimes and weights. The native application opens without downloads. In Settings → Mods and
models → Install models, choose a feature to install its model and supported
runtime from upstream. The installed files stay outside the application bundle.
On Apple Silicon with macOS 26 or later, installing Transcription or Qwen3-TTS
also provisions HDemucs for retaining the video's background in a dub.
To prepare the Whisper Base weights from a source checkout, run
`python -m voice_studio.app.first_run --models-only`. The same external model
directory is used by the source and desktop applications on the same platform.
Runtime readiness and the packaged `desktop-product.json` record this boundary.
An available file or command does not establish model quality or successful inference.
The browser control remains available for browser capabilities absent in a native web view.

## Screen recording on macOS

On macOS 15 or later, choose **View → Запись экрана…** or the record icon
in the native toolbar. In either this panel or **View → Запись звука…**, click
**Проверить разрешения** to inspect all three inputs without starting a recording.
The indicators show persistent permissions or **При выборе** for one-time access. **Выбор macOS** can use a selection
for one recording without requesting unrestricted display access.
Microphone-only capture needs just microphone access.
For **Текущий экран**, **Запросить** asks ScreenCaptureKit for available displays
without capturing frames or audio. A refusal, no displays and other errors have
distinct messages. If macOS declines without a new prompt, **Показать Studio в Finder**
selects the running copy for re-adding via **Настройки…**. Click **Обновить**
after returning to check the persistent grant.
Restart Studio if prompted by macOS. The recorder runs in the Studio process.
Ad-hoc signatures can invalidate persistent grants on rebuild. For repeatable
signing, set `AG_MEDIA_CODESIGN_IDENTITY` to the same installed signing identity
on each build. This does not grant recording permission. If the toggle is stale,
re-add the current application in System Settings or use the system picker.

Choose system audio, microphone and recognition language in the floating panel.
Neither capture mode requires the virtual mixer or a change to the Mac's audio devices.

- **Выбор macOS** (default) → **Выбрать и записать…** opens the macOS picker.
  Choose one window, application or display. Cancelling leaves the previous session intact.
  Window audio can include other windows of the same app.
- **Текущий экран** → **Записать** captures the display containing the recording
  panel. This shortcut uses screen recording permission.

**Без панели** defaults on and is saved between sessions. For whole-display
video it keeps the floating recorder and its captions out of both the movie
and live OCR. Other Studio windows stay in the picture. With direct display
access, ScreenCaptureKit excludes the recorder while it stays visible locally.
If macOS cannot exclude the window, Studio keeps the selected stream and hides
the recording panel before capture starts. The content underneath remains
visible in the movie and OCR. To finish, use the stop button in the main
Studio toolbar, **View → Остановить запись экрана** (⌥⌘. in Studio), or the
system sharing control. The panel returns when recording ends.
Turn the checkbox off before recording to include the recorder.
Single-window, application and audio-only captures retain their original scope.

When the panel remains visible, compact mode hides the title and transport during recording. The last three
utterances show speaker labels when available. The transparency slider and
red stop icon stay at the bottom. Select **Остановить** or the icon to finish.

Each session keeps `screen.mov` and `transcript.json` in the Studio workspace
under `screen-recordings/`. New folder names include local start time, the source,
and the full session ID. After recognition finishes, the first spoken phrase
is included in the name and may be visible in Finder. Older ID-only folders still open. The movie has one video track and an
independent audio track for each selected source. The transcript uses the
movie's clock and labels system and microphone speech separately. Its
`sources` list matches the order of the movie's audio tracks. Recognition
uses the selected local speech model. Speech appears in short windows as they finish.
If some windows fail, their local WAVs can be retried with **Дочитать звук**.

With **OCR экрана** enabled, Apple Vision reads the first frame and searches
for text in changed screen regions while recording. Unchanged regions keep
their previous readings. The panel lists new and changed text as **Экран**,
and saves these cues in the transcript on the same clock as the audio. Vision
loads in the background when you open the panel. Its first load can delay live
text even when video recording has already started. Very brief changes can
also be skipped if display updates arrive faster than OCR can handle them.

Choose **Анализировать вместе** to run Studio's visual scan on the movie and
merge its timed OCR and object readings with the saved transcript. Click a row
to seek the recording. **Открыть…** reopens a saved session and **Показать
файлы** reveals the two files. The panel stops each recording after two hours.

## Live audio transcription on macOS

Open **View → Запись звука…** or select **Только звук** in the capture panel.
Choose system audio, microphone or both. With system audio enabled, the same source
selector determines which audio to capture. With only the microphone enabled,
**Записать** skips the picker entirely. Audio-only sessions save an
`audio.mov` with the selected AAC tracks and a timed `transcript.json`.

The model menu selects the Studio default, Whisper Live Q5, Base, Small, Turbo or
GigaAM v4 (Russian only). Install and enable the desired model first. Larger
models may lag behind live audio. **Очистка** processes a temporary copy for
speech recognition and speaker labels in both screen and audio-only sessions.
**Сильно** reduces low rumble and residual steady noise, with gentle attenuation
between words. It does not change the Mac's live audio output or the original recording.
**Изоляция голоса** uses aligned system audio to suppress speaker leakage from the
microphone. Zipformer checks for music before invoking the MRX dialogue decoder.
Install the local Zipformer audio tagger and MRX separation model first. MRX uses
Metal when supported and retries on CPU if the GPU fails. Blocks without music
receive strong filtering. Missing models also trigger strong filtering and a warning.
Studio saves `clean.m4a` with one track per source. With **Выкл.**, recognition
and playback use the original while the separate copy gets mild noise reduction.
Otherwise Studio plays the cleaned tracks with the original picture by default.
The headphones icon switches audio at the current position.
The folder button shows total space used by recordings and opens Finder.
Only delete completed sessions you no longer need.
The filter icon **Только речь** hides screen rows, recognized background labels
and likely echoes across system and microphone. It leaves the transcript file
intact. The arrows switch between compact and full views before recording. The compact view highlights the latest line above
a transparency slider and keeps two preceding lines for context. Source,
language, model, transparency and filter settings persist.

Install **Разделение говорящих** in the
Studio models screen to label recurring voices on each source. The panel
shows anonymous numbers such as **Голос 1** and **Голос 2**. Short or uncertain
turns can remain unlabeled. Detected overlapping voices receive a separate
marker. The current service keeps voice references in memory, so retries after
a service restart can introduce fresh numbers. Existing saved labels stay on
their original cues.

## Виртуальный микшер на macOS

Откройте **View → Виртуальный микшер…** или **Микшер…** в окне записи.
При первом запуске установите `AGMediaVirtualAudio.pkg` с правами администратора
и перезагрузите Mac. В сборке с вложенным пакетом его открывает кнопка
**Установить драйвер…**. Локальный установщик не подписан Developer ID.

Выберите физический микрофон и физические наушники или динамики. Нажмите
**Запустить** и разрешите доступ к микрофону. Studio переключит системные
устройства на **AG Media — Наушники** и **AG Media — Микрофон**. Если приложение
использует собственные настройки звука, выберите эти устройства и в нём.

- Входящий звук проходит от приложений через микшер в выбранные наушники.
- Исходящий звук проходит с выбранного микрофона через микшер в приложения.

Для каждого направления доступны четыре уровня шумоподавления и **Изоляция голоса**.
Изоляция включается отдельно для наушников и виртуального микрофона. Два потока
работают параллельно, каждый собирает по секунде монофонического звука 16 кГц.
Первый запуск модели требует дополнительного времени. Пока буфер пуст или нет
связи с локальной службой, на выходе тишина. Для разговоров с минимальной
задержкой выберите обычное шумоподавление. По умолчанию оно
выключено. Прежняя включённая настройка переходит в «Мягко». «Средне» усиливает
подавление, «Сильно» повторяет прежнюю обработку. Микшер работает при закрытом окне
панели. **Остановить** или штатный выход из Studio возвращает прежние системные
устройства. Если Studio завершилась аварийно, откройте панель снова или
выберите физические устройства в настройках звука macOS.

Для сборки драйвера нужны Xcode, CMake и закреплённая версия
[libASPL](https://github.com/gavv/libASPL). Команды выполняются из корня проекта.

```sh
git clone https://github.com/gavv/libASPL.git /tmp/ag-media-libaspl
git -C /tmp/ag-media-libaspl checkout 633e0f70203edd87d320fc5a3cae901e1363aac5
python3 packaging/build_audio_driver.py --aspl /tmp/ag-media-libaspl \
  --work /tmp/ag-media-hal-build --output /tmp/AGMediaVirtualAudio.pkg
```

Для размещения пакета в приложении передайте его сборщику macOS
`build_native.py --audio-driver /tmp/AGMediaVirtualAudio.pkg`.

## Install from a package

- **macOS.** Download the DMG for your processor and its adjacent `.sha256` file.
  Run `shasum -a 256 -c NAME.dmg.sha256` in the download directory using the
  actual filename. Open the DMG, drag the app to Applications and open it from
  Finder. Current local builds are ad-hoc signed. Use the release's signing and
  notarization metadata to decide whether your system policy permits the build.
- **Linux.** On a supported Debian system, check the `.deb` with
  `sha256sum -c NAME.deb.sha256`. Install with `sudo apt install ./NAME.deb`
  using the actual filename. Launch AG Media Studio from the app menu or run
  `ag-media-studio` from a terminal in the desktop session.
- **Windows.** Verify the x64 ZIP, install the WebView2 runtime and follow the
  [PowerShell install steps](WINDOWS-DISTRIBUTION.md#install-and-run).

In the opened app, **Help → Studio Documentation** gives the workflow and model
requirements. To test media analysis, use a short local clip and provision the
engine it requires.

## External state and launch

macOS stores the default workspace in `~/Library/Application Support/Voice Studio/studio`.
Linux uses `$XDG_DATA_HOME/voice-studio/studio` or `~/.local/share/voice-studio/studio`.
On these platforms, set `VOICE_STUDIO_DATA` or pass `--data` to select another
workspace. Windows defaults to `%LOCALAPPDATA%\AG Media Studio\workspace`.
`VOICE_MODELS_DIR`, `VOICE_DEPENDENCIES_DIR` and `VOICE_TEMP_DIR` configure the
separate engine and scratch directories.

For an isolated macOS launch:

```sh
'/path with spaces/ag-media-studio.app/Contents/MacOS/AgMediaStudio' \
  --data /absolute/temporary/native-data --port 0
```

The host reserves its own service port, writes private
`<workspace>/desktop-instance.json`. macOS and Linux also persist presentation
in `desktop-window.json`. Native hosts request an ephemeral port by default.
On macOS and Linux `VOICE_DESKTOP_STATUS_FILE` can record readiness for a QA runner.
Closing the native window now hides it, retaining its WebView document, UI MCP
Bridge session and the owned background service. On macOS restore it from the Dock
or **View → Show Studio** (⌘0); **Window → Close Window** (⌘W) hides it. On Windows
use the tray icon's **Show Studio** action or double-click the icon. On Linux launch
the same workspace again: GtkApplication activation presents the existing window
without starting another backend (a desktop D-Bus session is required).

Choose **Quit** in the native menu/tray to exit fully; macOS also supports ⌘Q.
Explicit Quit and OS termination still drain off the
UI thread with a bounded deadline and signal only their recorded owned process
identities, including workers with separate process groups. Unrelated servers are
never stopped. Abrupt OS/process crashes can bypass orderly cleanup.

On macOS14+ WKWebView uses the public `inactiveSchedulingPolicy = .none` so hiding
does not suspend agent requests. The retained document is not reloaded on restore.
While closed to the background, a balanced user-initiated ProcessInfo activity
also prevents App Nap of the host; it explicitly allows idle system/display
sleep and ends on restore or completed Quit. No timer or fake media is involved.
On macOS13 the window remains attached to its WebView; extended hidden-page
responsiveness still needs qualification on that OS. Windows does not call
WebView2 `TrySuspend`; Linux keeps its GTK application held while hidden. No
synthetic media, private WebKit API or periodic keep-awake loop is used.

## MCP

Start the native GUI before using HTTP-backed tools. On macOS or Linux, run its
executable with `--print-config --data /absolute/workspace`. On Windows, run the
[bundled Python command](WINDOWS-DISTRIBUTION.md#mcp). The helper validates the
workspace's live PID, exact loopback origin and instance nonce before printing
the stdio configuration. The client uses explicit workspace, graph and output
paths. Reconnect after the app restarts if the port has changed.

## Native Help and update checks

Use **Help → Studio Documentation** to open the bundled Wiki in the system
browser. The active Studio document remains open. On GTK, Help is inside the
native Studio menu.

**Help → Check for Updates** compares the installed version with the latest
public stable GitHub release. The official build uses `PonomarevRA/ag-media`.
Other editions can set `releaseRepository` in `packaging/desktop-product.json`
before building. The operator can override it with `VOICE_RELEASE_REPOSITORY` when
launching the application. With no repository configured the dialog reports the
installed version. A private GitHub repository requires a public release
channel for this check to see its metadata.

The check runs when selected in Help. A newer version is marked available when
its platform package and corresponding `.sha256` asset are listed. The dialog
can open the configured GitHub Releases page. Download and install a package
manually after verifying its checksum. The check itself only reads release metadata.

## Build

Use an empty output directory. Builds never replace an installed application.

```sh
# macOS: the base interpreter must be a relocatable standalone CPython build.
.venv/bin/python packaging/build_native.py \
  --python .venv/bin/python \
  --site-packages .venv/lib/python3.12/site-packages \
  --output /absolute/output/macos --work /absolute/temporary/build

# Debian 13/trixie Linux with Python 3.12+ and pip/dpkg-deb installed.
python3 packaging/build_linux.py --output /absolute/output/linux
```

macOS produces `.app`, a drag-install `.dmg`, SHA-256 and release metadata. It is
ad-hoc signed and **not notarized**. Linux produces an unsigned architecture-specific
`.deb` plus checksum/release metadata. The manifest's signing, bundled packages,
external dependencies and validation claims must describe the actual artifact.
The CI workflow builds platform packages; a successful build does not qualify a
GUI runtime on another operating system.

## Validation boundary

The focused tests exercise process-level workspace exclusion, occupied-port
fallback, live instance identity, rejected nonce tampering, external MCP paths and
metadata expiry. Native qualification separately checks actual OS controls,
keyboard navigation, window/sidebar restoration, bundled Python worker execution
and cleanup of an owned worker in a separate session. A synthetic test tone is
not a successful recognition or synthesis test. Keep platform runtime results
and unperformed checks explicit in release reports.
