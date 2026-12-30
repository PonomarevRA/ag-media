# Карта модулей и исходников

[English](Modules.md) · [Все разделы](Home-ru.md) · [AG Media Studio](../../README.ru.md) · [Скачать](https://github.com/PonomarevRA/ag-media/releases/latest)

Ниже названа ответственность пакета и перечислены все его исполняемые Python-модули и браузерные JS-модули. Python-описания взяты из module docstring; браузерные обязанности явно описаны и проверены по исходникам. Это карта назначения, а не доказательство полного runtime-контракта. `__init__.py` и сгенерированные зависимости не включены.

Для поиска реализации начинай с функционального пакета и проверяй указанные файлы через Code Atlas и исходник. Машиночитаемые пути и SHA-256 доступны в `docs/wiki/module-index.json` и по `/wiki/module-index.json`. Изменение исходников требует пересборки wiki; `--check` обнаруживает устаревший индекс.

## Приложение и HTTP

Входные маршруты, сохранение материала, история и локальная выдача файлов. Не содержит модели распознавания.

| Источник | Назначение модуля |
| --- | --- |
| `voice_studio/app/capture_archive.py` | Rebuild the listening copy on the original screen or audio recording clock. |
| `voice_studio/app/capture_isolation.py` | Sample-aligned voice isolation shared by capture, archive and mixer. |
| `voice_studio/app/container_settings.py` | One durable AG Container opt-out per Studio workspace, shared by all its tabs. |
| `voice_studio/app/desktop_config.py` | Explicit native-instance discovery and MCP launch configuration, with no development-port fallback. |
| `voice_studio/app/desktop_linux.py` | Native GTK3/WebKit2 desktop host; packaged Linux uses explicit distro GUI dependencies. |
| `voice_studio/app/desktop_runtime.py` | Owned loopback service for the native desktop hosts; never attaches to another instance. |
| `voice_studio/app/desktop_updates.py` | Read stable native release metadata on demand and report matching packages. |
| `voice_studio/app/dialogue_audit_service.py` | Validate and serialize source-bound dialogue audits for UI and local agents. |
| `voice_studio/app/dub_comparison.py` | Resolve the current local blind dubbing comparison without exposing its key. |
| `voice_studio/app/first_run.py` | Prepare local transcription from a checkout, then open the Studio. |
| `voice_studio/app/http_analysis.py` | Translate validated media requests into analysis options and bounded uploads. |
| `voice_studio/app/http_assets.py` | Serve the Studio shell, bundled wiki and ephemeral preview files. |
| `voice_studio/app/http_dubbing.py` | Expose comparison audio, translation and dubbing within a validated Studio request. |
| `voice_studio/app/http_models.py` | Handle model and mod management after same-origin admission. |
| `voice_studio/app/http_recordings.py` | Handle studio recordings, recognition trials and audio processing. |
| `voice_studio/app/http_transport.py` | HTTP transport for the studio's loopback server. |
| `voice_studio/app/image_analysis.py` | Adapt a bounded browser image upload to the same local vision worker used by screenshot MCP. |
| `voice_studio/app/interface_language.py` | Workspace-scoped interface preferences shared by desktop and browser loopback ports. |
| `voice_studio/app/listening.py` | Read local WAV metrics and save listening decisions without copying speech or scripts. |
| `voice_studio/app/live_capture.py` | Bounded local analysis for explicitly selected browser tab fragments. |
| `voice_studio/app/media_pipeline.py` | Reuse the graph's bounded source pipeline for long uploads instead of truncating audio. |
| `voice_studio/app/screen_capture.py` | Recognize native screen-capture audio and join saved observations on the playback clock. |
| `voice_studio/app/scroll_previews.py` | Keep the latest successful set of scroll mosaics in the Studio's private cache. |
| `voice_studio/app/server.py` | Serve the single-user ag-media-studio on loopback. |
| `voice_studio/app/shot_backgrounds.py` | Read source-bound background stills published for selected video intervals. |
| `voice_studio/app/static_assets.py` | Shared UI asset catalogue and response policy, with no model or database imports. |
| `voice_studio/app/studio.py` | Persist voice samples, queue model runs, and assemble approved audio. |
| `voice_studio/app/studio_database.py` | Prepare the local voice workspace schema and recover interrupted jobs at startup. |
| `voice_studio/app/studio_storage.py` | Inspect this Studio workspace and expire its explicitly registered disposable caches. |
| `voice_studio/app/transcript_editor.py` | Store timed transcript material and revision-checked edits in the local studio. |
| `voice_studio/app/ui_bridge.py` | Bounded, in-memory rendezvous between local MCP and an explicitly connected page. |
| `voice_studio/app/ui_bridge_gateway.py` | Serve the updated UI/bridge while relaying domain requests to an untouched local Studio. |
| `voice_studio/app/voice_library.py` | Archive loose voice material without breaking saved profiles or comparisons. |
| `voice_studio/app/wiki_assets.py` | Resolve only versioned, generated documentation assets, never workspace data. |

## Оркестрация и ресурсы

Общие стадии, бюджеты потоков, блокировки и время жизни кэша. Эти правила переиспользуют обработчики.

| Источник | Назначение модуля |
| --- | --- |
| `voice_studio/core/accelerators.py` | Identify optional torch backends inside model workers, never at server import. |
| `voice_studio/core/analysis_cancel.py` | Propagate a Studio upload cancellation to its stage waits and child processes. |
| `voice_studio/core/analysis_runs.py` | Collect bounded pipeline progress for the local Studio and graph MCP. |
| `voice_studio/core/analysis_stages.py` | Report real analysis boundaries to optionally subscribed media clients. |
| `voice_studio/core/container_sdk.py` | Find optional AG Container capabilities without importing a planner or starting a service. |
| `voice_studio/core/full_weight_launch.py` | Admission for indivisible MLX checkpoints, including their speech codecs. |
| `voice_studio/core/host_limits.py` | Detect process-visible resources without importing model libraries. |
| `voice_studio/core/inference_memory.py` | Working-set estimates for native workers without a tensor layout or measured profile. |
| `voice_studio/core/mcp_lanes.py` | Bound blocking MCP operations without blocking the server event loop or other media lanes. |
| `voice_studio/core/media_event_bus.py` | Bounded job-local scheduling for graph publication and object enrichment. |
| `voice_studio/core/media_limits.py` | Shared source limits; individual native inference windows remain bounded separately. |
| `voice_studio/core/media_resources.py` | Plan CPU and memory for concurrent local media inference. |
| `voice_studio/core/media_source.py` | Local media formats, playback-clock metadata and bounded FFmpeg input windows. |
| `voice_studio/core/memory_budget.py` | Local cooperative admission in MiB, shared by Studio and the container SDK. |
| `voice_studio/core/model_artifacts.py` | Pinned file identities shared by installation, calibration and model execution. |
| `voice_studio/core/optional_runtime.py` | Find optional inference wheels installed outside the application bundle. |
| `voice_studio/core/pp_memory.py` | Cooperative memory accounting for one PP-OCR worker in the isolated pilot. |
| `voice_studio/core/process_usage.py` | Collect process timings without requiring Unix-only resource counters. |
| `voice_studio/core/service_endpoints.py` | Own and validate the private POSIX directory shared by a Studio and its workers. |
| `voice_studio/core/storage_cache.py` | Coordinate regenerable storage with its readers across Studio and MCP processes. |
| `voice_studio/core/storage_winlock.py` | Windows shared and exclusive leases on byte zero of the storage lock file. |
| `voice_studio/core/synthesis_launch.py` | Compare loading strategies for one supported checkpoint, without loading ML libraries. |
| `voice_studio/core/synthesis_memory.py` | Track local weight ceilings and share worker charges across Studio and SDK processes. |
| `voice_studio/core/tool_names.py` | The finite page-operation allowlist; no legacy aliases or runtime imports. |
| `voice_studio/core/voice_registry_lock.py` | Serialize writers to one source's private voice registry without locking UI parsing. |
| `voice_studio/core/weight_plan.py` | Calibrate a reusable transformer prefix and one live block from local tensor sizes. |
| `voice_studio/core/worker_process.py` | Build child commands for modules owned by the installed Studio package. |
| `voice_studio/core/worker_rss.py` | Read one owned subprocess's current working set. Never treat a failed sample as free RAM. |
| `voice_studio/core/workspace_lock.py` | Cross-platform, process-lifetime ownership for one writable Studio workspace. |

## Речь и спикеры

Распознавание, языки ролика, голосовые группы, короткие ответы, сопоставление и редакторские исправления.

| Источник | Назначение модуля |
| --- | --- |
| `voice_studio/speech/asr_context_graph.py` | Suggest Russian ASR corrections using typed local evidence links. |
| `voice_studio/speech/asr_recovery.py` | Retry structurally unreliable clip transcripts on their original PCM clock. |
| `voice_studio/speech/dialogue_audit.py` | Find reviewable dialogue defects without editing ASR or inferring identities. |
| `voice_studio/speech/dialogue_audit_runner.py` | Run a local, cancellable dialogue audit with content-keyed atomic outputs. |
| `voice_studio/speech/diarization_resident.py` | One reusable Pyannote + ERes2Net pipeline behind the bounded speaker transport. |
| `voice_studio/speech/embedding_protocol.py` | Bounded wire values shared by the native embedding parent and child. |
| `voice_studio/speech/embedding_worker.py` | Own one lazy native speaker process, bounded serial admission and its deadline. |
| `voice_studio/speech/embedding_worker_server.py` | Native-only JSONL service; model resources are resolved exclusively by its parent. |
| `voice_studio/speech/encoder_probe.py` | Opt-in Core ML measurement for the Small encoder in an isolated Studio build. |
| `voice_studio/speech/eres_coreml.py` | Opt-in Core ML CPU encoder for single-speaker windows in the Studio pilot. |
| `voice_studio/speech/gigaam.py` | Run the optional Russian ASR provider outside the Studio process. |
| `voice_studio/speech/gigaam_resident.py` | One lazy, isolated GigaAM process per Studio. The provider's SLOT serializes requests. |
| `voice_studio/speech/gigaam_worker.py` | Decode Russian PCM with the GigaAM-v4 ONNX graphs and source-clock token frames. |
| `voice_studio/speech/live_speakers.py` | Associate diarized capture windows with anonymous, source-local speakers. |
| `voice_studio/speech/local_voice_anchors.py` | Use confirmed speaking intervals to avoid sampling unrelated audio in long cues. |
| `voice_studio/speech/media_transcript.py` | Extract local media audio and return segment timestamps and SRT subtitles. |
| `voice_studio/speech/native_turn_bounds.py` | Adapt bounded native EOF rounding for dialogue audits without changing raw facts. |
| `voice_studio/speech/ocr_checks.py` | Compare utterance tokens against nearby on-screen text without changing the transcript. |
| `voice_studio/speech/person_mentions.py` | Find text positions with the local ag-privacy model and leave cue text intact. |
| `voice_studio/speech/recognition.py` | Transcribe a local recording with multilingual Whisper. |
| `voice_studio/speech/short_reply_review.py` | Recover a missed short speaker turn from independent face and voice evidence. |
| `voice_studio/speech/speaker_context.py` | Reapply explicit speaker anchors to exact cues while retaining competing evidence. |
| `voice_studio/speech/speaker_diarization.py` | Run local speaker segmentation and label timed Whisper words. |
| `voice_studio/speech/speaker_identity.py` | Replay confirmed same-person groups on an exact source using timed evidence. |
| `voice_studio/speech/speaker_photos.py` | Sample visible faces from local video using YuNet in the vision runtime. |
| `voice_studio/speech/speaker_pipeline.py` | Connect source-scoped voice profiles and non-destructive dialogue evidence to stages. |
| `voice_studio/speech/speaker_profiles.py` | Catalog reviewed speaker references for repeated analysis of an exact upload. |
| `voice_studio/speech/speaker_review.py` | Review provisional Sherpa clusters against local voice and active-face references. |
| `voice_studio/speech/speech_overlap.py` | Represent simultaneous audio or visual speech without assigning mixed words. |
| `voice_studio/speech/subtitle_script.py` | Convert the writing system of Chinese subtitle text with bundled OpenCC dictionaries. |
| `voice_studio/speech/transcription_languages.py` | Keep clip recognition languages separate from studio languages and live capture. |
| `voice_studio/speech/visible_speaker_evidence.py` | Project saved visual-speaker observations onto bounded transcript intervals. |
| `voice_studio/speech/voice_profile_evidence.py` | Validate speaking evidence separately from face presence and acoustic identity. |
| `voice_studio/speech/voice_profile_public.py` | Whitelist vector-free profile/evidence facts at every public JSON boundary. |
| `voice_studio/speech/voice_profiles.py` | Bounded, source-scoped acoustic identities with explicit speaking-video priority. |
| `voice_studio/speech/voiced_speaker_review.py` | Reconcile one clean Sherpa turn with a confirmed talker in a wider subtitle. |
| `voice_studio/speech/whisper_assets.py` | Resolve and provision the multilingual Whisper Base runtime assets. |
| `voice_studio/speech/whisper_client.py` | Opt-in, deadline-aware Whisper service for independent, timed Base clips. |
| `voice_studio/speech/whisper_service.py` | Bounded local Whisper Base requests. Only the weights persist across clips. |
| `voice_studio/speech/whisper_staged.py` | Strict opt-in for the private single-processor GGML weight loader. |

## Анализ и обработка звука

Шумоподавление, EQ, паузы, фоновые события, музыка и измерение интонации.

| Источник | Назначение модуля |
| --- | --- |
| `voice_studio/audio/agent_audio.py` | Export aligned dialogue, music and effects for local MCP clients. |
| `voice_studio/audio/agent_prosody.py` | Publish local audio and timing evidence for an agent's prosody comparison. |
| `voice_studio/audio/audio_processing.py` | Prepare a separate WAV preview with local noise reduction and broad EQ. |
| `voice_studio/audio/audio_scene.py` | Classify independent music and sound cues on prepared audio and attach pitch evidence. |
| `voice_studio/audio/capture_echo.py` | Conservative loudspeaker leakage removal for aligned 16 kHz microphone blocks. |
| `voice_studio/audio/capture_filters.py` | Shared filter settings for screen audio, recognition copies and voice isolation. |
| `voice_studio/audio/capture_isolation.py` | Music-aware dialogue isolation for the local screen capture worker. |
| `voice_studio/audio/dialogue_pauses.py` | Measure edit-review intervals on the same millisecond clock as dialogue cues. |
| `voice_studio/audio/dub_eq.py` | Classical voice EQ and loudness matching for a controlled listening comparison. |
| `voice_studio/audio/listening_metrics.py` | Read small, non-destructive waveform and level summaries for listening comparisons. |
| `voice_studio/audio/music_sample.py` | Prepare a short original clip and the signal removed by local denoising. |
| `voice_studio/audio/pauses.py` | Measure quiet spans and suggest punctuation at recognized boundaries. |
| `voice_studio/audio/pitch_vdsp.py` | Use Accelerate to compute the same autocorrelation numerators on macOS. |
| `voice_studio/audio/speech_cuts.py` | Plan excerpts that retain whole source and dubbed dialogue on a common clock. |
| `voice_studio/audio/speech_intonation.py` | Estimate phrase-level pitch contours from the original speech PCM. |
| `voice_studio/audio/timeline_envelope.py` | Read bounded timeline peaks from prepared mono PCM. |
| `voice_studio/audio/timeline_spectrogram.py` | Measure a bounded time-frequency raster from prepared PCM. |
| `voice_studio/audio/voice_character.py` | Measure acoustic voice characteristics independently of speaker identity. |
| `voice_studio/audio/voice_quality.py` | Measure dialogue and render an optional restored copy on its original clock. |
| `voice_studio/audio/voiced_timing.py` | Find and shorten acoustically stable voiced intervals in 24 kHz speech. |
| `voice_studio/audio/zipformer_audio.py` | Run the local Sherpa-ONNX audio tagger on overlapping PCM windows. |

## Кадры и визуальные наблюдения

Планы, лица, активное говорение, фигуры, взгляд, одежда, предметы, OCR, интерфейсы и технический экспорт.

| Источник | Назначение модуля |
| --- | --- |
| `voice_studio/vision/active_speaker_changes.py` | Route localized head motion to a bounded second audiovisual model pass. |
| `voice_studio/vision/activity_proxies.py` | Lend a prepared video proxy to the same worker's clothing review exactly once. |
| `voice_studio/vision/activity_startup.py` | Hide optional MediaPipe import cost behind speech on a fresh Studio workspace. |
| `voice_studio/vision/activity_window_pool.py` | Schedule Light-ASD windows without sharing native workers or timeline state. |
| `voice_studio/vision/activity_worker_session.py` | Reuse local video workers across bounded, synchronous requests. |
| `voice_studio/vision/adaptive_faces.py` | Reduce YuNet calls at 25 fps by refining unstable six-frame intervals. |
| `voice_studio/vision/background_repair.py` | Recover a single video background plate with explicit pixel provenance. |
| `voice_studio/vision/background_scene.py` | Decode masked source frames and export one background plate and evidence maps. |
| `voice_studio/vision/background_surfaces.py` | Register static environment surfaces across cuts using local visual anchors. |
| `voice_studio/vision/camera_motion.py` | Estimate shot-local apparent camera motion from sparse background matches. |
| `voice_studio/vision/character_face_reidentification.py` | Verify seeded human face identities with the installed face models. |
| `voice_studio/vision/character_face_signals.py` | Measure eye and mouth changes in an already matched character crop. |
| `voice_studio/vision/character_profile_features.py` | Compare visible details of a character against explicitly marked reference regions. |
| `voice_studio/vision/character_reidentification.py` | Find a seeded identity away from the previous position and across shot cuts. |
| `voice_studio/vision/character_track_comparison.py` | Compare measured boxes from two source-mode character reports. |
| `voice_studio/vision/character_track_service.py` | Decode a bounded source interval for one user- or agent-seeded character. |
| `voice_studio/vision/character_tracking.py` | Track a user-selected visual character within one contiguous image sequence. |
| `voice_studio/vision/clothing_match.py` | Use segmented clothing as corroboration for borderline within-video face matches. |
| `voice_studio/vision/clothing_review.py` | Sample a small set of outfit references between the face and audio stages. |
| `voice_studio/vision/container_compute.py` | Use the optional ag-container SDK at pure, independently measurable graph boundaries. |
| `voice_studio/vision/decoder_session.py` | Keep at most one idle decoder between windows of one upload's private worker. |
| `voice_studio/vision/decoder_trial.py` | Qualify Metal against the CPU on actual requests before adopting a decoder. |
| `voice_studio/vision/depth_anything.py` | Optional local relative-depth inference with pinned Depth Anything V2 Small weights. |
| `voice_studio/vision/depth_scene.py` | Order existing scene detections when their exclusive regions have distinct depths. |
| `voice_studio/vision/early_activity.py` | Precompute face tracks within one upload, leaving all speech decisions to the normal stage. |
| `voice_studio/vision/face_appearance.py` | Summarize sampled face appearance without using demographics to match identities. |
| `voice_studio/vision/face_color_alignment.py` | Cheap eye-aligned source crop used solely by the colour-change sampler. |
| `voice_studio/vision/face_motion.py` | On-demand face contours for a bounded interval on the original presentation clock. |
| `voice_studio/vision/face_motion_features.py` | Shared selectors for face measurements and their independently optional polygons. |
| `voice_studio/vision/face_motion_geometry.py` | Measure MediaPipe face contours and expression changes without temporal state. |
| `voice_studio/vision/face_motion_polygons.py` | Build normalized face masks from measured contours in oriented source pixels. |
| `voice_studio/vision/face_motion_store.py` | Index short runs of measured frames in one private, disposable database per upload. |
| `voice_studio/vision/face_motion_tracks.py` | Local observation continuity. Tracks do not identify people across requests. |
| `voice_studio/vision/face_reid.py` | Match separate visual tracks within one upload using bounded face signatures. |
| `voice_studio/vision/face_speakers.py` | Bind the numbered face boxes to transcript speakers using aligned evidence. |
| `voice_studio/vision/face_track_comparison.py` | Measure selected face pairs on the same local video clock without merging tracks. |
| `voice_studio/vision/facial_expression_model.py` | Classify visible facial expression using the pinned OpenCV Zoo model locally. |
| `voice_studio/vision/facial_expressions.py` | Project measured expression samples onto source time without inferring mental states. |
| `voice_studio/vision/feature_change.py` | Local-change veto on the shared NanoDet frontier, never a standalone skip rule. |
| `voice_studio/vision/flow_transfer.py` | Conservative, one-hop propagation of NanoDet boxes in a single shot. |
| `voice_studio/vision/frame_batch.py` | Bound the lifetime of independent vision computations to one ordered stream. |
| `voice_studio/vision/frame_change_events.py` | Group shot-local pixel changes and retain useful source-frame witnesses. |
| `voice_studio/vision/frame_change_motion.py` | Optional exposure and camera-motion compensation for the frame-change raster. |
| `voice_studio/vision/frame_change_objects.py` | Use measured regions as additional, bounded detector requests. |
| `voice_studio/vision/frame_change_panels.py` | Use measured change distribution to locate a persistent split-screen panel. |
| `voice_studio/vision/frame_change_pulses.py` | Keep short returns through native decoding, cut reconciliation and crop selection. |
| `voice_studio/vision/frame_change_recognition.py` | Read the contents of selected frame-change crops without inventing objects. |
| `voice_studio/vision/frame_change_reference.py` | Detect local changes relative to adjacent and last stable frame tiles. |
| `voice_studio/vision/frame_changes.py` | Measure bounded pixel-change candidates before selecting OCR and object frames. |
| `voice_studio/vision/frame_contrast.py` | Measure local exposure and fine-scale contrast for sampled video geometry. |
| `voice_studio/vision/frame_fences.py` | Identify measured boundaries of rail fences and rough roadside enclosures. |
| `voice_studio/vision/frame_geometry.py` | Report straight edges, visible junctions, supported perspective and repeated motifs. |
| `voice_studio/vision/frame_graphics.py` | Track candidates for screen-fixed graphics from their appearance and persistent pixels. |
| `voice_studio/vision/frame_guides.py` | Decide whether nearby measured fragments support one guide across a gap. |
| `voice_studio/vision/frame_landscape_grid.py` | Use bounded Lab cells to measure outdoor structure in the visible raster. |
| `voice_studio/vision/frame_lane_paint.py` | Measure painted lane boundaries on a forward-facing camera image. |
| `voice_studio/vision/frame_masonry_contours.py` | Trace the visible stone surface on both sides of a measured rural road. |
| `voice_studio/vision/frame_pool.py` | Reuse original BGR samples inside one scene worker without mixing video requests. |
| `voice_studio/vision/frame_rhythm.py` | Find visually matching motifs that also form a measured row. |
| `voice_studio/vision/frame_road.py` | Find candidate road surfaces with widening sides and a different shoulder material. |
| `voice_studio/vision/frame_share.py` | Exchange selected BGR frames via request-private file-backed shared pages. |
| `voice_studio/vision/frame_surfaces.py` | Propose structural surfaces from measured edges and local material evidence. |
| `voice_studio/vision/frame_texture.py` | Measure local ground and boundary directions inside visible structural regions. |
| `voice_studio/vision/frame_texture_grid.py` | Measure one dominant texture axis per cell of a bounded luminance preview. |
| `voice_studio/vision/frame_trend.py` | Maintain a spatial trend while successive bands still corroborate it. |
| `voice_studio/vision/gaze_targets.py` | Estimate candidate gaze targets from measured directions and same-shot observations. |
| `voice_studio/vision/gaze_tracking.py` | Estimate screen-relative gaze and stabilize exact visible-track samples. |
| `voice_studio/vision/geometry_frame_pipe.py` | Stream lossless geometry samples through one fixed-size RGB/BGR buffer pool. |
| `voice_studio/vision/geometry_resident.py` | Keep the trusted geometry interpreter warm between uploads on POSIX hosts. |
| `voice_studio/vision/geometry_reuse.py` | Keep verified video frames and the scene clock private to a short upload. |
| `voice_studio/vision/geometry_track.py` | Measure optional scene geometry on bounded samples of the native video clock. |
| `voice_studio/vision/graphic_ui_details.py` | Measure repeated graphic UI marks and captioned avatars in an original frame. |
| `voice_studio/vision/head_pose.py` | Estimate screen-relative head orientation from a tracked Face Landmarker crop. |
| `voice_studio/vision/image_input.py` | Shared bounds and decoder validation for browser image uploads and MCP screenshots. |
| `voice_studio/vision/image_objects.py` | Use the scene detector for one still image, without creating video tracks or speaker identities. |
| `voice_studio/vision/image_qr.py` | Locate and decode QR codes in one oriented image or screenshot region. |
| `voice_studio/vision/image_status.py` | Reduce screenshot OCR coverage without hiding failed crops behind successful control-label reads. |
| `voice_studio/vision/light_fp32.py` | Pilot the pinned 25-frame Light-ASD visual encoder on Core ML CPU only. |
| `voice_studio/vision/local_tracking.py` | Persist the Studio subset of experiment records in workspaces without MLflow. |
| `voice_studio/vision/local_visible_speech.py` | Keep short audiovisual confirmations on the measured part of a speech cue. |
| `voice_studio/vision/motion_evidence.py` | Plan bounded native-frame measurements of stabilized local video changes. |
| `voice_studio/vision/motion_regions.py` | Group consecutive local motion measurements on the source-video clock. |
| `voice_studio/vision/motion_registration.py` | Register small grayscale video frames and verify shared scene structure. |
| `voice_studio/vision/motion_residual.py` | Measure changes in an aligned raster after global exposure correction. |
| `voice_studio/vision/nano_batch.py` | Coalesce compatible NanoDet views across sessions with one GPU owner. |
| `voice_studio/vision/nano_bridge.py` | Keep NanoDet's first shuffle on the same MPS stream as its batched suffix. |
| `voice_studio/vision/nano_cooldown.py` | Short-lived CPU decisions only. A cached value can never authorize GPU execution. |
| `voice_studio/vision/nano_dispatch.py` | Choose an ordered NanoDet lane from measured input-to-detections latency. |
| `voice_studio/vision/nano_endpoint.py` | Share one short private socket path between isolated workers of a Studio server. |
| `voice_studio/vision/nano_features.py` | Offline reuse of NanoDet's first 12 ONNX operations for exact local edits. |
| `voice_studio/vision/nano_gpu.py` | Whole-graph FP32 NanoDet provider for the pinned 416 px ShuffleNet export. |
| `voice_studio/vision/nano_hybrid.py` | Bridge ordered v9 Metal updates at ONNX tensor 439 to a batched MPS suffix. |
| `voice_studio/vision/nano_metal.py` | FP32 NanoDet prefix for one ordered Metal stream, with a portable ORT tail. |
| `voice_studio/vision/nano_nms.py` | Run ordered NanoDet suppression on the same MPS queue as proposal generation. |
| `voice_studio/vision/nano_outputs.py` | Bounded readback of NanoDet proposals with optional per-image Metal NMS. |
| `voice_studio/vision/nano_queue.py` | Keep bounded work in flight across Metal, CPU heads and ordered scene processing. |
| `voice_studio/vision/nano_remote.py` | Studio client for a private local NanoDet device queue. |
| `voice_studio/vision/nano_replay.py` | Isolated pilot benchmark: retain only v9-eligible JPEGs in private, ignored storage. |
| `voice_studio/vision/nano_service.py` | Resident NanoDet inference. One binary request holds up to eight resized BGR views. |
| `voice_studio/vision/nano_tensor.py` | Fixed-width OpenCV NanoDet forwards for the verified Studio export. |
| `voice_studio/vision/nano_timing.py` | Choose the NanoDet prefix from observed device costs for one ordered stream. |
| `voice_studio/vision/object_appearance.py` | Measure object appearance on the scene worker's decoded frames. |
| `voice_studio/vision/object_edge_profile.py` | Compare local object texture axes after projecting an already verified crop match. |
| `voice_studio/vision/object_foreground.py` | Optional foreground-only diagnostics from the unmodified source crop. |
| `voice_studio/vision/object_reconciliation.py` | Run optional local-part crop measurement in the existing vision environment. |
| `voice_studio/vision/object_reconciliation_parts.py` | Bounded optional local-part measurements on original video object crops. |
| `voice_studio/vision/object_track_continuation.py` | Continue confirmed tracks with a single nearby weak detector measurement. |
| `voice_studio/vision/object_tracking_camera.py` | Measure camera displacement outside object boxes for a disputed track continuation. |
| `voice_studio/vision/object_tracking_contract.py` | Wire contract for detector proposals retained only as existing track evidence. |
| `voice_studio/vision/ocr_batch.py` | Group private Vision crop requests across uploads, preserving each caller's order. |
| `voice_studio/vision/ocr_fallback.py` | Choose a repair provider for missing crops inside the current Studio run. |
| `voice_studio/vision/ocr_frame_quality.py` | Bounded local stroke measurements for ranking already verified OCR crops. |
| `voice_studio/vision/ocr_reuse.py` | Bound exact PP-OCRv5 detector reuse to one continuous sequence in one worker. |
| `voice_studio/vision/ocr_session.py` | Share at most two native Vision processes during one scene analysis. |
| `voice_studio/vision/ocr_texture_retry.py` | Prepare texture-assisted OCR retries for an already tracked line. |
| `voice_studio/vision/ort_memory.py` | Per-worker ORT memory experiments for synchronous RapidOCR 3.10.1 on CPU. |
| `voice_studio/vision/person_face_pilot.py` | Sample visible people and retry YuNet on source-resolution head crops. |
| `voice_studio/vision/person_layers.py` | Select and execute bounded body, gaze or clothing-mask tasks. |
| `voice_studio/vision/person_motion.py` | Estimate shot-local person motion and relative depth from existing geometry. |
| `voice_studio/vision/perspective_tracking.py` | Corroborate measured geometry in two samples of the same shot. |
| `voice_studio/vision/portable_nano.py` | Optional single-image NanoDet provider, preserving OpenCV decoding and recovery. |
| `voice_studio/vision/pp_ocr.py` | Run the pinned PP-OCRv5 Mobile pair in a separate, reusable CPU worker. |
| `voice_studio/vision/pp_ocr_profiles.py` | AC-13 pilot controls for the single-request PP-OCRv5 worker (RapidOCR 3.10.1). |
| `voice_studio/vision/pp_ocr_worker.py` | Private line protocol for local PP-OCRv5 inference. No runtime downloads. |
| `voice_studio/vision/projective_families.py` | Fit several vanishing directions, including directions at infinity. |
| `voice_studio/vision/proxy_ahead.py` | Overlap one private FFmpeg encode with the previous face scan, never drop a window. |
| `voice_studio/vision/rec_memory.py` | Limit synchronous PP-OCR inference without changing normalized line tensors. |
| `voice_studio/vision/recognition_input_policy.py` | Bound optional photometric corrections to temporary recognition inputs. |
| `voice_studio/vision/recognition_ocr_retry.py` | Retry empty OCR crops with photometric corrections and optional enlargement. |
| `voice_studio/vision/recognition_photometry.py` | Measure and condition pixels for recognition while leaving source images intact. |
| `voice_studio/vision/resident_video.py` | A bounded sequential FFmpeg cursor for source-resolution model inputs. |
| `voice_studio/vision/road_boundary_tracking.py` | Carry a missing lane boundary across one verified pair of frames in a shot. |
| `voice_studio/vision/scene_graphic_ui.py` | Run bounded native UI detail analysis on promising video samples. |
| `voice_studio/vision/scene_object_motion.py` | Measure scene-relative displacement from tracked boxes and supported background geometry. |
| `voice_studio/vision/scene_objects.py` | Run the NanoDet-Plus and PicoDet-M 416 COCO detectors through OpenCV DNN. |
| `voice_studio/vision/scene_ocr.py` | Run local bilingual OCR and project sector coordinates back onto the video. |
| `voice_studio/vision/scene_ocr_reuse.py` | Meter OCR within one scene and reuse successful exact crop inputs. |
| `voice_studio/vision/scene_overlap.py` | Start scene inference from prepared face geometry, validating every input before use. |
| `voice_studio/vision/scene_prefetch.py` | Reuse decoded scene pixels for the graphics pass, without caching OCR decisions. |
| `voice_studio/vision/scene_sampling.py` | Allocate native object and OCR samples on the source playback clock. |
| `voice_studio/vision/scene_screen_pilots.py` | Attach optional video UI evidence to exact source-frame observations. |
| `voice_studio/vision/scene_text_tracking.py` | Bounded native-frame follow-up of verified text in ordinary video. |
| `voice_studio/vision/scene_transcript.py` | Reconcile a near-miss surname with repeated title-card OCR during the same cue. |
| `voice_studio/vision/screen_analysis.py` | Select screen crops and run local OCR without increasing ordinary scene sampling. |
| `voice_studio/vision/screen_control_grid.py` | Locate compact UI controls in overlapping bands without shrinking a tall image. |
| `voice_studio/vision/screen_crop.py` | Extract a local screenshot region or timed video region for use as visual evidence. |
| `voice_studio/vision/screen_diff.py` | Locate changed pixels in two equally sized oriented screenshots. |
| `voice_studio/vision/screen_geometry.py` | Find candidate interface blocks inside visually separated screen recordings. |
| `voice_studio/vision/screen_geometry_rhythm.py` | Qualify observed screen tiles with local repeat spacing and image motifs. |
| `voice_studio/vision/screen_layout.py` | Recover visible layout evidence from an already decoded frame and its OCR boxes. |
| `voice_studio/vision/screen_mark_profiles.py` | Aggregate visible label and symbol co-occurrences from analyzed screenshots. |
| `voice_studio/vision/screen_markdown.py` | Serialize recorded interface evidence as a readable Markdown layout and coordinate index. |
| `voice_studio/vision/screen_markdown_layout.py` | Project screen boxes onto an HTML table embedded in a Markdown document. |
| `voice_studio/vision/screen_perspective.py` | Find and rectify filmed displays from device proposals and visible bezel edges. |
| `voice_studio/vision/screen_perspective_ocr.py` | Add bounded, projectively verified display readings to the ordinary scene OCR. |
| `voice_studio/vision/screen_regions.py` | Select large, persistent visual regions for bounded original-frame OCR. |
| `voice_studio/vision/screen_repeated_tiles.py` | Recover short labels and visible marks in rows of repeated UI tiles. |
| `voice_studio/vision/screen_scroll.py` | Register vertical screen motion and keep each OCR reading on the source clock. |
| `voice_studio/vision/screen_session.py` | Bound private screenshot results by both session age and generation count. |
| `voice_studio/vision/screen_small_controls.py` | Bounded native-pixel detection of small controls in a verified UI region. |
| `voice_studio/vision/screen_state_ocr.py` | Read independently changing areas of verified panels on their source clock. |
| `voice_studio/vision/screen_states.py` | Find stable screen changes inside a measured viewport and read each representative once. |
| `voice_studio/vision/screen_ui.py` | Shared visual UI interpretation for screenshots, video frames and mosaics. |
| `voice_studio/vision/screenshot_structure.py` | Turn OCR lines into conservative list and title-bar evidence for a still image. |
| `voice_studio/vision/seek_policy.py` | Choose continuation or an independent seek for each requested video frame. |
| `voice_studio/vision/selective_video.py` | Deadline-bound request protocol for the optional AG Container selective decoder. |
| `voice_studio/vision/shared_frames.py` | Request-local frame store for repeated analysis of short constant-rate video. |
| `voice_studio/vision/short_pulse.py` | Local one- or two-frame excursions with measured return to the background. |
| `voice_studio/vision/shot_moodbook.py` | Extract a compact shot palette and visible-person statistics from sampled video pixels. |
| `voice_studio/vision/small_object_pass.py` | Add detail from production anchor crops without replacing the baseline observations. |
| `voice_studio/vision/source_clock.py` | Strict source clock for bounded native video readers, independent of proxy fps. |
| `voice_studio/vision/spatial_color.py` | Measure small spatial colour grids for routing optional visual checks. |
| `voice_studio/vision/speaker_face_recheck.py` | Confirm a short, isolated speaking-face change from original frames. |
| `voice_studio/vision/static_face_evidence.py` | Conservative static/frozen face-crop veto for unverified visual inferences. |
| `voice_studio/vision/temporal_nano.py` | Optional, scene-local NanoDet prefix and one-hop proposal audit. |
| `voice_studio/vision/track_clarity.py` | Decode short native windows for optional late-to-early track refinement. |
| `voice_studio/vision/track_clarity_plan.py` | Select bounded, shot-local anchors from existing detector and OCR observations. |
| `voice_studio/vision/track_clarity_worker.py` | Extend a visual observation backwards only while its local image evidence holds. |
| `voice_studio/vision/track_lines.py` | Clip-local line reuse for the synchronous RapidOCR 3.10.1 ESLAV pilot. |
| `voice_studio/vision/track_ocr.py` | Select temporal video analysis from the immutable mod snapshot for this run. |
| `voice_studio/vision/track_sequence.py` | Bound PP reuse to one ordered sequence of full frames in one Studio request. |
| `voice_studio/vision/track_speech_refinement.py` | Verify speech on opt-in recovered head samples using the original local audio. |
| `voice_studio/vision/track_text_verification.py` | Verify an OCR track using independent reads of its aligned native-frame crops. |
| `voice_studio/vision/tracking.py` | Persist experiment metadata in MLflow or a standalone SQLite workspace. |
| `voice_studio/vision/traffic_signal_pass.py` | Recover small traffic-light boxes from colored regions in sampled video frames. |
| `voice_studio/vision/transient_object_recheck.py` | Select consecutive source frames and verify two-frame object detections. |
| `voice_studio/vision/ui_activity.py` | Track sampled visual anchors without inferring speech, people, or identity. |
| `voice_studio/vision/ui_static_regions.py` | Cheap, color-independent geometry proposals from an already decoded BGR frame. |
| `voice_studio/vision/vehicle_body_color.py` | Measure spatially coherent vehicle color in original source frames. |
| `voice_studio/vision/vehicle_evidence.py` | Shared contract for optional vehicle evidence from original detector crops. |
| `voice_studio/vision/video_activity_chunks.py` | Accumulate independent Light-ASD windows on the video playback clock. |
| `voice_studio/vision/video_color.py` | Color policy shared by the browser proxy and the technical MP4 renderer. |
| `voice_studio/vision/video_colors.py` | Measure representative colors and caption contrast from source video pixels. |
| `voice_studio/vision/video_export.py` | Bake timed face boxes, shot numbers and captions into a local MP4. |
| `voice_studio/vision/video_revolver.py` | Collect visual proposals without rewriting the audio transcript or speaker labels. |
| `voice_studio/vision/video_scene.py` | Plan local scene OCR and object recognition without re-running face detection. |
| `voice_studio/vision/video_sync.py` | Estimate the common audio alignment of two camera recordings. |
| `voice_studio/vision/video_text_continuation.py` | Trace measured video text locally without turning visual matches into OCR reads. |
| `voice_studio/vision/visual_attributes.py` | Estimate head turn and a dominant clothing patch from a clear detector sample. |
| `voice_studio/vision/yunet_tensor.py` | Dense YuNet inference on actual NCHW batches with OpenCV-compatible decoding. |

## Граф и цифровые профили

Нормализация наблюдений, временные окна, идентичность предметов, вложенность, происхождение и компактное хранение.

| Источник | Назначение модуля |
| --- | --- |
| `voice_studio/graph/agent_boundaries.py` | Optional bounded second look at graph cuts. Preserve every original reference. |
| `voice_studio/graph/agent_edit.py` | Source-clock editing evidence for external models. Never infer audience reactions. |
| `voice_studio/graph/agent_evidence.py` | Small source-pinned views over existing evidence. No model or media decoding. |
| `voice_studio/graph/agent_occurrence.py` | Resolve a source observation across immutable snapshots without moving decisions. |
| `voice_studio/graph/agent_plan.py` | Check an external edit decision list. Never copy media, labels or dialogue from the reference. |
| `voice_studio/graph/agent_trace.py` | Bounded breadth-first traversal of one consistent editorial link version. |
| `voice_studio/graph/agent_ui.py` | Reconstruct a sampled screen path. A visible transition does not prove input or success. |
| `voice_studio/graph/dialogue_audit_graph.py` | Publish vector-free voice identities and review-required dialogue issues beside raw evidence. |
| `voice_studio/graph/editor_context.py` | A short context and a separate audit trail from one consistent history revision. |
| `voice_studio/graph/editor_history.py` | Read untrusted workspace and project annotations for an explicit draft review. |
| `voice_studio/graph/editor_ledger.py` | Append-only decisions in the history database. Only trusted paths can decide. |
| `voice_studio/graph/editor_local.py` | Interactive workstation entry point for one local editorial decision. |
| `voice_studio/graph/editor_match.py` | Check explicitly typed constraints. Creative and factual judgments stay outside this check. |
| `voice_studio/graph/editor_pages.py` | Bound complete editor replies in compact UTF-8 JSON bytes without splitting a row. |
| `voice_studio/graph/editor_projection_cache.py` | Keep a bounded set of versioned editorial projections per live Studio graph store. |
| `voice_studio/graph/editor_validation.py` | Bind a technical edit check to the current editorial and plan revisions. |
| `voice_studio/graph/frame_change_graph.py` | Expose geometric change witnesses as first-class source-clock graph nodes. |
| `voice_studio/graph/media_analysis_revolver.py` | Persist successful media-analysis stages so a local graph build can resume. |
| `voice_studio/graph/media_attention.py` | Plan review frames from frozen measurements without decoding or modifying the source. |
| `voice_studio/graph/media_events.py` | Query saved graph observations and changes without rescanning the original. |
| `voice_studio/graph/media_events_tracks.py` | Bounded comparisons of sampled, shot-local object tracks. |
| `voice_studio/graph/media_graph_events.py` | Detach cumulative graph reports before asynchronous immutable publication. |
| `voice_studio/graph/media_graph_evidence.py` | Small, paged answers for detector labels in a single immutable video snapshot. |
| `voice_studio/graph/media_graph_expressions.py` | Keep facial-expression classifier evidence queryable with explicit temporal provenance. |
| `voice_studio/graph/media_graph_frame.py` | Render a source frame at a media-graph time without storing screenshot blobs. |
| `voice_studio/graph/media_graph_frame_cache.py` | Bounded process-local reuse of undecorated source PNGs and color measurements. |
| `voice_studio/graph/media_graph_health.py` | Expose evidence gaps without interpreting detection counts as people or model accuracy. |
| `voice_studio/graph/media_graph_ingest.py` | Index local media on its playback clock using bounded transcription windows. |
| `voice_studio/graph/media_graph_interfaces.py` | Project sampled visual screen evidence onto the source-clock media graph. |
| `voice_studio/graph/media_graph_interval.py` | Bounded, source-clock evidence briefs from one immutable media graph. |
| `voice_studio/graph/media_graph_interval_frames.py` | Build a bounded source-frame grid with measured timestamps and separate captions. |
| `voice_studio/graph/media_graph_interval_wire.py` | Reversibly tabulate an interval packet without selecting or interpreting evidence. |
| `voice_studio/graph/media_graph_mod_extensions.py` | Validate and project bounded user-defined graph facts without changing native nodes. |
| `voice_studio/graph/media_graph_model.py` | Build a typed, source-clock graph from local media analysis observations. |
| `voice_studio/graph/media_graph_objects.py` | Track sampled object boxes within cuts and describe their relation to stable speakers. |
| `voice_studio/graph/media_graph_placement.py` | Fit a transparent replacement asset to one measured object on the source clock. |
| `voice_studio/graph/media_graph_progress.py` | Bounded progress state for immutable snapshots created by one graph build. |
| `voice_studio/graph/media_graph_store.py` | Immutable local media snapshots with indexed time ranges, text and relations. |
| `voice_studio/graph/media_object_profiles.py` | Describe shot-local objects using detector labels and text on their surface. |
| `voice_studio/graph/media_object_review.py` | Cache the optional final identity review independently from scene detection. |
| `voice_studio/graph/media_recheck.py` | Recheck one bounded graph region on distinct source frames, preserving conflicting evidence. |
| `voice_studio/graph/media_recheck_audio.py` | Compare measured source tracks on one pinned video or audio clock. |
| `voice_studio/graph/media_recheck_worker.py` | Run Studio vision engines once per batch in the provisioned vision runtime. |
| `voice_studio/graph/media_stage_cache.py` | Dependency-keyed checkpoints for the common short-media pipeline. |
| `voice_studio/graph/media_stage_selection.py` | Validate selective media runs and expose pending work without starting a worker. |
| `voice_studio/graph/media_video.py` | Bounded local frame and audio reads over immutable Studio snapshots. |
| `voice_studio/graph/object_reappearance.py` | Link non-overlapping object track groups using bounded comparisons of measured views. |
| `voice_studio/graph/object_reconciliation.py` | Optional conservative identity reconciliation from measured source-crop parts. |
| `voice_studio/graph/object_screens.py` | Infer display context from timed UI evidence without replacing detector observations. |
| `voice_studio/graph/production_map.py` | Map a user's production to source evidence without treating a hypothesis as a fact. |
| `voice_studio/graph/scene_hierarchy.py` | Build a frame-local containment tree while preserving the identity and timing graphs. |
| `voice_studio/graph/speech_screen_evidence.py` | Link timed speech to independently observed on-screen text. |
| `voice_studio/graph/trace_batch.py` | Read related paths under one history snapshot. No data survives across calls. |
| `voice_studio/graph/trace_coverage.py` | Use the same measured layer for traversal and safe incremental reuse. |
| `voice_studio/graph/trace_links.py` | Versioned directed evidence links in the same transaction domain as editorial decisions. |
| `voice_studio/graph/trace_rebuild.py` | Select reusable proof rows from verified immutable graph publications. |
| `voice_studio/graph/ui_activity_graph.py` | Publish raw sampled UI anchors without turning their changes into speech identity. |
| `voice_studio/graph/ui_regions.py` | Local OCR changes warrant inspection, even when most of the screen is unchanged. |
| `voice_studio/graph/vehicle_reappearance.py` | Conservative cross-shot links for vehicles with measured body color. |
| `voice_studio/graph/video_history.py` | Local project history for video snapshots. No transcript capture or automatic interpretation. |
| `voice_studio/graph/video_history_events.py` | Explicit, bounded annotations supplied by callers of the local video tools. |

## Синтез и дубляж

Адаптеры TTS, корпус, попытки, метрики, сборка блоков, тайминг дубляжа и сохранение фона.

| Источник | Назначение модуля |
| --- | --- |
| `voice_studio/synthesis/accent_profiles.py` | Explicit delivery styles and reference metadata for saved dub voices. |
| `voice_studio/synthesis/apple_translation.py` | Run the macOS Translation framework with installed language assets only. |
| `voice_studio/synthesis/auto_synthesis.py` | Persist and run bounded synthesis trials with an immutable evaluation recording. |
| `voice_studio/synthesis/block_assembly.py` | Validate time ranges from approved takes and join their normalized PCM. |
| `voice_studio/synthesis/clone_quality.py` | Local diagnostics for prompt leakage and repeatable voice-clone comparisons. |
| `voice_studio/synthesis/commercial_voice.py` | Pinned local MLX checkpoints for reference-based voice synthesis. |
| `voice_studio/synthesis/corpus.py` | Stable reading prompts and separate evaluation material. |
| `voice_studio/synthesis/dub_acoustics.py` | Conservative post-fit timing helpers for dubbing with a fixed source clock. |
| `voice_studio/synthesis/dub_background.py` | Separate a continuous source bed and mix it with an aligned dub. |
| `voice_studio/synthesis/dub_dynamic_tempo.py` | Speed up the lead-in of a long dub cue while preserving its ending. |
| `voice_studio/synthesis/dub_local_prosody.py` | Build and apply a bounded local prosody correction on the fitted dub clock. |
| `voice_studio/synthesis/dub_pace.py` | Set a conservative articulation rate from text units and measured pauses. |
| `voice_studio/synthesis/dub_phoneme_tempo.py` | Estimate Russian vowel boundaries and soften excessive length in a dry dub. |
| `voice_studio/synthesis/dub_phrase_prosody.py` | Transfer slow reference contours to synthesized speech on its existing sample clock. |
| `voice_studio/synthesis/dub_preview.py` | Render a single dry dubbed utterance from a bounded local audio or video excerpt. |
| `voice_studio/synthesis/dub_pronunciation.py` | Prepare a narrow technical pronunciation variant for the dub engine. |
| `voice_studio/synthesis/dub_register.py` | Measure and gently match the register and pitch span of voiced phrase regions. |
| `voice_studio/synthesis/dub_take_selection.py` | Select complete OmniVoice takes before any background mix or prosody transfer. |
| `voice_studio/synthesis/dub_tempo_stage.py` | Integrate optional Russian vowel timing into the dry dialogue export. |
| `voice_studio/synthesis/dub_text_translation.py` | Route transcript text to the selected translation mod and preserve cue order. |
| `voice_studio/synthesis/dub_timing.py` | Measure conservative speech edges in 16-bit mono PCM. |
| `voice_studio/synthesis/dub_voice_profiles.py` | Build bounded speaker prompts for cross-language dubbing. |
| `voice_studio/synthesis/engines.py` | Local engine adapters and audio preparation for Voice Studio. |
| `voice_studio/synthesis/expressive_dub.py` | Postprocess emphasis and relative pitch in time-aligned dubbing cues. |
| `voice_studio/synthesis/external_quality.py` | Conservative signal checks on a freshly rendered external take, before dubbing. |
| `voice_studio/synthesis/external_tts.py` | Opt-in OpenAI-compatible speech over loopback HTTP. Only text and saved voice IDs leave Studio. |
| `voice_studio/synthesis/f5_windows.py` | CPU F5 inference with a resident prefix and a single mapped DiT block at a time. |
| `voice_studio/synthesis/fragment_similarity.py` | Compare the voice in matching, timed word windows from an original and a take. |
| `voice_studio/synthesis/generated_media.py` | Publish local prompt-based audio or video from a selected, explicitly trusted mod. |
| `voice_studio/synthesis/omni_dub.py` | Reuse a verified longer Russian take for short lines by the same speaker. |
| `voice_studio/synthesis/omni_windows.py` | Stream OmniVoice decoder layers from the pinned BF16 checkpoint after cloning. |
| `voice_studio/synthesis/omnivoice.py` | Local OmniVoice cloning with one transcribed reference per take. |
| `voice_studio/synthesis/pronunciation.py` | Literal, opt-in respellings shared by preview, synthesis and video dubbing. |
| `voice_studio/synthesis/prosody_alignment.py` | Acoustic phrase placement and conservative F0 transfer, independent of any TTS model. |
| `voice_studio/synthesis/prosody_evaluation.py` | Conservative experiment-only promotion rules; scores are proxies, never perceptual truth. |
| `voice_studio/synthesis/qualification.py` | Use local matched comparisons to decide whether keeping a speech worker is worthwhile. |
| `voice_studio/synthesis/reference_enrollment.py` | Inspect local takes and rank a clean representative for reference-based TTS. |
| `voice_studio/synthesis/reference_selection.py` | Rank TTS references by signal quality within independently matched voices. |
| `voice_studio/synthesis/resident.py` | One private synthesis process per POSIX Studio host, explicitly enabled or qualified. |
| `voice_studio/synthesis/russian_numbers.py` | Convert numeric expressions in Russian speech without modifying display text. |
| `voice_studio/synthesis/russian_numeric_words.py` | Russian cardinal and ordinal word forms for deterministic speech preparation. |
| `voice_studio/synthesis/russian_references.py` | Keep a bounded set of synthetic Russian prompts separate from human recordings. |
| `voice_studio/synthesis/setup_commercial_voices.py` | Install exact checkpoint revisions after creating the MLX audio environment. |
| `voice_studio/synthesis/setup_dub_background.py` | Install the fixed TorchAudio accompaniment checkpoint for local dubbing. |
| `voice_studio/synthesis/speaker_metric.py` | Measure the cosine of normalized speaker embeddings using the fixed base XTTS encoder. |
| `voice_studio/synthesis/speech_metrics.py` | Measure words and speaker similarity independently for a local WAV pair. |
| `voice_studio/synthesis/video_dub.py` | Render a dub from a reviewed transcript on the source video's clock. |
| `voice_studio/synthesis/voice_catalog.py` | Summarize saved voice evidence without loading audio or running models. |
| `voice_studio/synthesis/voice_controls.py` | Explicit pronunciation conditioning supported by the pinned local MLX backends. |
| `voice_studio/synthesis/voice_sequence.py` | Choose a continuous sequence of whole TTS phrases and smooth the PCM joins. |
| `voice_studio/synthesis/worker_watchdog.py` | Detect stalled synchronization inside a disposable TTS process, never the Studio host. |

## Просодия и контекст

Ударения, контекст предыдущих слов, мини-модели, граф морфем/слогов и подготовка корпуса записи.

| Источник | Назначение модуля |
| --- | --- |
| `voice_studio/prosody/anchor_matrix.py` | Match timed words and known roots across two independently measured speech clocks. |
| `voice_studio/prosody/matrix_semantics.py` | Verify candidate cross-language correspondences with installed local translation assets. |
| `voice_studio/prosody/morpheme_graph.py` | Build a versioned word alignment and optional dictionary morphology layer. |
| `voice_studio/prosody/prosody.py` | Plan opt-in prosody and separate transcript corrections from canonical text. |
| `voice_studio/prosody/reading_story.py` | Russian voice recording script. Each part also works as a separate reference. |
| `voice_studio/prosody/reference_script.py` | Studio-authored reading prompts with instructions separate from spoken text. |
| `voice_studio/prosody/reference_take_matching.py` | Locate prompt boundaries in Whisper's timed words before saving a voice sample. |
| `voice_studio/prosody/revolver.py` | Prepare independent synthesis candidates and review the resulting speech. |
| `voice_studio/prosody/stress.py` | Compact character model and dictionary for Russian lexical stress. |
| `voice_studio/prosody/stress_char_runtime.py` | Dependency-free inference for the local Russian character stress model. |
| `voice_studio/prosody/stress_context.py` | Sparse local context model for Russian homographs. |

## Контракты агентов

Каталог инструментов, stdio, граф, скриншоты и запросы обработки звука; это API поверх функциональных модулей.

| Источник | Назначение модуля |
| --- | --- |
| `voice_studio/mcp/agent_audio_mcp.py` | Publish bounded, pollable audio work to MCP clients. |
| `voice_studio/mcp/agent_confirmation.py` | Confirm individual proposal responses and history reviews through interactive MCP forms. |
| `voice_studio/mcp/agent_video_tools.py` | Agent workflows over a single, explicitly pinned analysis. |
| `voice_studio/mcp/background_mcp.py` | Expose shot-local background preparation and refinement evidence to agents. |
| `voice_studio/mcp/character_tracking_mcp.py` | Expose seeded character tracking through the local Studio MCP server. |
| `voice_studio/mcp/dialogue_audit_mcp.py` | Expose independently queued dialogue checks and vector-free voice profiles to agents. |
| `voice_studio/mcp/editor_tools.py` | Explicitly versioned draft tools. Editing authority never crosses this boundary. |
| `voice_studio/mcp/event_tools.py` | Expose structured, read-only temporal queries over a pinned Studio graph. |
| `voice_studio/mcp/face_comparison_mcp.py` | Expose local face comparison as evidence for transcript and tracking review. |
| `voice_studio/mcp/face_motion_mcp.py` | Bounded, read-only source-video queries independent of full speech/scene analysis. |
| `voice_studio/mcp/face_motion_pages.py` | Bound face-motion replies while keeping complete native frames in every interval. |
| `voice_studio/mcp/media_graph_mcp.py` | Register the Video as Code workflow on the existing local MCP server. |
| `voice_studio/mcp/model_tools.py` | Separate model imports and evaluations from settings and interactive MCP requests. |
| `voice_studio/mcp/recheck_tools.py` | Expose bounded second-pass evidence on the graph render lane. |
| `voice_studio/mcp/runtime_info.py` | Describe the MCP source baseline so clients can detect a long-lived process after updates. |
| `voice_studio/mcp/screen_mcp.py` | Expose local screenshot OCR and geometry as an editable first-pass description. |
| `voice_studio/mcp/trace_tools.py` | Expose source-pinned evidence and directed editorial links to Studio clients. |
| `voice_studio/mcp/ui_bridge_mcp.py` | MCP access to shared semantic tools in a selected live Studio page. |
| `voice_studio/mcp/video_sync_mcp.py` | Expose read-only two-camera audio alignment over the local MCP connection. |
| `voice_studio/mcp/video_tools.py` | Publish video planning and binary evidence tools on the existing graph lanes. |
| `voice_studio/mcp/voice_catalog.py` | Discover registered MCP tools by media domain and task. |
| `voice_studio/mcp/voice_mcp.py` | ag-media-studio MCP over stdio, backed by the running local studio. |
| `voice_studio/mcp/web_graph.py` | Expose the named read operations of the local media graph to the Studio UI. |

## Изолированные обработчики

Запуск моделей в отдельных окружениях и процессах с ограниченным контрактом ввода/вывода.

| Источник | Назначение модуля |
| --- | --- |
| `voice_studio/workers/asd_batch.py` | Bounded Light-ASD track transport and private resident FP32 device service. |
| `voice_studio/workers/asd_compute.py` | Light-ASD inference with shared visual features and bounded device buffers. |
| `voice_studio/workers/asd_edges.py` | Share Light-ASD visual activations without leaking evidence across vote boundaries. |
| `voice_studio/workers/asd_routing.py` | Admit one synchronous Light-ASD call per adapter across workers sharing a profile. |
| `voice_studio/workers/asd_startup.py` | Overlap cold Light-ASD imports with the first face scan in a private worker. |
| `voice_studio/workers/asd_tensor.py` | Execute independent Light-ASD tracks in shared temporal batches without padding. |
| `voice_studio/workers/asd_window_audio.py` | Reuse identical CPU audio embeddings across face tracks in a single scoring window. |
| `voice_studio/workers/capture_isolation_worker.py` | Bound the lifetime of optional ML runtimes independently of the desktop server. |
| `voice_studio/workers/clothing_sample_worker.py` | Extract small clothing descriptors in the existing MediaPipe CPU environment. |
| `voice_studio/workers/commercial_voice_worker.py` | Render one speech segment with the pinned MLX runtime. |
| `voice_studio/workers/dub_background_worker.py` | Extract the accompaniment of a stereo WAV using the installed HDemucs weights. |
| `voice_studio/workers/dub_take_worker.py` | Evaluate short dry Russian takes in an isolated GigaAM and Sherpa runtime. |
| `voice_studio/workers/face_motion_raster.py` | Encode cropped binary masks in the display-oriented source pixel grid. |
| `voice_studio/workers/face_motion_stream.py` | Decode one video stream with bounded pipe backpressure and an integer PTS clock. |
| `voice_studio/workers/face_motion_worker.py` | Run face mesh inference once per selected native frame in the optional MediaPipe runtime. |
| `voice_studio/workers/light_asd_worker.py` | Score time-aligned local audio and tracked faces with the pinned Light-ASD model. |
| `voice_studio/workers/live_face_worker.py` | Track sampled tab faces in one bounded, warm local OpenCV process. |
| `voice_studio/workers/model_benchmark_vision.py` | Use the optional vision runtime to measure a single provider on one common image. |
| `voice_studio/workers/model_worker.py` | Run inference in the separately installed F5 or XTTS environment. |
| `voice_studio/workers/mrx_audio_worker.py` | Run the pinned MERL three-source model in the existing TorchAudio environment. |
| `voice_studio/workers/person_layer_worker.py` | Run body detection, head and gaze estimation, and clothing masks on decoded crops. |
| `voice_studio/workers/resident_tts.py` | Serve one local engine on a private socket inherited from Studio. |
| `voice_studio/workers/track_speech_worker.py` | Rescore a few recovered head windows using aligned Light-ASD audio and crops. |

## Браузерные модули

Формы, навигация, запись, плееры, шкала, инспекторы, разметка и WebMCP. Выводы модели не создаются интерфейсным цветом.

| Источник | Назначение модуля |
| --- | --- |
| `web/analysis-inspector.js` | Закрепляет выбранный элемент и синхронизирует кадр, расшифровку и шкалу. |
| `web/analysis-review-model.js` | Индексирует наблюдения с таймкодами и сверяет предложенные правки с исходным текстом. |
| `web/analysis-review.js` | Поиск по анализу, заметки с таймкодами, предпросмотр, подтверждение и отмена правок к расшифровке. |
| `web/analysis-stage-selection.js` | Переключатели и статусы выборочного анализа и повторного запуска. |
| `web/analysis-step-window.js` | Окно шага анализа показывает состояние, время, ошибки и доступный повтор. |
| `web/app.js` | Состояние приложения, формы записи/профилей/синтеза, загрузка результатов и маршрутизация рабочих страниц. |
| `web/auto-synthesis.js` | Граф карточек попыток автосинтеза, время, оценки, прослушивание и отображение выбранного результата. |
| `web/browser-ml-kernel.js` | Проверяемое ядро нормализации векторов и косинусного сходства с WebNN и эталонным JS-путём. |
| `web/browser-ml-worker.js` | Изолированный worker для ограниченных проверок backend и вычислений косинусного сходства. |
| `web/browser-ml.js` | Клиент браузерного ML worker: один активный запрос, обработка ошибок и управление жизненным циклом. |
| `web/capture-audio.js` | Захват аудио из MediaStream и сборка PCM/WAV фрагментов в браузере. |
| `web/capture-worklet.js` | AudioWorklet для передачи аудиосэмплов из realtime audio graph в поток захвата. |
| `web/deck.js` | Многодорожечный TrackDeck: общая позиция прослушивания, управление дорожками и индикация деки. |
| `web/dialogue-audit.js` | Независимая проверка границ диалога, переход к кандидатам по времени исходника и черновики ASR без замены исходного текста. |
| `web/dub-chat.js` | Парные реплики, прослушивание исходника и управление пробными дублями. |
| `web/dub-comparison.js` | Слепое прослушивание дорожек дубляжа и оригинальной речи на общей шкале времени. |
| `web/editor-marks.js` | Управляет отметками на шкале времени. |
| `web/editor-monitor-actions.js` | Компактные действия монитора: перенос существующих контролов экспорта/разметки, раскрытие масок и восстановление при dispose. |
| `web/editor-monitor-fullscreen.js` | Сохраняет монитор и его инспектор в полноэкранном режиме. |
| `web/editor-object-window.js` | Открытие, сворачивание, разворачивание и восстановление окон деталей. |
| `web/editor-observations.js` | Группирует наблюдения по дорожкам и разделяет разрывы. |
| `web/editor-panel-resizer.js` | Переиспользуемый AG-adapter изменения размеров панели мышью и клавиатурой. |
| `web/editor-playback-controls.js` | Синхронизирует кнопки плеера и позицию воспроизведения. |
| `web/editor-range.js` | Определяет границы фрагмента и повторы. |
| `web/editor-review.js` | Связывает просмотр, поиск и заметки редактора. |
| `web/editor-snapshot.js` | Сохраняет кадр из монитора редактора. |
| `web/editor-track-media.js` | Показывает превью на дорожках редактора. |
| `web/editor-workspace.js` | Компоновка монитора/инспектора/шкалы, ограничения размеров и сохранение предпочтений рабочей области. |
| `web/expression-frame-preview.js` | Открытие исходного кадра выражения лица и отрисовка рамки головы с синхронизацией времени video. |
| `web/external-tts.js` | Показывает параметры внешнего синтеза и изменения в дублях. |
| `web/face-motion-overlay.js` | Отображает контуры лица, губ и глаз на техническом слое текущего кадра. |
| `web/face-motion-pages.js` | Проверяет манифест анализа и загружает страницы контуров по мере перемещения по видео. |
| `web/face-motion.js` | Запускает анализ контуров лица, глаз и губ, связывает результаты с монитором и экспортом. |
| `web/facial-expression-view.js` | Краткое представление измеренной статистики выражений в профиле лица/спикера. |
| `web/facial-expressions.js` | Нормализация интервалов/меток выражений, группы дорожек и ограниченные выборки статистики для UI/MCP. |
| `web/i18n.js` | Смена языка интерфейса без смены языка речи. Для отсутствующих переводов используется английский. |
| `web/image-analysis-model.js` | Проверка импорта изображений и нормализация групп результатов. |
| `web/image-analysis.js` | Импорт изображения, фоновый анализ, разметка предпросмотра и просмотр результата. |
| `web/language-packs.js` | Проверка, экспорт и загрузка локальных словарей интерфейса. |
| `web/language-panel.js` | Установка, замена и удаление языковых пакетов в настройках Studio. |
| `web/listening-history.js` | Сохраняет и восстанавливает сравнения в рабочем пространстве без копирования звука. |
| `web/listening.js` | Синхронизирует переключение дублей по времени, рисует волны и регулирует громкость плеера. |
| `web/mcp-bridge.js` | Ревизии контекста и канал страницы для локальных MCP-клиентов. |
| `web/media-transcript.js` | UI-контроллер загрузки/анализа медиа, сохранённых транскриптов и общей установки слоёв отчёта. |
| `web/messages-en.js` | Английский каталог строк интерфейса по исходным русским ключам. |
| `web/model-trials.js` | Импорт моделей и сравнение двух распознавателей на одной записи. |
| `web/morpheme-graph.js` | Просмотр графа морфем и слогов, блоков синтеза и связанных фрагментов. |
| `web/music-sample.js` | UI выделения и прослушивания фрагмента фоновой музыки для дальнейшей проверки. |
| `web/person-layer.js` | Запрос масок одежды и упаковка исходника/настроек в существующий экспортный контракт. |
| `web/player.js` | Доступный плеер WAV: транспорт, позиция, громкость и жизненный цикл обработчиков. |
| `web/processing.js` | Управление дорожками обработки, шумоподавлением/EQ, запросом обработанного WAV и скачиванием результата. |
| `web/profile-moment-timeline.js` | Общая компактная шкала моментов профиля с маркерами, таймкодами и выборкой по времени. |
| `web/pronunciation.js` | Проверяет формат записей произношения перед отправкой на сервер. |
| `web/reference-live.js` | Черновое распознавание реплик короткими аудиофрагментами во время записи эталона. |
| `web/scene-geometry-tool.js` | Показывает грани, перспективу и ритмы текущего кадра в инструментах анализа. |
| `web/scene-ocr-tool.js` | Показывает текстовые области и свидетельства распознавания поверх исходного кадра. |
| `web/speaker-gaze.js` | Интервалы направления взгляда, их метки/иконки и статистика по спикеру. |
| `web/speaker-label.js` | Единая эффективная метка спикера с учётом редакторских исправлений и смешанных реплик. |
| `web/speaker-profile-dialog.js` | Диалог цифрового профиля спикера: свойства, JSON, взгляд, выражения и переходы ко времени. |
| `web/speaker-profiles.js` | Сборка браузерных профилей и привязок face/speaker для списка, диалога и редакторских действий. |
| `web/spectrum.js` | Расчёт/отрисовка спектральных полос и частотной характеристики эквалайзера. |
| `web/stress-comparison.js` | A/B UI проверок ударения и пилота просодии, подписи и группировка дублей. |
| `web/studio-design.js` | Установка дизайн-профиля и темы, палитра сигналов и фабрики поверхностей плееров. |
| `web/studio-docs.js` | Открывает локальную справку в студии и передаёт ей текущую цветовую схему. |
| `web/studio-icons.js` | SVG-иконки существующего семейства и подсказки для мыши/клавиатуры. |
| `web/studio-mod-fields.js` | Поля настроек модели по схеме и проверка типов значений. |
| `web/studio-model-catalog.js` | Управляет выбором моделей и состоянием каталога студии. |
| `web/studio-model-install.js` | Установка моделей по функциям и вывод прогресса в настройках. |
| `web/studio-mods.js` | Список провайдеров, параметры, доступность и управление. |
| `web/studio-navigation.js` | Одна навигация для desktop-sidebar и native мобильного диалога без дублирования ID. |
| `web/studio-pipeline-model.js` | Проверка зависимостей и раскладка графа обработки. |
| `web/studio-pipeline.js` | Редактируемый граф обработки, управление зависимостями и статусы провайдеров. |
| `web/studio-settings.js` | Страница настроек и действия над сохранёнными материалами через текущие API. |
| `web/studio-shell.js` | Сворачивание sidebar в icon rail, хранение предпочтения и подсказки скрытых подписей. |
| `web/studio-storage.js` | Представление инвентаря хранения, кандидатов очистки и явных операций пользователя. |
| `web/synthesis-setup.js` | Согласует настройки синтеза с доступными локальными голосами. |
| `web/take-audition.js` | Слепое сравнение двух или трёх дублей одной реплики. |
| `web/timeline-intervals.js` | Поиск активных интервалов и выборка сегментов в пределах окна монтажной шкалы. |
| `web/timeline-spectrogram.js` | Спектрограмма на монтажной шкале с исходными таймкодами и пропусками замеров. |
| `web/timeline-waveform.js` | Показывает на шкале измеренные пики звука и оставляет пропуски без данных. |
| `web/tool-names.js` | Общие актуальные имена инструментов WebMCP и моста открытой страницы. |
| `web/transcript-chat.js` | Компактные сообщения расшифровки, сохраняющие исходные действия и подробности анализа. |
| `web/transcript-editor.js` | Редактирование сохранённого транскрипта и отдельных реплик с контролем текущей ревизии. |
| `web/transcript-inspector.js` | Сворачивание и восстановление правой панели расшифровки без удаления исходного video. |
| `web/transcript-ocr-checks.js` | Показ расхождений между расшифровкой и текстом на экране с переходом к кадру. |
| `web/transcript-search.js` | Ищет реплики и открывает их на шкале времени. |
| `web/transcript-srt.js` | Подготовка SRT с исходными таймкодами и выбором письма для китайского текста. |
| `web/trial-player.js` | Воспроизводит пробы одного запуска и перемешивает их для слепого сравнения. |
| `web/trial-workspace.js` | Связывает выбор модели и текущие пробы с обработкой копии звука на экране синтеза. |
| `web/ui-measurement-geometry.js` | Рамки экрана, отступы текста и попарное выравнивание в CSS-пикселях. |
| `web/ui-measurements.js` | Измерение DOM и поиск отображаемых элементов для агентов студии. |
| `web/video-analysis.js` | Чтение потока прогресса, слияние частичных результатов и восстановление состояния анализа. |
| `web/video-color-grid.js` | Показывает измеренную RGB-сетку поверх видео. |
| `web/video-color-palette.js` | Палитра измеренных цветов кадра/предмета и доступные текстовые значения. |
| `web/video-dub.js` | UI перевода и сборки английского дубляжа, состояния задания и выдачи результата. |
| `web/video-evidence.js` | Кандидаты фото лица для реплики, основания Light-ASD и действия прикрепления/удаления подтверждённого фото спикера. |
| `web/video-frame-details.js` | Сведения текущего кадра и панель локальных изменений с переходом к исходному таймкоду. |
| `web/video-frame-difference.js` | Подсвечивает отличия между двумя кадрами. |
| `web/video-frame-inspection.js` | Интерактивные данные кадра и переходы к деталям обнаруженных элементов. |
| `web/video-object-appearance-timeline.js` | Мини-шкала повторных появлений предмета с позициями, интервалами и подсказками времени. |
| `web/video-object-profile.js` | Представление цифрового профиля предмета, исходных меток/уверенности, кадров и склейки прокрутки. |
| `web/video-overlay.js` | Единый план и canvas-отрисовка технического слоя: спикеры, рамки, предметы, реплики и экспорт. |
| `web/video-reference-comparison.js` | Сравнивает выбранные опорные кадры и формирует наблюдение для анализа. |
| `web/video-scene.js` | Просмотр визуального отчёта сцены, OCR/предметов, профилей и переходов к соответствующим кадрам. |
| `web/video-shortcuts.js` | Транспорт video и горячие клавиши с границами времени, исключением полей ввода и модальных окон. |
| `web/video-statistics-chart.js` | Адаптивный SVG-график статистики: дискретные интервалы, точные подсказки и выбор с мыши, клавиатуры или касания; освобождение наблюдателей. |
| `web/video-statistics-view.js` | Нативный диалог статистики с SVG-графиками, точными таблицами и переходом в исходное видео. |
| `web/video-statistics.js` | Агрегация готового отчёта: уникальные профили, слова и измеренные временные ряды без запуска моделей. |
| `web/video-texture-grid.js` | Показывает измеренные направления текстур и локальное дробление сетки поверх видео. |
| `web/video-timeline.js` | Построение и управление многослойной монтажной шкалой: дорожки, seek, масштаб, fit и плотность. |
| `web/video-ui-components.js` | Отображаемые подписи измеренных элементов экранного интерфейса. |
| `web/voice-accent-profiles.js` | Загрузка и прослушивание голосовых образцов для дубляжа с выбором подачи. |
| `web/voice-catalog.js` | Выбор сохранённой версии голоса и показ измерений эталонных записей. |
| `web/voice-enrollment.js` | Показ результатов проверки голоса и сравнение образцов перед сохранением профиля. |
| `web/voice-takes.js` | Прослушивание дублей в общем плеере и выбор нескольких результатов в пределах текущего фильтра. |
| `web/web-mcp.js` | Регистрация браузерных MCP-инструментов для текущей страницы и UI управления подключением. |
