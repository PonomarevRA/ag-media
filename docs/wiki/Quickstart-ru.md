# Быстрый старт для анализа видео и расшифровки речи с Whisper

[English](Quickstart.md) · [Все разделы](Home-ru.md) · [AG Media Studio](../../README.ru.md) · [Скачать](https://github.com/PonomarevRA/ag-media/releases/latest)

## Первая запись в приложении

- Установите сборку для своей системы. В настройках проверьте доступность Whisper и моделей для выбранных слоёв.
- Откройте «Анализ» и выберите короткий ролик с речью и надписью в кадре. Включите расшифровку и анализ сцены с текстом и предметами.
- Дождитесь завершения выбранных этапов. Выберите реплику, прослушайте звук и сравните распознанную надпись с исходным кадром. Откройте дорожку на шкале времени, чтобы увидеть подробности.

## Расшифровка из исходников

Выполните команду из корня проекта с Python 3.12 или новее. В Windows замените `python3` на `py -3`. При первом запуске загрузится Whisper Base. В macOS можно использовать Homebrew. В Windows и Linux сначала добавьте FFmpeg и whisper.cpp в PATH.

```text
python3 -m voice_studio.app.first_run
```

## Деморежим из исходников на macOS или Linux

Нужен Python 3.12 или новее. Выполните команды для своей системы в корне проекта и откройте `http://127.0.0.1:8767/`. В деморежиме звучат тестовые сигналы.

```text
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-core.txt
.venv/bin/python ag_media_studio.py --demo --port 8767
```

## Деморежим в Windows PowerShell

```text
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-core.txt
.\.venv\Scripts\python.exe ag_media_studio.py --demo --port 8767
```

## Что изменилось в имени

| Поверхность | Текущее поведение |
| --- | --- |
| Продукт и сервер MCP | `ag-media-studio` |
| Новые launcher-файлы | `ag_media_studio.py`, `ag_media_studio_mcp.py` |
| Каталог проекта | Имя каталога можно выбрать при клонировании или распаковке |
| Старые launcher-файлы | `server.py` и `voice_mcp.py` продолжают работать |
| Внутренний Python-пакет | `voice_studio` сохранён, чтобы не сломать импорты и worker-команды |
| Веса, зависимости и настройки | Исторические папки `Voice Studio`, переменные `VOICE_*` и ключи браузера сохранены |

Для рабочей студии убери `--demo` и выбери внешний каталог через `--data`. Навыки агентов и настройка MCP описаны в `docs/AGENT-SETUP.md` и `skills/README.md` в репозитории.

- [Данные и модели](Models-and-storage-ru.md)
- [Интерфейс](Interface-ru.md)
