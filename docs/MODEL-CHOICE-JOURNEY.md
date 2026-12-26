# От модели до результата

Граф описывает проверяемые переходы в интерфейсе. Изменение обработчика по умолчанию — отдельное действие в настройках. Для сравнения оно не требуется.

```mermaid
flowchart TD
  A["Синтез · профиль, язык, текст"] --> B{"Модель готова?"}
  B -->|Да| C["Выбрать модели для реплики"]
  B -->|Нет весов| D["Проверить пакет и подтвердить установку"]
  D --> E["Зависимости → веса → проверка"]
  E -->|Ошибка| D
  E -->|Готово| C
  B -->|Нужен другой режим| F["Причина и доступные варианты"]
  F --> C
  C --> G["Проба на одном тексте"]
  G --> H["Дубли · слепое сравнение"]
  G --> S["A/B · одна позиция, волны и выравнивание громкости"]
  S -->|В историю или выбор модели| T["История сравнений в Синтезе"]
  H -->|Показать версии| T
  T -->|Открыть на паузе| S
  T -->|Убрать из истории| V["Дубли остаются в библиотеке"]
  H -->|Выбор| I["Раскрыть модели и открыть дубль в плеере"]
  I -->|Вернуть выбор| H
  H -->|Ни один| A
  J["Настройки · каталог"] --> K{"Откуда файл?"}
  K -->|Hugging Face| L["Выбрать пример или ввести ревизию и SHA-256"]
  K -->|Компьютер| M["Проверить путь и загрузчик"]
  L --> N["Импортировать и проверить файл"]
  M --> N
  N -->|Ошибка| K
  N --> O["Выключенный мод · проверить и разрешить вручную"]
  O -->|Распознавание речи| P["Две модели, запись и проверенный текст"]
  O -->|Другой загрузчик| R["Проверить в соответствующем модуле"]
  P --> Q["Ошибки слов и время по каждому варианту"]
  Q -->|Сменить запись или пару| P
```

Проверяемые инварианты — одинаковый текст для дублей одной группы сравнения, скрытые обозначения до выбора, отсутствие автоматического запуска после установки, сохранение исходных файлов и глобального выбора. При отказе одного кандидата второй результат остаётся видимым.

### Interface language

The globe in the Studio toolbar controls menus independently of the recording, recognition and synthesis language. A fresh workspace follows the browser language when available and otherwise uses English. A saved choice follows the workspace across local ports. A link with `?ui=en` or `?ui=ru` can override the presentation for that visit.

1. Open **Settings → Languages → Language packs**. Choose **Download template** or try the [partial German example](language-pack.de.json).
2. Save the JSON as UTF-8. Set `locale` to a canonical language tag such as `de`, `pt-BR` or `zh-Hant` and `name` to the language's own name. Keep the Russian keys in `messages`. Translate their English values and preserve numbered arguments such as `{0}`. You may omit any messages you have not translated.
3. Choose **Add JSON file…** and select the language in the menu above. Confirm before switching if the Studio warns of unsaved work. Missing translations fall back to English. Use the globe to return to English or Russian at any time.
4. Download a backup before replacing or removing a pack. Importing the same tag offers to replace the entire dictionary. Changing the active dictionary reloads the page.

Limits per workspace are ten custom languages, 1 MiB per file and 6,000 entries per pack. The built-in codes `ru` and `en` are reserved. Import only translations you trust because they can change action labels. The native macOS windows, built-in wiki and speech models use separate language resources.
