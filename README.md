# Нейростенографист

Бесплатная локальная расшифровка речи. Комплект для Windows x64 и Android ARM64/x86_64.

## Скачать и запустить

**Windows:** скачай архив `Neurostenographer-Windows-x64.zip` из [Releases](https://github.com/romanorleanusa-cell/stenka1/releases), распакуй **всю** папку, запусти `Neurostenographer.exe`. Python, регистрация, API-ключи и интернет при работе не нужны. Модели уже лежат в архиве. Перемещать EXE отдельно от папок `models` и `_internal` нельзя.

**Android:** используй [готовый APK исходного автора](https://github.com/Ai-b0ss/nuclear-neurostenographer/releases/download/v0.3.17-eta-playback-final/Neurostenographer-0.3.17-playback-candidate.apk) (636 818 690 байт). SHA-256: `60db53a52ae637eacc21cbff650560d719f5eae7e78fbb92bbf9aabc465ca4c1`. Это оригинальное приложение команды автора, не новая наша сборка. Модели встроены; отдельные аккаунты не нужны. APK не переиздаётся под чужим авторством. Установка: разреши установку из выбранного источника, установи APK, открой «Нейростенограф». Проверка на твоём телефоне ещё нужна.

## Что умеет Windows

- Выбор микрофона и устройства системного звука (колонки/наушники). Запись каждого источника отдельно или обоих вместе; независимые переключатели работают и во время записи. Кнопка «Обновить» перечитывает устройства до начала записи.
- Импорт WAV/FLAC/OGG/MP3, русский и английский языки на выбор.
- GigaAM v3 e2e RNN-T INT8: русский с пунктуацией; Whisper Tiny INT8: английский.
- Nemotron 3 Diarization INT8: говорящие и временные метки, консервативная метка `unknown` при неоднозначности.
- Поиск, исправление текста двойным щелчком, имена говорящих, прослушивание реплики.
- TXT, SRT, JSON; локальная история в `%LOCALAPPDATA%\Neurostenographer`.
- Никакого облачного распознавания и телеметрии в коде приложения.

Это первая самостоятельная Windows-реализация, **не полный перенос Android**: FDDT и автоматическое переключение языка не включены. Запись сначала сохраняется, после «Стоп» начинается расшифровка; живой вывод в процессе записи пока отсутствует. Ограничение Windows — 1 час; реальные часовые файлы ещё не проверялись. M4A/AAC не заявлены. Результат может содержать ошибки и требует просмотра; одновременная речь полностью не восстанавливается.

## Проверено

- Исходный Android APK: SHA-256 совпал с опубликованным автором, внутри найдены GigaAM, Nemotron, Whisper, Silero, FDDT и библиотеки ARM64/x86_64. Физический телефон в этой работе не подключён.
- Windows: настоящая 33-секундная контрольная запись автора, три различённых голоса и экспорт; все сетевые соединения Python запрещены во время теста.
- Тесты обработки таймкодов, перекрытий, целых слов и экспорта.
- Подробный актуальный отчёт после упаковки: `VERIFICATION.md`.

## Разработка и сборка

Python 3.12, Windows x64. Для подготовки нужен интернет, для готового приложения — нет.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-lock.txt
.venv\Scripts\python tools\prepare_models.py
.venv\Scripts\python -m pytest tests -q
.venv\Scripts\python -m PyInstaller --noconfirm --windowed --onedir --name Neurostenographer --collect-all sherpa_onnx --collect-all onnxruntime --collect-all sounddevice --collect-all soundfile --collect-all pyaudiowpatch run.py
Copy-Item models dist\Neurostenographer\models -Recurse
Copy-Item licenses dist\Neurostenographer\licenses -Recurse
```

Модели закреплены по ревизиям Hugging Face; SHA-256 LFS сверяется при загрузке. `models/manifest.json` содержит фактические контрольные суммы. В Git веса, личные записи и ключи не добавляются.

## Источники и права

Идея и Android: [Ai-b0ss/nuclear-neurostenographer](https://github.com/Ai-b0ss/nuclear-neurostenographer), [портфолио автора](https://i99er-igor-portfolio.static.hf.space/cases.html#nuclear). Его исходники изучены локально, но не скопированы в этот репозиторий: общей лицензии на Android-код в изученном дереве не найдено.

Windows-интерфейс, оркестрация, экспорт и тесты созданы отдельно. `neurosteno/nemotron.py` — неизменённый пример Joost Helfers из [Nemotron ONNX](https://huggingface.co/joosthel/Nemotron-3-Diarization-ONNX/tree/4a911fc3ca821b76a99fffd5ce5135bd1efca540), OpenMDW-1.1; лицензия и NOTICE находятся в `licenses`. GigaAM и Whisper — MIT, sherpa-onnx — Apache-2.0, ONNX Runtime — MIT. Условия библиотек и моделей сохраняются отдельно от нашего кода.
