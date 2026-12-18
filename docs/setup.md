# Повторение на своей колонке

## 0. Прежде чем начинать

Это руководство для уже доступной по ADB/SSH Капсулы Мини с установленным
MicroPython и разрешённым доступом к её файлам. Оно **не устанавливает jailbreak,
панель, HAL, Яндекс и не прошивает устройство**. На других моделях/версиях
пути, ABI и результаты могут отличаться. Перед изменениями служб сделайте
бэкап и проверьте, как восстановить работающее состояние.

Штатный `voice-agent` не должен владеть микрофоном при локальном тесте.
Не останавливайте и не перезапускайте его вслепую: на некоторых прошивках
он включает watchdog, из-за которого колонка перезагрузится. Используйте
известный и уже проверенный для вашей системы способ перехода в локальный
режим. В этом проекте нет команды отключения watchdog.

## 1. Модель и ПК

```sh
python -m pip install -r requirements-pc.txt
python tools/verify_model.py
python -m unittest discover -s tests -v
python tools/make_frontend_tables.py frontend-tables.f32
```

Файл таблиц (166 560 байт) не перезаписывается. Модель можно проверить также
путём копирования `/usr/share/voice-agent/model.bin` со своей колонки:

```sh
adb -s DEVICE_SERIAL pull /usr/share/voice-agent/model.bin model-from-device.bin
python tools/verify_model.py model-from-device.bin
```

`DEVICE_SERIAL` — свой ADB serial, например `IP:5555`. Не публикуйте собственные
снимки прошивки, ключи, сетевые адреса, настройки аккаунта или записи голоса.

## 2. Зависимости и сборка для ARM64

На колонке нужны `/usr/bin/micropython` с `ffi` и `uctypes`, glibc,
`/usr/lib/libfftw3f.so.3`. Отдельно нужен `libtensorflowlite_c.so`, совместимый
с моделью и glibc колонки; [источник испытанной сборки и хеши](../THIRD_PARTY.md).
Сначала проверяйте зависимости библиотеки, лицензию и доверие к сборке.

Для нативного фронтенда нужен кросс-компилятор под `aarch64-linux-gnu` и
совместимая библиотека FFTW для линковки. Пример с компилятором и sysroot,
настроенными пользователем:

```sh
aarch64-linux-gnu-gcc -O3 -shared -fPIC src/frontend_native.c \
  -lfftw3f -lm -o libcapsula_frontend.so
```

Если FFTW отсутствует в sysroot, скопируйте **свою** библиотеку с устройства
в отдельную папку сборки и передайте её компилятору как входной файл:

```sh
adb -s DEVICE_SERIAL pull /usr/lib/libfftw3f.so.3 ./libfftw3f-device.so.3
aarch64-linux-gnu-gcc -O3 -shared -fPIC src/frontend_native.c \
  ./libfftw3f-device.so.3 -lm -o libcapsula_frontend.so
```

Для сборки на Windows также можно использовать `zig cc -target
aarch64-linux-gnu.2.17 ...`; проверяйте реальные зависимости и glibc на
устройстве. После компиляции проверьте ELF (`readelf -h/-d/-V`) и нужную
библиотеку `libfftw3f.so.3`. Не заменяйте системные библиотеки.

## 3. Изолированная проверка файла на устройстве

Пример использует `/tmp/local-kws-test`, который исчезнет после перезагрузки.
Укажите свои пути; команды не запускают VK-агент и не обращаются к микрофону.
Не отправляйте на устройство приватные записи, если этому не доверяете.

```sh
adb -s DEVICE_SERIAL shell 'mkdir -p /tmp/local-kws-test'
adb -s DEVICE_SERIAL push src/factory_kws.py /tmp/local-kws-test/
adb -s DEVICE_SERIAL push libcapsula_frontend.so /tmp/local-kws-test/
adb -s DEVICE_SERIAL push frontend-tables.f32 /tmp/local-kws-test/
adb -s DEVICE_SERIAL push libtensorflowlite_c.so /tmp/local-kws-test/
adb -s DEVICE_SERIAL push models/model.bin /tmp/local-kws-test/
```

Запись для теста: моно WAV, PCM signed 16-bit, 16 кГц. Скрипт не
перезаписывает существующий файл:

```sh
python tools/wav_to_pcm.py sample.wav sample.pcm
adb -s DEVICE_SERIAL push sample.pcm /tmp/local-kws-test/
adb -s DEVICE_SERIAL shell 'KWS_MODEL_PATH=/tmp/local-kws-test/model.bin micropython /tmp/local-kws-test/factory_kws.py dryrun-pcm /tmp/local-kws-test/libcapsula_frontend.so /tmp/local-kws-test/frontend-tables.f32 /tmp/local-kws-test/libtensorflowlite_c.so /tmp/local-kws-test/sample.pcm'
```

Режим печатает число блоков и максимальную оценку, не открывает микрофон и не
создаёт запрос ассистенту. Храните и удаляйте свои тестовые записи по своему
усмотрению. Можно также проверить поведение после трёх перезапусков модели
на синтетической тишине, заменив `dryrun-pcm` на `dryrun-restart`.

Для покадровой сверки с ПК доступны `tools/make_frontend_fixture.py`,
`tools/frontend_device_probe.py` и `tools/tflite_device_probe.py`. Не путайте
`kw_loc` с вероятностью слова: сопоставление выходов описано в `design.md`.

## 4. Живой dry-run (только для совместимого capsula-control)

На протестированной системе уже были установлены `/data/capsula-control`,
`micro_hal`, микрофонный helper и локальный `voice_service.py`. Требуются его
актуальный `/tmp/capsula-voice-status.json` со статусом `idle` и отсутствие
активного `voice-agent`. Иной системе понадобится собственный микрофонный слой.

```sh
adb -s DEVICE_SERIAL shell 'MICROPYPATH=/data/capsula-control:/usr/lib/micropython:.frozen KWS_MODEL_PATH=/tmp/local-kws-test/model.bin micropython -X heapsize=16M /tmp/local-kws-test/factory_kws.py dryrun-live /tmp/local-kws-test/libcapsula_frontend.so /tmp/local-kws-test/frontend-tables.f32 /tmp/local-kws-test/libtensorflowlite_c.so 30'
```

Колонка локально слушает 30 секунд и выводит только оценки. Она не сохраняет
аудио и не запускает ассистента в этом режиме. Не выполняйте при активном
конфликтующем захвате микрофона; остановите тест при возникновении конфликта.
Проверяйте отдельно слово и похожие негативы («Мария», обычный разговор,
телевизор, клавиатура) в вашей комнате. Это не полноценная оценка FAR/FRR.

## 5. Интеграция с ассистентом

`worker` и `kws_mic.py` отражают конкретную существующую интеграцию. Они ожидают:

* `/data/capsula-control/kws.enabled`: явный флаг включения;
* `/data/capsula-control/mic.muted`: запрет захвата и детекции;
* `/tmp/capsula-voice.pid`, `/tmp/capsula-voice-status.json` с `state: idle`;
* FIFO `/tmp/capsula-kws.pcm`; перед каждым потоком и после него микрофонный
  процесс посылает маркер `0x55 0xaa` × 320, чтобы сбросить контекст;
* при детекции атомарно создаётся `/tmp/capsula-voice-request`, его обрабатывает
  **ваш** локальный голосовой сервис, после чего микрофон передаётся ASR.

В настоящем примере микрофонный процесс ожидает `micro_hal` из
Capsula-mini-Tools-Lite. При другой архитектуре реализуйте свой источник PCM,
жизненный цикл FIFO и событие, убедитесь в корректной передаче микрофона и
отмене при mute. Не копируйте примеры как автозапуск, пока dry-run и ваш
ассистент не проверены. Наш Яндекс-ассистент является отдельной конфигурацией:
после wake он использует Yandex SpeechKit/LLM/TTS по сети.

Остановить эксперимент — штатно остановить свои процессы и отключить ваш
явный флаг `kws.enabled`; не применять команды к `voice-agent` или разделам
устройства. Показанный `/tmp/local-kws-test` сам исчезнет после перезагрузки.
