"""Windows WASAPI capture: independent microphone and output loopback streams."""
import math
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import pyaudiowpatch as pa

RATE = 16000
BLOCK = 320


@dataclass(frozen=True)
class Device:
    index: int
    name: str
    rate: int
    channels: int
    kind: str
    default: bool = False


def list_devices():
    with pa.PyAudio() as audio:
        api = audio.get_host_api_info_by_type(pa.paWASAPI)
        try:
            default_loop = audio.get_default_wasapi_loopback()['index']
        except (OSError, LookupError):
            default_loop = -1
        devices = []
        for d in audio.get_device_info_generator():
            if d['hostApi'] != api['index'] or d['maxInputChannels'] <= 0:
                continue
            loop = d.get('isLoopbackDevice', False)
            devices.append(Device(d['index'], d['name'], int(d['defaultSampleRate']),
                                  int(d['maxInputChannels']), 'system' if loop else 'mic',
                                  d['index'] == (default_loop if loop else api['defaultInputDevice'])))
        return devices


def mono_resample(data, channels, rate):
    samples = np.frombuffer(data, dtype=np.float32).reshape(-1, channels).mean(axis=1)
    if rate != RATE:
        divisor = math.gcd(rate, RATE)
        samples = resample_poly(samples, RATE // divisor, rate // divisor)
    return np.asarray(samples, dtype=np.float32)


class TimelineMixer:
    """Bounded pending blocks on one wall-clock timeline; missing sources mean silence."""
    def __init__(self, sink):
        self.sink = sink
        self.position = 0
        self.pending = {}

    def add(self, start, samples):
        offset = max(0, self.position - start, -start)
        start += offset
        samples = samples[offset:]
        while len(samples):
            block_id, inside = divmod(start, BLOCK)
            count = min(len(samples), BLOCK - inside)
            block = self.pending.setdefault(block_id, np.zeros(BLOCK, np.float32))
            block[inside:inside + count] += samples[:count]
            start += count
            samples = samples[count:]

    def flush(self, until, final=False):
        until = max(self.position, int(until))
        if not final:
            until = until // BLOCK * BLOCK
        while self.position < until:
            block_id = self.position // BLOCK
            count = min(BLOCK, until - self.position)
            samples = self.pending.pop(block_id, np.zeros(BLOCK, np.float32))
            self.sink.write(np.clip(samples[:count], -1, 1))
            self.position += count


class Recorder:
    def __init__(self, path, devices):
        self.path = Path(path)
        self.devices = devices
        self.streams = {}
        self.cursors = {}
        self.error = None
        self.audio = None
        self.worker = None
        self.packets = queue.Queue(maxsize=1000)
        self.epoch = 0
        self.closing = False

    def start(self, enabled):
        if not any(enabled.values()):
            raise ValueError('Включи микрофон или звук компьютера.')
        self.audio = pa.PyAudio()
        self.epoch = time.monotonic()
        try:
            # Open selected streams before starting the disk worker. Roll back all on failure.
            for kind, value in enabled.items():
                if value:
                    self.set_enabled(kind, True)
            self.worker = threading.Thread(target=self._write, daemon=True)
            self.worker.start()
        except Exception:
            self.stop()
            raise

    def set_enabled(self, kind, enabled):
        if not enabled:
            stream = self.streams.pop(kind, None)
            if stream:
                stream.stop_stream()
                stream.close()
            self.cursors.pop(kind, None)
            return
        if kind in self.streams:
            return
        device = self.devices.get(kind)
        if device is None:
            raise ValueError('Не найден источник: ' + ('микрофон' if kind == 'mic' else 'звук компьютера'))
        current = self.audio.get_device_info_by_index(device.index)
        if current['name'] != device.name:
            raise ValueError('Список устройств изменился. Останови запись и нажми «Обновить».')
        frames = device.rate // 50  # 20 ms; standard 44.1/48 kHz map exactly to 320 samples.

        def callback(data, count, timing, flags):
            try:
                if flags:
                    self.error = 'Потеря аудиоданных в источнике «' + device.name + '».'
                samples = mono_resample(data, device.channels, device.rate)
                # PortAudio ADC/current time share a clock. Some loopback drivers return 0.
                now = time.monotonic()
                adc = timing.get('input_buffer_adc_time', 0)
                current_time = timing.get('current_time', 0)
                age = current_time - adc
                elapsed = now - self.epoch - (age if adc > 0 and 0 <= age < 2 else count / device.rate)
                start = round(elapsed * RATE)
                cursor = self.cursors.get(kind)
                if cursor is not None and abs(start - cursor) < RATE * .08:
                    start = cursor
                self.cursors[kind] = start + len(samples)
                gain = .5 if len(self.streams) > 1 else 1.0
                self.packets.put_nowait((start, samples * gain))
            except Exception as exc:
                self.error = 'Ошибка записи: ' + str(exc)
                return (None, pa.paAbort)
            return (None, pa.paContinue)

        stream = self.audio.open(format=pa.paFloat32, channels=device.channels,
                                 rate=device.rate, input=True, input_device_index=device.index,
                                 frames_per_buffer=frames, stream_callback=callback, start=False)
        self.streams[kind] = stream
        try:
            stream.start_stream()
        except Exception:
            self.streams.pop(kind, None)
            stream.close()
            raise

    def _write(self):
        try:
            with sf.SoundFile(self.path, 'w', samplerate=RATE, channels=1, subtype='PCM_16') as sink:
                mixer = TimelineMixer(sink)
                while True:
                    try:
                        packet = self.packets.get(timeout=.02)
                    except queue.Empty:
                        packet = False
                    if packet is None:
                        mixer.flush(self.end_frame, final=True)
                        break
                    if packet is not False:
                        mixer.add(*packet)
                    # Hold 350 ms for callback jitter; wall time still advances during silence.
                    limit = self.end_frame if self.closing else (time.monotonic() - self.epoch - .35) * RATE
                    mixer.flush(limit)
        except Exception as exc:
            self.error = 'Не удалось сохранить запись: ' + str(exc)

    def stop(self):
        if self.closing:
            return
        self.closing = True
        self.end_frame = max(0, round((time.monotonic() - self.epoch) * RATE))
        failures = []
        for kind in list(self.streams):
            try:
                self.set_enabled(kind, False)
            except Exception as exc:
                failures.append(str(exc))
        if self.worker:
            while self.worker.is_alive():
                try:
                    self.packets.put(None, timeout=.1)
                    break
                except queue.Full:
                    continue
            self.worker.join(timeout=5)
            if self.worker.is_alive():
                failures.append('Не удалось завершить сохранение файла.')
        if self.audio:
            self.audio.terminate()
            self.audio = None
        if failures:
            self.error = '; '.join(failures)
