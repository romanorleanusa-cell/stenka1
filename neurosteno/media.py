"""Bounded-memory local media decoding. Video is never loaded or copied in full."""
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

RATE = 16000
CHUNK_SECONDS = 180
NO_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0)


class Cancelled(Exception):
    pass


def tool_path(name):
    base = Path(sys.executable).parent if getattr(sys, 'frozen', False) else Path(__file__).resolve().parents[1]
    path = base / 'vendor' / 'ffmpeg' / (name + ('.exe' if os.name == 'nt' else ''))
    if not path.is_file():
        raise FileNotFoundError('В комплекте приложения отсутствует ' + name + '. Переустанови всю папку приложения.')
    return str(path)


def local_path(path):
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError('Файл не найден: ' + str(path))
    return str(path)


def popen(command):
    return subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, creationflags=NO_WINDOW)


def stop_process(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=3)


def communicate(proc, cancel, timeout=60):
    started = time.monotonic()
    try:
        while True:
            if cancel.is_set():
                raise Cancelled()
            if time.monotonic() - started > timeout:
                raise ValueError('Не удалось прочитать медиаданные за отведённое время. Возможно, файл повреждён.')
            try:
                return proc.communicate(timeout=.1)
            except subprocess.TimeoutExpired:
                continue
    finally:
        stop_process(proc)
        proc.stdout.close()
        proc.stderr.close()


@dataclass(frozen=True)
class MediaInfo:
    duration: float | None
    size: int


def probe(path, cancel):
    path = local_path(path)
    proc = popen([tool_path('ffprobe'), '-v', 'error', '-protocol_whitelist', 'file,pipe',
                  '-select_streams', 'a:0', '-show_entries', 'format=duration:stream=duration',
                  '-of', 'json', path])
    data, error = communicate(proc, cancel)
    if proc.returncode:
        raise ValueError('Не удалось открыть аудио или видео. ' + error.decode('utf-8', errors='replace')[-1500:])
    meta = json.loads(data)
    streams = meta.get('streams', [])
    if not streams:
        raise ValueError('В выбранном файле нет звуковой дорожки.')
    duration = None
    for value in (meta.get('format', {}).get('duration'), streams[0].get('duration')):
        try:
            parsed = float(value)
            if math.isfinite(parsed) and parsed > 0:
                duration = parsed
                break
        except (TypeError, ValueError):
            pass
    return MediaInfo(duration, Path(path).stat().st_size)


def quiet_cut(samples, maximum):
    """Prefer a quiet 20-ms boundary near the end; never skip or duplicate samples."""
    if maximum < RATE * 2:
        return maximum
    start = maximum - RATE * 2
    region = samples[start:maximum]
    energies = np.mean(np.abs(region.reshape(-1, 320)), axis=1)
    index = len(energies) - 1 - int(np.argmin(energies[::-1]))
    return start + (index + 1) * 320


class MediaReader:
    def __init__(self, path, cancel, chunk_seconds=CHUNK_SECONDS):
        self.path = local_path(path)
        self.cancel = cancel
        self.maximum = round(chunk_seconds * RATE)
        if self.maximum <= 0 or self.maximum % 320:
            raise ValueError('Длина части должна быть положительной и кратной 20 мс.')
        self.finished = threading.Event()
        self.packets = queue.Queue(maxsize=1)
        self.errors = deque(maxlen=16)
        self.proc = None

    def __enter__(self):
        if self.cancel.is_set():
            raise Cancelled()
        self.proc = popen([tool_path('ffmpeg'), '-nostdin', '-hide_banner', '-loglevel', 'error',
                           '-protocol_whitelist', 'file,pipe', '-i', self.path,
                           '-map', '0:a:0', '-vn', '-sn', '-dn', '-ac', '1', '-ar', str(RATE),
                           '-f', 'f32le', '-acodec', 'pcm_f32le', 'pipe:1'])

        def offer(packet):
            while not self.finished.is_set():
                try:
                    self.packets.put(packet, timeout=.1)
                    return
                except queue.Full:
                    continue

        def read_audio():
            try:
                while not self.finished.is_set():
                    data = self.proc.stdout.read(self.maximum * 4)
                    if not data:
                        break
                    offer(data)
                offer(None)
            except Exception as exc:
                if not self.finished.is_set():
                    offer(exc)

        def read_errors():
            try:
                while data := self.proc.stderr.read(4096):
                    self.errors.append(data)
            except (OSError, ValueError):
                pass

        self.audio_thread = threading.Thread(target=read_audio, daemon=True)
        self.error_thread = threading.Thread(target=read_errors, daemon=True)
        self.audio_thread.start()
        self.error_thread.start()
        return self

    def __iter__(self):
        pending = np.empty(0, np.float32)
        offset = 0
        while True:
            if self.cancel.is_set():
                raise Cancelled()
            try:
                data = self.packets.get(timeout=.1)
            except queue.Empty:
                continue
            if isinstance(data, Exception):
                raise data
            if data is None:
                self.proc.wait(timeout=10)
                self.error_thread.join(timeout=1)
                if self.proc.returncode:
                    error = b''.join(self.errors).decode('utf-8', errors='replace')
                    raise ValueError('Ошибка чтения звуковой дорожки: ' + error[-1500:])
                if len(pending):
                    yield offset / RATE, pending
                break
            if len(data) % 4:
                raise ValueError('Получены неполные аудиоданные.')
            pending = np.concatenate((pending, np.frombuffer(data, dtype='<f4')))
            while len(pending) >= self.maximum:
                end = quiet_cut(pending, self.maximum)
                yield offset / RATE, pending[:end].copy()
                pending = pending[end:].copy()
                offset += end

    def __exit__(self, *_):
        self.finished.set()
        stop_process(self.proc)
        self.audio_thread.join(timeout=3)
        self.error_thread.join(timeout=3)
        self.proc.stdout.close()
        self.proc.stderr.close()


def excerpt(path, start, duration, cancel):
    proc = popen([tool_path('ffmpeg'), '-nostdin', '-hide_banner', '-loglevel', 'error',
                  '-protocol_whitelist', 'file,pipe', '-ss', str(max(0, start)), '-i', local_path(path),
                  '-t', str(min(120, max(.01, duration))), '-map', '0:a:0', '-vn', '-sn', '-dn',
                  '-ac', '1', '-ar', str(RATE), '-f', 'f32le', 'pipe:1'])
    data, error = communicate(proc, cancel)
    if proc.returncode:
        raise ValueError('Не удалось прослушать фрагмент: ' + error.decode('utf-8', errors='replace')[-1000:])
    return np.frombuffer(data, dtype='<f4').copy()
