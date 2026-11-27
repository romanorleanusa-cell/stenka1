# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1
# Continuous orchestration based on Joost Helfers' Nemotron ONNX reference,
# Copyright 2026 Joost Helfers. See licenses/Nemotron-NOTICE.txt and LICENSE.
"""One diarization session, preserving the speaker cache until true EOF.

Model steps and front-end frames follow the reference offline loop. Reader blocks
are transport only: they do not reset voices, zero-pad artificial boundaries,
or drop the model's right context. PCM and features stay bounded in memory.
"""
import numpy as np
from .media import RATE, Cancelled
from .nemotron import NumpySpeakerCache, sigmoid


class ContinuousDiarizer:
    def __init__(self, backend):
        self.backend = backend

    def segments(self, source, cancel):
        backend = self.backend
        factor = backend.subsampling_factor
        hop = 160
        cache = NumpySpeakerCache(backend.constants, backend.fifo_length,
                                  backend.speaker_cache_update_period)
        pending = np.empty(0, np.float32)
        buffer_start = 0
        seen = 0
        cursor = 0  # encoder frames; never reset at a reader boundary

        def advance(eof):
            nonlocal pending, buffer_start, cursor
            mel_total = 1 + seen // hop
            embeds_total = (mel_total + factor - 1) // factor
            while cursor < embeds_total:
                if cancel.is_set():
                    raise Cancelled()
                end = min(cursor + backend.chunk_length, embeds_total) if eof else cursor + backend.chunk_length
                mel_start = cursor * factor
                mel_end = min((end + backend.chunk_right_context) * factor, mel_total) if eof else (end + backend.chunk_right_context) * factor
                raw_start = mel_start * hop - 256
                raw_end = (mel_end - 1) * hop + 256
                if not eof and raw_end > seen:
                    break
                lookback = raw_start - 1
                real_start = max(0, lookback)
                real_end = min(seen, raw_end)
                wave = pending[real_start - buffer_start:real_end - buffer_start]
                if lookback >= 0:
                    emphasized = wave[1:] - .97 * wave[:-1]
                    content_start = raw_start
                else:
                    emphasized = wave.copy()
                    emphasized[1:] -= .97 * wave[:-1]
                    content_start = 0
                emphasized = np.pad(emphasized, (content_start - raw_start, raw_end - real_end))
                (mel,) = backend.preprocessor_core.run(None, {'preemphasized': emphasized[None, :]})
                mel = mel[:, :mel_end - mel_start].copy()
                if eof and mel_end == mel_total:
                    mel[:, -1] = 0
                valid = min(mel_end, mel_total - 1) - mel_start if eof else mel_end - mel_start
                context = cache.get_embeds()
                context_length = context.shape[1]
                logits, embeds = backend.run_chunk(mel, max(0, valid), context)
                cache.update(embeds, logits, end - cursor)
                count = min(end * factor, mel_total) - mel_start if eof else (end - cursor) * factor
                probs = sigmoid(logits[:, context_length * factor:context_length * factor + count])
                a = mel_start * hop
                b = min(end * factor * hop, seen)
                pcm = pending[a - buffer_start:b - buffer_start].copy()
                yield a / RATE, pcm, probs
                cursor = end
                # Retain the real pre-emphasis/STFT history for the next step.
                keep = max(0, cursor * factor * hop - 257)
                pending = pending[keep - buffer_start:].copy()
                buffer_start = keep

        for offset, wave in source:
            if round(offset * RATE) != seen:
                raise ValueError('Нарушена непрерывность звуковой дорожки.')
            pending = np.concatenate((pending, wave))
            seen += len(wave)
            yield from advance(False)
        if seen:
            if seen<RATE:
                probs=backend.diarize(np.pad(pending,(0,RATE-seen)),sample_rate=RATE)
                yield 0,pending,probs[:,:1+seen//hop]
            else:
                yield from advance(True)


def batches(segments, seconds):
    """Bound ASR work while keeping already inferred, globally stable speaker IDs."""
    audio, probabilities = [], []
    offset = 0
    count = 0
    for start, wave, probs in segments:
        if not len(wave):
            if audio:probabilities.append(probs)
            continue
        if not audio:
            offset = start
        audio.append(wave)
        probabilities.append(probs)
        count += len(wave)
        if count >= seconds * RATE:
            yield offset, np.concatenate(audio), np.concatenate(probabilities, axis=1)
            audio, probabilities, count = [], [], 0
    if audio:
        yield offset, np.concatenate(audio), np.concatenate(probabilities, axis=1)
