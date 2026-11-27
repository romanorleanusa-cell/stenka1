#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1
# Copyright 2026 Joost Helfers
"""Offline speaker diarization with the ONNX export of nvidia/Nemotron-3-Diarization.

numpy + onnxruntime + soundfile only -- no torch. Runs `preprocessor_core.onnx` over the
whole file in bounded-memory windows (`OnnxDiarizer.log_mel`), then re-plays
`Nemotron3DiarizationForAudioFrameClassification.forward`'s
offline chunking loop (transformers `modeling_nemotron3_diarization.py:781-812`) by calling
`model.onnx` once per 30.4 s chunk, threading a numpy port of
`Nemotron3DiarizationSpeakerCache` between calls exactly as the torch loop threads the torch
one. The geometry this mirrors and the reasoning behind the graph split are in this
package's own `docs/RESULTS.md` and `scripts/README.md`.

Usage:
    python diarize.py in.wav --out out.rttm [--probs out.npy] [--threads N] [--model model.onnx]

This is the release copy: paths default to files alongside this script (`preprocessor_core.onnx`,
`model.onnx`, `model.int8.onnx`, `constants.npz`), and both the CLI's `--model` and the
`OnnxDiarizer` class default to the int8 graph (`model.int8.onnx`) -- see README.md's
"Accuracy" and "Limitations" sections for what that trades off. Pass `model.onnx` for fp32.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf

SAMPLE_RATE = 16000
HOP_LENGTH = 160
N_FFT = 512
PREEMPHASIS = 0.97
FRAME_DURATION = HOP_LENGTH / SAMPLE_RATE  # 0.01 s/mel-frame
THRESHOLD = 0.5
# Bounds preprocessor_core.onnx's per-call STFT buffer to ~60 s of audio regardless of file
# length: peak RSS was 3.4 GB on a 50-minute file when the whole waveform went through
# preprocessor.onnx in one call (its STFT decomposition scales with input length); this is
# the fix (see OnnxDiarizer.log_mel).
LOG_MEL_WINDOW_FRAMES = 6000

ONNX_DIR = Path(__file__).parent  # release layout: graphs sit alongside this script


MAX_PLAUSIBLE_CHANNELS = 8  # generous: real recordings essentially never exceed this


def prepare_waveform(waveform: np.ndarray, sample_rate: int) -> np.ndarray:
    """Validates `sample_rate` (every frame-rate constant downstream is hard-coded to
    `SAMPLE_RATE`, so silently accepting the wrong rate would produce plausible-looking
    garbage, not an error) and downmixes multi-channel audio to mono. Shared by
    `OnnxDiarizer.diarize` and the CLI, so both give the same protection rather than the CLI
    checking and the Python API trusting the caller.

    A 2-D array is assumed to be `soundfile`'s own `(frames, channels)` layout (what
    `sf.read(...)` returns, and what this module's docstrings and README examples all use) --
    *not* the `(channels, frames)` layout some other libraries (and raw numpy code) produce.
    Silently averaging the wrong axis of a channels-first array would happily "downmix" tens
    of thousands of fake channels down to a couple of samples' worth of mush, no error at
    all. `shape[1] > MAX_PLAUSIBLE_CHANNELS` is essentially always a channels-first array by
    mistake, not a real recording with that many channels, so it raises instead of guessing.
    """
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"expected {SAMPLE_RATE} Hz, got {sample_rate} Hz -- resample before calling diarize()")
    waveform = np.asarray(waveform)
    if waveform.ndim == 2:
        if waveform.shape[1] > MAX_PLAUSIBLE_CHANNELS:
            raise ValueError(
                f"got a 2-D array of shape {waveform.shape}. Expected one of: mono, 1-D "
                f"(samples,); or multi-channel, 2-D (samples, channels) with channels as the "
                f"*second* axis -- soundfile's own layout, sf.read(...)'s default -- and no "
                f"more than {MAX_PLAUSIBLE_CHANNELS} of them. This array's second axis is "
                f"{waveform.shape[1]}, which is either a real recording with more channels "
                f"than that (not supported), or a (channels, samples) array that needs "
                f"transposing to (samples, channels) first"
            )
        waveform = waveform.mean(axis=1)  # soundfile's (frames, channels) convention
    elif waveform.ndim != 1:
        raise ValueError(f"expected mono (1-D) or multi-channel (2-D, frames x channels) audio, got shape {waveform.shape}")
    return waveform


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid. `np.where(x >= 0, 1/(1+exp(-x)), exp(x)/(1+exp(x)))`
    looks stable but isn't: numpy evaluates both branch expressions eagerly over the whole
    array before selecting, so `exp(x)` still overflows (a harmless but noisy
    `RuntimeWarning`, hit on real logits from TS3006d) wherever `x` is large and positive,
    even though that branch is discarded there. `exp(-|x|)` is never more than 1, so this
    formulation never overflows in either branch."""
    z = np.exp(-np.abs(x))
    return np.where(x >= 0, 1.0 / (1.0 + z), z / (1.0 + z))


def stable_topk_indices(scores: np.ndarray, k: int, axis: int) -> np.ndarray:
    """Indices of the `k` largest entries along `axis`, ties broken toward the lower index.

    `torch.topk`'s docs say ties return "the indices of the first occurrence", but that is
    *not* what CPU `torch.topk(..., sorted=False)` actually does: probed directly against
    quantized-score fixtures (development test suite, not shipped in this package),
    `torch.topk(torch.tensor([[3.,3.,3.,3.,3.]]), 3)` returns indices
    `[2, 4, 3]`, not `[0, 1, 2]` -- its internal selection algorithm's tie order isn't a
    simple function of index at all, and isn't reproduced here. This function instead picks
    the lowest-index tied candidates (a stable sort of the negated scores keeps equal-valued
    entries in ascending-index order), which is deterministic and matches torch exactly
    whenever there are no ties, but can pick a different frame among score ties than torch
    does. `_boost_scores` and `_compress` are the two callers; a tie there only changes
    *which* equally-scored frame is kept, never how many are, so the effect on end-to-end
    output is a rare frame-level RTTM boundary shift, not a systematic bias -- see the
    Phase 1 "2-minute clip" vs. full-17.5-minute-file parity numbers in the export report for
    how small this stays in practice (full parity chasing exact tie order is Phase 2 work).
    """
    order = np.argsort(-scores, axis=axis, kind="stable")
    return np.take(order, np.arange(k), axis=axis)


class RecordedTopK:
    """Teacher-forcing: replays a sequence of `torch.topk` index arrays recorded from a real
    torch run (`scripts/reference_record_topk.py`), in call order, instead of computing our
    own tie-break.

    The teacher-forced end-to-end check this exists for (see README.md's "Parity with
    PyTorch") exists because free-running parity is bounded by real score ties torch's CPU
    `topk` breaks in an order
    `stable_topk_indices` doesn't reproduce (see its docstring): teacher-forcing removes that
    one degree of freedom so every other part of the port (score formula, boost budgets,
    compress bookkeeping, the two ONNX graphs) can be checked to a tight tolerance on its own.
    Calls are consumed strictly in order -- `_boost_scores`'s two calls (strong boost, then
    weak boost) and then `_compress`'s own top-k call, once per `update()` that compresses --
    exactly the order `scripts/reference_record_topk.py` records them in.
    """

    def __init__(self, recorded_indices: list[np.ndarray]):
        self._queue = list(recorded_indices)
        self._position = 0

    def __call__(self, scores: np.ndarray, k: int, axis: int) -> np.ndarray:
        if self._position >= len(self._queue):
            raise IndexError(
                f"teacher-forcing ran out of recorded topk calls at position {self._position} "
                f"(recording has {len(self._queue)}) -- was it made for this exact file/config?"
            )
        idx = self._queue[self._position]
        self._position += 1
        if idx.shape[axis] != k or idx.shape[0] != scores.shape[0]:
            raise ValueError(f"recorded topk call {self._position - 1} has shape {idx.shape}, expected k={k} on axis {axis}")
        return idx

    @property
    def exhausted(self) -> bool:
        return self._position >= len(self._queue)

    @property
    def remaining(self) -> int:
        return len(self._queue) - self._position


class NumpySpeakerCache:
    """Line-by-line numpy port of `Nemotron3DiarizationSpeakerCache`
    (transformers/models/nemotron3_diarization/modeling_nemotron3_diarization.py:54-247).

    Unlike the torch original, the fixed-size `embeds`/`probs`/`fifo` buffers are allocated
    eagerly in `__init__` rather than lazily on first use -- `hidden_size` is a known export
    constant here, so there is no shape to discover from the first call, and the buffers are
    all zero-filled either way until their valid prefix (`num_cache_frames`/`num_fifo_frames`)
    is written.
    """

    def __init__(
        self,
        constants: dict,
        fifo_length: int,
        speaker_cache_update_period: int,
        topk_fn=stable_topk_indices,
    ):
        self._topk_fn = topk_fn
        self.hidden_size = int(constants["hidden_size"])
        self.num_speakers = int(constants["num_speakers"])
        self.subsampling_factor = int(constants["subsampling_factor"])
        self.speaker_cache_length = int(constants["speaker_cache_length"])
        self.num_silence_frames = int(constants["speaker_cache_silence_frames_per_speaker"])
        self.prediction_score_threshold = float(constants["prediction_score_threshold"])
        self.latest_frames_score_boost = float(constants["latest_frames_score_boost"])
        self.silence_embeds = constants["silence_embeds"].astype(np.float32)

        self.fifo_length = fifo_length
        self.speaker_cache_update_period = speaker_cache_update_period

        budget = self.speaker_cache_length // self.num_speakers - self.num_silence_frames
        self.min_positive_scores = math.floor(budget * float(constants["min_positive_scores_rate"]))
        self.num_strong_boosted_frames = math.floor(budget * float(constants["strong_boost_rate"]))
        self.num_weak_boosted_frames = math.floor(budget * float(constants["weak_boost_rate"]))

        self.embeds = np.zeros((1, self.speaker_cache_length, self.hidden_size), dtype=np.float32)
        self.probs = np.zeros((1, self.speaker_cache_length, self.num_speakers), dtype=np.float32)
        self.fifo = np.zeros((1, self.fifo_length, self.hidden_size), dtype=np.float32)
        self.num_cache_frames = 0
        self.num_fifo_frames = 0
        self.is_compressed = False

    def get_embeds(self) -> np.ndarray:
        return np.concatenate([self.embeds[:, : self.num_cache_frames], self.fifo[:, : self.num_fifo_frames]], axis=1)

    def _pool_probs(self, logits: np.ndarray) -> np.ndarray:
        """Speaker probabilities at the encoder frame rate (`avg_pool1d(kernel=stride=8)`)."""
        factor = self.subsampling_factor
        probs = sigmoid(logits)
        batch, num_frames, num_speakers = probs.shape
        # num_frames is always a multiple of `factor`: it comes straight out of model.onnx,
        # whose output length is (context_len + chunk_encoder_frames) * subsampling_factor.
        pooled = probs.reshape(batch, num_frames // factor, factor, num_speakers).mean(axis=2)
        return pooled.astype(self.probs.dtype)

    def _num_popped_frames(self, num_fifo_frames: int) -> int:
        if num_fifo_frames <= self.fifo_length:
            return 0
        num_popped = max(self.speaker_cache_update_period, num_fifo_frames - self.fifo_length)
        return min(num_popped, num_fifo_frames)

    def update(self, chunk_input_embeds: np.ndarray, chunk_logits: np.ndarray, num_chunk_frames: int):
        """Pushes a processed chunk into the FIFO, moving frames into the speaker cache once
        it overflows -- see `Nemotron3DiarizationSpeakerCache.update` for the argument
        semantics this mirrors 1:1."""
        num_cache_frames, num_fifo_frames = self.num_cache_frames, self.num_fifo_frames
        probs = self._pool_probs(chunk_logits)

        chunk_start = num_cache_frames + num_fifo_frames
        chunk_embeds = chunk_input_embeds[:, chunk_start : chunk_start + num_chunk_frames]
        fifo_embeds = np.concatenate([self.fifo[:, :num_fifo_frames], chunk_embeds], axis=1)

        num_popped = self._num_popped_frames(fifo_embeds.shape[1])
        if num_popped:
            fifo_probs = probs[:, num_cache_frames : num_cache_frames + fifo_embeds.shape[1]]
            stored_probs = self.probs[:, :num_cache_frames] if self.is_compressed else probs[:, :num_cache_frames]
            cache_embeds = np.concatenate([self.embeds[:, :num_cache_frames], fifo_embeds[:, :num_popped]], axis=1)
            cache_probs = np.concatenate([stored_probs, fifo_probs[:, :num_popped]], axis=1)
            fifo_embeds = fifo_embeds[:, num_popped:]

            if cache_embeds.shape[1] > self.speaker_cache_length:
                cache_embeds, cache_probs = self._compress(cache_embeds, cache_probs)
                self.is_compressed = True
            self.num_cache_frames = cache_embeds.shape[1]

            self.embeds[:, : self.num_cache_frames] = cache_embeds
            self.probs[:, : self.num_cache_frames] = cache_probs

        self.num_fifo_frames = fifo_embeds.shape[1]
        self.fifo[:, : self.num_fifo_frames] = fifo_embeds

    def _get_frame_scores(self, probs: np.ndarray) -> np.ndarray:
        threshold = self.prediction_score_threshold
        log_probs = np.log(np.clip(probs, threshold, None))
        log_complements = np.log(np.clip(1.0 - probs, threshold, None))

        scores = log_probs - log_complements + log_complements.sum(axis=-1, keepdims=True) - math.log(0.5)

        is_speech = probs > 0.5
        scores = np.where(is_speech, scores, -np.inf)
        is_positive = scores > 0
        has_enough_positive = is_positive.sum(axis=1, keepdims=True) >= self.min_positive_scores
        scores = np.where(~is_positive & is_speech & has_enough_positive, -np.inf, scores)
        return scores

    def _boost_scores(self, scores: np.ndarray, num_boosted: int, boost: float) -> np.ndarray:
        if num_boosted <= 0:
            return scores
        topk_idx = self._topk_fn(scores, num_boosted, axis=1)
        scores = scores.copy()
        boosted = np.take_along_axis(scores, topk_idx, axis=1) + boost
        np.put_along_axis(scores, topk_idx, boosted, axis=1)
        return scores

    def _compress(self, embeds: np.ndarray, probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Keeps the `speaker_cache_length` most important frames -- see
        `Nemotron3DiarizationSpeakerCache._compress` for the score policy this mirrors."""
        batch_size, num_frames, num_speakers = probs.shape

        scores = self._get_frame_scores(probs)
        # frames beyond the cache capacity are the ones popped from fifo
        scores = scores.copy()
        scores[:, self.speaker_cache_length :] += self.latest_frames_score_boost

        scores = self._boost_scores(scores, self.num_strong_boosted_frames, boost=-2.0 * math.log(0.5))
        scores = self._boost_scores(scores, self.num_weak_boosted_frames, boost=-math.log(0.5))
        scores = np.pad(scores, ((0, 0), (0, self.num_silence_frames), (0, 0)), constant_values=np.inf)
        embeds = np.concatenate(
            [embeds, np.broadcast_to(self.silence_embeds.reshape(1, 1, -1), (batch_size, 1, embeds.shape[-1]))],
            axis=1,
        )
        probs = np.pad(probs, ((0, 0), (0, 1), (0, 0)))

        num_scored_frames = num_frames + self.num_silence_frames
        sentinel = num_scored_frames * num_speakers
        flat_scores = scores.transpose(0, 2, 1).reshape(batch_size, -1)

        topk_idx = self._topk_fn(flat_scores, self.speaker_cache_length, axis=1)
        topk_scores = np.take_along_axis(flat_scores, topk_idx, axis=1)
        topk_idx = np.where(topk_scores == -np.inf, sentinel, topk_idx)
        topk_idx = np.sort(topk_idx, axis=1)
        frame_indices = np.where(topk_idx == sentinel, num_frames, np.minimum(topk_idx % num_scored_frames, num_frames))

        batch_indices = np.arange(batch_size)[:, None]
        return embeds[batch_indices, frame_indices], probs[batch_indices, frame_indices]


class OnnxDiarizer:
    def __init__(
        self,
        onnx_dir: Path = ONNX_DIR,
        threads: int | None = None,
        model_filename: str = "model.int8.onnx",
    ):
        """`model_filename` selects the chunk-step graph within `onnx_dir` -- `model.int8.onnx`
        (the default in this release copy: quantized, smaller, faster) or `model.onnx` (fp32);
        `preprocessor_core.onnx` is always fp32 (see README.md's "Accuracy" and "How it was
        made" sections)."""
        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        providers = ["CPUExecutionProvider"]
        self.preprocessor_core = ort.InferenceSession(str(onnx_dir / "preprocessor_core.onnx"), options, providers=providers)
        self.model = ort.InferenceSession(str(onnx_dir / model_filename), options, providers=providers)
        self.constants = dict(np.load(onnx_dir / "constants.npz"))

        self.subsampling_factor = int(self.constants["subsampling_factor"])
        self.chunk_length = int(self.constants["chunk_length"])
        self.chunk_right_context = int(self.constants["chunk_right_context"])
        self.fifo_length = int(self.constants["fifo_length"])
        self.speaker_cache_update_period = int(self.constants["speaker_cache_update_period"])

    def log_mel(self, waveform: np.ndarray) -> np.ndarray:
        """Bounded-memory log-mel: `preprocessor_core.onnx` (no preemphasis, no `center=True`
        padding -- see `scripts/export_preprocessor.py`'s `LogMelCore`) processes the file in
        `LOG_MEL_WINDOW_FRAMES`-sized windows instead of one shot, so its internal STFT
        buffer stays a fixed size regardless of file length -- and neither the output array
        nor the preemphasis step allocates a second full-file-sized copy (both were real
        costs at 50-minute-file scale, not just the STFT buffer this was first written to
        fix).

        Preemphasis *is* windowed here, correctly: each window fetches one extra real sample
        of lookback (`raw_start - 1`) before its own first frame, computes `x[t] - 0.97*x[t-1]`
        over the real samples only (still a local, O(window) numpy op, not a graph call, and
        not touching any STFT zero-padding -- preemphasis must only ever see real signal, so
        the zero-padding is added *after*, to the preemphasized result, never mixed into the
        subtraction itself: a padding zero is not "the previous sample" for the real value
        next to it, and treating it as one leaks a scaled copy of that real value into what
        must stay exactly zero). At the true start of the recording there is no real lookback
        sample, so that window's first output position falls back to the reference's own
        explicit special case, "first sample kept as-is" (`x[0]`, no subtraction).
        Reproduces `preprocessor.onnx`'s full-file output exactly: every window is fed the
        same real-audio lookback/lookahead `center=True`'s own internal padding would have
        used, with only the true recording's start and end zero-padded to match it --
        verified against `preprocessor.onnx` in the development test suite (not shipped in
        this package), including at several adversarial lengths."""
        waveform = np.asarray(waveform, dtype=np.float32)  # no copy if already float32/1-D contiguous
        num_samples = waveform.shape[0]
        num_frames_total = 1 + num_samples // HOP_LENGTH
        mel = np.empty((1, num_frames_total, 128), dtype=np.float32)

        start_frame = 0
        while start_frame < num_frames_total:
            end_frame = min(start_frame + LOG_MEL_WINDOW_FRAMES, num_frames_total)
            raw_start = start_frame * HOP_LENGTH - N_FFT // 2
            raw_end = (end_frame - 1) * HOP_LENGTH - N_FFT // 2 + N_FFT
            lookback = raw_start - 1
            real_start = max(0, lookback)
            real_end = max(real_start, min(num_samples, raw_end))
            real_segment = waveform[real_start:real_end]

            if lookback >= 0:
                # real_segment[0] is a genuine previous sample: context only, dropped after.
                preemph_real = real_segment[1:] - PREEMPHASIS * real_segment[:-1]
                content_start = raw_start
            else:
                # This window reaches the recording's true start: no real sample precedes
                # position 0, so it -- and only it -- gets the boundary special case.
                preemph_real = real_segment.copy()
                preemph_real[1:] -= PREEMPHASIS * real_segment[:-1]
                content_start = real_start  # == 0

            left_pad = content_start - raw_start
            right_pad = raw_end - real_end
            preemphasized = np.pad(preemph_real, (left_pad, right_pad)) if (left_pad or right_pad) else preemph_real

            (mel_chunk,) = self.preprocessor_core.run(None, {"preemphasized": preemphasized[None, :]})
            mel[:, start_frame:end_frame] = mel_chunk[:, : end_frame - start_frame]
            start_frame = end_frame

        # preprocessor.onnx always zeroes exactly the trailing mel frame (its own attention
        # mask always marks it invalid, see export_preprocessor.py) -- done here, once, on
        # the assembled array, instead of inside the graph, since it isn't specific to any
        # one window.
        if num_frames_total:
            mel[:, -1, :] = 0.0
        return mel

    def run_chunk(
        self, chunk_mel: np.ndarray, chunk_mel_length: int, context_embeds: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        logits, embeds = self.model.run(
            None,
            {
                "chunk_mel": chunk_mel,
                "chunk_mel_length": np.array(chunk_mel_length, dtype=np.int64),
                "context_embeds": context_embeds,
                "context_length": np.array(context_embeds.shape[1], dtype=np.int64),
            },
        )
        return logits, embeds

    def diarize(self, waveform: np.ndarray, sample_rate: int = SAMPLE_RATE, topk_fn=stable_topk_indices) -> np.ndarray:
        """Offline forward: mirrors `Nemotron3DiarizationForAudioFrameClassification.forward`'s
        chunking loop (line 781) with `num_lookahead_frames=None`, `speaker_cache=None`.

        `sample_rate` is validated here (not just in the CLI) so a caller using the Python
        API directly -- a bare numpy array carries no sample-rate metadata of its own -- gets
        the same protection: passing audio that was never actually resampled to 16 kHz would
        otherwise silently produce garbage (every downstream frame-rate assumption, `hop`,
        `chunk_length` in seconds, etc. is hard-coded to 16 kHz), not an error. Multi-channel
        audio (`waveform.ndim == 2`, `soundfile`'s `(frames, channels)` convention) is
        downmixed to mono by averaging channels; anything else raises.

        `topk_fn` defaults to the free-running lowest-index tie-break; pass a `RecordedTopK`
        built from `scripts/reference_record_topk.py`'s output for the teacher-forced check
        described in README.md's "Parity with PyTorch" section.
        """
        waveform = prepare_waveform(waveform, sample_rate)
        mel = self.log_mel(waveform)
        num_mel_frames = mel.shape[1]
        num_embeds = -(-num_mel_frames // self.subsampling_factor)  # ceil division
        # preprocessor.onnx always zeroes exactly the trailing mel frame (scripts/export_preprocessor.py) --
        # the reference feature extractor's `attention_mask` marks
        # that same frame invalid, and only the last chunk's window ever reaches it.
        valid_mel_frames = max(num_mel_frames - 1, 0)

        cache = NumpySpeakerCache(
            self.constants,
            fifo_length=self.fifo_length,
            speaker_cache_update_period=self.speaker_cache_update_period,
            topk_fn=topk_fn,
        )

        chunk_logits = []
        for start_idx in range(0, num_embeds, self.chunk_length):
            end_idx = min(start_idx + self.chunk_length, num_embeds)
            num_chunk_frames = end_idx - start_idx

            mel_start = start_idx * self.subsampling_factor
            mel_end = min((end_idx + self.chunk_right_context) * self.subsampling_factor, num_mel_frames)
            chunk_mel = mel[:, mel_start:mel_end]
            chunk_mel_length = max(min(mel_end, valid_mel_frames) - mel_start, 0)

            context_embeds = cache.get_embeds()
            context_length = context_embeds.shape[1]

            logits, chunk_input_embeds = self.run_chunk(chunk_mel, chunk_mel_length, context_embeds)
            cache.update(chunk_input_embeds, logits, num_chunk_frames)

            start_logit_idx = context_length * self.subsampling_factor
            end_logit_idx = (context_length + num_chunk_frames) * self.subsampling_factor
            chunk_logits.append(logits[:, start_logit_idx:end_logit_idx])

        logits = np.concatenate(chunk_logits, axis=1)[:, :num_mel_frames]
        return sigmoid(logits)


def extract_speaker_dict(probs: np.ndarray, threshold: float = THRESHOLD) -> list[dict]:
    """Threshold + edge detection -> segments, matching
    `Nemotron3DiarizationProcessor.extract_speaker_dict` (processing_nemotron3_diarization.py:191)."""
    active = (probs > threshold).astype(np.int32)
    boundary = np.zeros((active.shape[0], 1, active.shape[2]), dtype=np.int32)
    changes = np.diff(np.concatenate([boundary, active, boundary], axis=1), axis=1)

    segments = []
    for speaker in range(changes.shape[2]):
        starts = np.nonzero(changes[0, :, speaker] == 1)[0]
        ends = np.nonzero(changes[0, :, speaker] == -1)[0]
        for start, end in zip(starts, ends):
            segments.append(
                {"Start": round(start * FRAME_DURATION, 2), "End": round(end * FRAME_DURATION, 2), "Speaker": int(speaker)}
            )
    segments.sort(key=lambda seg: (seg["Start"], seg["Speaker"]))
    return segments


def segments_to_rttm(segments: list[dict], uri: str) -> str:
    lines = []
    for seg in segments:
        dur = round(seg["End"] - seg["Start"], 2)
        if dur <= 0:
            continue
        lines.append(f"SPEAKER {uri} 1 {seg['Start']:.3f} {dur:.3f} <NA> <NA> speaker_{seg['Speaker']} <NA> <NA>")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="output RTTM path")
    parser.add_argument("--probs", type=Path, default=None, help="optional: save per-frame probabilities (.npy)")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--onnx-dir", type=Path, default=ONNX_DIR)
    parser.add_argument(
        "--model", default="model.int8.onnx", help="chunk-step graph filename within --onnx-dir (model.onnx or model.int8.onnx)"
    )
    args = parser.parse_args()

    try:
        if not args.wav.is_file():
            raise ValueError(f"no such file: {args.wav}")

        waveform, sr = sf.read(str(args.wav), dtype="float32")

        diarizer = OnnxDiarizer(onnx_dir=args.onnx_dir, threads=args.threads, model_filename=args.model)
        # validates sr, downmixes multi-channel, rejects a likely-channels-first array -- see diarize()'s docstring
        probs = diarizer.diarize(waveform, sample_rate=sr)
    except Exception as exc:
        # A bad input -- missing/unreadable audio (soundfile raises its own
        # SoundFileError/LibsndfileError, not ValueError), a wrong sample rate, a misread
        # channel layout, a --model/--onnx-dir that doesn't exist (onnxruntime raises its own
        # NoSuchFile, also not a ValueError) -- is the user's to fix, not a bug to hand them a
        # stack trace for. Catching Exception broadly here, at the CLI's outermost boundary,
        # is deliberate: the library API (OnnxDiarizer, diarize()) still raises real
        # exceptions for a caller to handle programmatically, this is only the CLI's own
        # top-level presentation of whatever came up. One line, a conventional
        # sysexits-style exit code (64 would be "usage", but 2 is what argparse itself
        # already uses for bad arguments, so failures here read the same way to a caller).
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)

    if args.probs:
        np.save(args.probs, probs)

    segments = extract_speaker_dict(probs)
    args.out.write_text(segments_to_rttm(segments, uri=args.wav.stem))
    print(f"wrote {len(segments)} segments to {args.out}")


if __name__ == "__main__":
    main()
