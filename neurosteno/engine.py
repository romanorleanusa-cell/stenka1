"""Local inference only. Models are provisioned by a separate setup command."""
import math
import os
import threading
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from .transcript import assign_words, speech_windows

class Cancelled(Exception):
    pass

def read_audio(path):
    info=sf.info(path)
    if info.duration>3600:raise ValueError('В Windows поддерживаются записи до 1 часа.')
    wave, rate = sf.read(path, dtype='float32', always_2d=True)
    if len(wave) == 0:
        raise ValueError('Аудиофайл пуст.')
    wave = wave.mean(axis=1)
    if rate != 16000:
        divisor = math.gcd(rate,16000)
        wave = resample_poly(wave,16000//divisor,rate//divisor).astype(np.float32)
    if len(wave)>16000*3600:
        raise ValueError('В Windows пока поддерживаются записи до 1 часа.')
    return np.ascontiguousarray(wave)

class Engine:
    def __init__(self, models):
        self.models=Path(models)
        self.asr=None
        self.diar=None
        self.english=None
    def load(self, progress):
        import sherpa_onnx
        from .nemotron import OnnxDiarizer
        threads=max(1,min(4,os.cpu_count() or 2))
        if self.diar is None:
            progress('Загрузка Nemotron…')
            self.diar=OnnxDiarizer(self.models/'nemotron',threads=threads)
        if self.asr is None:
            progress('Загрузка GigaAM…')
            p=self.models/'gigaam'
            self.asr=sherpa_onnx.OfflineRecognizer.from_transducer(
                encoder=str(p/'gigaam_v3_e2e_rnnt_encoder_int8.onnx'),
                decoder=str(p/'gigaam_v3_e2e_rnnt_decoder.onnx'),
                joiner=str(p/'gigaam_v3_e2e_rnnt_joint.onnx'),
                tokens=str(p/'gigaam_v3_e2e_rnnt_tokens.txt'),
                num_threads=threads, sample_rate=16000, feature_dim=64,
                model_type='nemo_transducer', decoding_method='greedy_search')
    def process(self,path,language,progress,cancel):
        import sherpa_onnx
        wave=read_audio(path)
        self.load(progress)
        if cancel.is_set(): raise Cancelled()
        progress('Определение говорящих…')
        probs=self.diar.diarize(wave,sample_rate=16000)
        if cancel.is_set(): raise Cancelled()
        windows=speech_windows(probs,len(wave)/16000)
        recognizer=self.asr
        if language=='Английский':
            if self.english is None:
                p=self.models/'whisper'
                self.english=sherpa_onnx.OfflineRecognizer.from_whisper(
                    encoder=str(p/'tiny-encoder.int8.onnx'),
                    decoder=str(p/'tiny-decoder.int8.onnx'),
                    tokens=str(p/'tiny-tokens.txt'), language='en',task='transcribe',num_threads=4, enable_token_timestamps=True)
            recognizer=self.english
        rows=[]
        for i,(start,end) in enumerate(windows):
            if cancel.is_set(): raise Cancelled()
            progress(f'Распознавание фрагмента {i+1} из {len(windows)}…')
            stream=recognizer.create_stream()
            samples=wave[round(start*16000):round(end*16000)]
            if len(samples)<16000:samples=np.pad(samples,(0,16000-len(samples)))
            stream.accept_waveform(16000,samples)
            recognizer.decode_stream(stream)
            r=stream.result
            rows.extend(assign_words(r.text,list(r.tokens),list(r.timestamps),end-start,start,probs))
        progress('Готово' if rows else 'Речь не обнаружена')
        return rows

