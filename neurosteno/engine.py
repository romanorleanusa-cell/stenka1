"""Local inference only. Models are provisioned by a separate setup command."""
import os
from pathlib import Path
import numpy as np
from .transcript import assign_words, speech_windows, stamp
from .media import Cancelled, MediaReader, probe, CHUNK_SECONDS

class Engine:
    def __init__(self, models):
        self.models=Path(models)
        self.asr=None
        self.diar=None
        self.english=None
        self.chunk_seconds=CHUNK_SECONDS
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
    def process(self,path,language,progress,cancel,on_chunk=None,mode='whole'):
        import sherpa_onnx
        if mode not in ('whole','parts'):raise ValueError('Неизвестный режим обработки.')
        progress('Чтение сведений о звуковой дорожке…')
        info=probe(path,cancel)
        self.load(progress)
        if cancel.is_set(): raise Cancelled()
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
        processed=0
        with MediaReader(path,cancel,chunk_seconds=self.chunk_seconds) as media:
            if mode=='whole':
                from .continuous import ContinuousDiarizer,batches
                progress('Целиком: одна сессия с общей памятью голосов…')
                source=batches(ContinuousDiarizer(self.diar).segments(media,cancel),self.chunk_seconds)
            else:
                source=((offset,wave,None) for offset,wave in media)
            for part,(offset,wave,probs) in enumerate(source,1):
                if cancel.is_set():raise Cancelled()
                total=stamp(info.duration*1000) if info.duration else 'неизвестно'
                label='Целиком' if mode=='whole' else f'Часть {part}'
                prefix=f'{label} · {stamp(offset*1000)} / {total}'
                notify=lambda m:progress(prefix+' · '+m)
                chunk=(self._recognize_chunk(wave,probs,recognizer,notify,cancel) if mode=='whole'
                       else self._process_chunk(wave,recognizer,notify,cancel))
                for row in chunk:
                    row['start_ms']+=round(offset*1000)
                    row['end_ms']+=round(offset*1000)
                    if mode=='parts' and row['speaker_id']!='unknown' and (offset>0 or (info.duration or 0)>self.chunk_seconds):
                        row['speaker_id']=f"Часть {part} · {row['speaker_id']}"
                rows.extend(chunk)
                processed=offset+len(wave)/16000
                if on_chunk:on_chunk(rows,processed,info.duration)
                progress(f'Сохранено {stamp(processed*1000)} из {total}')
                # Drop model features/probabilities with each short chunk, not with the file.
        if processed==0:raise ValueError('Звуковая дорожка пуста.')
        progress('Готово' if rows else 'Речь не обнаружена')
        return rows
    def _process_chunk(self,wave,recognizer,progress,cancel):
        progress('Определение говорящих…')
        padded=np.pad(wave,(0,max(0,16000-len(wave))))
        probs=self.diar.diarize(padded,sample_rate=16000)
        if cancel.is_set():raise Cancelled()
        return self._recognize_chunk(wave,probs,recognizer,progress,cancel)
    def _recognize_chunk(self,wave,probs,recognizer,progress,cancel):
        windows=speech_windows(probs,len(wave)/16000)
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
        return rows

