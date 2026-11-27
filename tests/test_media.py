import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from neurosteno import media
from neurosteno.engine import Engine


@pytest.fixture
def audio(tmp_path):
    path=tmp_path/'пример с пробелами.wav'
    rate=44100
    x=np.sin(np.arange(rate*5)/rate*440*2*np.pi).astype(np.float32)*.1
    sf.write(path,x,rate)
    return path


def test_streamed_audio_has_no_missing_or_repeated_samples(audio):
    cancel=threading.Event()
    with media.MediaReader(audio,cancel,chunk_seconds=2) as reader:
        parts=list(reader)
    decoded=np.concatenate([x for _,x in parts])
    raw=subprocess.check_output([media.tool_path('ffmpeg'),'-v','error','-i',str(audio),
                                 '-ac','1','-ar','16000','-f','f32le','pipe:1'])
    assert np.array_equal(decoded,np.frombuffer(raw,dtype='<f4'))
    assert all(len(x)<=2*16000 for _,x in parts)
    position=0
    for offset,x in parts:
        assert offset==position/16000
        position+=len(x)
    assert reader.proc.poll()==0


def test_probe_and_bounded_video_excerpt(audio):
    info=media.probe(audio,threading.Event())
    assert abs(info.duration-5)<.01
    samples=media.excerpt(audio,3,1,threading.Event())
    assert len(samples)==16000


def test_cancel_blocked_decoder_exits_promptly(audio,monkeypatch):
    real_popen=media.popen
    monkeypatch.setattr(media,'popen',lambda command:real_popen([sys.executable,'-c','import time;time.sleep(60)']))
    cancel=threading.Event()
    timer=threading.Timer(.3,cancel.set)
    timer.start()
    started=time.monotonic()
    with pytest.raises(media.Cancelled):
        with media.MediaReader(audio,cancel) as reader:
            list(reader)
    timer.join()
    assert time.monotonic()-started<5
    assert reader.proc.poll() is not None


def test_corrupt_file_error(tmp_path):
    path=tmp_path/'broken.mov';path.write_bytes(b'not a movie')
    with pytest.raises(ValueError,match='Не удалось открыть'):
        media.probe(path,threading.Event())


def test_long_media_offsets_and_speaker_scope(monkeypatch):
    from neurosteno import engine
    monkeypatch.setattr(engine,'probe',lambda *args:media.MediaInfo(4000,50*1024**3))
    class Reader:
        def __init__(self,*a,**kw):pass
        def __enter__(self):return self
        def __exit__(self,*a):pass
        def __iter__(self):
            for offset in (0,180,360):yield offset,np.zeros(16000)
    monkeypatch.setattr(engine,'MediaReader',Reader)
    e=Engine('not-used')
    e.load=lambda progress:None
    e._process_chunk=lambda *args:[{'speaker_id':'Говорящий 1','start_ms':10,'end_ms':200,'text':'текст'}]
    checkpoints=[]
    rows=e.process('not-used','Русский',lambda m:None,threading.Event(),
                   on_chunk=lambda rows,seconds,total:checkpoints.append((len(rows),seconds)),mode='parts')
    assert [r['start_ms'] for r in rows]==[10,180010,360010]
    assert len({r['speaker_id'] for r in rows})==3
    assert checkpoints==[(1,1),(2,181),(3,361)]


def test_failed_atomic_export_preserves_last_checkpoint(tmp_path,monkeypatch):
    from neurosteno.transcript import export
    path=tmp_path/'checkpoint.json'
    rows=[{'speaker_id':'unknown','start_ms':0,'end_ms':100,'text':'сохранено'}]
    export(rows,path)
    original=path.read_bytes()
    def fail(*a,**kw):raise OSError('disk full')
    monkeypatch.setattr(Path,'replace',fail)
    with pytest.raises(OSError):export([],path)
    assert path.read_bytes()==original
    assert list(tmp_path.iterdir())==[path]
