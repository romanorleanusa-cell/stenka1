import threading
from types import SimpleNamespace

import numpy as np
import pytest
from neurosteno import continuous
from neurosteno.media import Cancelled


def backend(monkeypatch):
    caches=[]
    class Cache:
        def __init__(self,*args):self.steps=0;caches.append(self)
        def get_embeds(self):return np.zeros((1,self.steps,1),np.float32)
        def update(self,*args):self.steps+=1
    monkeypatch.setattr(continuous,'NumpySpeakerCache',Cache)
    class Preprocessor:
        def run(self,_,data):
            n=(data['preemphasized'].shape[1]-512)//160+1
            return (np.zeros((1,n,128),np.float32),)
    b=SimpleNamespace(constants={},fifo_length=40,speaker_cache_update_period=300,
        subsampling_factor=8,chunk_length=20,chunk_right_context=4,preprocessor_core=Preprocessor())
    def run_chunk(mel,length,context):
        count=context.shape[1]+(mel.shape[1]+7)//8
        return np.zeros((1,count*8,8),np.float32),None
    b.run_chunk=run_chunk
    return b,caches


def test_transport_boundaries_never_reset_speaker_memory(monkeypatch):
    b,caches=backend(monkeypatch)
    wave=np.zeros(8*16000,np.float32)
    source=((i/16000,wave[i:i+16000]) for i in range(0,len(wave),16000))
    pieces=list(continuous.ContinuousDiarizer(b).segments(source,threading.Event()))
    assert len(caches)==1 and caches[0].steps>=5
    assert sum(len(w) for _,w,_ in pieces)==len(wave)
    assert np.concatenate([p for _,_,p in pieces],axis=1).shape[1]==801
    # A new file gets a fresh cache, rather than inheriting another conversation.
    list(continuous.ContinuousDiarizer(b).segments([(0,wave)],threading.Event()))
    assert len(caches)==2


def test_continuous_session_obeys_cancellation(monkeypatch):
    b,caches=backend(monkeypatch)
    cancel=threading.Event();cancel.set()
    with pytest.raises(Cancelled):
        list(continuous.ContinuousDiarizer(b).segments([(0,np.zeros(16000*5,np.float32))],cancel))
