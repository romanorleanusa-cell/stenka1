import numpy as np
import pytest
from neurosteno.recording import TimelineMixer, mono_resample, Recorder, RATE


class Sink:
    def __init__(self):
        self.blocks=[]
    def write(self, block):
        self.blocks.append(block.copy())
    @property
    def samples(self):
        return np.concatenate(self.blocks)


def test_simultaneous_sources_and_independent_mute():
    sink=Sink(); mixer=TimelineMixer(sink)
    mixer.add(0,np.full(320,.2))
    mixer.add(0,np.full(320,.3))
    mixer.add(320,np.full(320,.4))  # Second source disabled, first continues.
    mixer.add(960,np.full(320,.6))  # Both disabled for one block, then re-enabled.
    mixer.flush(1280,final=True)
    assert np.allclose(sink.samples[:320],.5)
    assert np.allclose(sink.samples[320:640],.4)
    assert np.allclose(sink.samples[640:960],0)
    assert np.allclose(sink.samples[960:],.6)


def test_delayed_source_keeps_alignment_and_final_partial_block():
    sink=Sink(); mixer=TimelineMixer(sink)
    mixer.add(400,np.ones(200))
    mixer.add(0,np.full(100,-.5))
    mixer.flush(610,final=True)
    assert len(sink.samples)==610
    assert np.all(sink.samples[100:400]==0)
    assert np.all(sink.samples[400:600]==1)


@pytest.mark.parametrize('rate',[44100,48000])
def test_stereo_resampling_has_exact_twenty_ms_duration(rate):
    data=np.full((rate//50,2),.25,dtype=np.float32)
    out=mono_resample(data.tobytes(),2,rate)
    assert len(out)==320
    assert np.allclose(out[20:-20],.25,atol=.001)


def test_start_without_sources_does_not_open_audio(tmp_path):
    r=Recorder(tmp_path/'empty.wav',{})
    with pytest.raises(ValueError):r.start({'mic':False,'system':False})
    assert r.audio is None
    assert not r.path.exists()


def test_negative_initial_latency_and_clipping():
    sink=Sink(); mixer=TimelineMixer(sink)
    mixer.add(-10,np.ones(30)*2)
    mixer.flush(30,final=True)
    assert np.all(sink.samples[:20]==1)
    assert np.all(sink.samples[20:]==0)


def test_source_open_failure_rolls_back_other_streams(tmp_path, monkeypatch):
    from neurosteno import recording
    class Stream:
        closed=False
        def start_stream(self):pass
        def stop_stream(self):pass
        def close(self):self.closed=True
    stream=Stream()
    class Audio:
        terminated=False
        def get_device_info_by_index(self,index):return {'name':str(index)}
        def open(self,**kwargs):
            if kwargs['input_device_index']==2:raise OSError('disconnected')
            return stream
        def terminate(self):self.terminated=True
    audio=Audio()
    monkeypatch.setattr(recording.pa,'PyAudio',lambda:audio)
    devices={k:recording.Device(i,str(i),48000,2,k) for k,i in [('mic',1),('system',2)]}
    r=Recorder(tmp_path/'failed.wav',devices)
    with pytest.raises(OSError):r.start({'mic':True,'system':True})
    assert stream.closed and audio.terminated and not r.streams


def test_system_only_never_opens_microphone_and_can_toggle(tmp_path,monkeypatch):
    from neurosteno import recording
    calls=[]
    class Stream:
        def start_stream(self):pass
        def stop_stream(self):pass
        def close(self):pass
    class Audio:
        def get_device_info_by_index(self,index):return {'name':str(index)}
        def open(self,**kwargs):
            calls.append(kwargs['input_device_index'])
            return Stream()
        def terminate(self):pass
    monkeypatch.setattr(recording.pa,'PyAudio',Audio)
    devices={k:recording.Device(i,str(i),48000,2,k) for k,i in [('mic',1),('system',2)]}
    r=Recorder(tmp_path/'system.wav',devices)
    r.start({'mic':False,'system':True})
    assert calls==[2]
    r.set_enabled('mic',True)
    r.set_enabled('system',False)
    assert calls==[2,1] and list(r.streams)==['mic']
    r.stop()
    assert not r.worker.is_alive() and r.error is None
