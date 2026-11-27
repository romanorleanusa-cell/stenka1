import json
import queue
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize('fail',[False,True])
def test_import_saves_result_or_recoverable_partial(tmp_path,monkeypatch,fail):
    from neurosteno import app
    monkeypatch.setattr(app,'DATA',tmp_path)
    monkeypatch.setattr(app.sd,'stop',lambda:None)
    source=tmp_path/'input.mov';source.write_bytes(b'original video')
    output=tmp_path/'result.txt'
    rows=[{'speaker_id':'Говорящий 1','start_ms':100,'end_ms':1100,'text':'Текст из видео.'}]
    class Engine:
        def process(self,path,language,progress,cancel,on_chunk,mode='whole'):
            on_chunk(rows,180,360)
            if fail:raise ValueError('decoder failed halfway')
            return rows
    application=app.App.__new__(app.App)
    import threading
    application.play_cancel=threading.Event()
    application.cancel=threading.Event()
    application.events=queue.Queue()
    application.engine=Engine()
    application.lang=SimpleNamespace(get=lambda:'Русский')
    application.processing_mode=SimpleNamespace(get=lambda:'Целиком · общие голоса')
    application.names={};application.names_lock=threading.Lock()
    application.busy=False;application.session_path=None;application.name_save_job=None
    application.output_target=None;application.processing_complete=True
    application.render=lambda *a,**kw:None
    application.set_busy=lambda value:None
    application.process(source,output)
    for _ in range(5):
        kind,value=application.events.get(timeout=5)
        if kind in ('done','error'):break
    else:raise AssertionError('No terminal event')
    assert source.read_bytes()==b'original video'
    if fail:
        assert kind=='error'
        partial=list(tmp_path.glob('result.partial-*.txt'))
        assert len(partial)==1 and 'Текст из видео.' in partial[0].read_text(encoding='utf-8')
        assert not output.exists()
        checkpoint=list(tmp_path.glob('*.partial.json'))[0]
        assert json.loads(checkpoint.read_text(encoding='utf-8'))['processing_complete'] is False
    else:
        assert kind=='done'
        assert 'Текст из видео.' in output.read_text(encoding='utf-8')
        assert not list(tmp_path.glob('*.partial.*'))
        data=json.loads(application.pending_session_path.read_text(encoding='utf-8'))
        assert data['processing_complete'] is True
