import json
import threading
from types import SimpleNamespace

from neurosteno.app import App


def application(tmp_path):
    app=App.__new__(App)
    app.names={};app.names_lock=threading.Lock()
    app.name_save_job=None;app.busy=False
    app.processing_complete=True;app.result_mode='whole';app.audio='source.mov'
    app.session_path=tmp_path/'history.json';app.output_target=tmp_path/'result.txt'
    app.rows=[{'speaker_id':sid,'start_ms':i*1000,'end_ms':i*1000+900,'text':'Фраза'}
              for i,sid in enumerate(['Говорящий 1','Говорящий 2','Говорящий 1'])]
    app.root=SimpleNamespace(after=lambda *a:'timer',after_cancel=lambda *a:None)
    app.render=lambda **kw:None
    return app


def test_inline_name_updates_every_occurrence_and_existing_output(tmp_path):
    app=application(tmp_path)
    app.autosave()
    app.name_changed('Говорящий 1','Анна')
    app.flush_name_save()
    text=app.output_target.read_text(encoding='utf-8')
    assert text.count('Анна:')==2 and text.count('Говорящий 2:')==1
    assert json.loads(app.session_path.read_text(encoding='utf-8'))['speaker_names']=={'Говорящий 1':'Анна'}


def test_empty_name_restores_original_label(tmp_path):
    app=application(tmp_path)
    app.name_changed('Говорящий 1','Анна')
    app.name_changed('Говорящий 1','')
    app.flush_name_save()
    assert not app.names
    assert app.output_target.read_text(encoding='utf-8').count('Говорящий 1:')==2


def test_editing_during_processing_does_not_overwrite_checkpoint(tmp_path):
    app=application(tmp_path)
    app.autosave();before=app.session_path.read_bytes()
    app.busy=True
    app.name_changed('Говорящий 1','Анна')
    app.flush_name_save()
    assert app.session_path.read_bytes()==before
    assert app.names['Говорящий 1']=='Анна'
    app.busy=False;app.flush_name_save()
    assert 'Анна' in app.session_path.read_text(encoding='utf-8')
