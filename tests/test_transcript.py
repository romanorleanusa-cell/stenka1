import numpy as np
from neurosteno.transcript import assign_words, speech_windows, export, stamp
def test_speaker_switch_and_overlap():
    p=np.zeros((1,300,8),dtype=np.float32)
    p[0,:100,0]=.9;p[0,100:200,1]=.9;p[0,200:,0:2]=.9
    rows=assign_words('привет пока вместе',['привет',' пока',' вместе'],[0,1,2],3,0,p)
    assert [r['speaker_id'] for r in rows]==['Говорящий 1','Говорящий 2','unknown']
    assert rows[2]['end_ms']==2080
def test_no_timestamp_does_not_invent_speaker():
    p=np.ones((1,20,8))
    assert assign_words('hello',[],[],.2,5,p)[0]['speaker_id']=='unknown'
def test_silence_and_bounds():
    p=np.zeros((1,1000,8))
    assert speech_windows(p,10)==[]
    p[:,:,:]=.9
    spans=speech_windows(p,10,3)
    assert spans[0][0]==0 and spans[-1][1]==10
    assert all(b-a<=3 for a,b in spans)
def test_exports(tmp_path):
    rows=[{'speaker_id':'Говорящий 1','start_ms':1001,'end_ms':2500,'text':'Привет'}]
    p=tmp_path/'a.srt';export(rows,p,{'Говорящий 1':'Роман'})
    assert '00:00:01,001 --> 00:00:02,500' in p.read_text(encoding='utf-8')
    assert 'Роман: Привет' in p.read_text(encoding='utf-8')
    p=tmp_path/'a.json';export(rows,p)
    import json
    assert json.loads(p.read_text(encoding='utf-8'))['transcript']==rows
def test_hour_timestamp():
    assert stamp(3600001)=='01:00:00.001'

def test_word_not_split_and_punctuation_attached():
    p=np.zeros((1,300,8));p[0,:,0]=.9
    rows=assign_words('Привет мир.', ['▁При','вет','▁мир','.'],[.1,.2,.6,.8],3,0,p)
    assert len(rows)==1
    assert rows[0]['text']=='Привет мир.'
    assert rows[0]['end_ms']==880
