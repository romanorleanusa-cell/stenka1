"""Offline transcript utilities. No network access."""
import json
import tempfile
from pathlib import Path

def stamp(ms, srt=False):
    ms = max(0, int(ms))
    seconds, millis = divmod(ms, 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}{',' if srt else '.'}{millis:03}"

def export(rows, path, names=None, metadata=None):
    names = names or {}
    path = Path(path)
    def speaker(r):
        sid = r['speaker_id']
        return names.get(sid, sid)
    if path.suffix.lower() == '.json':
        content = json.dumps({**(metadata or {}), 'transcript': rows, 'speaker_names': names}, ensure_ascii=False, indent=2)
    elif path.suffix.lower() == '.srt':
        content = '\n\n'.join(f"{i}\n{stamp(r['start_ms'], True)} --> {stamp(r['end_ms'], True)}\n{speaker(r)}: {r['text']}" for i, r in enumerate(rows, 1))
    else:
        content = '\n'.join(f"[{stamp(r['start_ms'])} — {stamp(r['end_ms'])}] {speaker(r)}: {r['text']}" for r in rows)
    # A failed disk write must preserve the preceding checkpoint/export.
    temporary=None
    try:
        with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=path.parent,
                                         prefix='.'+path.name+'.',suffix='.tmp',delete=False) as f:
            temporary=Path(f.name)
            f.write(content+'\n')
        temporary.replace(path)
    finally:
        if temporary is not None:temporary.unlink(missing_ok=True)

def assign_words(text, tokens, times, duration, offset, probs):
    """Map timed model tokens to speakers. Overlaps remain unknown."""
    import numpy as np
    if not tokens or len(tokens) != len(times):
        return [{'speaker_id':'unknown', 'start_ms':round(offset*1000),
                 'end_ms':round((offset+duration)*1000), 'text':text}] if text.strip() else []
    words=[]
    for token, time in zip(tokens,times):
        piece=token.replace('▁',' ')
        if not piece: continue
        if piece[0].isspace() or not words:
            words.append([piece,float(time),float(time)])
        else:
            words[-1][0]+=piece
            words[-1][2]=float(time)
    rows=[]
    for i,(word,start,last) in enumerate(words):
        # Do not average trailing silence into a speaker's word.
        end=min(duration,max(start+.08,last+.08))
        a,b=int((offset+start)*100),int((offset+end)*100)
        activity=probs[0,a:max(a+1,b)]
        score=activity.mean(axis=0) if len(activity) else np.zeros(8)
        order=np.argsort(score)[::-1]
        sid=f"Говорящий {int(order[0])+1}" if score[order[0]]>.4 and score[order[1]]<.4 else 'unknown'
        if rows and rows[-1]['speaker_id']==sid:
            rows[-1]['text']+=word
            rows[-1]['end_ms']=round((offset+end)*1000)
        else:
            rows.append({'speaker_id':sid,'start_ms':round((offset+start)*1000),
                         'end_ms':round((offset+end)*1000),'text':word})
    for r in rows:r['text']=r['text'].strip()
    return [r for r in rows if r['text']]

def speech_windows(probs, duration, maximum=25):
    """Union speaker activity; split long speech into bounded ASR windows."""
    import numpy as np
    active = np.max(probs[0], axis=1) > .35
    edges = np.diff(np.r_[False, active, False].astype(int))
    spans = []
    for a,b in zip(np.flatnonzero(edges==1), np.flatnonzero(edges==-1)):
        a,b = max(0,a/100-.15), min(duration,b/100+.15)
        if spans and a-spans[-1][1] < .45:
            spans[-1][1] = b
        else:
            spans.append([a,b])
    out=[]
    for a,b in spans:
        while b-a > maximum:
            out.append((a,a+maximum)); a+=maximum
        if b-a>.15: out.append((a,b))
    return out
