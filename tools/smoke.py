import threading
import json
import socket
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
# An inference run must not access the network.
def forbidden(*a,**kw):
    raise RuntimeError('NETWORK FORBIDDEN DURING INFERENCE')
socket.socket.connect=forbidden
socket.create_connection=forbidden
from neurosteno.engine import Engine
from neurosteno.transcript import export
base=Path(__file__).resolve().parents[1]
rows=Engine(base/'models').process(sys.argv[1],'Русский',lambda m:print(m,flush=True),threading.Event())
assert rows and any(r['text'].strip() for r in rows)
assert len({r['speaker_id'] for r in rows if r['speaker_id']!='unknown'})>=2
for ext in ('json','txt','srt'):export(rows,base/('smoke-output.'+ext))
print(json.dumps(rows,ensure_ascii=False,indent=2))
