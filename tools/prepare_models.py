"""Download pinned models before offline use; never called by the desktop app."""
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
JREV='4a911fc3ca821b76a99fffd5ce5135bd1efca540'
GREV='6888903da215c7735f51101d939f3bfa679fb2b8'
WREV='65176e2deb88badc814a94058666cadccc29b61c'
GROUPS={
 'gigaam':('Smirnov75/GigaAM-v3-sherpa-onnx',GREV,[
 'gigaam_v3_e2e_rnnt_encoder_int8.onnx','gigaam_v3_e2e_rnnt_decoder.onnx',
 'gigaam_v3_e2e_rnnt_joint.onnx','gigaam_v3_e2e_rnnt_tokens.txt']),
 'nemotron':('joosthel/Nemotron-3-Diarization-ONNX',JREV,[
 'model.int8.onnx','preprocessor_core.onnx','constants.npz','LICENSE','NOTICE']),
 'whisper':('csukuangfj/sherpa-onnx-whisper-tiny',WREV,[
 'tiny-encoder.int8.onnx','tiny-decoder.int8.onnx','tiny-tokens.txt'])
}
def digest(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def download(url,target,expected=None):
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists() and expected and digest(target)==expected:return
    temp=target.with_suffix(target.suffix+'.part')
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url,timeout=90) as src,temp.open('wb') as dst:
                shutil.copyfileobj(src,dst,1024*1024)
            if expected and digest(temp)!=expected:raise ValueError('SHA256 mismatch: '+str(target))
            temp.replace(target)
            return
        except Exception:
            if attempt==2:raise
def main():
    manifest={}
    for group,(repo,rev,names) in GROUPS.items():
        print(group,flush=True)
        with urllib.request.urlopen(f'https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true',timeout=90) as r:
            meta={f['rfilename']:f for f in json.load(r)['siblings']}
        for name in names:
            print('  '+name,flush=True)
            target=ROOT/'models'/group/name
            expected=meta[name].get('lfs',{}).get('sha256')
            download(f'https://huggingface.co/{repo}/resolve/{rev}/{name}',target,expected)
            manifest[f'{group}/{name}']={'repo':repo,'revision':rev,'sha256':digest(target),'bytes':target.stat().st_size}
    for name,url in {
        'GigaAM-MIT.txt':'https://raw.githubusercontent.com/salute-developers/GigaAM/main/LICENSE',
        'Whisper-MIT.txt':'https://raw.githubusercontent.com/openai/whisper/main/LICENSE',
        'sherpa-onnx-Apache.txt':'https://raw.githubusercontent.com/k2-fsa/sherpa-onnx/v2.0.3/LICENSE',
        'ONNXRuntime-MIT.txt':'https://raw.githubusercontent.com/microsoft/onnxruntime/rel-1.22.0/LICENSE'
    }.items():
        if name=='ONNXRuntime-MIT.txt':
            import onnxruntime
            shutil.copyfile(Path(onnxruntime.__file__).parent/'LICENSE',ROOT/'licenses'/name)
        else:
            download(url,ROOT/'licenses'/name)
    (ROOT/'models'/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('All models ready for offline use.',flush=True)
if __name__=='__main__':main()
