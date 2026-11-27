"""Prepare pinned LGPL FFmpeg executables before building. Never runs at app startup."""
import hashlib
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
URL='https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/autobuild-2026-11-27-12-42/ffmpeg-n8.1.3-41-ga8029b6528-win64-lgpl-8.1.zip'
SHA256='566c6ee6ec15f36580116117a0ffc20431d5c7ce2dcae1d456e98d19e66a8878'
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    cache=ROOT/'.local/ffmpeg-lgpl.zip';cache.parent.mkdir(parents=True,exist_ok=True)
    if not cache.exists() or digest(cache)!=SHA256:
        temporary=cache.with_suffix('.part')
        try:
            with urllib.request.urlopen(URL,timeout=90) as src,temporary.open('wb') as dst:shutil.copyfileobj(src,dst,1024*1024)
            if digest(temporary)!=SHA256:raise ValueError('FFmpeg SHA-256 mismatch')
            temporary.replace(cache)
        finally:temporary.unlink(missing_ok=True)
    output=ROOT/'vendor/ffmpeg';output.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(cache) as archive:
        for name in archive.namelist():
            p=Path(name)
            if not name.endswith('/') and (p.name in ('ffmpeg.exe','ffprobe.exe') or any(k in p.name.lower() for k in ('license','copying','readme'))):
                (output/p.name).write_bytes(archive.read(name))
    (output/'PROVENANCE.json').write_text(json.dumps({'url':URL,'archive_sha256':SHA256},indent=2),encoding='utf-8')
    print('Offline video decoder ready:',output)
if __name__=='__main__':main()
