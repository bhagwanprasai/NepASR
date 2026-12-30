"""Fetch pinned encoder files and speaker-disjoint OpenSLR 54 data."""
import hashlib, json, struct, subprocess, zipfile, zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path('data/slr')
REV = '0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239'
MIRRORS = ['https://'+h+'/resources/54/' for h in
           ('www.openslr.org','openslr.trmal.net','openslr.elda.org')]

def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(f.read()).hexdigest()

def download(path, urls, sha=None, prefix=False):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and (not sha or digest(path)==sha):
        return
    tmp = path.with_suffix(path.suffix+'.tmp')
    for url in urls:
        print('Downloading',url,flush=True)
        cmd = ['curl','-fsSL','--retry','2','--connect-timeout','20','--speed-limit','1024','--speed-time','60']
        if prefix:
            cmd += ['--range','0-33554431']
        if subprocess.call(cmd+['-o',str(tmp),url]) == 0:
            if sha and digest(tmp)!=sha:
                continue
            if path.suffix=='.zip' and not zipfile.is_zipfile(tmp):
                continue
            tmp.replace(path)
            return
    raise IOError(f'Download failed or wrong checksum: {path}')

def bootstrap():
    for name,sha in json.loads(Path(__file__).with_name('sources.json').read_text()).items():
        download(Path('upstream')/name,[f'https://huggingface.co/TelegramMessenger/TinyASR/resolve/{REV}/{name}'],sha)
    import prepare

def sample(path):
    # SLR54 uses stored ZIP entries. Only consume complete CRC-checked records.
    with path.open('rb') as f, zipfile.ZipFile(ROOT/'sample.tmp','w') as out:
        for _ in range(300):
            header = f.read(30)
            if len(header)<30:
                break
            sig,_,flags,method,_,_,crc,size,_,n,m = struct.unpack('<4s5H3I2H',header)
            if sig!=b'PK\x03\x04' or flags or method:
                raise ValueError('Unexpected SLR54 ZIP format')
            name = f.read(n).decode()
            f.read(m)
            raw = f.read(size)
            if len(raw)!=size:
                break
            if zlib.crc32(raw)!=crc:
                raise IOError(name)
            if name.endswith('.flac'):
                out.writestr(name,raw)
        if len(out.namelist())<100:
            raise ValueError('Incomplete sample')
    (ROOT/'sample.tmp').replace(ROOT/'sample.zip')

def fetch(smoke):
    name='utt_spk_text.tsv'
    download(ROOT/name,[url+name for url in MIRRORS],'2e4379f4799a280ef71150bce91dc629cc87e89ae344db1ec1575b00c76740fa')
    if smoke:
        if not (ROOT/'sample.zip').exists():
            p=ROOT/'prefix.bin'
            download(p,[url+'asr_nepali_0.zip' for url in MIRRORS],prefix=True)
            sample(p)
        return [ROOT/'sample.zip']
    def shard(i):
        name=f'asr_nepali_{i}.zip'
        download(ROOT/name,[url+name for url in MIRRORS])
        return ROOT/name
    with ThreadPoolExecutor(3) as pool:
        return list(pool.map(shard,'0123456789abcdef'))

def split(speaker):
    bucket=int(hashlib.sha256(speaker.encode()).hexdigest()[:8],16)%100
    return 'test' if bucket<5 else 'valid' if bucket<10 else 'train'
