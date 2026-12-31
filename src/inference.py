"""CPU inference from the complete Nepali CTC checkpoint."""
import argparse, io, json, time, zipfile, tempfile, subprocess
from pathlib import Path
import corpus

COMPACT = Path("data/trained/nepali.compact.safetensors")
RELEASE_URL = "https://github.com/bhagwanprasai/NepASR/releases/download/v1.0.0/" + COMPACT.name
COMPACT_SHA256 = "f28286ce3347f2bb25c3f5c9c485a000902265f16961027241e69281efd37fe8"


def resolve_weights(weights=None):
    """Keep explicit local checkpoints untouched. Verify the default release offline."""
    if weights is not None:
        path = Path(weights)
        if not path.is_file():
            raise FileNotFoundError(f"Missing trained checkpoint {path}")
        return path
    if COMPACT.exists():
        if corpus.digest(COMPACT) != COMPACT_SHA256:
            raise ValueError(f"{COMPACT} differs from v1.0.0. Move it aside to download "
                             "the release or use --weights for a trusted custom checkpoint.")
        return COMPACT
    COMPACT.parent.mkdir(parents=True, exist_ok=True)
    # Separate staging directories keep concurrent first launches independent.
    with tempfile.TemporaryDirectory(dir=COMPACT.parent) as staging:
        candidate = Path(staging) / COMPACT.name
        corpus.download(candidate, [RELEASE_URL], COMPACT_SHA256)
        candidate.replace(COMPACT)
    return COMPACT


def load(weights=None):
    weights = resolve_weights(weights)
    for name,sha in json.loads(Path(__file__).with_name('sources.json').read_text()).items():
        if not name.endswith('.safetensors'):
            corpus.download(Path('upstream')/name,[f'https://huggingface.co/TelegramMessenger/TinyASR/resolve/{corpus.REV}/{name}'],sha)
    import prepare
    from asr import Nepali
    from compact import state
    model=Nepali(complete=state(weights))
    print('Loaded',weights,'parameters',sum(p.numel() for p in model.parameters()),flush=True)
    return model

def transcribe(model,source):
    from asr import torch, decode
    with torch.inference_mode():
        return decode(model(source))

def predict_file(model,path):
    with tempfile.TemporaryDirectory() as d:
        wav=Path(d)/'clip.wav'
        subprocess.run(['ffmpeg','-nostdin','-v','error','-i',str(path.resolve()),'-t','31','-ac','1','-ar','16000',str(wav)],check=True)
        return transcribe(model,wav)

def check(model):
    from jiwer import cer,wer
    truth={'000f91b35e':'देखि नेपाल टेलिभिजनबाट','00180ecd4a':'विकी सायद त्यै'}
    outputs=[]
    with zipfile.ZipFile(corpus.fetch(True)[0]) as z:
        for uid,s in truth.items():
            start=time.monotonic()
            hyp=transcribe(model,io.BytesIO(z.read(f'asr_nepali/data/00/{uid}.flac')))
            outputs.append(hyp)
            print(uid,s,'→',hyp,round(time.monotonic()-start,2),'s',flush=True)
    print('Two examples only',dict(cer=cer(list(truth.values()),outputs),wer=wer(list(truth.values()),outputs)))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--weights',type=Path,help='Use a local checkpoint instead of the v1.0.0 compact model')
    parser.add_argument('audio',nargs='*',type=Path)
    a=parser.parse_args()
    model=load(a.weights)
    if not a.audio:
        check(model)
    for path in a.audio:
        print(path, predict_file(model,path))
