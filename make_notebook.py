import json
from pathlib import Path

cells=[]
def add(source,kind='code'):
    cell=dict(cell_type=kind,metadata={},id=f'ne-{len(cells)}',source=source.strip().splitlines(True))
    if kind=='code':
        cell.update(execution_count=None,outputs=[])
    cells.append(cell)

add("""# Nepali speech recognition · Telegram TinyASR
Upload this notebook to Colab or Kaggle. Enable internet access and run all cells. **The default run stops after the smoke test.** CPU is sufficient for a first check. Repeat on your chosen GPU to test CUDA and batch memory. Only switch to `full` when ready to spend compute. Each full launch repeats the safety check first.

This notebook contains all scripts. It downloads the pinned [Telegram encoder](https://huggingface.co/TelegramMessenger/TinyASR) (Apache-2.0) and [OpenSLR 54](https://www.openslr.org/54/) (CC BY-SA 4.0). It adapts the Hindi–Marathi–Urdu encoder using a new Nepali CTC head. Respect license and attribution requirements when sharing derivatives. No tokens required.
""",'markdown')
add("""
MODE = "smoke" # @param ["smoke", "full", "infer"]
BATCH = 16 # @param {type:"integer"}
EPOCHS = 5 # @param {type:"integer"}
AUDIO = "" # @param {type:"string"}
WEIGHTS = "" # @param {type:"string"}
assert MODE in {"smoke","full","infer"} and BATCH>0 and EPOCHS>0
import os,sys,subprocess,json
from pathlib import Path
COLAB = Path('/content').exists() and not Path('/kaggle/working').exists()
ROOT = Path('/content/nepali_asr' if COLAB else '/kaggle/working/nepali_asr' if Path('/kaggle/working').exists() else './nepali_asr').resolve()
ROOT.mkdir(exist_ok=True,parents=True)
os.chdir(ROOT)
def run(*args):
    from collections import deque
    tail=deque(maxlen=24)
    log=ROOT/'run.log'
    with log.open('a',encoding='utf-8') as f, subprocess.Popen(
        [sys.executable,'-u',*map(str,args)],cwd=ROOT,stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,text=True,errors='replace') as proc:
        for line in proc.stdout:
            print(line,end='',flush=True)
            f.write(line)
            f.flush()
            tail.append(line)
        code=proc.wait()
    if code:
        raise RuntimeError(f'{args[0]} exited with {code}. Log saved to {log}'+chr(10)+''.join(tail))
run('-m','pip','install','-q','soundfile>=0.12,<1','jiwer>=3,<5','safetensors>=0.4,<1')
run('-c','import torch,torchaudio; print(torch.__version__,torchaudio.__version__,torch.cuda.is_available())')
""")
add("""## Included source files
The scripts below are written into the temporary runtime. They verify the source and weight hashes before importing the encoder. The original single-file trainer is included for its model class and decoder. The batched training entry point is `train_ne.py`.""",'markdown')
for file in ['sources.json','portable.py','prepare.py','asr.py','corpus.py','train_ne.py']:
    src=Path(file).read_text()
    assert "'''" not in src
    add(f"Path('{file}').write_text(r'''"+src+"''',encoding='utf-8')")
add("""## Validate before training
The sample uses the first part of one archive. Eight train, four validation and four test recordings are selected by speaker. This checks gradients, updates, loss reduction, checkpoint restore, prediction parity and a batch of repeated short recordings. Longer examples can require more memory. High WER is expected here. A failed subprocess stops the run.""",'markdown')
add("""
passed=False
if MODE!='infer':
    run('train_ne.py','--mode','smoke','--workers',0,'--probe-batch',BATCH)
    report=json.loads(Path('data/runs/smoke/metrics.json').read_text())
    print(report)
    passed=report['steps']==4 and report['after']<report['before']
    assert passed
""")
add("""## Train, resume and test
Full mode requires a GPU. Colab prompts to mount Drive and saves under `MyDrive/NepaliTinyASR/v1/full`. Kaggle saves locally under `/kaggle/working/nepali_asr/results/full`. Save Kaggle outputs before ending the session. Use a fresh folder for a new experiment. After a disconnect, rerun with identical batch size and folder to resume. Audio archives stay on temporary disk and may download again.

The full corpus is about 9 GiB. The split is approximately 90/5/5 by speaker. Nonmatching scripts and unsupported symbols are excluded. Script checks cannot remove every non-Nepali phrase. Clips outside 0.25–30 seconds and impossible CTC alignments are skipped. The last two Zipformer stacks and classifier train in float32. Best validation loss selects the model. Checkpoints are written every 500 updates and each epoch. Test predictions, CER and WER follow automatically. Monitor compute use in your account. No credit limit can be enforced here.""",'markdown')
add("""
OUT=ROOT/'results'
if MODE=='full':
    assert passed and report['device']=='cuda', 'GPU smoke test required'
if COLAB and (MODE=='full' or (MODE=='infer' and (not WEIGHTS or '/drive/' in WEIGHTS or '/drive/' in AUDIO))):
    from google.colab import drive
    try:
        drive.mount('/content/drive', timeout_ms=300000)
    except (ValueError, OSError) as error:
        print('Drive connection failed. Retrying once.', error)
        drive.mount('/content/drive', force_remount=True, timeout_ms=300000)
    if not Path('/content/drive/MyDrive').is_dir():
        raise RuntimeError('MyDrive unavailable. Training stopped before download.')
    OUT=Path('/content/drive/MyDrive/NepaliTinyASR/v1')
if MODE=='full':
    import tempfile
    dest=OUT/'full'
    dest.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as folder:
        check=Path(folder)/'probe'
        check.write_bytes(b'ok')
        check.replace(check.with_suffix('.saved'))
        if check.with_suffix('.saved').read_bytes()!=b'ok':
            raise IOError('Checkpoint storage verification failed')
    print('Checkpoint storage verified',dest)
    run('train_ne.py','--mode','full','--batch',BATCH,'--epochs',EPOCHS,'--output',OUT)
    print((OUT/'full/metrics.json').read_text())
    print((OUT/'full/predictions.jsonl').read_text().splitlines()[:5])
""")
add("""## Transcribe a recording
Set MODE to `infer`, set AUDIO to an absolute WAV or FLAC path (0.25–30 s), and run all. Leave WEIGHTS empty to load the default trained checkpoint or specify a saved best.safetensors path. This skips the dataset. To transcribe immediately after training, supply AUDIO before starting.""",'markdown')
add("""
if MODE=='infer' or (MODE=='full' and AUDIO):
    assert AUDIO and Path(AUDIO).is_file(), 'Set AUDIO to an existing recording'
    run('train_ne.py','--mode','infer','--audio',AUDIO,'--weights',WEIGHTS or OUT/'full/best.safetensors')
""")
for c in cells:
    if c['cell_type']=='code':
        compile(''.join(c['source']),c['id'],'exec')
Path('Nepali_TinyASR.ipynb').write_text(json.dumps(dict(nbformat=4,nbformat_minor=5,
    metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),cells=cells),ensure_ascii=False,indent=1))
