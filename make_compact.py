import json
from pathlib import Path
nb=json.loads(Path('Nepali_Inference.ipynb').read_text())
cells=nb['cells']
cells[0]['source']=['# Compact Nepali TinyASR · CPU only\nRun all in a fresh Colab session. Your original checkpoint remains unchanged. A new compact file is saved beside it on Drive and offered for download. The optional last cell compares both models on a small held-out sample from [OpenSLR 54](https://www.openslr.org/54/) (Google, CC BY-SA 4.0). This is a quick regression check, not a new full-test score. Based on [Telegram TinyASR](https://huggingface.co/TelegramMessenger/TinyASR/tree/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239) under Apache-2.0.']
del cells[next(i for i,c in enumerate(cells) if 'from inference import load' in ''.join(c['source'])):]
def add(src):
    compile(src,'cell','exec')
    cells.append(dict(cell_type='code',metadata={},id=f'compact-{len(cells)}',execution_count=None,outputs=[],source=src.splitlines(True)))
add("""import compact, shutil, tempfile
from google.colab import files
with tempfile.TemporaryDirectory() as d:
    packed=Path(d)/'nepali.compact.safetensors'
    compact.pack(weights,packed)
    dest=weights.with_name(packed.name)
    if not dest.exists():
        shutil.copyfile(packed,dest)
        print('Saved',dest)
    else:
        print('Existing Drive export preserved. Download this fresh copy below.')
    local=root/packed.name
    shutil.copyfile(packed,local)
files.download(str(local))
""")
add("""import corpus, io, zipfile, jiwer, inference
labels={}
for line in (corpus.fetch(True)[0].parent/'utt_spk_text.tsv').read_text().splitlines():
    uid,speaker,text=line.split('\\t',2)
    if corpus.split(speaker)=='test':
        labels[uid]=text
with zipfile.ZipFile(corpus.ROOT/'sample.zip') as z:
    clips=[(labels[Path(n).stem],z.read(n)) for n in z.namelist() if Path(n).stem in labels]
print(len(clips),'held-out examples, raw reference text')
refs=[s for s,_ in clips]
for path in (weights,local):
    model=inference.load(path)
    hyp=[inference.transcribe(model,io.BytesIO(audio)) for _,audio in clips]
    print(path.name,'WER',jiwer.wer(refs,hyp),'CER',jiwer.cer(refs,hyp))
    for ref,pred in zip(refs[:3],hyp[:3]):
        print(ref,'→',pred)
    del model
""")
Path('Nepali_Compact.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1))
