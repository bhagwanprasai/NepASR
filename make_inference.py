import json
from pathlib import Path
cells=[]
def add(s,md=False):
    c=dict(cell_type='markdown' if md else 'code',source=s.strip().splitlines(True),metadata={},id='infer-'+str(len(cells)))
    if not md:
        compile(s,'cell','exec')
        c.update(outputs=[],execution_count=None)
    cells.append(c)

old='7a22af6ecb5b28aab96afb92be6b528b079a4d7d'
new='0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239'
add("""# Nepali speech recognition · inference only
Use a fresh CPU runtime in Colab. Run all and mount the same Drive used for training. The first test replays two short [OpenSLR 54](https://openslr.org/54/) clips (Google, CC BY-SA 4.0). The final cell accepts recordings from your computer. Audio is processed in the Colab runtime. No training or checkpoint changes.

Based on [Telegram TinyASR](https://huggingface.co/TelegramMessenger/TinyASR/tree/"""+new+""") under [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). Modified for a Nepali CTC head and PyTorch activation functions.""",True)
add("""from pathlib import Path
import subprocess, os, sys
from google.colab import drive
drive.mount('/content/drive')
weights=Path('/content/drive/MyDrive/NepaliTinyASR/v1/full/best.safetensors')
assert weights.is_file(), f'Check your Drive account and path {weights}'
root=Path('/content/nepali_inference')
root.mkdir(exist_ok=True)
os.chdir(root)
subprocess.run([sys.executable,'-m','pip','install','-q','jiwer>=3,<5','soundfile','safetensors'],check=True)""")
for n in ['sources.json','asr.py','prepare.py','portable.py','corpus.py','compact.py','inference.py']:
    add(f"Path('{n}').write_text(r'''"+Path(n).read_text().replace(old,new)+"''',encoding='utf-8')")
add("""from inference import load, check, predict_file
model=load(weights)
print('Model ready')""")
add("""## Replay two held-out clips
The original test log predicted “देखि नेपाल टेलिभिजनबाट” and “विकि सय त्यहै”. Single-clip inference may differ from padded batch decoding. Skip this cell if OpenSLR is unavailable.""",True)
add("check(model)")
add("""## Try your own voice
Upload one or more recordings, each 0.25–30 seconds long. Rerun only this cell to try more files. For example, say “म भोलि बिहान सात बजे पोखरा जान्छु।”""",True)
add("""from google.colab import files
from IPython.display import Audio,display
for name in files.upload():
    print(name)
    display(Audio(filename=name))
    print(predict_file(model,Path(name)))""")
Path('Nepali_Inference.ipynb').write_text(json.dumps(dict(nbformat=4,nbformat_minor=5,cells=cells,metadata={'kernelspec':dict(name='python3',display_name='Python 3',language='python')}),ensure_ascii=False,indent=1))
