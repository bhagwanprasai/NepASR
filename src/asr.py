import sys, json, random, unicodedata, argparse
from pathlib import Path
import torch, torchaudio, soundfile, jiwer
from torch import nn
from safetensors.torch import load_file, save_file
sys.path.insert(0, "upstream/portable_encoder")
from subsampling import Conv2dSubsampling
from zipformer import Zipformer2

torch.set_num_threads(4)
torch.manual_seed(42)
random.seed(42)
base = Path("upstream/checkpoints/float32/hi-mr-ur")
alphabet = "_ ।,?!-" + "".join(map(chr,range(0x900,0x964))) + "०१२३४५६७८९"

class Nepali(nn.Module):
    def __init__(self,complete=None):
        super().__init__()
        c = json.loads((base/"config.json").read_text())["runtime_config"]
        keys = "num_encoder_layers downsampling_factor encoder_dim query_head_dim pos_head_dim value_head_dim num_heads feedforward_dim cnn_module_kernel"
        args = {k:tuple(c[f"{k}.{i}"] for i in range(6)) for k in keys.split()}
        self.encoder_embed = Conv2dSubsampling(in_channels=80,out_channels=192)
        self.encoder = Zipformer2(**args,output_downsampling_factor=2,
            encoder_unmasked_dim=(192,192,256,256,256,192),pos_dim=48,
            causal=True,chunk_size=(32,),left_context_frames=(128,))
        if complete is None:
            state = load_file(base/"model.dequantized.safetensors")
            self.load_state_dict({k:v for k,v in state.items() if k.startswith("encoder")})
            lang = state["lang_embed.weight"][1].clone()
        else:
            lang = torch.zeros(192)
        self.requires_grad_(False)
        self.language = nn.Parameter(lang)
        self.head = nn.Sequential(nn.LayerNorm(512),nn.Linear(512,len(alphabet)))
        if complete is not None:
            self.load_state_dict(complete,strict=True)
        self.eval()  # deterministic encoder, gradients still enabled
    def forward(self,path):
        audio,sr = soundfile.read(path,dtype="float32",always_2d=True)
        wav = torch.from_numpy(audio.mean(1))[None]
        if sr != 16000:
            wav = torchaudio.functional.resample(wav,sr,16000)
        if not 4000 <= wav.numel() <= 480000:
            raise ValueError(f"{path}: use clips from 0.25 to 30 seconds")
        x = torchaudio.compliance.kaldi.fbank(wav,num_mel_bins=80,snip_edges=False)
        x,lens = self.encoder_embed(x[None],torch.tensor([len(x)]))
        x,lens = self.encoder((x+self.language).transpose(0,1),lens)
        return self.head(x[:int(lens[0])]).log_softmax(-1)

def read(path):
    rows = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        s = " ".join(unicodedata.normalize("NFC",r["text"]).split())
        bad = set(s)-set(alphabet[1:])
        if bad or not any("अ"<=x<="ह" for x in s):
            raise ValueError(f"Check transcript {s!r}, unsupported {bad}")
        rows.append(((path.parent/r["audio"]).resolve(strict=True),s))
    if not rows:
        raise ValueError(f"Empty manifest {path}")
    return rows

def decode(p):
    return "".join(alphabet[i] for i in p.argmax(-1).flatten().unique_consecutive() if i).strip()

def loss(p,s):
    ids = [alphabet.index(x) for x in s]
    if len(ids)+sum(a==b for a,b in zip(ids,ids[1:])) > len(p):
        raise ValueError(f"Too many characters for audio duration: {s}")
    return nn.functional.ctc_loss(p,torch.tensor(ids),[len(p)],[len(ids)])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,default=Path("data"))
    parser.add_argument("--epochs",type=int,default=5)
    parser.add_argument("--audio")
    parser.add_argument("--unfreeze",action="store_true")
    a = parser.parse_args()
    model = Nepali()
    out = a.data/"best.safetensors"
    if a.audio:
        model.load_state_dict(load_file(out))
        with torch.no_grad():
            print(decode(model(a.audio)))
        return
    train,valid = [read(a.data/(name+".jsonl")) for name in ("train","valid")]
    if {x for x,_ in train} & {x for x,_ in valid}:
        raise ValueError("Overlapping train and validation audio")
    groups = [dict(params=model.head.parameters(),lr=.001),dict(params=[model.language],lr=.0001)]
    if a.unfreeze:
        last = model.encoder.encoders[-1].requires_grad_(True)
        groups.append(dict(params=last.parameters(),lr=.00001))
    opt = torch.optim.AdamW(groups)
    best = float("inf")
    for epoch in range(a.epochs):
        random.shuffle(train)
        total = 0
        for x,s in train:
            opt.zero_grad()
            value = loss(model(x),s)
            value.backward()
            nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True)
            opt.step()
            total += value.item()
        with torch.no_grad():
            scores = [(model(x),s) for x,s in valid]
            dev = sum(loss(p,s).item() for p,s in scores)/len(valid)
            refs = [s for _,s in scores]
            hyps = [decode(p) for p,_ in scores]
            print(epoch+1,"train",total/len(train),"valid",dev,"CER",jiwer.cer(refs,hyps),"WER",jiwer.wer(refs,hyps),flush=True)
            if dev < best:
                save_file(model.state_dict(),out)
                best = dev

if __name__ == "__main__":
    main()
