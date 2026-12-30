"""One GPU or CPU, float32, speaker-disjoint Nepali CTC transfer."""
import argparse, io, json, math, random, time, unicodedata, zipfile
from functools import lru_cache
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import corpus
import torch, torchaudio, soundfile as sf, jiwer
from torch import nn
from torch.utils.data import DataLoader
from safetensors.torch import load_file, save_file

def clean(text):
    text = unicodedata.normalize('NFC',text).replace('\u200d','').replace('\u200c','')
    text = ' '.join(text.replace('.','।').split())
    if set(text)-set(alphabet[1:]) or not any('अ'<=c<='ह' for c in text):
        return ''
    return text

def manifests(smoke, out):
    files = corpus.fetch(smoke)
    labels = {}
    with (corpus.ROOT/'utt_spk_text.tsv').open() as f:
        for line in f:
            uid,spk,s = line.rstrip('\n').split('\t',2)
            labels[uid]=(spk,s)
    parts={k:[] for k in ['train','valid','test']}
    seen=set()
    for path in files:
        with zipfile.ZipFile(path) as z:
            for name in sorted(z.namelist()):
                if not name.endswith('.flac'):
                    continue
                uid=Path(name).stem
                if uid in seen or uid not in labels:
                    continue
                seen.add(uid)
                spk,s=labels[uid]
                s=clean(s)
                if s and spk:
                    parts[corpus.split(spk)].append((str(path),name,spk,s))
    if not smoke and len(seen)<150000:
        raise ValueError(f'Only {len(seen)} matched recordings. Check archive layout.')
    speakers=set()
    for name,rows in parts.items():
        if smoke:
            del rows[8 if name=='train' else 4:]
        ids={r[2] for r in rows}
        if not rows or ids & speakers:
            raise ValueError('Missing split or speaker overlap')
        speakers.update(ids)
        print(name,len(rows),'clips',len(ids),'speakers')
        with (out/f'{name}.jsonl').open('w') as f:
            for path,member,spk,s in rows:
                print(json.dumps(dict(archive=path,member=member,speaker=spk,text=s),ensure_ascii=False),file=f)
    return parts

@lru_cache(maxsize=16)
def archive(path):
    return zipfile.ZipFile(path)

def features(source):
    x,sr=sf.read(source,dtype='float32',always_2d=True)
    if not .25<=len(x)/sr<=30:
        return None
    x=torch.from_numpy(x.mean(1))[None]
    if sr!=16000:
        x=torchaudio.functional.resample(x,sr,16000)
    return torchaudio.compliance.kaldi.fbank(x,num_mel_bins=80,snip_edges=False)

def collate(rows):
    xs,refs,ids=[],[],[]
    for path,name,_,s in rows:
        x=features(io.BytesIO(archive(path).read(name)))
        need=len(s)+sum(a==b for a,b in zip(s,s[1:]))
        if x is None or ((len(x)-7)//2+1)//2<need:
            continue
        xs.append(x)
        refs.append(s)
        ids.append(Path(name).stem)
    if not xs:
        return None
    return nn.utils.rnn.pad_sequence(xs,batch_first=True,padding_value=-23.),torch.tensor(list(map(len,xs))),refs,ids

def forward(model,x,lens):
    dev=model.language.device
    x,lens=model.encoder_embed(x.to(dev),lens.to(dev))
    mask=torch.arange(x.size(1),device=dev)[None,:]>=lens[:,None]
    x,lens=model.encoder((x+model.language).transpose(0,1),lens,mask)
    return model.head(x).float().log_softmax(-1),lens.cpu()

def step(model,batch):
    x,lens,refs,_=batch
    p,n=forward(model,x,lens)
    targets=torch.tensor([alphabet.index(c) for s in refs for c in s],device=p.device)
    loss=nn.functional.ctc_loss(p,targets,n,torch.tensor(list(map(len,refs))))
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite CTC loss')
    return loss,p,n

@torch.no_grad()
def evaluate(model,loader,output=None):
    refs,hyps,ids=[],[],[]
    total=0.
    for batch in loader:
        if batch is None:
            continue
        loss,p,n=step(model,batch)
        total+=loss.item()*len(n)
        refs.extend(batch[2])
        ids.extend(batch[3])
        tokens=p.argmax(-1).cpu()
        for i,t in enumerate(n):
            hyps.append(''.join(alphabet[j] for j in tokens[:t,i].unique_consecutive() if j).strip())
    if not refs:
        raise ValueError('No usable evaluation examples')
    if output:
        with output.open('w') as f:
            for uid,r,h in zip(ids,refs,hyps):
                print(json.dumps(dict(id=uid,reference=r,prediction=h),ensure_ascii=False),file=f)
        print('Example:',refs[0],'→',hyps[0])
    return dict(loss=total/len(refs),cer=jiwer.cer(refs,hyps),wer=jiwer.wer(refs,hyps),clips=len(refs))

def atomic(path,writer):
    tmp=path.with_suffix('.tmp')
    writer(tmp)
    tmp.replace(path)

def main(a):
    global alphabet
    corpus.bootstrap()
    from asr import Nepali, alphabet
    smoke=a.mode=='smoke'
    dev='cuda' if torch.cuda.is_available() and not a.cpu else 'cpu'
    if a.mode=='full' and dev!='cuda' and not a.cpu:
        raise RuntimeError('Select a GPU runtime before full training')
    print('Device:',torch.cuda.get_device_name() if dev=='cuda' else dev)
    torch.set_float32_matmul_precision('high')
    out=a.output/('smoke' if smoke else 'full')
    out.mkdir(exist_ok=True,parents=True)
    best=out/'best.safetensors'
    latest=out/'resume.pt'
    model=Nepali().to(dev)
    if a.mode=='infer':
        model.load_state_dict(load_file(a.weights or best))
        x=features(a.audio)
        if x is None:
            raise ValueError('Use a 0.25–30 second recording')
        from asr import decode
        with torch.no_grad():
            p,n=forward(model,x[None],torch.tensor([len(x)]))
            print(decode(p[:n[0]]))
        return
    parts=manifests(smoke,out)
    batch_size=a.batch or (2 if smoke else 16)
    def loader(split,start=0,epoch=0):
        rows=parts[split].copy()
        if split=='train':
            random.Random(42+epoch).shuffle(rows)
        return DataLoader(rows[start*batch_size:],batch_size=batch_size,collate_fn=collate,
                          num_workers=a.workers,pin_memory=dev=='cuda')
    # Keep Zipformer in deterministic eval mode. Only update the last two
    # stacks and head. Freeze the language vector to avoid early-stack backprop.
    model.language.requires_grad_(False)
    tail=model.encoder.encoders[-2:].requires_grad_(True)
    opt=torch.optim.AdamW([dict(params=model.head.parameters(),lr=.001),
                          dict(params=tail.parameters(),lr=.00003)],weight_decay=.01)
    params={k:v for k,v in model.named_parameters() if v.requires_grad}
    config=dict(revision=corpus.REV,alphabet=alphabet,batch=batch_size,
                train=corpus.digest(out/'train.jsonl'),version=1)
    first=offset=steps=0
    lowest=math.inf
    def restore():
        state=torch.load(latest,map_location='cpu',weights_only=True)
        # The original run used identical model and encoder files (see docs/provenance.json).
        if (state['config']['revision']=='7a22af6ecb5b28aab96afb92be6b528b079a4d7d'
                and corpus.REV=='0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239'):
            state['config']['revision']=corpus.REV
        if state['config']!=config:
            raise ValueError('Run configuration changed. Choose another output directory.')
        with torch.no_grad():
            for k,v in params.items():
                v.copy_(state['weights'][k])
        opt.load_state_dict(state['optimizer'])
        return state['epoch'],state['offset'],state['steps'],state['lowest']
    def checkpoint(epoch,offset):
        atomic(latest,lambda p:torch.save(dict(config=config,weights={k:v.detach() for k,v in params.items()},
            optimizer=opt.state_dict(),epoch=epoch,offset=offset,steps=steps,lowest=lowest),p))
    if not smoke and latest.exists():
        first,offset,steps,lowest=restore()
        print('Resuming at epoch',first+1,'batch',offset)
    if smoke:
        probe=next(iter(loader('train')))
        before=step(model,probe)[0].item()
        original=model.head[1].weight.detach().clone()
        enc=next(p for p in tail.parameters() if p.ndim==2)
        old_enc=enc.detach().clone()
    start=time.monotonic()
    for epoch in range(first,1 if smoke else a.epochs):
        count=0
        for i,batch in enumerate(loader('train',offset,epoch),offset):
            if batch is None:
                continue
            opt.zero_grad(set_to_none=True)
            loss,_,_=step(model,batch)
            loss.backward()
            nn.utils.clip_grad_norm_(list(params.values()),5,error_if_nonfinite=True)
            opt.step()
            steps+=1
            count+=len(batch[2])
            if smoke or steps%100==0:
                print(f'epoch {epoch+1} step {steps} batch {i+1} loss {loss.item():.4f} elapsed {time.monotonic()-start:.1f}s',flush=True)
            if not smoke and steps%500==0:
                checkpoint(epoch,i+1)
        if not count and not offset:
            raise ValueError('Empty training split')
        offset=0
        metrics=evaluate(model,loader('valid'))
        print('Validation',metrics,flush=True)
        with (out/'history.jsonl').open('a') as f:
            print(json.dumps(dict(epoch=epoch+1,steps=steps,**metrics)),file=f)
        if metrics['loss']<lowest:
            lowest=metrics['loss']
            atomic(best,lambda p:save_file(model.state_dict(),str(p)))
        checkpoint(epoch+1,0)
    if smoke:
        if a.probe_batch:
            # Check the requested batch size on real, repeated short clips.
            x,lens,refs,ids=probe
            idx=torch.arange(a.probe_batch)%len(refs)
            big=(x[idx],lens[idx],[refs[i] for i in idx],[ids[i] for i in idx])
            opt.zero_grad(set_to_none=True)
            check=step(model,big)[0]
            check.backward()
            nn.utils.clip_grad_norm_(list(params.values()),5,error_if_nonfinite=True)
            opt.zero_grad(set_to_none=True)
            print('Batch forward/backward passed:',len(idx))
            if dev=='cuda':
                print('Peak GPU memory GiB',round(torch.cuda.max_memory_allocated()/2**30,2))
        after=step(model,probe)[0].item()
        print('Probe loss',before,'→',after)
        assert after<before and not torch.equal(original,model.head[1].weight) and not torch.equal(old_enc,enc)
        expected=model.head[1].weight.detach().clone()
        with torch.no_grad():
            model.head[1].weight.zero_()
        assert restore()[:3]==(1,0,steps)
        torch.testing.assert_close(model.head[1].weight,expected)
    fresh=Nepali()
    fresh.load_state_dict(load_file(best))
    fresh.to(dev)
    if smoke:
        with torch.no_grad():
            # Check every saved parameter and persistent buffer exactly.
            torch.testing.assert_close(fresh.state_dict(),model.state_dict(),rtol=0,atol=0)
            print('Checkpoint weights and buffers match exactly')
            prior=torch.get_float32_matmul_precision()
            try:
                torch.set_float32_matmul_precision('highest')
                actual=step(fresh,probe)[1]
                expected=step(model,probe)[1]
                print('Reload max absolute log-probability difference:',(actual-expected).abs().max().item())
                torch.testing.assert_close(actual,expected,rtol=0,atol=0.003 if dev=='cuda' else 1e-5)
            finally:
                torch.set_float32_matmul_precision(prior)
    test=evaluate(fresh,loader('test'),out/'predictions.jsonl')
    print('Test',test)
    report=dict(test=test,steps=steps,device=dev,seconds=time.monotonic()-start)
    if smoke:
        report.update(before=before,after=after)
    (out/'metrics.json').write_text(json.dumps(report,indent=2))
    print('SMOKE PASS' if smoke else 'TRAINING COMPLETE',out)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['smoke','full','infer'],default='smoke')
    p.add_argument('--output',type=Path,default=Path('data/runs'))
    p.add_argument('--epochs',type=int,default=5)
    p.add_argument('--batch',type=int)
    p.add_argument('--probe-batch',type=int)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--audio',type=Path)
    p.add_argument('--weights',type=Path)
    p.add_argument('--cpu',action='store_true')
    main(p.parse_args())
