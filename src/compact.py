"""Mixed precision storage for Nepali TinyASR. Decode to FP32 on CPU."""
import argparse
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file,save_file

FORMAT='ne-ctc-mixed-v1'

def pack(src,dst):
    if dst.exists():
        raise FileExistsError(f'{dst} exists. Choose a new output path.')
    weights=load_file(str(src))
    if 'head.1.weight' not in weights:
        raise ValueError('Expected a full Nepali CTC checkpoint')
    data={}
    layout={}
    sizes={4:0,8:0,16:0,32:0}
    for k,x in weights.items():
        if x.dtype!=np.float32 or not np.isfinite(x).all():
            raise ValueError(f'Expected finite FP32 weights in {k}')
        bits=32
        if x.ndim==2 and x.size%64==0 and not k.startswith('head.'):
            a=x.reshape(-1,64)
            peak=np.abs(a).max(1,keepdims=True)
            for bits,limit in [(4,7),(8,127)]:
                scale=(peak/limit).astype(np.float16).astype(np.float32)
                scale=np.where(scale==0,1,scale)
                q=np.rint(a/scale).clip(-limit,limit).astype(np.int8)
                if bits==4 and not np.array_equal(q*scale,a):
                    continue
                data[k+'@scale']=scale.astype(np.float16)
                if bits==4:
                    u=(q+7).astype(np.uint8)
                    data[k]=u[:,::2] | (u[:,1::2]<<4)
                else:
                    data[k]=q
                break
        if bits==32:
            if np.array_equal(x.astype(np.float16).astype(np.float32),x):
                bits=16
                data[k]=x.astype(np.float16)
            else:
                data[k]=x
        sizes[bits]+=x.size
        layout[k]=(bits,x.shape)
    tmp=dst.with_suffix('.partial')
    save_file(data,str(tmp),metadata={'format':FORMAT,'layout':json.dumps(layout)})
    rebuilt=unpack(tmp)
    assert rebuilt.keys()==weights.keys()
    for k,x in weights.items():
        if layout[k][0]==8:
            assert np.all(abs(x-rebuilt[k]).reshape(-1,64)<=data[k+'@scale'].astype('f')*.501)
        else:
            assert np.array_equal(x,rebuilt[k])
    tmp.replace(dst)
    print('Parameters by stored bit width',sizes)
    print(f'{src.stat().st_size/2**20:.2f} → {dst.stat().st_size/2**20:.2f} MiB',dst)

def unpack(path):
    with safe_open(str(path),framework='numpy') as f:
        meta=f.metadata() or {}
        if meta.get('format')!=FORMAT:
            raise ValueError('Unexpected compact model format')
        out={}
        for k,(bits,shape) in json.loads(meta['layout']).items():
            x=f.get_tensor(k)
            if bits==4:
                x=np.stack((x&15,x>>4),axis=-1).reshape(-1,64).astype(np.int8)-7
            if bits==16:
                x=x.astype(np.float32)
            if bits in (4,8):
                x=x*f.get_tensor(k+'@scale').astype(np.float32)
            out[k]=x.reshape(shape)
        return out

def state(path):
    import torch
    from safetensors.torch import load_file
    with safe_open(str(path),framework='numpy') as f:
        fmt=(f.metadata() or {}).get('format')
    if fmt==FORMAT:
        return {k:torch.from_numpy(v) for k,v in unpack(path).items()}
    return load_file(str(path))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path,nargs='?',default=Path('data/trained/best.safetensors'))
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    pack(args.source,args.output or args.source.with_name('nepali.compact.safetensors'))
