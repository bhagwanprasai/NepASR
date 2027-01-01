"""Run from the repository root with src on PYTHONPATH."""
from pathlib import Path
import sys, io, json, gzip
import onnx
import torch
import torchaudio.compliance.kaldi as kaldi
import prepare

# Keep offline attention masking during tracing (upstream defaults to streaming).
sys.path.insert(0, str(prepare.dst))
import zipformer
import inspect, textwrap
method = textwrap.dedent(inspect.getsource(zipformer.Zipformer2.forward))
method = method.replace('attn_mask = None', 'attn_mask = self._get_attn_mask(x, chunk_size, left_context_chunks)')
exec(method, vars(zipformer))
zipformer.Zipformer2.forward = zipformer.forward
conv = textwrap.dedent(inspect.getsource(zipformer.ConvolutionModule.forward))
exec(conv.replace("and not torch.jit.is_tracing()", ""), vars(zipformer))
zipformer.ConvolutionModule.forward = zipformer.forward
from compact import state
from asr import Nepali

class Browser(torch.nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.model = Nepali(state(weights))
        # Real and imaginary DFT bases for the Kaldi 25 ms Povey window.
        basis = torch.fft.rfft(torch.eye(400), n=512)[:, :256]
        self.dft = torch.cat([basis.real, basis.imag], 1) * torch.hann_window(400, periodic=False).pow(.85)[:, None]
        self.mel = kaldi.get_mel_banks(80,512,16000,20,0,100,-500,1)[0].T.contiguous()
        self.indices = torch.arange(647)[:, None]*160 + torch.arange(400)

    def forward(self, audio):
        padded = torch.cat([audio[:120].flip(0),audio,audio[-120:].flip(0)])
        frames = padded[self.indices]
        frames = frames - frames.mean(1,keepdim=True)
        frames = frames - .97*torch.cat([frames[:,:1],frames[:,:-1]],1)
        real, imag = (frames @ self.dft).chunk(2,1)
        features = ((real.square()+imag.square()) @ self.mel).clamp_min(2**-23).log()
        m = self.model
        x,n = m.encoder_embed(features[None], torch.tensor([647]))
        x,n = m.encoder((x+m.language).transpose(0,1),n)
        return m.head(x[:,0]).argmax(-1).int()

def compress(graph):
    """Recover exact blockwise INT8 storage from exported linear weights."""
    import numpy as np
    from onnx import numpy_helper, helper, TensorProto

    nodes = []
    extra = []
    for tensor in graph.graph.initializer:
        if tensor.data_type != TensorProto.FLOAT or len(tensor.dims) != 2:
            continue
        # ONNX MatMul stores the transpose of PyTorch's linear weight.
        matrix = numpy_helper.to_array(tensor).T
        if matrix.size < 4096 or matrix.size % 64:
            continue
        blocks = matrix.reshape(-1, 64)
        scales = np.abs(blocks).max(axis=1, keepdims=True) / 127
        scales[scales == 0] = 1
        codes = np.rint(blocks / scales).astype(np.int8)
        if not np.array_equal(codes * scales, blocks):
            continue
        key = tensor.name
        tensor.CopyFrom(numpy_helper.from_array(codes, key+'_codes'))
        extra.extend([
            numpy_helper.from_array(scales, key+'_scale'),
            numpy_helper.from_array(np.array(matrix.shape, dtype=np.int64), key+'_shape'),
        ])
        nodes.extend([
            helper.make_node('Cast', [tensor.name], [key+'_float'], to=TensorProto.FLOAT),
            helper.make_node('Mul', [key+'_float', key+'_scale'], [key+'_blocks']),
            helper.make_node('Reshape', [key+'_blocks', key+'_shape'], [key+'_weight']),
            helper.make_node('Transpose', [key+'_weight'], [key]),
        ])
    graph.graph.initializer.extend(extra)
    nodes.extend(graph.graph.node)
    del graph.graph.node[:]
    graph.graph.node.extend(nodes)


if __name__ == '__main__':
    weights = Path(sys.argv[1] if len(sys.argv)>1 else 'models/nepali.compact.safetensors')
    net = Browser(weights).eval()
    audio = torch.randn(647*160)*.05
    buffer = io.BytesIO()
    torch.onnx.export(net,audio,buffer,dynamo=False,opset_version=17,input_names=['audio'],output_names=['ids'])
    graph = onnx.load_model_from_string(buffer.getvalue())
    compress(graph)
    onnx.checker.check_model(graph)
    payload = gzip.compress(graph.SerializeToString(), compresslevel=3, mtime=0)
    if len(payload) >= 100_000_000:
        raise ValueError("Model too large for deployment. Use the compact v2 weights.")
    Path('vercel/nep-v2.bin').write_bytes(payload)
    Path('vercel/alphabet.json').write_text(json.dumps(net.model.alphabet))
