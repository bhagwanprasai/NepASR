"""Mixed precision storage and native low-RAM CPU INT8 loading for NepASR."""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import warnings
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file, save_file

FORMAT = "ne-ctc-mixed-v1"


def pack(src, dst):
    if dst.exists():
        raise FileExistsError(f"{dst} exists. Choose a new output path.")
    weights = load_file(str(src))
    if "head.1.weight" not in weights:
        raise ValueError("Expected a full Nepali CTC checkpoint")
    data = {}
    layout = {}
    sizes = {4: 0, 8: 0, 16: 0, 32: 0}
    for k, x in weights.items():
        if x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError(f"Expected finite FP32 weights in {k}")
        bits = 32
        if x.ndim == 2 and x.size % 64 == 0 and not k.startswith("head."):
            a = x.reshape(-1, 64)
            peak = np.abs(a).max(1, keepdims=True)
            for bits, limit in [(4, 7), (8, 127)]:
                scale16 = (peak / limit).astype(np.float16)
                scale16 = np.where(
                    (peak > 0) & (scale16.astype(np.float32) * limit < peak),
                    np.nextafter(scale16, np.float16(np.inf)),
                    scale16,
                )
                scale = scale16.astype(np.float32)
                scale = np.where(scale == 0, 1, scale)
                q = np.rint(a / scale).clip(-limit, limit).astype(np.int8)
                if bits == 4 and not np.array_equal(q * scale, a):
                    continue
                data[k + "@scale"] = scale.astype(np.float16)
                if bits == 4:
                    u = (q + 7).astype(np.uint8)
                    data[k] = u[:, ::2] | (u[:, 1::2] << 4)
                else:
                    data[k] = q
                break
        if bits == 32:
            if np.array_equal(x.astype(np.float16).astype(np.float32), x):
                bits = 16
                data[k] = x.astype(np.float16)
            else:
                data[k] = x
        sizes[bits] += x.size
        layout[k] = (bits, x.shape)
    tmp = dst.with_suffix(".partial")
    save_file(data, str(tmp), metadata={"format": FORMAT, "layout": json.dumps(layout)})
    rebuilt = unpack(tmp)
    assert rebuilt.keys() == weights.keys()
    for k, x in weights.items():
        if layout[k][0] == 8:
            assert np.all(abs(x - rebuilt[k]).reshape(-1, 64) <= data[k + "@scale"].astype("f") * 0.501)
        else:
            assert np.array_equal(x, rebuilt[k])
    tmp.replace(dst)
    print("Parameters by stored bit width", sizes)
    print(f"{src.stat().st_size/2**20:.2f} → {dst.stat().st_size/2**20:.2f} MiB", dst)


def _unpack_one(handle, layout: dict | None, key: str) -> np.ndarray:
    if layout is None:
        return handle.get_tensor(key)
    bits, shape = layout[key]
    x = handle.get_tensor(key)
    if bits == 4:
        x = np.stack((x & 15, x >> 4), axis=-1).reshape(-1, 64).astype(np.int8) - 7
    if bits == 16:
        x = x.astype(np.float32)
    if bits in (4, 8):
        x = x * handle.get_tensor(key + "@scale").astype(np.float32)
    out = x.reshape(shape)
    return np.ascontiguousarray(out, dtype=np.float32) if out.ndim > 0 else np.asarray(out, dtype=np.float32)


def unpack(path):
    with safe_open(str(path), framework="numpy") as f:
        meta = f.metadata() or {}
        if meta.get("format") != FORMAT:
            raise ValueError("Unexpected compact model format")
        layout = json.loads(meta["layout"])
        return {k: _unpack_one(f, layout, k) for k in layout}


def state(path):
    import torch
    from safetensors.torch import load_file as load_torch_file

    with safe_open(str(path), framework="numpy") as f:
        fmt = (f.metadata() or {}).get("format")
    if fmt == FORMAT:
        return {k: torch.from_numpy(v) for k, v in unpack(path).items()}
    return load_torch_file(str(path))


def _trim_memory() -> None:
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def load_int8_model(model_cls, weights_path: str | Path, *, left_context_frames: int = 128):
    """Stream weights directly from disk into native CPU INT8 linear layers.

    Auto-detects Nepali (117-char) vs bilingual ne+en (154-char) checkpoints from
    head.1.weight and never materializes the full 218 MiB FP32 model in RAM.
    """
    import torch
    from torch import nn
    from decode_lm import alphabet_for_size
    from scaling import ActivationDropoutAndLinear, SwooshLForward, SwooshRForward

    qcfg = torch.ao.quantization.QConfig(
        activation=torch.ao.quantization.PlaceholderObserver.with_args(dtype=torch.quint8, is_dynamic=True),
        weight=torch.ao.quantization.default_per_channel_weight_observer,
    )

    class QuantizedActivationLinear(nn.Module):
        def __init__(self, activation: str, weight: torch.Tensor, bias: torch.Tensor | None):
            super().__init__()
            self.activation = activation
            lin = nn.Linear(weight.shape[1], weight.shape[0], bias=bias is not None)
            with torch.no_grad():
                lin.weight.copy_(weight)
                if bias is not None:
                    lin.bias.copy_(bias)
            lin.qconfig = qcfg
            self.linear = torch.ao.nn.quantized.dynamic.Linear.from_float(lin)

        def forward(self, x):
            x = SwooshLForward(x) if self.activation == "SwooshL" else SwooshRForward(x)
            return self.linear(x)

    with safe_open(str(weights_path), framework="numpy") as f:
        meta = f.metadata() or {}
        layout = json.loads(meta["layout"]) if meta.get("format") == FORMAT else None
        available = set(layout.keys()) if layout is not None else set(f.keys())
        if layout is not None:
            num_classes = int(layout["head.1.weight"][1][0])
        else:
            num_classes = int(f.get_slice("head.1.weight").get_shape()[0])
        vocab = alphabet_for_size(num_classes)

        with torch.device("meta"):
            model = model_cls(complete="meta", vocab=vocab, left_context_frames=left_context_frames)

        def get_t(key: str) -> torch.Tensor:
            return torch.from_numpy(_unpack_one(f, layout, key))

        quantized_params = 0
        fp32_params = 0

        def populate(mod: nn.Module, prefix: str = "") -> None:
            nonlocal quantized_params, fp32_params
            # Reset any non-buffer positional-encoding meta tensors so they recompute on CPU
            pe = getattr(mod, "pe", None)
            if isinstance(pe, torch.Tensor) and pe.is_meta:
                mod.pe = None
            # Materialize direct parameters & buffers of this module
            for pname, p in list(mod._parameters.items()):
                if p is None:
                    continue
                full = f"{prefix}.{pname}" if prefix else pname
                t = get_t(full)
                mod._parameters[pname] = nn.Parameter(t, requires_grad=False)
                fp32_params += t.numel()
            for bname, b in list(mod._buffers.items()):
                if b is None:
                    continue
                full = f"{prefix}.{bname}" if prefix else bname
                if full in available:
                    t = get_t(full)
                    mod._buffers[bname] = t
                    fp32_params += t.numel()
                elif b.is_meta:
                    mod._buffers[bname] = torch.zeros(b.shape, dtype=b.dtype)

            for cname, child in list(mod.named_children()):
                full = f"{prefix}.{cname}" if prefix else cname
                is_head = full == "head" or full.startswith("head.")
                if not is_head and isinstance(child, ActivationDropoutAndLinear):
                    w = get_t(f"{full}.weight")
                    b = get_t(f"{full}.bias") if f"{full}.bias" in available else None
                    quantized_params += w.numel() + (b.numel() if b is not None else 0)
                    setattr(mod, cname, QuantizedActivationLinear(child.activation, w, b))
                    del w, b
                elif not is_head and isinstance(child, nn.Linear):
                    w = get_t(f"{full}.weight")
                    b = get_t(f"{full}.bias") if f"{full}.bias" in available else None
                    quantized_params += w.numel() + (b.numel() if b is not None else 0)
                    lin = nn.Linear(w.shape[1], w.shape[0], bias=b is not None)
                    with torch.no_grad():
                        lin.weight.copy_(w)
                        if b is not None:
                            lin.bias.copy_(b)
                    lin.qconfig = qcfg
                    setattr(mod, cname, torch.ao.nn.quantized.dynamic.Linear.from_float(lin))
                    del w, b, lin
                else:
                    populate(child, full)

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*quantize_per_channel.*")
            populate(model)

    model.eval()
    model._int8_stats = dict(quantized_params=quantized_params, fp32_params=fp32_params)
    _trim_memory()
    return model


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, nargs="?", default=Path("data/trained/best.safetensors"))
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    pack(args.source, args.output or args.source.with_name("nepali.compact.safetensors"))
