"""NepASR Zipformer2 CTC model (Nepali & bilingual ne+en) with native continuous streaming."""
import argparse
import json
import random
import sys
import unicodedata
from pathlib import Path

import jiwer
import numpy as np
import soundfile
import torch
import torchaudio
from safetensors.torch import load_file, save_file
from torch import nn

sys.path.insert(0, "upstream/portable_encoder")
from subsampling import Conv2dSubsampling
from zipformer import Zipformer2
from decode_lm import ALPHABET_BILINGUAL, ALPHABET_NE, alphabet_for_size

torch.set_num_threads(4)
torch.manual_seed(42)
random.seed(42)
base = Path("upstream/checkpoints/float32/hi-mr-ur")
alphabet = ALPHABET_NE


class Nepali(nn.Module):
    def __init__(
        self,
        complete=None,
        *,
        vocab: str | None = None,
        chunk_size: int = 32,
        left_context_frames: int = 128,
    ):
        super().__init__()
        if vocab is None:
            if isinstance(complete, dict) and "head.1.weight" in complete:
                vocab = alphabet_for_size(complete["head.1.weight"].shape[0])
            else:
                vocab = ALPHABET_NE
        self.alphabet = vocab
        self.chunk_size = int(chunk_size)
        self.left_context_frames = int(left_context_frames)

        c = json.loads((base / "config.json").read_text())["runtime_config"]
        keys = (
            "num_encoder_layers downsampling_factor encoder_dim query_head_dim "
            "pos_head_dim value_head_dim num_heads feedforward_dim cnn_module_kernel"
        )
        args = {k: tuple(c[f"{k}.{i}"] for i in range(6)) for k in keys.split()}
        self.encoder_embed = Conv2dSubsampling(in_channels=80, out_channels=192)
        self.encoder = Zipformer2(
            **args,
            output_downsampling_factor=2,
            encoder_unmasked_dim=(192, 192, 256, 256, 256, 192),
            pos_dim=48,
            causal=True,
            chunk_size=(self.chunk_size,),
            left_context_frames=(self.left_context_frames,),
        )
        if complete is None:
            state = load_file(base / "model.dequantized.safetensors")
            self.load_state_dict({k: v for k, v in state.items() if k.startswith("encoder")})
            lang = state["lang_embed.weight"][1].clone()
        else:
            lang = torch.zeros(192)
        self.requires_grad_(False)
        self.language = nn.Parameter(lang)
        self.head = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, len(self.alphabet)))
        if isinstance(complete, dict):
            self.load_state_dict(complete, strict=True)
        self.eval()  # deterministic encoder, gradients still enabled

    def load_with_head_expansion(self, state_dict: dict[str, torch.Tensor]) -> None:
        """Warm-start a bilingual (154-char) model from a Nepali (117-char) checkpoint.

        Preserves 100% of encoder, language, LayerNorm, and rows 0..116 of the CTC
        head so Nepali accuracy is preserved from step 0 while rows 117..153 learn English.
        """
        old_w = state_dict.get("head.1.weight")
        if old_w is None or old_w.shape[0] == len(self.alphabet):
            self.load_state_dict(state_dict, strict=True)
            return
        if old_w.shape[0] > len(self.alphabet):
            raise ValueError(
                f"Cannot shrink head from {old_w.shape[0]} to {len(self.alphabet)} classes"
            )
        n_old = old_w.shape[0]
        body = {k: v for k, v in state_dict.items() if not k.startswith("head.1.")}
        missing, unexpected = self.load_state_dict(body, strict=False)
        if unexpected or set(missing) != {"head.1.weight", "head.1.bias"}:
            raise ValueError(f"Unexpected state mismatch during head expansion: {missing}, {unexpected}")
        with torch.no_grad():
            self.head[1].weight[:n_old].copy_(state_dict["head.1.weight"])
            self.head[1].bias[:n_old].copy_(state_dict["head.1.bias"])
            # Initialize new English rows gently so step-0 Nepali predictions stay intact
            nn.init.normal_(self.head[1].weight[n_old:], mean=0.0, std=0.01)
            self.head[1].bias[n_old:].fill_(-2.0)

    def forward_waveform(self, wav, normalize: bool = False):
        if wav.ndim == 1:
            wav = wav[None]
        if wav.numel() < 4000:
            raise ValueError("use clips at least 0.25 seconds long")
        if normalize:
            rms = wav.pow(2).mean().sqrt().item()
            if rms > 1e-4:
                wav = (wav * min(0.1 / rms, 10.0)).clamp(-1.0, 1.0)
        dev = self.language.device
        x = torchaudio.compliance.kaldi.fbank(wav.cpu(), num_mel_bins=80, snip_edges=False)
        x, lens = self.encoder_embed(x[None].to(dev), torch.tensor([len(x)], device=dev))
        x, lens = self.encoder((x + self.language).transpose(0, 1), lens)
        return self.head(x[: int(lens[0])]).float().log_softmax(-1)

    def forward(self, path, normalize: bool = False):
        audio, sr = soundfile.read(path, dtype="float32", always_2d=True)
        wav = torch.from_numpy(audio.mean(1))[None]
        if sr != 16000:
            wav = torchaudio.functional.resample(wav, sr, 16000)
        if wav.numel() < 4000:
            raise ValueError(f"{path}: use clips at least 0.25 seconds long")
        return self.forward_waveform(wav, normalize=normalize)


class StreamingRecognizer:
    """True stateful continuous Zipformer2 streaming recognizer (unlimited duration, O(1) RAM).

    Carries exact Conv2dSubsampling + Zipformer2 KV/conv caches across every 0.64s chunk
    with configurable left_context_frames (e.g. 128=2.56s, 256=5.12s, 512=10.24s).
    """

    def __init__(self, model: Nepali, *, normalize: bool = True, decoder=None):
        self.model = model
        self.dev = model.language.device
        self.chunk_size = int(model.chunk_size)  # 32 frames at 50 fps = 0.64s
        self.hop_fbank = 2 * self.chunk_size  # 64 fbank frames at 100 fps
        # Conv2dSubsampling.streaming_forward consumes (T - 7)//2 - 3 == chunk_size frames
        self.in_fbank = 7 + 2 * (self.chunk_size + 3)  # 77 fbank frames
        self.overlap_fbank = self.in_fbank - self.hop_fbank  # 13 frames
        self.normalize = bool(normalize)
        self.decoder = decoder
        self.reset()

    def reset(self) -> None:
        self.sub_state = self.model.encoder_embed.get_init_states(1, device=self.dev)
        self.enc_states = self.model.encoder.get_init_states(1, device=self.dev)
        self._seen_frames = 0
        # Keep trailing audio samples so fbank frames stay continuous across PCM pushes
        self._pcm_buf = np.zeros(0, dtype=np.float32)
        self._fbank_buf = torch.zeros((0, 80), dtype=torch.float32)
        self._running_rms = 0.05
        self._prev_token = -1
        self._chars: list[str] = []
        self._log_probs_chunks: list[np.ndarray] = []
        self.total_samples = 0

    def _compute_fbank(self, pcm: np.ndarray) -> torch.Tensor:
        if len(pcm) == 0:
            return torch.zeros((0, 80), dtype=torch.float32)
        if not pcm.flags.writeable:
            pcm = pcm.copy()
        wav = torch.from_numpy(pcm)[None]
        if self.normalize:
            rms = float(wav.pow(2).mean().sqrt().item())
            if rms > 2e-3:
                # Smooth EMA gain tracking avoids abrupt volume jumps between chunks
                self._running_rms = 0.85 * self._running_rms + 0.15 * rms
            gain = min(0.1 / max(self._running_rms, 1e-4), 10.0)
            wav = (wav * gain).clamp(-1.0, 1.0)
        return torchaudio.compliance.kaldi.fbank(wav, num_mel_bins=80, snip_edges=True)

    @torch.inference_mode()
    def _step_fbank_window(self, window: torch.Tensor) -> None:
        x = window[None].to(self.dev)
        lens = torch.tensor([window.size(0)], device=self.dev)
        x, lens, self.sub_state = self.model.encoder_embed.streaming_forward(x, lens, self.sub_state)
        left_ctx = self.model.left_context_frames
        seq_len = x.size(1)
        pad_left = max(0, left_ctx - self._seen_frames)
        mask = torch.zeros((1, left_ctx + seq_len), dtype=torch.bool, device=self.dev)
        if pad_left > 0:
            mask[:, :pad_left] = True
        x, lens, self.enc_states = self.model.encoder.streaming_forward(
            (x + self.model.language).transpose(0, 1), lens, self.enc_states, mask
        )
        self._seen_frames += seq_len
        lp = self.model.head(x[: int(lens[0])]).float().log_softmax(-1)[:, 0, :].cpu()
        self._log_probs_chunks.append(lp.numpy())
        # Incremental greedy update for instant low-latency partial display
        alpha = self.model.alphabet
        for idx in lp.argmax(dim=-1).tolist():
            if idx != self._prev_token and idx != 0:
                self._chars.append(alpha[idx])
            self._prev_token = idx

    def accept_waveform(self, pcm_16k: np.ndarray, *, keep_logprobs: bool = False) -> str:
        """Push an arbitrary chunk of 16 kHz mono float32 audio and return current transcript."""
        if len(pcm_16k) == 0:
            return self.text
        arr = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
        self.total_samples += len(arr)
        self._pcm_buf = np.concatenate([self._pcm_buf, arr]) if len(self._pcm_buf) else arr
        # Kaldi fbank with snip_edges=True needs >= 400 samples (25ms) and steps by 160 (10ms)
        if len(self._pcm_buf) >= 400:
            n_frames = 1 + (len(self._pcm_buf) - 400) // 160
            consume_end = (n_frames - 1) * 160 + 400
            fb = self._compute_fbank(self._pcm_buf[:consume_end])
            # Keep trailing 240 samples (15ms) overlap so the next frame aligns cleanly
            self._pcm_buf = self._pcm_buf[n_frames * 160 :]
            self._fbank_buf = torch.cat([self._fbank_buf, fb], dim=0) if self._fbank_buf.numel() else fb

        while self._fbank_buf.size(0) >= self.in_fbank:
            win = self._fbank_buf[: self.in_fbank]
            self._step_fbank_window(win)
            self._fbank_buf = self._fbank_buf[self.hop_fbank :]
            if not keep_logprobs and len(self._log_probs_chunks) > 4:
                self._log_probs_chunks = self._log_probs_chunks[-4:]
        return self.text

    def finish(self, *, keep_logprobs: bool = False) -> str:
        """Flush trailing buffered audio with right silence padding and return final text."""
        tail_pad = np.zeros(int(0.45 * 16000), dtype=np.float32)
        self.accept_waveform(tail_pad, keep_logprobs=keep_logprobs)
        if self._fbank_buf.size(0) > 0:
            need = self.in_fbank - self._fbank_buf.size(0)
            if need > 0:
                pad = torch.full((need, 80), -23.0, dtype=torch.float32)
                win = torch.cat([self._fbank_buf, pad], dim=0)
            else:
                win = self._fbank_buf[: self.in_fbank]
            self._step_fbank_window(win)
            self._fbank_buf = torch.zeros((0, 80), dtype=torch.float32)
        if keep_logprobs and self.decoder is not None and self._log_probs_chunks:
            full_lp = np.concatenate(self._log_probs_chunks, axis=0)
            return self.decoder.decode(full_lp)
        return self.text

    @property
    def text(self) -> str:
        return "".join(self._chars).strip()

    @property
    def duration_s(self) -> float:
        return self.total_samples / 16000.0

    def all_logprobs(self) -> np.ndarray:
        if not self._log_probs_chunks:
            return np.zeros((0, len(self.model.alphabet)), dtype=np.float32)
        return np.concatenate(self._log_probs_chunks, axis=0)


def read(path):
    rows = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        s = " ".join(unicodedata.normalize("NFC", r["text"]).split())
        bad = set(s) - set(alphabet[1:])
        if bad or not any("अ" <= x <= "ह" for x in s):
            raise ValueError(f"Check transcript {s!r}, unsupported {bad}")
        rows.append(((path.parent / r["audio"]).resolve(strict=True), s))
    if not rows:
        raise ValueError(f"Empty manifest {path}")
    return rows


def decode(p, vocab: str | None = None):
    chars = vocab or alphabet
    return "".join(chars[i] for i in p.argmax(-1).flatten().unique_consecutive() if i).strip()


def loss(p, s, vocab: str | None = None):
    chars = vocab or alphabet
    ids = [chars.index(x) for x in s]
    if len(ids) + sum(a == b for a, b in zip(ids, ids[1:])) > len(p):
        raise ValueError(f"Too many characters for audio duration: {s}")
    return nn.functional.ctc_loss(p, torch.tensor(ids), [len(p)], [len(ids)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--audio")
    parser.add_argument("--unfreeze", action="store_true")
    a = parser.parse_args()
    model = Nepali()
    out = a.data / "best.safetensors"
    if a.audio:
        model.load_state_dict(load_file(out))
        with torch.no_grad():
            print(decode(model(a.audio), model.alphabet))
        return
    train, valid = [read(a.data / (name + ".jsonl")) for name in ("train", "valid")]
    if {x for x, _ in train} & {x for x, _ in valid}:
        raise ValueError("Overlapping train and validation audio")
    groups = [dict(params=model.head.parameters(), lr=0.001), dict(params=[model.language], lr=0.0001)]
    if a.unfreeze:
        last = model.encoder.encoders[-1].requires_grad_(True)
        groups.append(dict(params=last.parameters(), lr=0.00001))
    opt = torch.optim.AdamW(groups)
    best = float("inf")
    for epoch in range(a.epochs):
        random.shuffle(train)
        total = 0
        for x, s in train:
            opt.zero_grad()
            value = loss(model(x), s)
            value.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
            opt.step()
            total += value.item()
        with torch.no_grad():
            scores = [(model(x), s) for x, s in valid]
            dev = sum(loss(p, s).item() for p, s in scores) / len(valid)
            refs = [s for _, s in scores]
            hyps = [decode(p, model.alphabet) for p, _ in scores]
            print(epoch + 1, "train", total / len(train), "valid", dev, "CER", jiwer.cer(refs, hyps), "WER", jiwer.wer(refs, hyps), flush=True)
            if dev < best:
                save_file(model.state_dict(), out)
                best = dev


if __name__ == "__main__":
    main()
