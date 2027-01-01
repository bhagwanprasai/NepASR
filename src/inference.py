"""CPU/GPU inference from the complete Nepali CTC checkpoint (greedy or Beam+LM)."""
from __future__ import annotations

import argparse
import io
import json
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np

import corpus
from decode_lm import CTCDecoder, DecodeResult, find_default_lm

COMPACT = Path("data/trained/nepali.compact.safetensors")
RELEASE_URL = "https://github.com/bhagwanprasai/NepASR/releases/download/v2.0.0/" + COMPACT.name
COMPACT_SHA256 = "f0a7e2774cdee1a79585f183e381930c425114eece2cb6704ac0cd0531fcff8e"
AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".webm", ".opus", ".aac"}


def resolve_weights(weights=None):
    """Keep explicit local checkpoints untouched. Verify the default release offline."""
    if weights is not None:
        path = Path(weights)
        if not path.is_file():
            raise FileNotFoundError(f"Missing trained checkpoint {path}")
        return path
    if COMPACT.exists():
        if corpus.digest(COMPACT) != COMPACT_SHA256:
            raise ValueError(
                f"{COMPACT} differs from v1.0.0. Move it aside to download "
                "the release or use --weights for a trusted custom checkpoint."
            )
        return COMPACT
    COMPACT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=COMPACT.parent) as staging:
        candidate = Path(staging) / COMPACT.name
        corpus.download(candidate, [RELEASE_URL], COMPACT_SHA256)
        candidate.replace(COMPACT)
    return COMPACT


def load(weights=None, device: str | None = None, int8: bool = False, left_context_frames: int = 128):
    weights = resolve_weights(weights)
    for name, sha in json.loads(Path(__file__).with_name("sources.json").read_text()).items():
        if not name.endswith(".safetensors"):
            corpus.download(
                Path("upstream") / name,
                [f"https://huggingface.co/TelegramMessenger/TinyASR/resolve/{corpus.REV}/{name}"],
                sha,
            )
    import prepare  # noqa: F401
    import torch
    from asr import Nepali
    from compact import load_int8_model, state

    dev = device or ("cuda" if torch.cuda.is_available() and not int8 else "cpu")
    if int8:
        if dev != "cpu":
            raise ValueError("Native INT8 dynamic quantization is supported on CPU only (pass --device cpu)")
        model = load_int8_model(Nepali, weights, left_context_frames=left_context_frames)
        stats = getattr(model, "_int8_stats", {})
        q_p = stats.get("quantized_params", 0)
        f_p = stats.get("fp32_params", 0)
        lang_mode = "ne+en" if len(model.alphabet) > 120 else "ne"
        print(
            f"Loaded {weights} [native INT8 CPU, {lang_mode}, ctx={left_context_frames/50:.2f}s: "
            f"{q_p:,} int8 + {f_p:,} fp32 params]",
            flush=True,
        )
        return model
    model = Nepali(complete=state(weights), left_context_frames=left_context_frames).to(dev)
    model.eval()
    lang_mode = "ne+en" if len(model.alphabet) > 120 else "ne"
    print(
        f"Loaded {weights} [{lang_mode}, ctx={left_context_frames/50:.2f}s] "
        f"parameters {sum(p.numel() for p in model.parameters())} device {dev}",
        flush=True,
    )
    return model


def make_decoder(
    *,
    alphabet: str | None = None,
    beam_width: int = 1,
    lm_path: str | Path | None = None,
    alpha: float = 0.45,
    beta: float = 0.5,
    hotwords: list[str] | None = None,
    backend: str = "auto",
) -> CTCDecoder:
    from decode_lm import ALPHABET_NE

    resolved_lm: Path | None = None
    if lm_path is not None:
        if str(lm_path) == "auto":
            resolved_lm = find_default_lm()
        else:
            resolved_lm = Path(lm_path)
    if resolved_lm is not None and beam_width <= 1:
        beam_width = 16
    return CTCDecoder(
        alphabet=alphabet or ALPHABET_NE,
        beam_width=beam_width,
        lm_path=resolved_lm,
        alpha=alpha,
        beta=beta,
        hotwords=hotwords,
        backend=backend,
    )


def _read_audio_16k(source) -> tuple[np.ndarray, float]:
    """Load wav/flac/BytesIO or decode arbitrary media via ffmpeg to 16 kHz mono float32."""
    import soundfile as sf

    try:
        audio, sr = sf.read(source, dtype="float32", always_2d=True)
        mono = audio.mean(axis=1)
        if sr != 16000:
            import torch
            import torchaudio

            wav = torchaudio.functional.resample(torch.from_numpy(mono)[None], sr, 16000)
            mono = wav[0].numpy()
        return mono, len(mono) / 16000.0
    except Exception:
        if not isinstance(source, (str, Path)):
            raise
        with tempfile.TemporaryDirectory() as d:
            wav_path = Path(d) / "clip.wav"
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-i",
                    str(Path(source).resolve()),
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    str(wav_path),
                ],
                check=True,
            )
            audio, _ = sf.read(wav_path, dtype="float32", always_2d=True)
            mono = audio.mean(axis=1)
            return mono, len(mono) / 16000.0


def _split_long_audio(
    mono: np.ndarray,
    sr: int = 16000,
    max_sec: float = 25.0,
    overlap_sec: float = 1.5,
) -> list[np.ndarray]:
    """Split long audio (>29s) into overlapping chunks preferring low-energy boundaries."""
    n = len(mono)
    max_len = int(max_sec * sr)
    if n <= int(29.5 * sr):
        return [mono]

    overlap = int(overlap_sec * sr)
    search_win = int(2.0 * sr)
    chunks: list[np.ndarray] = []
    start = 0
    while start < n:
        end = min(start + max_len, n)
        if end < n:
            win_start = max(start + int(10.0 * sr), end - search_win)
            frame = int(0.1 * sr)
            if end - win_start > frame * 2:
                seg = mono[win_start:end]
                trimmed = seg[: (len(seg) // frame) * frame].reshape(-1, frame)
                energies = np.mean(trimmed * trimmed, axis=1)
                quiet_idx = int(np.argmin(energies))
                end = win_start + quiet_idx * frame + frame // 2
        chunk = mono[start:end]
        if len(chunk) >= int(0.25 * sr):
            chunks.append(chunk)
        if end >= n:
            break
        start = max(start + int(5.0 * sr), end - overlap)
    return chunks


def _merge_chunk_texts(texts: list[str]) -> str:
    """Stitch overlapping chunk transcripts by matching boundary words."""
    if not texts:
        return ""
    merged = texts[0].split()
    for nxt in texts[1:]:
        words = nxt.split()
        if not words:
            continue
        max_ol = min(6, len(merged), len(words))
        overlap = 0
        for k in range(max_ol, 0, -1):
            if merged[-k:] == words[:k]:
                overlap = k
                break
        merged.extend(words[overlap:])
    return " ".join(merged).strip()


def _stream_mono(
    model,
    mono: np.ndarray,
    duration: float,
    *,
    decoder: CTCDecoder | None = None,
    normalize: bool = True,
    top_k: int = 1,
    chunk_seconds: float = 2.0,
) -> tuple[DecodeResult, float]:
    from asr import StreamingRecognizer

    dec = decoder or CTCDecoder(alphabet=model.alphabet, beam_width=1)
    rec = StreamingRecognizer(model, normalize=normalize, decoder=dec)
    step = max(1600, int(chunk_seconds * 16000))
    keep_lp = duration <= 600.0
    for pos in range(0, len(mono), step):
        rec.accept_waveform(mono[pos : pos + step], keep_logprobs=keep_lp)
    final_text = rec.finish(keep_logprobs=keep_lp)
    if keep_lp:
        lp = rec.all_logprobs()
        res = dec.decode_with_details(lp, top_k=top_k)
        return res, duration
    from decode_lm import ctc_confidence

    lp_tail = rec.all_logprobs()
    conf = ctc_confidence(lp_tail)
    return DecodeResult(text=final_text, backend=f"stream_{dec.backend}", **conf), duration


def transcribe_streaming(
    model,
    source,
    *,
    decoder: CTCDecoder | None = None,
    normalize: bool = True,
    top_k: int = 1,
    chunk_seconds: float = 2.0,
) -> tuple[DecodeResult, float]:
    """Transcribe audio of ANY length (seconds to hours) using native Zipformer2 streaming states."""
    mono, duration = _read_audio_16k(source)
    if duration < 0.25:
        raise ValueError(f"Audio too short ({duration:.2f}s < 0.25s)")
    return _stream_mono(
        model, mono, duration, decoder=decoder, normalize=normalize, top_k=top_k, chunk_seconds=chunk_seconds
    )


def transcribe_detailed(
    model,
    source,
    *,
    decoder: CTCDecoder | None = None,
    normalize: bool = False,
    top_k: int = 1,
    streaming: bool = False,
) -> tuple[DecodeResult, float]:
    """Transcribe an audio path or BytesIO. Automatically uses stateful streaming for >30s clips."""
    import torch

    mono, duration = _read_audio_16k(source)
    if duration < 0.25:
        raise ValueError(f"Audio too short ({duration:.2f}s < 0.25s)")

    dec = decoder or CTCDecoder(alphabet=model.alphabet, beam_width=1)
    if streaming or duration > 29.5:
        return _stream_mono(model, mono, duration, decoder=dec, normalize=normalize, top_k=top_k)

    wav = torch.from_numpy(mono)[None]
    with torch.inference_mode():
        log_probs = model.forward_waveform(wav, normalize=normalize)
    return dec.decode_with_details(log_probs, top_k=top_k), duration


def transcribe(model, source, *, decoder: CTCDecoder | None = None, normalize: bool = False) -> str:
    """Backward-compatible helper returning only the transcribed string."""
    if decoder is None and not normalize and not isinstance(source, (str, Path)):
        from asr import decode, torch

        with torch.inference_mode():
            return decode(model(source), model.alphabet)
    res, _ = transcribe_detailed(model, source, decoder=decoder, normalize=normalize, top_k=1)
    return res.text


def predict_file(model, path: Path, *, decoder: CTCDecoder | None = None, normalize: bool = False) -> str:
    res, _ = transcribe_detailed(model, Path(path), decoder=decoder, normalize=normalize, top_k=1)
    return res.text


def check(model, *, decoder: CTCDecoder | None = None, normalize: bool = False) -> None:
    from jiwer import cer, wer

    truth = {"000f91b35e": "देखि नेपाल टेलिभिजनबाट", "00180ecd4a": "विकी सायद त्यै"}
    outputs = []
    with zipfile.ZipFile(corpus.fetch(True)[0]) as z:
        for uid, s in truth.items():
            start = time.monotonic()
            res, dur = transcribe_detailed(
                model,
                io.BytesIO(z.read(f"asr_nepali/data/00/{uid}.flac")),
                decoder=decoder,
                normalize=normalize,
            )
            elapsed = time.monotonic() - start
            outputs.append(res.text)
            print(
                uid,
                s,
                "→",
                res.text,
                f"(conf={res.confidence:.2f}, {elapsed:.2f}s, RTF={elapsed / max(dur, 1e-3):.2f})",
                flush=True,
            )
    print(
        "Two examples only",
        dict(cer=cer(list(truth.values()), outputs), wer=wer(list(truth.values()), outputs)),
    )


def _expand_audio_inputs(paths: list[Path]) -> list[Path]:
    files: list[Path] = []
    for p in paths:
        if p.is_dir():
            files.extend(sorted(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in AUDIO_EXTS))
        else:
            files.append(p)
    return files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Transcribe Nepali audio with NepASR (greedy or Beam+LM).")
    parser.add_argument("--weights", type=Path, help="Use a local checkpoint instead of the v1.0.0 compact model")
    parser.add_argument("--beam-width", type=int, default=1, help="Beam width (1=greedy, 16-32 recommended with --lm)")
    parser.add_argument("--lm", type=str, default=None, help="Path to .arpa/.arpa.gz/.klm LM, or 'auto'")
    parser.add_argument("--alpha", type=float, default=0.45, help="LM weight for beam search")
    parser.add_argument("--beta", type=float, default=0.5, help="Word insertion bonus for beam search")
    parser.add_argument("--hotwords", nargs="*", default=None, help="Domain words to boost during beam decoding")
    parser.add_argument("--normalize", action="store_true", help="Apply RMS loudness normalization before inference")
    parser.add_argument("--details", action="store_true", help="Print JSON with confidence, duration, RTF, and beams")
    parser.add_argument("--top-k", type=int, default=1, help="Number of top beam hypotheses to return with --details")
    parser.add_argument("--int8", action="store_true", help="Stream weights directly into native CPU INT8 (low RAM, faster CPU)")
    parser.add_argument("--streaming", action="store_true", help="Force stateful streaming_forward even on clips <30s")
    parser.add_argument("--left-context", type=int, default=128, help="Zipformer left context frames at 50fps (128=2.56s, 256=5.12s, 512=10.24s)")
    parser.add_argument("--device", type=str, default=None, help="Force 'cpu' or 'cuda'")
    parser.add_argument("audio", nargs="*", type=Path)
    a = parser.parse_args()

    model = load(a.weights, device=a.device, int8=a.int8, left_context_frames=a.left_context)
    decoder = make_decoder(
        alphabet=model.alphabet,
        beam_width=a.beam_width,
        lm_path=a.lm,
        alpha=a.alpha,
        beta=a.beta,
        hotwords=a.hotwords,
    )
    if decoder.backend != "greedy":
        print(f"Decoder: {decoder.backend} (beam={decoder.beam_width}, lm={decoder.lm_path})", flush=True)

    if not a.audio:
        check(model, decoder=decoder, normalize=a.normalize)
    else:
        for path in _expand_audio_inputs(a.audio):
            t0 = time.monotonic()
            res, dur = transcribe_detailed(
                model, path, decoder=decoder, normalize=a.normalize, top_k=a.top_k, streaming=a.streaming
            )
            elapsed = time.monotonic() - t0
            if a.details:
                payload = dict(
                    audio=str(path),
                    text=res.text,
                    duration_s=round(dur, 2),
                    elapsed_s=round(elapsed, 3),
                    rtf=round(elapsed / max(dur, 1e-3), 3),
                    confidence=res.confidence,
                    avg_entropy=res.avg_entropy,
                    backend=res.backend,
                )
                if a.top_k > 1 and res.beams:
                    payload["beams"] = [
                        dict(text=b.text, score=round(b.score, 3), acoustic=round(b.acoustic_score, 3), lm=round(b.lm_score, 3))
                        for b in res.beams
                    ]
                print(json.dumps(payload, ensure_ascii=False))
            else:
                print(path, res.text)
