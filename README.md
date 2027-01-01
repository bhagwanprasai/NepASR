# NepASR
Lightweight, offline Nepali speech recognition built on Telegram TinyASR. A 59.3 MiB compact model (with native low-RAM CPU INT8 inference), CTC Beam+LM decoding, unlimited continuous microphone streaming, long-audio VAD segmentation, evaluation/triage tools, and reproducible v2/v3 fine-tuning notebooks.

> देखि नेपाल टेलिभिजनबाट

The v2.0.0 full checkpoint reached **5.19% character error** and **23.53% word error** (greedy) on 9,241 held-out OpenSLR recordings. The compact file is **59.33 MiB**. Adding the Nepali ARPA n-gram language model (`--lm auto`) reduces WER further on CPU with virtually zero latency overhead. See the [model report](docs/REPORT.md) for the v1 results and limitations.

## Run locally

Use Linux with Python 3.11, curl and FFmpeg. Run commands from the repository root. The dependency file pins the CPU environment used in testing.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0+cpu torchaudio==2.11.1+cpu
python -m pip install -r requirements.txt
```

### Start the microphone app (unlimited continuous streaming)

```bash
python web/mic.py --left-context 256
```

The microphone app and CLI automatically download the **59.33 MiB compact model** from [NepASR v2.0.0](https://github.com/bhagwanprasai/NepASR/releases/tag/v2.0.0) into `data/trained/nepali.compact.safetensors` on first use. By default, `web/mic.py` streams weights directly into **native CPU INT8** (`--fp32` disables INT8), carries stateful Zipformer2 caches continuously with **no 30-second limit** (`--left-context 256` = 5.12s window, or `512` = 10.24s), and automatically enables Beam+LM decoding if `data/trained/nepali.arpa` is present.

Open [the recorder](http://127.0.0.1:8765), allow microphone access, select **Start live stream**, speak continuously as long as you want, then click **Stop & finalize**.

## Boost accuracy immediately with a Nepali Language Model (no retraining)

Build a leak-free Nepali n-gram language model strictly from OpenSLR 54 **train** transcripts (plus any optional extra Nepali text):

```bash
python scripts/build_lm.py --output data/trained/nepali.arpa --order 3
# Optionally add extra Nepali text corpora (Wikipedia, news, verified domain text):
python scripts/build_lm.py --output data/trained/nepali.arpa --order 3 --extra-text path/to/nepali_text.txt
```

## Transcribe files, benchmark, and compare models

```bash
# Greedy decoding (default compact release)
python src/inference.py recording.wav

# Beam search + Language Model + native INT8 CPU + loudness normalization (auto-chunks >30s)
python src/inference.py --weights data/trained/nepali.compact.safetensors --int8 --beam-width 16 --lm auto --normalize --details recording.wav

# Benchmark with error breakdown (CER/WER, punctuation-free metrics, char confusions, duration buckets, worst clips)
python scripts/evaluate.py benchmark --weights data/trained/nepali.compact.safetensors --dataset slr-test --limit 500 --beam-width 16 --lm auto --out-md data/eval_report.md

# Side-by-side A/B comparison (Greedy vs Beam+LM, FP32 vs Compact, or v1 vs v2)
python scripts/evaluate.py compare --dataset slr-test --limit 500 \
  --weights-a data/trained/nepali.compact.safetensors --beam-a 1 \
  --weights-b data/trained/nepali.compact.safetensors --beam-b 16 --lm-b data/trained/nepali.arpa
```

Run `python scripts/compare.py` for the quick 18-clip OpenSLR comparison (or `python scripts/compare.py --full-test`).

## Segment, audit, and clean your own recordings

1. **Slice long recordings (e.g., 45–90 min MP3s) into clean 2–14s speech segments** at natural pauses:
   ```bash
   python scripts/segment.py "data/Record-002.mp3" --out-dir data/segments --transcribe --weights data/trained/nepali.compact.safetensors --beam-width 16 --lm auto --normalize
   ```
2. **Audit existing recordings with uncertain/noisy transcripts** into a prioritized review CSV:
   ```bash
   python scripts/evaluate.py triage \
     --weights data/trained/nepali.compact.safetensors --beam-width 16 --lm auto --normalize \
     --audio-dir data/my_recordings --output data/triage/review.csv
   ```
3. **Create leak-free golden test, valid, and train JSONLs** (deduplicated by audio SHA-256 and speaker-disjoint):
   ```bash
   python scripts/evaluate.py split --input data/triage/review.csv --out-dir data/custom --test-ratio 0.2 --valid-ratio 0.1
   ```

## Train v2 (Nepali) or v3 (Bilingual Nepali + English / Broken English)

| Notebook | Purpose |
|---|---|
| [Training v2 (Nepali)](notebooks/Nepali_TinyASR.ipynb) | Smoke test + v2 GPU training (CER checkpointing, top-K averaging, SpecAugment, speed/noise aug, cosine LR, layer-wise unfreezing, warm-start, extra datasets, and LM build). |
| [Training v3 (Bilingual ne+en)](notebooks/Nepali_Bilingual_v3.ipynb) | Expands your v2 Nepali checkpoint (`117 -> 154` chars) to understand **Nepali + English + Nepali-accented/broken English** with a **5.12s context window**, South-Asian English (Svarah + LibriSpeech), Whisper pseudo-labeling of your real MP3s, and synthetic code-switch concatenation. |
| [Inference](notebooks/Nepali_Inference.ipynb) | Load the compact release or Drive checkpoint (+ optional `nepali.arpa`) in Colab and transcribe uploaded audio. |
| [Compression](notebooks/Nepali_Compact.ipynb) | Create compact weights on CPU and compare predictions. |

```bash
# Local smoke test
python scripts/train_ne.py --mode smoke --workers 0 --probe-batch 16

# v2 warm-start + custom dataset training on GPU
python scripts/train_ne.py --mode full --epochs 10 --batch 16 --grad-accum 2 --amp \
  --init-weights data/trained/best.safetensors \
  --unfreeze-stacks 4 --select-by cer --keep-top 3 \
  --extra-train data/custom/custom_train.jsonl --extra-valid data/custom/custom_valid.jsonl --extra-weight 3
```

Rebuild notebooks after changing `src/` or `scripts/`:

```bash
python scripts/make_notebook.py && python scripts/make_inference.py && python scripts/make_compact.py
```

## Credits and license

Nepali adaptation based on Telegram Messenger TinyASR and Google OpenSLR 54. See [LICENSE](LICENSE), [NOTICE](NOTICE) and [release notes](docs/RELEASE.md). The dataset has separate terms.
