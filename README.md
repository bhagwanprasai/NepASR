# NepASR

Lightweight, offline Nepali speech recognition built on [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR). A 40.69 MiB quantized Zipformer-CTC model with CPU inference and a local microphone web app.

[Hugging Face](https://huggingface.co/MRGod/NepASR) · [Evaluation Report](docs/REPORT.md) · [Checksums](docs/SHA256SUMS)

> देखि नेपाल टेलिभिजनबाट

### Features

- **Tiny footprint:** 40.69 MiB compact checkpoint (`nepali.compact.safetensors`, expanded to FP32 in memory) included in [`models/`](models/nepali.compact.safetensors)
- **Offline CPU inference:** Runs locally on Linux after first-run verification of pinned encoder code against `src/sources.json`
- **Local mic web app:** Records up to 30 seconds in the browser, processes audio in memory on loopback, and transcribes to Devanagari
- **Integrity checked:** Pinned SHA-256 checksums for both checkpoints in [`docs/SHA256SUMS`](docs/SHA256SUMS)

### Models

| File | Size | Download | CER | WER |
| --- | --- | --- | --- | --- |
| `nepali.compact.safetensors` | 40.69 MiB | [`models/`](models/nepali.compact.safetensors) · [Hugging Face](https://huggingface.co/MRGod/NepASR/resolve/main/nepali.compact.safetensors) | 7.46% *(18-clip sample)* | 33.33% *(18-clip sample)* |
| `best.safetensors` | 217.51 MiB | [Hugging Face](https://huggingface.co/MRGod/NepASR/resolve/main/best.safetensors) | 6.82% *(9,241 test clips)* | 29.38% *(9,241 test clips)* |

The full FP32 checkpoint reached **6.82% CER** and **29.38% WER** on 9,241 held-out OpenSLR 54 recordings. The compact checkpoint's current evaluation covers an 18-clip sample (**17/18** identical transcripts vs. FP32). See [`docs/REPORT.md`](docs/REPORT.md) for full details and limitations.

### Run locally

Requires Linux with Python 3.11, `curl`, and FFmpeg. Run commands from the repository root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
python -m pip install -r requirements.txt
```
Start the microphone app:
```bash

python web/mic.py --weights models/nepali.compact.safetensors
```
Open the local URL, allow microphone access, click Start recording, then Stop & transcribe (up to 30 seconds). Stop the server with Ctrl+C.

Transcribe an audio file (0.25–30 seconds):
```bash

python src/inference.py --weights models/nepali.compact.safetensors recording.wav
```
To use the full FP32 checkpoint instead, download it from Hugging Face and pass it via --weights:
```bash

hf download MRGod/NepASR best.safetensors --local-dir models
python web/mic.py --weights models/best.safetensors
```
## License & Attribution

Code and model weights are licensed under Apache-2.0 (see LICENSE and NOTICE).

    Base model: TelegramMessenger/TinyASR (Apache-2.0) and Xiaomi Corp. Zipformer notices

    **Pretraining data:** ESPnet YODAS v3 (CC BY 3.0)

    **Fine-tuning data:** Google OpenSLR 54 — Nepali ASR corpus (CC BY-SA 4.0, separate dataset terms apply)
