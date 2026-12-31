# NepASR
Lightweight, offline Nepali speech recognition built on Telegram TinyASR. A 41 MB quantized model with CPU inference, microphone transcription, and reproducible fine-tuning notebooks.

Record a short Nepali utterance in the browser and transcribe it to Devanagari on your CPU. The project adapts [Telegram TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) with a Nepali character CTC head and includes a local microphone app, training notebooks and a compact weight format.

> देखि नेपाल टेलिभिजनबाट

The full checkpoint reached **6.82% character error** and **29.38% word error** on 9,241 held-out OpenSLR recordings. The compact file is **40.69 MiB**. Its evaluation covers only 18 clips. See the [model report](docs/REPORT.md) for the separate results and limitations.

## Run locally

Use Linux with Python 3.11, curl and FFmpeg. Run commands from the repository root. The dependency file pins the CPU environment used in testing.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0+cpu torchaudio==2.11.1+cpu
python -m pip install -r requirements.txt
```

### Start the microphone app

```bash
python app/mic.py
```

The microphone app and CLI automatically download the **40.69 MiB compact model** from [NepASR v1.0.0](https://github.com/bhagwanprasai/NepASR/releases/tag/v1.0.0) into `data/trained/nepali.compact.safetensors` on first use. Both check the pinned SHA-256 digest and reuse the cached file. If an existing file differs, move it aside or use `--weights` to select your own trusted checkpoint.

Open [the recorder](http://127.0.0.1:8765), allow microphone access, select **Start recording**, then **Stop & transcribe**. Record up to 30 seconds. The app binds to loopback, processes audio in memory and keeps the latest recording in the browser for playback. Stop the server with Ctrl+C.

First use downloads the pinned encoder code and configuration and verifies their hashes against [sources.json](src/sources.json). Inference runs locally once those files are cached. Colab notebooks run remotely.

## Transcribe files and compare models

```bash
python src/inference.py recording.wav
```

For a custom checkpoint or the [full FP32 model](https://github.com/bhagwanprasai/NepASR/releases/download/v1.0.0/best.safetensors), pass an existing file explicitly. This skips the automatic weight download.

```bash
python app/mic.py --weights data/trained/best.safetensors
python src/inference.py --weights data/trained/best.safetensors recording.wav
```

Use clips of 0.25–30 seconds. Omitting the audio argument replays two example recordings. To create a compact file from the full checkpoint, run `python src/compact.py` only when the target file does not already exist. The compact model requires this project's loader and expands to FP32 during inference.

The [release checksums](docs/SHA256SUMS) cover both published models. Run `python scripts/compare.py` with both files to evaluate a small OpenSLR sample and write `data/benchmark.json`. Downloads are cached under `data/slr/`.

## Train or reproduce

| Notebook | Purpose |
|---|---|
| [Training](notebooks/Nepali_TinyASR.ipynb) | Run a smoke test first. Select full mode on a GPU for five epochs with validation, checkpoints and held-out testing. |
| [Inference](notebooks/Nepali_Inference.ipynb) | Download the compact release in Colab and transcribe uploaded audio without mounting Drive. |
| [Compression](notebooks/Nepali_Compact.ipynb) | Create compact weights on CPU and compare predictions. |

Full training downloads roughly 9 GiB of audio. Colab saves recovery state in `MyDrive/NepaliTinyASR/v1/full/`. Keep the same batch size and output directory when resuming. The local smoke test needs no trained file and downloads the base checkpoint and a small audio sample.

```bash
python scripts/train_ne.py --mode smoke --workers 0 --probe-batch 16
```

Smoke weights are for testing only. The notebooks are self-contained. When changing shared model code, update the corresponding notebook cells as well.

## Credits and license

Nepali adaptation based on Telegram Messenger TinyASR and Google OpenSLR 54. See [LICENSE](LICENSE), [NOTICE](NOTICE) and [release notes](docs/RELEASE.md). The dataset has separate terms.
