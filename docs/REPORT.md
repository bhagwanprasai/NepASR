# Nepali speech recognition with TinyASR

30 December 2026 · Model evaluation and release review

**The best saved checkpoint produced 29.38% word error and 6.82% character error on 9,241 held-out OpenSLR clips.** It is a useful baseline for short Nepali utterances. Check names, dates, numbers and spelling before relying on the transcript. The evaluation does not establish accuracy for meetings, accents outside the dataset or noisy telephone calls.

## What the model does

It turns a short recording into Devanagari text. It does not translate, identify speakers or provide timestamps. The character inventory limits the script, but cannot distinguish Nepali from all other languages that use Devanagari.

The model uses Telegram’s dequantized Hindi–Marathi–Urdu Zipformer encoder with the original multilingual decoder replaced by a character-level connectionist temporal classification (CTC) head. It keeps a fixed Hindi Devanagari language embedding. Training updated the last two encoder stacks and the new head. The resulting architecture has 56,991,691 parameters. The full checkpoint is approximately 218 MiB. It requires the adapted Python model definition. It is not a quantized Telegram runtime pack.

Audio is converted to mono at 16 kHz, then represented as 80 filterbank features per frame. Greedy decoding selects the most likely symbol, collapses adjacent repeats and removes blank symbols. The supplied runner accepts 0.25–30 seconds per clip.

## Training and evaluation

The Colab log records five epochs, batch size 16 and 44,880 optimizer steps including the resumed session. Speaker IDs were partitioned by a deterministic hash. The split is project-specific. Training had 143,602 candidate clips from 479 speakers. Validation had 5,028 clips from 16 speakers. Testing had 9,241 clips from 32 speakers. The trainer excludes incompatible text and skips recordings outside the duration or CTC alignment constraints. Speakers are disjoint, but phrases may recur across splits.

| Evaluation | Loss | Character error | Word error |
|---|---:|---:|---:|
| Epoch 1 validation | 0.3022 | 8.22% | 35.69% |
| Epoch 2 validation | 0.2644 | 7.08% | 30.85% |
| Epoch 5 validation | 0.2896 | 6.59% | 28.56% |
| Best checkpoint on held-out test | 0.2601 | 6.82% | 29.38% |

The trainer selects the lowest validation **loss**. Epoch 2 already had a lower loss than epoch 5, so the final test used an earlier checkpoint. The exact winning epoch requires the complete history.jsonl. Word error counts substitutions, deletions and insertions relative to reference words. Character error uses Unicode characters, so a small spelling change can affect the entire word score. Neither score is the percentage of completely correct utterances.

### Examples from the final test log

| Reference | Prediction |
|---|---|
| धेरै धन्यवाद | धेरै धन्यवाद |
| र साउन महिनामा | र साउँ महिनामा |
| देखि नेपाल टेलिभिजनबाट | देखि नेपाल टेलिभिजनबाट |
| १९४९ को डिसेम्बरमा | १९४९ को डिसेम्बरमा |
| विकी सायद त्यै | विकि सय त्यहै |

## Local comparison of the two trained checkpoints

The full test metrics above come from the original Colab log. On 30 December 2026 the project also replayed 18 test-speaker clips on CPU using both downloaded checkpoints. This second evaluation used single-clip greedy decoding and the original TSV references. The sample consists of test-speaker clips found in the first part of OpenSLR archive 0. It is a convenience sample and is too small to estimate the accuracy change across the whole corpus.

| Storage format | Size | Character error | Word error |
|---|---:|---:|---:|
| FP32 | 217.51 MiB | 7.12% | 33.33% |
| Mixed precision | 40.69 MiB | 7.46% | 33.33% |

**17 of 18 transcripts matched exactly between models.** The compact file uses 81.3% less disk space. One transcription changed from “अधिक पारी बाउने” to “अधिक पारी बाने” against the reference “अधिक भारी बाउन्ने”. The unchanged word error rate masks that character difference. The compact model has not been assessed on all 9,241 test recordings.

The packer groups matrix weights in blocks of 64. It stores a matrix at four bits per value only when the reconstruction is exact. Other eligible matrices use eight-bit rounding. The output head and other small tensors are stored at full precision or losslessly reduced to half precision. This custom format expands to FP32 in memory. It reduces download size without promising lower runtime memory or faster inference.

The localhost endpoint also processed a held-out recording converted to WebM/Opus and returned “देखि नेपाल टेलिभिजनबाट” correctly. This checks decoding and the HTTP path. It does not measure performance with a physical microphone.

## Reproduction and limitations

Run `python scripts/compare.py` with both checkpoints installed as described in the [README](../README.md). See [machine-readable results](benchmark.json), [weight checksums](SHA256SUMS) and [upstream provenance](provenance.json). The complete training log and user recordings are excluded from the repository.

Before deployment, evaluate the compact checkpoint on the full test split and on independent conversational recordings. Include regional pronunciation, noisy rooms, names, dates and code-switching. Inspect critical transcription errors manually. This model does not provide confidence estimates or guarantee verbatim transcription.

## v2.0.0 Upgrade Results

Fine-tuned from v1 with CER-based checkpoint selection, SpecAugment, speed perturbation (0.9x–1.1x), gain/noise augmentation, cosine LR schedule, unfrozen language embedding, and all 6 Zipformer stacks unfrozen (BF16 on NVIDIA L4).

| Evaluation | Loss | Character error | Word error |
|---|---:|---:|---:|
| v1 full test (9,241 clips, greedy) | 0.2601 | 6.82% | 29.38% |
| **v2.0.0 full test (9,241 clips, greedy)** | **0.1901** | **5.19%** | **23.53%** |
| v2.0.0 sample FP32 (18 clips, greedy) | — | 5.76% | 25.00% |
| v2.0.0 sample Compact (59.33 MiB, greedy) | — | 5.76% | 25.00% |
| **v2.0.0 sample Compact + Beam+LM (18 clips)** | — | **5.08%** | **20.83%** |
