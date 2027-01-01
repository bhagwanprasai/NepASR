# Nepali Voice release guide

## Assets

Distribute the two trained files separately as GitHub Release assets with [SHA256SUMS](SHA256SUMS). The compact file needs the loader from the corresponding source revision. Keep optimizer state, smoke weights, private recordings, dataset archives and Colab credentials out of the release.

| Asset | Bytes |
|---|---:|
| best.safetensors | 228,071,580 |
| nepali.compact.safetensors | 62,214,876 |

Before publishing, verify both files with the checksums, run the comparison in the README and review the [model report](REPORT.md). Include the full-test metrics only for the FP32 model. Link the exact source commit, license and notices in the release description.

## Upstream provenance

The [original training revision](https://huggingface.co/TelegramMessenger/TinyASR/tree/7a22af6ecb5b28aab96afb92be6b528b079a4d7d) described the model as GPL-3.0-or-later. This repository uses the [Apache-2.0 release](https://huggingface.co/TelegramMessenger/TinyASR/tree/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239) of the same six required upstream inputs. The model SHA-256 and the configuration and encoder Git blob IDs matched the training inputs. The [comparison record](provenance.json) covers those inputs, not arbitrary files from earlier releases.

Keep [Apache-2.0](../LICENSE), [attribution](../NOTICE) and modification notices with distributions. The [OpenSLR corpus](https://www.openslr.org/54/) remains under CC BY-SA 4.0. Review the rights to any additional material before distributing it.
