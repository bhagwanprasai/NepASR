"""Run the two trained checkpoints on the same small SLR54 test subset."""
import io
import json
import zipfile
from pathlib import Path
import sys

import jiwer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import corpus
import inference


def main():
    folder = Path("data/trained")
    paths = [folder / name for name in ("best.safetensors", "nepali.compact.safetensors")]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    sample = corpus.fetch(True)[0]
    labels = {}
    with (corpus.ROOT / "utt_spk_text.tsv").open(encoding="utf-8") as lines:
        for line in lines:
            uid, speaker, text = line.rstrip("\n").split("\t", 2)
            if corpus.split(speaker) == "test":
                labels[uid] = text
    with zipfile.ZipFile(sample) as archive:
        clips = {Path(n).stem: archive.read(n) for n in archive.namelist()
                 if Path(n).stem in labels}
    if not clips:
        raise ValueError("No matching test clips in the archive")
    refs = [labels[uid] for uid in clips]
    results = {"clips": len(clips)}
    predictions = []
    for path in paths:
        model = inference.load(path)
        hyp = [inference.transcribe(model, io.BytesIO(audio)) for audio in clips.values()]
        predictions.append(hyp)
        results[path.name] = dict(bytes=path.stat().st_size, sha256=corpus.digest(path),
                                  cer=jiwer.cer(refs, hyp), wer=jiwer.wer(refs, hyp))
        del model
    results["identical"] = sum(a == b for a, b in zip(*predictions))
    print(json.dumps(results, indent=2))
    Path("data/benchmark.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
