"""Generate portable copies while retaining upstream notices."""
from pathlib import Path

src = Path("upstream/train/zipformer_v9a")
dst = Path("upstream/portable_encoder")
dst.mkdir(exist_ok=True, parents=True)
for name in ("encoder_interface", "subsampling", "scaling", "zipformer"):
    file = name + ".py"
    original = (src / file).read_text()
    code = original.replace("import k2\n", "import portable as k2\n")
    code = code.replace("from icefall.utils import torch_autocast", "from portable import torch_autocast")
    if code != original:
        code = "# Modified for Nepali ASR: use portable PyTorch helpers.\n" + code
    (dst / file).write_text(code)
