"""Text normalization, CTC confidence scoring, and beam search + n-gram LM decoding.

Supports two beam-search backends:
1. pyctcdecode + kenlm (when installed) for fast C++ KenLM decoding.
2. Built-in pure-NumPy CTC prefix beam search with an ARPA n-gram language model
   (.arpa or .arpa.gz) so Beam+LM works everywhere with zero C++ build steps.
"""
from __future__ import annotations

import gzip
import math
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

# Exact character inventories (index 0 is CTC blank '_').
# v1/v2 Nepali-only (117 chars) and v3 Bilingual Nepali+English (154 chars).
ALPHABET_NE = "_ ।,?!-" + "".join(map(chr, range(0x900, 0x964))) + "०१२३४५६७८९"
ALPHABET_EN_EXTRA = "abcdefghijklmnopqrstuvwxyz0123456789'"
ALPHABET_BILINGUAL = ALPHABET_NE + ALPHABET_EN_EXTRA
ALPHABET = ALPHABET_NE
VALID_CHARS = frozenset(ALPHABET_NE[1:])
VALID_CHARS_BILINGUAL = frozenset(ALPHABET_BILINGUAL[1:])
PUNCT_RE = re.compile(r"[।,?!\-]+")
SPACE_RE = re.compile(r"\s+")
LOG10_TO_LN = math.log(10.0)


def alphabet_for_size(num_classes: int) -> str:
    """Resolve the exact character inventory from a checkpoint's head output size."""
    if num_classes == len(ALPHABET_NE):
        return ALPHABET_NE
    if num_classes == len(ALPHABET_BILINGUAL):
        return ALPHABET_BILINGUAL
    raise ValueError(
        f"Unsupported checkpoint head size {num_classes}; expected {len(ALPHABET_NE)} (Nepali) "
        f"or {len(ALPHABET_BILINGUAL)} (bilingual ne+en)."
    )


def normalize_text(text: str, *, strict: bool = False, bilingual: bool = False) -> str:
    """Normalize Nepali (and optionally English/Neplish) text consistently.

    When bilingual=True:
    - Lowercases ASCII Latin letters and normalizes curly apostrophes to "'"
    - Keeps Devanagari + ASCII a-z, 0-9, "'" and shared punctuation
    - Maps '.' to '।' when Devanagari is present, otherwise drops trailing '.'
    """
    text = unicodedata.normalize("NFC", text or "")
    text = text.replace("\u200d", "").replace("\u200c", "")
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    if bilingual:
        text = text.lower()
        has_dev = any("अ" <= c <= "ह" for c in text)
        text = text.replace(".", "।" if has_dev else " ")
        # Strip quotes/brackets/colons/semicolons common in English datasets
        text = re.sub(r"[\"“”()\[\]{}:;/\\*_~`@#\$%\^&=+<>|]", " ", text)
    else:
        text = text.replace(".", "।")
    text = SPACE_RE.sub(" ", text).strip()
    if strict:
        valid = VALID_CHARS_BILINGUAL if bilingual else VALID_CHARS
        has_letter = (
            any(("अ" <= c <= "ह") or ("a" <= c <= "z") for c in text)
            if bilingual
            else any("अ" <= c <= "ह" for c in text)
        )
        if not text or (set(text) - valid) or not has_letter:
            return ""
    return text


def normalize_for_eval(text: str, *, strip_punct: bool = False, bilingual: bool = True) -> str:
    """Normalize text for fair CER/WER comparison (handles both Nepali and bilingual text)."""
    text = normalize_text(text, strict=False, bilingual=bilingual)
    if strip_punct:
        text = PUNCT_RE.sub(" ", text)
        text = SPACE_RE.sub(" ", text).strip()
    return text


def _to_numpy_logprobs(log_probs) -> np.ndarray:
    """Convert a (T, V) or (T, 1, V) torch.Tensor or ndarray to float32 (T, V)."""
    if hasattr(log_probs, "detach"):
        arr = log_probs.detach().cpu().float().numpy()
    else:
        arr = np.asarray(log_probs, dtype=np.float32)
    if arr.ndim == 3:
        if arr.shape[1] != 1:
            raise ValueError(f"Expected single sequence (T, 1, V), got {arr.shape}")
        arr = arr[:, 0, :]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D log_probs (T, V), got shape {arr.shape}")
    return arr


def greedy_decode(log_probs, alphabet: str = ALPHABET) -> str:
    """Fast CTC greedy decoding matching asr.decode."""
    arr = _to_numpy_logprobs(log_probs)
    ids = arr.argmax(axis=-1)
    chars: list[str] = []
    prev = -1
    for idx in ids.tolist():
        if idx != prev and idx != 0:
            chars.append(alphabet[idx])
        prev = idx
    return "".join(chars).strip()


def ctc_confidence(log_probs) -> dict[str, float]:
    """Compute lightweight frame-level CTC confidence metrics from log-probs (T, V)."""
    arr = _to_numpy_logprobs(log_probs)
    if arr.shape[0] == 0:
        return dict(confidence=0.0, mean_max_prob=0.0, avg_entropy=0.0, blank_ratio=1.0, emitted_frames=0)
    probs = np.exp(np.clip(arr, -30.0, 0.0))
    top_ids = arr.argmax(axis=-1)
    top_logp = arr[np.arange(arr.shape[0]), top_ids]
    top_p = np.exp(top_logp)
    entropy = -np.sum(probs * np.clip(arr, -30.0, 0.0), axis=-1)

    non_blank = top_ids != 0
    emitted = int(non_blank.sum())
    if emitted > 0:
        conf = float(np.exp(top_logp[non_blank].mean()))
    else:
        conf = 0.0
    return dict(
        confidence=round(conf, 4),
        mean_max_prob=round(float(top_p.mean()), 4),
        avg_entropy=round(float(entropy.mean()), 4),
        blank_ratio=round(float((~non_blank).mean()), 4),
        emitted_frames=emitted,
    )


class ArpaLM:
    """Pure-Python ARPA n-gram language model with exact backoff scoring.

    Reads standard .arpa or .arpa.gz files produced by build_lm.py or KenLM lmplz.
    All internal log-probabilities are stored in natural log (ln).
    """

    def __init__(self, path: str | Path, unk_logprob: float = -12.0):
        self.path = Path(path)
        self.order = 0
        self.unk_logprob = float(unk_logprob)
        self.ngrams: dict[tuple[str, ...], tuple[float, float]] = {}
        self.vocab: set[str] = set()
        self._load(self.path)

    def _load(self, path: Path) -> None:
        opener = gzip.open if path.suffix == ".gz" else open
        current_n = 0
        with opener(path, "rt", encoding="utf-8") as fh:
            for raw in fh:
                line = raw.strip()
                if not line or line.startswith("\\data\\") or line.startswith("ngram "):
                    continue
                if line == "\\end\\":
                    break
                if line.startswith("\\") and line.endswith("-grams:"):
                    current_n = int(line[1:-7])
                    self.order = max(self.order, current_n)
                    continue
                if current_n == 0:
                    continue
                parts = line.split("\t")
                if len(parts) < 2:
                    tokens = line.split()
                    if len(tokens) < current_n + 1:
                        continue
                    lp = float(tokens[0]) * LOG10_TO_LN
                    gram = tuple(tokens[1 : 1 + current_n])
                    bow = float(tokens[1 + current_n]) * LOG10_TO_LN if len(tokens) > 1 + current_n else 0.0
                else:
                    lp = float(parts[0]) * LOG10_TO_LN
                    gram = tuple(parts[1].split(" "))
                    bow = float(parts[2]) * LOG10_TO_LN if len(parts) >= 3 else 0.0
                self.ngrams[gram] = (lp, bow)
                if current_n == 1:
                    w = gram[0]
                    if w not in ("<s>", "</s>", "<unk>"):
                        self.vocab.add(w)
        if ("<unk>",) in self.ngrams:
            self.unk_logprob = self.ngrams[("<unk>",)][0]

    def score_word(self, word: str, context: tuple[str, ...]) -> float:
        """Return ln P(word | context) using ARPA backoff with length-scaled OOV guard."""
        if self.order <= 0:
            return 0.0
        ctx = context[-(self.order - 1) :] if self.order > 1 else ()
        acc_bow = 0.0
        for start in range(len(ctx) + 1):
            sub_ctx = ctx[start:]
            gram = sub_ctx + (word,)
            entry = self.ngrams.get(gram)
            if entry is not None:
                return acc_bow + entry[0]
            if sub_ctx:
                ctx_entry = self.ngrams.get(sub_ctx)
                if ctx_entry is not None:
                    acc_bow += ctx_entry[1]
        return acc_bow + self.unk_logprob - 0.8 * max(0, len(word) - 4)

    def score_sentence(self, text: str) -> float:
        """Return total ln P(w_1..w_m, </s> | <s>)."""
        words = normalize_text(text).split()
        ctx: tuple[str, ...] = ("<s>",)
        total = 0.0
        for w in words:
            total += self.score_word(w, ctx)
            ctx = (ctx + (w,))[-(self.order - 1) :] if self.order > 1 else ()
        total += self.score_word("</s>", ctx)
        return total


def _logaddexp(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


@dataclass
class BeamCandidate:
    text: str
    score: float
    acoustic_score: float
    lm_score: float = 0.0


@dataclass
class DecodeResult:
    text: str
    confidence: float
    mean_max_prob: float
    avg_entropy: float
    blank_ratio: float
    emitted_frames: int
    beams: list[BeamCandidate] = field(default_factory=list)
    backend: str = "greedy"


class CTCDecoder:
    """Unified Greedy / Prefix-Beam / KenLM-or-ARPA decoder for NepASR."""

    def __init__(
        self,
        *,
        alphabet: str = ALPHABET,
        beam_width: int = 1,
        lm_path: str | Path | None = None,
        alpha: float = 0.45,
        beta: float = 0.5,
        token_topk: int = 8,
        min_token_logp: float = -8.0,
        hotwords: Sequence[str] | None = None,
        hotword_weight: float = 2.0,
        backend: str = "auto",
    ):
        self.alphabet = alphabet
        self.beam_width = max(1, int(beam_width))
        self.lm_path = Path(lm_path) if lm_path else None
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.token_topk = max(2, int(token_topk))
        self.min_token_logp = float(min_token_logp)
        self.hotwords = frozenset(normalize_text(w) for w in (hotwords or ()) if normalize_text(w))
        self.hotword_weight = float(hotword_weight)
        self.backend = "greedy"
        self._pyctc = None
        self._arpa: ArpaLM | None = None

        if self.beam_width <= 1 and self.lm_path is None:
            self.backend = "greedy"
            return

        if self.beam_width <= 1 and self.lm_path is not None:
            self.beam_width = 16

        if self.lm_path is not None and not self.lm_path.is_file():
            raise FileNotFoundError(f"Language model not found: {self.lm_path}")

        use_pyctc = backend in ("auto", "pyctcdecode")
        if use_pyctc and self._try_init_pyctcdecode():
            self.backend = "pyctcdecode"
            return
        if backend == "pyctcdecode":
            raise RuntimeError("pyctcdecode backend requested, but pyctcdecode/kenlm could not be initialized")

        if self.lm_path is not None:
            if self.lm_path.suffix in (".bin", ".klm"):
                raise ValueError(
                    f"{self.lm_path} is a KenLM binary file. Install pyctcdecode+kenlm, "
                    "or pass a .arpa / .arpa.gz file for the built-in pure-Python decoder."
                )
            self._arpa = ArpaLM(self.lm_path)
            self.backend = "beam_arpa"
        else:
            self.backend = "beam"

    def _try_init_pyctcdecode(self) -> bool:
        try:
            from pyctcdecode import build_ctcdecoder
        except ImportError:
            return False
        if self.lm_path is not None:
            try:
                import kenlm  # noqa: F401
            except ImportError:
                return False
            if self.lm_path.suffix == ".gz":
                return False
        labels = [""] + list(self.alphabet[1:])
        kwargs: dict = dict(labels=labels, alpha=self.alpha, beta=self.beta)
        if self.lm_path is not None:
            kwargs["kenlm_model_path"] = str(self.lm_path)
            vocab_file = self.lm_path.with_suffix(".vocab.txt")
            if vocab_file.is_file():
                kwargs["unigrams"] = [
                    line.strip() for line in vocab_file.read_text(encoding="utf-8").splitlines() if line.strip()
                ]
        try:
            self._pyctc = build_ctcdecoder(**kwargs)
            return True
        except Exception:
            self._pyctc = None
            return False

    def _word_lm_delta(self, prefix_text: str, new_word: str) -> float:
        """Compute incremental LM score + word bonus + hotword boost for a completed word."""
        if not new_word:
            return 0.0
        delta = self.beta
        if self._arpa is not None:
            prev_words = prefix_text.split()
            ctx = ("<s>",) + tuple(prev_words)
            raw_lp = self._arpa.score_word(new_word, ctx)
            baseline = max(self._arpa.unk_logprob + 3.0, -9.0)
            delta += self.alpha * (raw_lp - baseline)
        if new_word in self.hotwords:
            delta += self.hotword_weight
        return delta

    def _beam_search_python(self, log_probs: np.ndarray, top_k: int = 5) -> list[BeamCandidate]:
        """CTC prefix beam search with top-K frame pruning and incremental word LM scoring."""
        T, V = log_probs.shape
        alphabet = self.alphabet
        beam_w = self.beam_width
        k_tok = min(self.token_topk, V)

        beams: dict[str, list[float]] = {"": [0.0, -math.inf, 0.0]}

        for t in range(T):
            frame = log_probs[t]
            blank_lp = float(frame[0])
            if k_tok < V:
                cand_ids = np.argpartition(frame, -k_tok)[-k_tok:]
            else:
                cand_ids = np.arange(V)
            active: list[tuple[int, float]] = []
            for cid in cand_ids.tolist():
                if cid == 0:
                    continue
                lp = float(frame[cid])
                if lp >= self.min_token_logp:
                    active.append((cid, lp))

            if not active and blank_lp > -0.001:
                for vals in beams.values():
                    tot = _logaddexp(vals[0], vals[1])
                    vals[0] = tot + blank_lp
                    vals[1] = -math.inf
                continue

            next_beams: dict[str, list[float]] = {}

            def add_state(pref: str, pb: float, pnb: float, lm_s: float) -> None:
                cur = next_beams.get(pref)
                if cur is None:
                    next_beams[pref] = [pb, pnb, lm_s]
                else:
                    cur[0] = _logaddexp(cur[0], pb)
                    cur[1] = _logaddexp(cur[1], pnb)

            for prefix, (pb, pnb, lm_s) in beams.items():
                total_ac = _logaddexp(pb, pnb)
                add_state(prefix, total_ac + blank_lp, -math.inf, lm_s)

                last_char = prefix[-1] if prefix else ""
                for cid, lp in active:
                    ch = alphabet[cid]
                    if ch == last_char:
                        if pnb > -math.inf:
                            add_state(prefix, -math.inf, pnb + lp, lm_s)
                        if pb > -math.inf:
                            new_pref = prefix + ch
                            new_lm = lm_s
                            if ch == " " and prefix and not prefix.endswith(" "):
                                completed = prefix.rsplit(" ", 1)[-1]
                                before = prefix[: -len(completed)].rstrip()
                                new_lm = lm_s + self._word_lm_delta(before, completed)
                            add_state(new_pref, -math.inf, pb + lp, new_lm)
                    else:
                        if ch == " " and (not prefix or last_char == " "):
                            continue
                        new_pref = prefix + ch
                        new_lm = lm_s
                        if ch == " ":
                            completed = prefix.rsplit(" ", 1)[-1]
                            before = prefix[: -len(completed)].rstrip()
                            new_lm = lm_s + self._word_lm_delta(before, completed)
                        add_state(new_pref, -math.inf, total_ac + lp, new_lm)

            if len(next_beams) > beam_w:
                def _prune_key(kv):
                    pref, vals = kv
                    score = _logaddexp(vals[0], vals[1]) + vals[2]
                    if self._arpa is not None and pref and not pref.endswith(" "):
                        tail_len = len(pref) - (pref.rfind(" ") + 1)
                        if tail_len > 14:
                            score -= self.alpha * 1.2 * (tail_len - 14)
                    return score

                scored = sorted(next_beams.items(), key=_prune_key, reverse=True)[:beam_w]
                beams = dict(scored)
            else:
                beams = next_beams

        final_cands: list[BeamCandidate] = []
        for prefix, (pb, pnb, lm_s) in beams.items():
            ac = _logaddexp(pb, pnb)
            clean_pref = prefix.strip()
            final_lm = lm_s
            if clean_pref and not prefix.endswith(" "):
                last_word = clean_pref.rsplit(" ", 1)[-1]
                before = clean_pref[: -len(last_word)].rstrip()
                final_lm += self._word_lm_delta(before, last_word)
            if self._arpa is not None and clean_pref:
                words = clean_pref.split()
                ctx = ("<s>",) + tuple(words)
                final_lm += self.alpha * self._arpa.score_word("</s>", ctx)
            final_cands.append(
                BeamCandidate(
                    text=clean_pref,
                    score=ac + final_lm,
                    acoustic_score=ac,
                    lm_score=final_lm,
                )
            )
        final_cands.sort(key=lambda c: c.score, reverse=True)
        return final_cands[: max(1, top_k)]

    def decode_with_details(self, log_probs, top_k: int = 5) -> DecodeResult:
        arr = _to_numpy_logprobs(log_probs)
        conf = ctc_confidence(arr)

        if self.backend == "greedy":
            text = greedy_decode(arr, self.alphabet)
            return DecodeResult(text=text, backend="greedy", **conf)

        if self.backend == "pyctcdecode" and self._pyctc is not None:
            kwargs: dict = dict(beam_width=self.beam_width)
            if self.hotwords:
                kwargs["hotwords"] = list(self.hotwords)
                kwargs["hotword_weight"] = self.hotword_weight
            raw_beams = self._pyctc.decode_beams(arr, **kwargs)
            cands = [
                BeamCandidate(
                    text=normalize_text(b[0]),
                    score=float(b[4]),
                    acoustic_score=float(b[3]),
                    lm_score=float(b[4] - b[3]),
                )
                for b in raw_beams[: max(1, top_k)]
            ]
            best_text = cands[0].text if cands else ""
            return DecodeResult(text=best_text, beams=cands, backend="pyctcdecode", **conf)

        cands = self._beam_search_python(arr, top_k=top_k)
        best_text = cands[0].text if cands else ""
        return DecodeResult(text=best_text, beams=cands, backend=self.backend, **conf)

    def decode(self, log_probs) -> str:
        return self.decode_with_details(log_probs, top_k=1).text


def find_default_lm(
    search_dirs: Iterable[Path] = (Path("data/trained"), Path("data/lm"), Path("models"), Path("data")),
) -> Path | None:
    """Locate a Nepali language model file if present in standard directories."""
    names = ("nepali.klm", "nepali.bin", "nepali.arpa", "nepali.arpa.gz")
    for folder in search_dirs:
        if not folder.is_dir():
            continue
        for name in names:
            candidate = folder / name
            if candidate.is_file():
                return candidate
    return None
