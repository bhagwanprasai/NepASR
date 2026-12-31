"""Offline tests for default model selection and download integrity."""
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import inference


class WeightTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "models" / "compact.safetensors"
        self.enterContext(patch.object(inference, "COMPACT", self.path))
        digest = hashlib.sha256(b"verified").hexdigest()
        self.enterContext(patch.object(inference, "COMPACT_SHA256", digest))

    def fetch(self, payload):
        def simulate_curl(args):
            Path(args[args.index("-o") + 1]).write_bytes(payload)
            return 0
        return patch("corpus.subprocess.call", side_effect=simulate_curl)

    def test_first_run_and_cache(self):
        with self.fetch(b"verified") as curl:
            self.assertEqual(inference.resolve_weights(), self.path)
            self.assertEqual(inference.resolve_weights(), self.path)
            curl.assert_called_once()
            self.assertEqual(curl.call_args.args[0][-1], inference.RELEASE_URL)

    def test_invalid_download_is_not_cached(self):
        with self.fetch(b"truncated"), self.assertRaises(OSError):
            inference.resolve_weights()
        self.assertEqual(list(self.path.parent.iterdir()), [])

    def test_preserve_custom_weights(self):
        self.path.parent.mkdir()
        self.path.write_bytes(b"custom")
        with patch("corpus.download") as download:
            with self.assertRaises(ValueError):
                inference.resolve_weights()
            self.assertEqual(inference.resolve_weights(self.path), self.path)
            self.assertEqual(self.path.read_bytes(), b"custom")
            with self.assertRaises(FileNotFoundError):
                inference.resolve_weights(self.path.with_name("missing"))
            download.assert_not_called()
