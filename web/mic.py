"""Loopback-only Nepali & bilingual microphone app with unlimited continuous streaming."""
import argparse
import io
import json
import os
import subprocess
import sys
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

import numpy as np

APP = Path(__file__).resolve().parent
os.chdir(APP.parent)
sys.path.insert(0, str(APP.parent / "src"))
import inference
from asr import StreamingRecognizer

WEIGHTS = inference.COMPACT
LM_PATH = None
USE_INT8 = True
LEFT_CONTEXT = 256  # 5.12s acoustic context window (vs 128 = 2.56s)

lock = Lock()
loaded = None
stamp = None
decoder = None
decoder_stamp = None
sessions: dict[str, StreamingRecognizer] = {}


def selected_lm():
    if LM_PATH is not None:
        return LM_PATH if LM_PATH.is_file() else None
    env = os.environ.get("NEPALI_LM")
    if env:
        p = Path(env).resolve()
        return p if p.is_file() else None
    from decode_lm import find_default_lm

    return find_default_lm((WEIGHTS.parent, Path("data/trained"), Path("data/lm"), Path("models")))


def ensure_loaded():
    global loaded, stamp, decoder, decoder_stamp
    path = WEIGHTS
    current = (path, path.stat().st_mtime_ns, USE_INT8, LEFT_CONTEXT)
    if current != stamp:
        loaded = inference.load(path, int8=USE_INT8, left_context_frames=LEFT_CONTEXT)
        stamp = current
        sessions.clear()
        decoder = None
    lm = selected_lm()
    lm_key = (lm, lm.stat().st_mtime_ns, len(loaded.alphabet)) if lm else (None, 0, len(loaded.alphabet))
    if decoder is None or lm_key != decoder_stamp:
        decoder = inference.make_decoder(
            alphabet=loaded.alphabet,
            beam_width=16 if lm else 1,
            lm_path=lm,
        )
        decoder_stamp = lm_key
    return loaded, decoder


def recognize_blob(audio: bytes):
    with lock:
        model, dec = ensure_loaded()
        pcm = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-protocol_whitelist",
                "pipe",
                "-i",
                "pipe:0",
                "-ar",
                "16000",
                "-ac",
                "1",
                "-f",
                "wav",
                "pipe:1",
            ],
            input=audio,
            capture_output=True,
            check=True,
            timeout=120,
        ).stdout
        res, _ = inference.transcribe_detailed(model, io.BytesIO(pcm), decoder=dec, normalize=True)
        return res


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, data):
        html = isinstance(data, bytes)
        body = data if html else json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", ("text/html" if html else "application/json") + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(body)

    def allowed(self):
        port = self.server.server_port
        host = self.headers.get("Host")
        return host in (f"localhost:{port}", f"127.0.0.1:{port}") and self.headers.get("Origin", f"http://{host}") == f"http://{host}"

    def do_GET(self):
        if not self.allowed():
            return self.reply(403, {})
        if self.path == "/":
            return self.reply(200, (APP / "mic.html").read_bytes())
        if self.path == "/status":
            lm = selected_lm()
            lang_mode = "ne+en" if (loaded is not None and len(loaded.alphabet) > 120) else "ne"
            return self.reply(
                200,
                dict(
                    found=WEIGHTS.is_file(),
                    path=str(WEIGHTS),
                    name=WEIGHTS.name,
                    int8=USE_INT8,
                    left_context_s=round(LEFT_CONTEXT / 50.0, 2),
                    lm=lm.name if lm else None,
                    lang_mode=lang_mode,
                    streaming=True,
                ),
            )
        self.reply(404, {})

    def do_POST(self):
        if not self.allowed() or self.headers.get("X-Recorder") != "local":
            return self.reply(403, {})
        length_hdr = self.headers.get("Content-Length", "0")
        if not length_hdr.isdigit():
            return self.reply(400, dict(error="Invalid Content-Length"))
        length = int(length_hdr)

        if self.path == "/stream/start":
            try:
                with lock:
                    model, dec = ensure_loaded()
                    sid = uuid.uuid4().hex
                    # Keep only a few recent sessions in memory
                    if len(sessions) > 8:
                        sessions.clear()
                    sessions[sid] = StreamingRecognizer(model, normalize=True, decoder=dec)
                return self.reply(200, dict(session=sid, backend=dec.backend, context_s=round(LEFT_CONTEXT / 50.0, 2)))
            except Exception as e:
                print(type(e).__name__, str(e)[:300], flush=True)
                return self.reply(500, dict(error="Could not initialize streaming model."))

        if self.path == "/stream/chunk":
            if length <= 0 or length > 8 * 1024 * 1024 or length % 4 != 0:
                return self.reply(400, dict(error="Invalid PCM float32 chunk"))
            sid = self.headers.get("X-Session", "")
            raw = self.rfile.read(length)
            try:
                with lock:
                    rec = sessions.get(sid)
                    if rec is None:
                        return self.reply(404, dict(error="Unknown streaming session"))
                    pcm = np.frombuffer(raw, dtype="<f4")
                    keep_lp = rec.duration_s <= 600.0
                    text = rec.accept_waveform(pcm, keep_logprobs=keep_lp)
                    dur = round(rec.duration_s, 1)
                return self.reply(200, dict(text=text, duration_s=dur))
            except Exception as e:
                print(type(e).__name__, str(e)[:300], flush=True)
                return self.reply(500, dict(error="Streaming chunk failed."))

        if self.path == "/stream/stop":
            sid = self.headers.get("X-Session", "")
            if length > 0:
                self.rfile.read(length)
            try:
                with lock:
                    rec = sessions.pop(sid, None)
                    if rec is None:
                        return self.reply(404, dict(error="Unknown streaming session"))
                    keep_lp = rec.duration_s <= 600.0
                    final_text = rec.finish(keep_logprobs=keep_lp)
                    dur = round(rec.duration_s, 1)
                return self.reply(200, dict(text=final_text, duration_s=dur))
            except Exception as e:
                print(type(e).__name__, str(e)[:300], flush=True)
                return self.reply(500, dict(error="Failed to finalize stream."))

        if self.path == "/transcribe":
            if not 0 < length <= 128 * 1024 * 1024:
                return self.reply(413, dict(error="Audio upload exceeds 128 MiB limit."))
            try:
                self.connection.settimeout(180)
                res = recognize_blob(self.rfile.read(length))
            except FileNotFoundError as e:
                return self.reply(404, dict(error=f"Missing file: {e.filename}"))
            except (subprocess.SubprocessError, ValueError):
                return self.reply(400, dict(error="Could not decode audio. Record at least one second and try again."))
            except Exception as e:
                print(type(e).__name__, str(e)[:300], flush=True)
                return self.reply(500, dict(error="Could not run the model. Check that the file is the correct NepASR checkpoint."))
            return self.reply(200, dict(text=res.text, confidence=res.confidence, backend=res.backend))

        self.reply(404, {})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, help="Use a local checkpoint instead of the compact release")
    parser.add_argument("--lm", type=Path, default=None, help="Optional Nepali/bilingual ARPA LM")
    parser.add_argument("--fp32", action="store_true", help="Use expanded FP32 weights instead of low-RAM native INT8 CPU")
    parser.add_argument("--left-context", type=int, default=256, help="Zipformer left context frames at 50fps (128=2.56s, 256=5.12s, 512=10.24s)")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    WEIGHTS = inference.resolve_weights(args.weights).resolve()
    LM_PATH = args.lm.resolve() if args.lm else None
    USE_INT8 = not args.fp32
    LEFT_CONTEXT = max(64, int(args.left_context))
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(
            f"Open http://127.0.0.1:{args.port} "
            f"({'FP32' if args.fp32 else 'INT8 CPU'}, streaming ctx={LEFT_CONTEXT/50:.2f}s, unlimited duration)",
            flush=True,
        )
        server.serve_forever()
