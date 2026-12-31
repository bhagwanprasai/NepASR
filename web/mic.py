"""Loopback-only Nepali microphone demo."""
import argparse
import io
import json
import os
from pathlib import Path
import sys
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock

APP = Path(__file__).resolve().parent
os.chdir(APP.parent)
sys.path.insert(0, str(APP.parent / "src"))
import inference

WEIGHTS = inference.COMPACT

lock = Lock()
loaded = None
stamp = None

def recognize(audio):
    global loaded, stamp
    with lock:
        path = WEIGHTS
        current = (path,path.stat().st_mtime_ns)
        if current != stamp:
            loaded = inference.load(path)
            stamp = current
        pcm = subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-protocol_whitelist','pipe',
            '-i','pipe:0','-t','30','-ar','16000','-ac','1','-f','wav','pipe:1'],
            input=audio,capture_output=True,check=True,timeout=12).stdout
        return inference.transcribe(loaded,io.BytesIO(pcm))

class Handler(BaseHTTPRequestHandler):
    def reply(self,status,data):
        html = isinstance(data,bytes)
        body = data if html else json.dumps(data).encode()
        self.send_response(status)
        self.send_header('Content-Type',('text/html' if html else 'application/json')+'; charset=utf-8')
        self.send_header('Content-Length',str(len(body)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Frame-Options','DENY')
        self.end_headers()
        self.wfile.write(body)

    def allowed(self):
        port=self.server.server_port
        host=self.headers.get('Host')
        return host in (f'localhost:{port}',f'127.0.0.1:{port}') and self.headers.get('Origin',f'http://{host}')==f'http://{host}'

    def do_GET(self):
        if not self.allowed():
            return self.reply(403,{})
        if self.path=='/':
            return self.reply(200,(APP / 'mic.html').read_bytes())
        if self.path=='/status':
            return self.reply(200,dict(found=WEIGHTS.is_file(),path=str(WEIGHTS),name=WEIGHTS.name))
        self.reply(404,{})

    def do_POST(self):
        if not self.allowed() or self.path!='/transcribe' or self.headers.get('X-Recorder')!='local':
            return self.reply(403,{})
        length=self.headers.get('Content-Length','')
        if not length.isdigit() or not 0<int(length)<=8*1024*1024:
            return self.reply(413,dict(error='Record a shorter clip.'))
        try:
            self.connection.settimeout(20)
            text=recognize(self.rfile.read(int(length)))
        except FileNotFoundError as e:
            return self.reply(404,dict(error=f'Missing file: {e.filename}'))
        except (subprocess.SubprocessError,ValueError):
            return self.reply(400,dict(error='Could not decode audio. Record at least one second and try again.'))
        except Exception as e:
            print(type(e).__name__,str(e)[:300],flush=True)
            return self.reply(500,dict(error='Could not run the model. Check that the file is the correct NepASR checkpoint.'))
        self.reply(200,dict(text=text))

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, help='Use a local checkpoint instead of the compact release')
    args = parser.parse_args()
    WEIGHTS = inference.resolve_weights(args.weights).resolve()
    with ThreadingHTTPServer(('127.0.0.1',8765),Handler) as server:
        print('Open http://127.0.0.1:8765',flush=True)
        server.serve_forever()
