# Deploy the NepASR browser demo

The entire static site is in `vercel/`. Keep all files together, including
`nep-v2.bin` (the gzip-compressed ONNX model) and the WebAssembly runtime.
No build command, environment variables, API keys or inference server are needed.

## Vercel via GitHub

1. Commit and push the `vercel/` folder to your GitHub repository. Verify that
   `vercel/nep-v2.bin` is present as a binary file (about 52 MB).
2. Open https://vercel.com/new and import your repository.
3. Set **Root Directory** to `vercel` and **Framework Preset** to **Other**.
   Leave build and install commands empty. Use the project root (`.`) as output.
4. Deploy and open the HTTPS URL. Allow microphone access or upload a short WAV.

Alternatively, extract the supplied ZIP, open its folder in a terminal with Node
and npm installed, and run `npx vercel --prod` from the folder containing
`index.html`. Choose the current directory when prompted.

## Local preview

From the repository root, run `python3 -m http.server 8080 --bind 127.0.0.1 --directory vercel`
and visit http://127.0.0.1:8080. Opening index.html directly will not load workers.

## Limits

Use a modern browser with WebAssembly SIMD and DecompressionStream support.
The initial transfer is about 63 MB before HTTP compression. Low-memory devices
may struggle. Audio stays in the browser. Select **Stop & transcribe** to finish recording. There is no fixed duration
limit. Audio must be at least 0.25 seconds. The 12 MB file limit applies only
to uploads. The browser decodes the entire recording in memory after stopping,
so very long recordings can exhaust device memory. Longer clips are split near quiet points, which can cut words. The model uses a fixed 6.47-second padded window and greedy CTC
decoding without the optional language model. Results may differ from the CLI.
Public deployment makes the converted weights downloadable.

## Optional model regeneration

The included model is ready to serve. To regenerate, use the project's CPU Python
environment, run local inference once to populate the upstream sources, install
`onnx==1.24.0`, then run `PYTHONPATH=src python export_web.py` from the repo root.
This uses the tracked v2 compact checkpoint and PyTorch's legacy ONNX exporter.

To select the local v2 checkpoint explicitly, run
`PYTHONPATH=src python export_web.py data/v2/nepali.compact.safetensors`.
The exporter preserves exactly representable INT8 blocks and reconstructs
float weights in the browser. The smaller download does not imply INT8 runtime
memory use. The Python app's continuous streaming and Beam+LM are separate
from the browser's greedy decoding after recording.
