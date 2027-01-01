import * as ort from './ort.wasm.min.mjs'
ort.env.wasm.numThreads = 1
let session, alphabet

async function load() {
  alphabet = await (await fetch('./alphabet.json')).json()
  const response = await fetch('./nep.bin')
  if (!response.ok) throw Error('Model download failed')
  const stream = response.body.pipeThrough(new DecompressionStream('gzip'))
  const bytes = await new Response(stream).arrayBuffer()
  postMessage({status:'Preparing speech model…'})
  session = await ort.InferenceSession.create(bytes, {executionProviders:['wasm']})
}

// The exported encoder takes exactly 6.47 seconds of mono 16 kHz PCM.
const windowSize = 103520
const frame = 320 // 20 ms

function energy(samples) {
  let sum = 0
  for (const sample of samples) sum += sample * sample
  return Math.sqrt(sum / samples.length)
}

function split(samples) {
  const parts = []
  let start = 0
  while (samples.length - start > windowSize) {
    // Prefer a quiet 100 ms near the end, leaving at least a second for the tail.
    const end = Math.min(start + 6*16000, samples.length - 16000)
    let cut = end, lowest = Infinity
    for (let i=end; i>=start+4*16000; i-=frame) {
      const level = energy(samples.subarray(i-800,i+800))
      if (level < lowest) {
        lowest = level
        cut = i
      }
    }
    parts.push(samples.subarray(start,cut))
    start = cut
  }
  parts.push(samples.subarray(start))
  return parts
}

async function recognize(samples) {
  const rms = energy(samples)
  if (rms < .00003) return ''
  let peak = 0
  for (const x of samples) peak = Math.max(peak,Math.abs(x))
  const gain = Math.min(.1/rms, .98/peak, 100)
  const input = new Float32Array(windowSize)
  for (let i=0; i<samples.length; i++) input[i] = samples[i]*gain
  const audio = new ort.Tensor('float32', input, [windowSize])
  const {ids} = await session.run({audio})
  return Array.from(ids.data, (id,i) =>
    id && id !== ids.data[i-1] ? alphabet[id] : '').join('').trim()
}

onmessage = async ({data}) => {
  try {
    if (!session) {
      postMessage({status:'Loading speech model (~102 MB on first use)…'})
      await load()
    }
    const start = performance.now()
    const parts = split(data)
    const words = []
    for (const [index, part] of parts.entries()) {
      postMessage({status:'Transcribing on your device · '+(index+1)+' / '+parts.length})
      const phrase = await recognize(part)
      if (phrase) words.push(phrase)
    }
    const text = words.join(' ')
    postMessage({text, seconds:((performance.now()-start)/1000).toFixed(1)})
  } catch (error) {
    console.error(error)
    postMessage({error:'Model failed to run. Check your connection or try a recent desktop browser.'})
  }
}
