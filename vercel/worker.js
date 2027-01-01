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

onmessage = async ({data}) => {
  try {
    if (!session) {
      postMessage({status:'Loading speech model (~102 MB on first use)…'})
      await load()
    }
    postMessage({status:'Transcribing on your device…'})
    const start = performance.now()
    const audio = new ort.Tensor('float32', data, [data.length])
    const {ids} = await session.run({audio})
    const text = Array.from(ids.data, (id,i) =>
      id && id !== ids.data[i-1] ? alphabet[id] : '').join('').trim()
    postMessage({text, seconds:((performance.now()-start)/1000).toFixed(1)})
  } catch (error) {
    console.error(error)
    postMessage({error:'Model failed to run. Check your connection or try a recent desktop browser.'})
  }
}
