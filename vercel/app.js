const $ = id => document.getElementById(id)
const record = $('record'), upload = $('upload'), file = $('file')
const player = document.querySelector('audio')
let worker, recorder, timer

function busy(value) {
  record.disabled = upload.disabled = value
}
function finish(message) {
  $('status').textContent = message
  busy(false)
}
function reset() {
  busy(true)
  $('result').textContent = ''
  $('copy').disabled = true
  $('copy').textContent = 'Copy'
  player.pause()
  if (player.src) URL.revokeObjectURL(player.src)
  player.removeAttribute('src')
  player.hidden = true
}

function startWorker() {
  const w = new Worker('./worker.js', {type:'module'})
  w.onmessage = ({data}) => {
    if (data.status) $('status').textContent = data.status
    else if (data.error) finish(data.error)
    else {
      $('result').textContent = data.text
      $('copy').disabled = !data.text
      finish(data.text ? 'Transcribed in '+data.seconds+' s' : 'No speech detected. Try again.')
    }
  }
  w.onerror = () => {
    worker = null
    finish('Could not start inference. Try a recent desktop browser.')
  }
  return w
}

async function transcribe(blob, recorded=false) {
  busy(true)
  $('status').textContent = 'Reading audio…'
  if (blob.size > 4000000) return finish('Choose a clip under 4 MB.')
  try {
    const ctx = new OfflineAudioContext(1, 1, 16000)
    const decoded = await ctx.decodeAudioData(await blob.arrayBuffer())
    if (decoded.duration < .25 || (!recorded && decoded.duration > 6.01))
      return finish('Choose a clip between 0.25 and 6 seconds.')
    const audio = new Float32Array(103520)
    const length = Math.min(decoded.length, audio.length)
    for (let c=0; c<decoded.numberOfChannels; c++) {
      const channel = decoded.getChannelData(c)
      for (let i=0; i<length; i++) audio[i] += channel[i]/decoded.numberOfChannels
    }
    const rms = Math.sqrt(audio.reduce((sum,x)=>sum+x*x,0)/length)
    if (rms < .0001) return finish('Audio is too quiet. Try again.')
    const gain = Math.min(.1/rms,10)
    for (let i=0; i<length; i++) audio[i] = Math.max(-1,Math.min(1,audio[i]*gain))
    player.src = URL.createObjectURL(blob)
    player.hidden = false
    worker ??= startWorker()
    worker.postMessage(audio,[audio.buffer])
  } catch (error) {
    console.error(error)
    finish('Could not read audio. Try a short WAV file in a modern browser.')
  }
}
upload.onclick = () => file.click()
file.onchange = () => {
  const clip = file.files[0]
  if (!clip) return
  file.value = ''
  reset()
  transcribe(clip)
}
record.onclick = async () => {
  if (recorder?.state === 'recording') {
    record.disabled = true
    recorder.stop()
    return
  }
  reset()
  $('status').textContent = 'Waiting for microphone access…'
  let stream
  try {
    stream = await navigator.mediaDevices.getUserMedia({audio:true})
    recorder = new MediaRecorder(stream)
    const chunks = []
    recorder.ondataavailable = e => chunks.push(e.data)
    recorder.onstop = () => {
      clearInterval(timer)
      stream.getTracks().forEach(t=>t.stop())
      record.classList.remove('live')
      record.textContent = '●  Record speech'
      transcribe(new Blob(chunks,{type:recorder.mimeType}),true)
    }
    recorder.start()
    record.disabled = false
    record.classList.add('live')
    record.textContent = '■  Stop & transcribe'
    const start = performance.now()
    $('status').textContent = 'Recording · 6 s left'
    timer = setInterval(()=>{
      const left = Math.ceil(6-(performance.now()-start)/1000)
      if (left<=0 && recorder.state==='recording') recorder.stop()
      else $('status').textContent = 'Recording · '+left+' s left'
    },100)
  } catch {
    stream?.getTracks().forEach(t=>t.stop())
    finish('Microphone unavailable. Allow access over HTTPS or upload a clip.')
  }
}
$('copy').onclick = async () => {
  try {
    await navigator.clipboard.writeText($('result').textContent)
    $('copy').textContent = 'Copied'
  } catch {
    $('status').textContent = 'Select the transcript and copy it manually.'
  }
}
