const $ = id => document.getElementById(id)
const record = $('record'), upload = $('upload'), file = $('file')
const player = document.querySelector('audio')
let worker, recorder, timer
const label = record.querySelector('span')
const clock = document.querySelector('time')
const canvas = document.querySelector('canvas')
const pen = canvas.getContext('2d')
const samples = new Uint8Array(256)
let frame

function draw(analyser, start) {
  if (analyser) {
    analyser.getByteTimeDomainData(samples)
    const seconds = Math.min(6, Math.floor((performance.now()-start)/1000))
    clock.textContent = '00:0'+seconds
    frame = requestAnimationFrame(()=>draw(analyser, start))
  }
  pen.clearRect(0,0,canvas.width,canvas.height)
  pen.fillStyle = '#b8f48f'
  for (let i=0; i<80; i++) {
    const height = analyser ? Math.min(144,6+Math.abs(samples[i*3]-128)*3) : 6
    pen.fillRect(33+i*13,75-height/2,6,height)
  }
}
draw()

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
  $('copy').textContent = 'Copy text'
  clock.textContent = '00:00'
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
    clock.textContent = '00:0'+Math.min(6,Math.round(decoded.duration))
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
  let stream, context
  try {
    stream = await navigator.mediaDevices.getUserMedia({audio:true})
    context = new AudioContext()
    await context.resume()
    const analyser = context.createAnalyser()
    analyser.fftSize = 256
    context.createMediaStreamSource(stream).connect(analyser)
    recorder = new MediaRecorder(stream)
    const chunks = []
    recorder.ondataavailable = e => chunks.push(e.data)
    recorder.onstop = () => {
      clearTimeout(timer)
      cancelAnimationFrame(frame)
      draw()
      context.close()
      stream.getTracks().forEach(t=>t.stop())
      record.classList.remove('live')
      label.textContent = 'Start recording'
      transcribe(new Blob(chunks,{type:recorder.mimeType}),true)
    }
    recorder.start()
    record.disabled = false
    record.classList.add('live')
    label.textContent = 'Stop & transcribe'
    draw(analyser, performance.now())
    $('status').textContent = 'Recording · stops automatically at 6 seconds'
    timer = setTimeout(()=>{
      if (recorder.state === 'recording') recorder.stop()
    },6000)
  } catch {
    context?.close()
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
