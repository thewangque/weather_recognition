<script setup>
import { computed, onMounted, onUnmounted, ref, watch } from 'vue'
import { api } from '../api/client'

const emit = defineEmits(['frame-change', 'catalog-change'])
const days = ref([])
const date = ref('')
const frames = ref([])
const index = ref(0)
const loading = ref(false)
const frameLoading = ref(false)
const error = ref('')
const playing = ref(false)
const speed = ref(800)
const frame = computed(() => frames.value[index.value] || null)
const clock = time => time?.slice(11, 16) || '—'
const seconds = time => Number(time?.slice(11, 13) || 0) * 3600 + Number(time?.slice(14, 16) || 0) * 60 + Number(time?.slice(17, 19) || 0)
const progress = computed(() => seconds(frame.value?.time) / 86399 * 100)
const controller = new AbortController()
let timer = null
let request = 0

function pause() { playing.value = false; clearInterval(timer); timer = null }
function start() {
  if (frames.value.length < 2) return
  if (index.value >= frames.value.length - 1) index.value = 0
  playing.value = true
  clearInterval(timer)
  timer = setInterval(() => {
    if (frameLoading.value) return
    if (index.value >= frames.value.length - 1) pause()
    else index.value++
  }, Number(speed.value))
}
function step(offset) { pause(); index.value = Math.max(0, Math.min(frames.value.length - 1, index.value + offset)) }
function selectTime(time) { pause(); const i = frames.value.findIndex(row => row.time === time); if (i >= 0) index.value = i }
function seek(event) {
  pause()
  const value = Number(event.target.value)
  index.value = frames.value.reduce((best, row, i) => Math.abs(seconds(row.time) - value) < Math.abs(seconds(frames.value[best].time) - value) ? i : best, 0)
  event.target.value = seconds(frame.value?.time)
}
async function loadDay(value = '') {
  const run = ++request
  pause(); loading.value = true; error.value = ''; frames.value = []
  emit('frame-change', null); emit('catalog-change', [])
  try {
    const { data } = await api.get('radar/catalog/', { params: value ? { date: value } : {}, signal: controller.signal })
    if (run !== request) return
    days.value = data.days
    date.value = data.date || ''
    frames.value = data.frames
    index.value = Math.max(0, data.frames.length - 1)
    emit('catalog-change', data.frames)
  } catch (e) {
    if (run === request && !controller.signal.aborted) error.value = e.response?.data?.error || 'The radar archive is temporarily unavailable. Try again shortly.'
  } finally { if (run === request) loading.value = false }
}
function loaded() {
  frameLoading.value = false
  const next = frames.value[index.value + 1]
  if (next) { const image = new window.Image(); image.src = next.url }
}
function failed() { pause(); frameLoading.value = false; error.value = 'The selected radar image is unavailable. Select another time.'; emit('frame-change', null) }
watch(frame, value => { frameLoading.value = !!value; error.value = ''; emit('frame-change', value) })
watch(speed, () => { if (playing.value) start() })
onMounted(() => loadDay())
onUnmounted(() => { request++; pause(); controller.abort() })
defineExpose({ pause, selectTime })
</script>

<template>
  <section id="radar" class="panel radar-player">
    <div class="radar-heading"><div><p class="step">RADAR OBSERVATION</p><h2>National radar echoes</h2></div><span class="radar-badge">Daily playback in Beijing time</span></div>
    <div class="radar-filters">
      <label>Observation date<select v-model="date" aria-label="Radar observation date" :disabled="loading" @change="loadDay(date)"><option v-if="!days.length" value="">No archived observations</option><option v-for="day in days" :key="day.date" :value="day.date">{{ day.date }} · {{ day.count }} frames</option></select></label>
      <label>Observation time<select :value="index" aria-label="Radar observation time" :disabled="!frames.length || loading" @change="pause(); index = Number($event.target.value)"><option v-if="!frames.length" :value="0">No observations</option><option v-for="(row, i) in frames" :key="row.time" :value="i">{{ clock(row.time) }}</option></select></label>
      <button class="radar-refresh" :disabled="loading" @click="loadDay(date)" aria-label="Refresh radar archive">Refresh</button>
    </div>
    <div class="radar-stage" :aria-busy="loading || frameLoading">
      <img v-if="frame" :src="frame.url" :alt="`${frame.time.replace('T', ' ')} National radar echoes`" @load="loaded" @error="failed" />
      <div v-else class="radar-empty"><span class="radar-map-symbol">◎</span><p>{{ loading ? 'Loading the radar archive...' : error || 'No archived radar images' }}</p><button v-if="!loading" class="text-button" @click="loadDay(date)">Retry</button></div>
      <span v-if="frame" class="radar-stamp">{{ frame.time.replace('T', ' ') }}</span>
      <span v-if="frameLoading && frame" class="radar-loading">Loading image...</span>
    </div>
    <p v-if="error && frame" class="radar-error" role="alert">{{ error }}</p>
    <div class="radar-playbar">
      <button class="play-toggle" :disabled="frames.length < 2 || !!error" @click="playing ? pause() : start()" :aria-label="playing ? 'Pause playback' : 'Play the selected day'">{{ playing ? 'Pause' : 'Play' }}</button>
      <button class="frame-step" :disabled="!frames.length || index === 0" @click="step(-1)" aria-label="Previous frame">‹</button>
      <button class="frame-step" :disabled="!frames.length || index === frames.length - 1" @click="step(1)" aria-label="Next frame">›</button>
      <strong class="radar-clock">{{ clock(frame?.time) }}</strong>
      <label class="speed-label">Speed<select v-model="speed" aria-label="Playback speed"><option :value="1200">Slow</option><option :value="800">Normal</option><option :value="400">Fast</option></select></label>
    </div>
    <div class="radar-timeline"><input type="range" min="0" max="86399" step="60" :value="seconds(frame?.time)" :disabled="!frames.length" :style="{ '--progress': `${progress}%` }" aria-label="Radar playback time" :aria-valuetext="clock(frame?.time)" @input="seek" /><div class="timeline-ticks"><span>00:00</span><span>06:00</span><span>12:00</span><span>18:00</span><span>24:00</span></div></div>
    <div class="radar-caption"><span>National composite reflectivity</span><span v-if="frames.length">Available observations {{ clock(frames[0].time) }}—{{ clock(frames[frames.length - 1].time) }} · {{ frames.length }} frames</span><span v-else>Playback shows available observations on the selected date.</span></div>
  </section>
</template>

<style scoped>
.radar-player{padding:24px;min-width:0}.radar-heading{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:20px}.radar-heading h2{font-size:19px;color:#2e536f}.radar-badge{font-size:10px;color:#6398b2;background:#eef7fb;border:1px solid #dfedf5;padding:7px 11px;border-radius:20px;white-space:nowrap}.radar-filters{display:flex;align-items:end;gap:12px;padding:15px;background:#f6f9fc;border-radius:9px;margin-bottom:18px}.radar-filters label{display:grid;gap:8px;font-size:10px;color:#7c95aa;flex:1;min-width:0}.radar-filters select,.speed-label select{border:1px solid #dbe8f1;background:white;color:#466b85;border-radius:6px;padding:10px;font:inherit;font-size:12px;max-width:100%;min-width:0}.radar-refresh{border:0;background:none;color:#6a96af;font-size:12px;padding:10px 4px}.radar-stage{position:relative;background:#e9eff4;border:1px solid #e3ebf2;border-radius:8px;overflow:hidden;min-height:240px}.radar-stage>img{width:100%;height:auto;max-height:640px;object-fit:contain;display:block}.radar-stamp{position:absolute;top:10px;left:10px;font-size:10px;background:#ffffffde;color:#355f7b;padding:7px 10px;border-radius:5px;pointer-events:none}.radar-loading{position:absolute;right:10px;top:10px;font-size:10px;background:#ffffffdf;color:#5d829b;padding:7px;border-radius:5px}.radar-empty{min-height:400px;display:flex;flex-direction:column;align-items:center;justify-content:center;color:#87a0b4;font-size:13px;gap:10px;text-align:center;padding:24px}.radar-map-symbol{font-size:55px;color:#b4cedf}.radar-playbar{display:flex;align-items:center;gap:10px;margin:20px 0}.play-toggle{border:0;border-radius:7px;background:#258fc2;color:#fff;padding:10px 16px;font-size:12px;min-width:80px}.frame-step{border:1px solid #dce8f2;background:#f8fbfd;border-radius:5px;color:#6088a4;font-size:23px;line-height:28px;width:30px}.radar-clock{font-size:15px;font-weight:500;color:#40728e;margin-left:3px}.speed-label{margin-left:auto;display:flex;align-items:center;gap:8px;color:#8b9fb1;font-size:10px}.speed-label select{padding:6px 9px;font-size:11px}.radar-timeline input{width:100%;height:5px;appearance:none;border-radius:5px;display:block;margin:12px 0;background:linear-gradient(to right,#399bc6 var(--progress),#e5edf4 var(--progress));accent-color:#2996c6;cursor:pointer}.radar-timeline input::-webkit-slider-thumb{appearance:none;width:13px;height:13px;border:3px solid #fff;background:#349bc9;border-radius:50%;box-shadow:0 0 0 1px #a3cce1}.timeline-ticks{display:flex;justify-content:space-between;font-size:9px;color:#98abbb}.radar-caption{border-top:1px solid #edf2f7;margin-top:19px;padding-top:14px;display:flex;justify-content:space-between;gap:12px;font-size:10px;color:#96aabc;flex-wrap:wrap}.radar-error{color:#b26d5d;font-size:12px}@media(max-width:650px){.radar-player{padding:16px}.radar-heading h2{font-size:17px}.radar-badge{font-size:9px;padding:6px}.radar-filters{padding:10px;gap:8px}.radar-filters select{font-size:11px;padding:9px 5px}.radar-refresh{font-size:10px}.radar-playbar{gap:7px}.play-toggle{padding:9px 10px;min-width:70px;font-size:11px}.frame-step{width:26px}.speed-label{gap:4px}.radar-clock{font-size:13px}.radar-empty{min-height:270px}.radar-stamp{font-size:9px;padding:5px;top:6px;left:6px}.radar-loading{top:auto;bottom:8px}}
</style>
