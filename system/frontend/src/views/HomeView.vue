<script setup>
import { computed, nextTick, onMounted, onUnmounted, ref } from 'vue'
import { api } from '../api/client'
import WeatherOverview from '../components/WeatherOverview.vue'
import RadarPlayer from '../components/RadarPlayer.vue'
import RegionalRainfallReport from '../components/RegionalRainfallReport.vue'

const connected = ref(false)
const activeNav = ref('weather')
const player = ref(null)
const activeFrame = ref(null)
const frames = ref([])
const cities = ref([])
const selectedCity = ref('340100')
const queryTime = ref('')
const followFrame = ref(true)
const image = ref(null)
const uploading = ref(false)
const busy = ref(false)
const question = ref('')
const error = ref('')
const messages = ref([])
const phase = ref('')
const fileInput = ref(null)
const chatBox = ref(null)
const controller = new AbortController()
const city = computed(() => cities.value.find(row => row.code === selectedCity.value))
const examples = ['How heavy is the rain in 340100?', 'Is it raining in 130300?', 'What can you do?']
const sourceLabels = { deepseek_api: 'AI interpretation', local_llm: 'Local model', template_fallback: 'Local interpretation', scope_response: 'System information', clarification: 'More information needed' }
const percent = value => `${((value ?? 0) * 100).toFixed(1)}%`
const stamp = value => value?.replace('T', ' ').slice(0, 16) || 'No time selected'
const errorText = e => e.response?.data?.error || (e.code === 'ECONNABORTED' ? 'The request timed out. Try again shortly.' : 'Cannot connect. Check that the backend is running.')

async function connect() {
  try { const { data } = await api.get('health/'); connected.value = data.status === 'ok' }
  catch { connected.value = false }
}
function navigate(section) { activeNav.value = section; document.getElementById(section)?.scrollIntoView({ behavior: 'smooth', block: 'start' }) }
function updateCatalog(value) { frames.value = value; queryTime.value = value.at(-1)?.time || ''; followFrame.value = true }
function updateFrame(value) { activeFrame.value = value; if (followFrame.value) queryTime.value = value?.time || '' }
async function scrollChat(reportStart = false) {
  await nextTick()
  const box = chatBox.value
  const last = box?.querySelector('.exchange:last-child')
  const top = reportStart && last ? last.getBoundingClientRect().top - box.getBoundingClientRect().top + box.scrollTop : box?.scrollHeight || 0
  box?.scrollTo({ top, behavior: 'smooth' })
}

async function upload(file) {
  if (!file || busy.value) return
  if (file.size > 10 * 1024 * 1024) { error.value = 'Select an image no larger than 10 MB.'; return }
  uploading.value = true; error.value = ''
  try {
    await connect()
    if (!connected.value) throw new Error('Start the backend and try again.')
    const form = new FormData(); form.append('image', file)
    const { data } = await api.post('images/', form)
    image.value = data
  } catch (e) { error.value = e.response || e.code ? errorText(e) : e.message }
  finally { uploading.value = false; if (fileInput.value) fileInput.value.value = '' }
}

function queryCity() {
  if (!city.value || !queryTime.value || busy.value || uploading.value) return
  const time = queryTime.value
  followFrame.value = true
  player.value?.selectTime(time)
  sendQuestion(`Rainfall in ${city.value.name}`, time, true)
}

async function sendQuestion(text = question.value, time = null, forceArchive = false) {
  if (!text.trim() || busy.value || uploading.value) return
  const imageId = forceArchive ? null : image.value?.id || null
  const archiveTime = imageId ? null : time || activeFrame.value?.time || null
  player.value?.pause()
  messages.value.push({ question: text.trim(), answer: '', source: '', analysis: null, failed: false,
    context: imageId ? `Uploaded image: ${image.value.name}` : archiveTime ? `Archived radar: ${stamp(archiveTime)}` : '' })
  const index = messages.value.length - 1
  if (!forceArchive) question.value = ''
  busy.value = true; error.value = ''; phase.value = 'Submitting query...'; scrollChat()
  try {
    await connect()
    if (!connected.value) throw new Error('Start the backend and try again.')
    const { data: submitted } = await api.post('questions/', { question: text.trim(), image_id: imageId, archive_time: archiveTime })
    const deadline = Date.now() + 240000
    while (!controller.signal.aborted) {
      const { data: job } = await api.get(`jobs/${submitted.id}/`, { signal: controller.signal })
      if (job.state === 'failed') throw new Error(job.error || 'Recognition failed. Try again.')
      if (job.state === 'completed') {
        const response = job.result
        Object.assign(messages.value[index], { answer: response.answer, summary: response.summary, advice: response.advice,
          scope: response.scope_note, time: response.recognition?.temporal_selection?.matched_time,
          recognition: response.recognition, report: response.report, exportUrl: `/api/jobs/${submitted.id}/report.docx`, source: sourceLabels[response.answer_source] || 'System response',
          analysis: response.question_analysis, warnings: response.warnings || response.question_analysis?.warnings || [] })
        break
      }
      phase.value = job.state === 'queued' ? 'Waiting in the queue...' : 'Analyzing radar echoes and generating the report...'
      if (Date.now() > deadline) throw new Error('Processing is taking longer than expected. Try again later.')
      await new Promise(resolve => setTimeout(resolve, 1200))
    }
  } catch (e) {
    if (!controller.signal.aborted) Object.assign(messages.value[index], { failed: true,
      answer: e.response || e.code ? errorText(e) : e.message, source: 'Query incomplete' })
  } finally { busy.value = false; phase.value = ''; scrollChat(true) }
}

onMounted(async () => {
  void connect()
  try { const { data } = await api.get('weather/cities/', { signal: controller.signal }); cities.value = data.cities }
  catch { error.value = 'The location list is unavailable. Refresh the page or enter a city name below.' }
})
onUnmounted(() => controller.abort())
</script>

<template>
  <div class="workspace">
    <aside class="sidebar">
      <div class="side-brand"><span class="brand-icon">◉</span><div>Radar Weather<span>Forecasts and rainfall reports</span></div></div>
      <nav aria-label="Main navigation"><button v-for="item in [{id:'weather',icon:'☀',label:'City weather'},{id:'radar',icon:'◎',label:'Radar playback'},{id:'assistant',icon:'✧',label:'Rainfall assistant'}]" :key="item.id" :class="{active:activeNav===item.id}" @click="navigate(item.id)"><span>{{ item.icon }}</span>{{ item.label }}</button></nav>
    </aside>
    <div class="main-shell">
      <header class="topbar"><div class="breadcrumb">Radar Weather <span>/</span><strong>Weather and rainfall</strong></div><button class="connection" @click="connect"><span :class="['dot', {online:connected}]"></span>{{ connected ? 'Connected' : 'Disconnected. Select to retry.' }}</button></header>
      <main class="dashboard">
        <WeatherOverview />
        <section class="radar-section-heading"><div><p class="eyebrow">RADAR & RAINFALL</p><h2>Radar archive playback</h2><p>Choose an observation date or query the rainfall assistant.</p></div><span>Local archive</span></section>
        <div v-if="error" class="error-banner" role="alert">{{ error }}</div>
        <div class="radar-workspace">
          <RadarPlayer ref="player" @frame-change="updateFrame" @catalog-change="updateCatalog" />
          <section id="assistant" class="panel chat-panel integrated-chat">
            <div class="panel-heading"><div><p class="step">YOUR RAINFALL ASSISTANT</p><h2>City rainfall assistant</h2></div><button class="text-button" :disabled="busy || !messages.length" @click="messages = []">Clear conversation</button></div>
            <form class="assistant-query" @submit.prevent="queryCity">
              <label>Query location<select v-model="selectedCity" aria-label="Query location" :disabled="busy || !cities.length"><option v-if="!cities.length" value="340100">Loading locations...</option><option v-for="row in cities" :key="row.code" :value="row.code">{{ row.name }} · {{ row.province }}</option></select></label>
              <label>Query time<select v-model="queryTime" aria-label="Query time" :disabled="busy || !frames.length" @change="followFrame = false"><option v-if="!frames.length" value="">No archived times</option><option v-for="row in frames" :key="row.time" :value="row.time">{{ stamp(row.time) }}</option></select></label>
              <button type="submit" class="button primary" :disabled="busy || uploading || !city || !queryTime">Query</button>
            </form>
            <p class="query-context">Select a time here or use the current time in the radar player. Queries use the radar archive.</p>
            <div ref="chatBox" class="conversation" aria-live="polite">
              <div v-if="!messages.length" class="welcome"><span class="chat-symbol" aria-hidden="true">✦</span><h3>Choose a location and observation time</h3><p>Use the controls above<br/>or enter a question below.</p><div class="examples"><button v-for="example in examples" :key="example" @click="question = example">{{ example }} <span>↗</span></button></div><p class="small-note">You can query archived observations or upload a radar image.</p></div>
              <article v-for="(message, i) in messages" :key="i" class="exchange">
                <p v-if="message.context" class="question-context">{{ message.context }}</p>
                <div class="user-message">{{ message.question }}</div>
                <div v-if="message.answer" :class="['answer-message', {failed:message.failed}]"><p class="answer-source">{{ message.source }}<span v-if="message.analysis?.city"> · {{ message.analysis.city }}</span></p><p v-if="message.time" class="chat-time">Matched radar time: {{ stamp(message.time) }}</p><RegionalRainfallReport v-if="message.report" :report="message.report" :export-url="message.exportUrl" /><template v-else><p class="answer-text">{{ message.summary || message.answer }}</p><div v-if="message.recognition" class="inline-rain-result"><span class="inline-rain-category">{{ message.recognition.rainfall_class_label || message.recognition.rainfall_class || 'Unclassified' }}</span><span>Valid echoes {{ percent(message.recognition.statistics?.echo_ratio) }}</span></div><div v-if="message.advice" class="chat-advice"><span>Travel advice</span><p>{{ message.advice }}</p></div><details v-if="message.recognition" class="city-result-details"><summary>View the classified city area</summary><img :src="message.recognition.assets.city_only" :alt="`${message.recognition.city} classified area`" loading="lazy" /><p>Classified city coverage {{ percent(message.recognition.classified_city_fraction) }}<span v-if="message.recognition.confidence != null"> / Model score {{ percent(message.recognition.confidence) }}</span></p></details><p v-if="message.scope" class="chat-scope">{{ message.scope }}</p></template><p v-if="message.warnings?.length" class="fallback-note">Local rules were used for part of this response.</p></div>
                <div v-else class="pending"><span class="loading-dot"></span>{{ phase }}</div>
              </article>
            </div>
            <form class="composer" @submit.prevent="sendQuestion()">
              <input ref="fileInput" class="hidden-input" type="file" accept="image/png,image/jpeg" aria-label="Upload a radar image" :disabled="busy || uploading" @change="upload($event.target.files[0])" />
              <div v-if="image" class="attachment"><img :src="image.url" alt="Attached radar image"/><div><strong>Radar image attached</strong><span>{{ image.name }}</span></div><button type="button" :disabled="busy" aria-label="Remove attachment" @click="image = null">×</button></div>
              <label class="sr-only" for="question">Enter a city or rainfall question</label><div class="input-shell"><textarea id="question" v-model="question" maxlength="2000" rows="3" :disabled="busy" placeholder="Enter a city name or administrative code and a question..." @keydown.ctrl.enter.prevent="sendQuestion()"></textarea><div class="composer-footer"><button type="button" class="attach-button" :disabled="uploading || busy" @click="fileInput.click()" aria-label="Upload radar image">＋ <span>{{ uploading ? 'Uploading...' : 'Upload image' }}</span></button><button class="button primary" type="submit" :disabled="busy || uploading || !question.trim()">{{ busy ? 'Processing...' : 'Send' }}</button></div></div><p class="input-context">{{ image ? 'Questions use the attachment unless a historical date is specified.' : activeFrame ? `The query uses the selected radar frame at ${stamp(activeFrame.time)}.` : 'Select an archive time or upload a radar image.' }}</p>
            </form>
          </section>
        </div>
        <footer class="page-footer">Forecasts by Open-Meteo. Radar interpretation applies to the selected observation. Times are in Beijing time.</footer>
      </main>
    </div>
  </div>
</template>

<style scoped>
.radar-section-heading{border-top:1px solid #dde9f2;padding-top:28px;display:flex;align-items:center;justify-content:space-between;gap:15px;margin-bottom:24px}.radar-section-heading .eyebrow{font-size:9px;color:#72a8bf;letter-spacing:2px}.radar-section-heading h2{font-size:23px;font-weight:600;color:#365b74;margin:9px 0 10px}.radar-section-heading p:last-child{font-size:12px;color:#8ba1b3;line-height:1.8;margin:0}.radar-section-heading>span{font-size:10px;padding:9px 12px;color:#70a0ba;border:1px solid #dbeaf3;border-radius:5px;white-space:nowrap}.radar-workspace{display:grid;grid-template-columns:minmax(0,1.55fr) minmax(340px,1fr);gap:22px;align-items:start}.integrated-chat{min-width:0;padding:24px;position:sticky;top:18px}.integrated-chat .panel-heading{margin-bottom:16px}.assistant-query{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.2fr) auto;gap:9px;align-items:end;background:#f5f9fc;padding:13px;border-radius:8px}.assistant-query label{font-size:10px;color:#819aae;display:grid;gap:8px;min-width:0}.assistant-query select{border:1px solid #dce8f1;border-radius:5px;padding:9px 5px;color:#52768f;font-size:11px;background:#fff;min-width:0;width:100%}.assistant-query .button{padding:10px 13px}.query-context{font-size:9px;color:#9badbc;line-height:1.8;margin:10px 0 18px}.conversation{min-height:330px;max-height:570px}.welcome{padding:20px 3px}.welcome h3{font-size:17px;color:#4c7892}.welcome>p{font-size:12px}.question-context{font-size:9px;color:#98aebb;text-align:right;margin:0 4px 7px;overflow-wrap:anywhere}.inline-rain-result{display:flex;align-items:center;gap:12px;margin:14px 0;flex-wrap:wrap;font-size:10px;color:#89a1b3}.inline-rain-category{background:#edf7fb;color:#3188b0;border-radius:6px;font-size:13px;padding:8px 11px}.city-result-details{font-size:10px;color:#809eb2;margin-top:14px}.city-result-details summary{cursor:pointer;color:#5993b4;padding:7px 0}.city-result-details img{display:block;max-width:100%;height:100px;image-rendering:pixelated;object-fit:contain;margin-top:10px;background:#eef4f8;border-radius:5px;padding:8px}.city-result-details p{line-height:1.9}.composer{margin-top:18px;padding-top:17px}.input-shell{border:1px solid #dce8f2;border-radius:10px;background:#f9fcfe;padding:5px 10px 10px}.input-shell:focus-within{outline:2px solid #a8cfe5}textarea{border:0;background:none;outline:none!important;min-height:76px;max-height:180px;padding:9px 3px;font-size:12px}.composer-footer{margin-top:2px}.attach-button{border:0;background:transparent;color:#7097af;font-size:20px;display:flex;align-items:center;gap:5px;padding:0 3px}.attach-button span{font-size:10px}.composer .primary{padding:9px 17px;font-size:11px}.input-context{font-size:9px;color:#a0b1be;line-height:1.8;margin:9px 2px 0}.attachment{display:flex;align-items:center;gap:9px;padding:9px;background:#f0f7fc;border:1px solid #e0edf6;border-radius:7px;margin-bottom:10px;min-width:0}.attachment img{height:35px;width:40px;object-fit:cover;border-radius:3px}.attachment>div{min-width:0;flex:1}.attachment strong{display:block;font-size:10px;font-weight:500;color:#638da8}.attachment span{display:block;overflow:hidden;white-space:nowrap;text-overflow:ellipsis;font-size:9px;max-width:220px;color:#9bb0bf;margin-top:3px}.attachment>button{border:0;background:none;font-size:19px;color:#8ca9b9}.error-banner{font-size:12px}.answer-text{font-size:13px;line-height:1.95}.user-message{font-size:12px}.input-shell .composer-footer{display:flex}.integrated-chat .examples button{font-size:11px}@media(min-width:1600px){.conversation{max-height:650px;min-height:410px}}@media(max-width:1180px){.radar-workspace{grid-template-columns:minmax(0,1.3fr) minmax(330px,1fr);gap:17px}.integrated-chat{padding:19px}.assistant-query{padding:11px;gap:6px}.assistant-query select{font-size:10px}.conversation{min-height:290px;max-height:490px}}@media(max-width:950px){.radar-workspace{grid-template-columns:minmax(0,1fr)}.integrated-chat{position:static}.conversation{min-height:300px;max-height:500px}}@media(max-width:650px){.radar-section-heading>span{display:none}.radar-section-heading h2{font-size:21px}.radar-section-heading p:last-child{font-size:11px}.integrated-chat{padding:17px}.assistant-query{grid-template-columns:minmax(0,1fr) minmax(0,1.25fr);gap:10px}.assistant-query .button{grid-column:1/-1}.assistant-query select{font-size:11px}.query-context{font-size:9px}.conversation{max-height:480px}.welcome{padding:15px 2px}}
</style>
