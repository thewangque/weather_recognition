<script setup>
import { ref } from 'vue'
const props = defineProps({ report: { type: Object, required: true }, exportUrl: { type: String, default: '' } })
const exporting = ref(false)
const exportError = ref('')
async function downloadReport() {
  exporting.value = true; exportError.value = ''
  try {
    const response = await fetch(props.exportUrl, { credentials: 'same-origin' })
    if (!response.ok) { const data = await response.json().catch(() => ({})); throw new Error(data.error || 'Export failed. Try again shortly.') }
    const blob = await response.blob()
    const url = URL.createObjectURL(blob)
    const anchor = document.createElement('a')
    anchor.href = url
    anchor.download = `${props.report.region}_rainfall_report_${(props.report.observation_time || 'unknown_time').replaceAll(':', '')}.docx`
    document.body.appendChild(anchor); anchor.click(); anchor.remove()
    setTimeout(() => URL.revokeObjectURL(url), 1000)
  } catch (e) { exportError.value = e.message || 'Export failed. Check the network connection.' }
  finally { exporting.value = false }
}
const stamp = value => value?.replace('T', ' ') || 'No observation time supplied'
const pair = value => Array.isArray(value) ? value.join('—') : 'Unavailable'
</script>

<template>
  <article class="regional-report" aria-label="Regional rainfall report">
    <div v-if="exportUrl" class="report-export"><button type="button" :disabled="exporting" @click="downloadReport">{{ exporting ? 'Exporting...' : 'Download Word report' }}</button><span v-if="exportError" role="alert">{{ exportError }}</span></div>
    <header><span class="report-kicker">REGIONAL RAINFALL REPORT</span><h3>{{ report.title }}</h3><span class="report-status">{{ report.rainfall_class_label || report.rainfall_class || report.status_label }}</span></header>
    <dl class="report-meta"><div><dt>Region</dt><dd>{{ report.region }}</dd></div><div><dt>Observation time (Beijing time)</dt><dd>{{ report.observation_time_label }}</dd></div><div v-if="report.requested_time && report.requested_time !== report.observation_time"><dt>Requested time</dt><dd>{{ stamp(report.requested_time) }}</dd></div><div><dt>Recognition status</dt><dd>{{ report.status_label }}</dd></div></dl>
    <section class="report-section"><h4>01 <span>Rainfall interpretation</span></h4><p>{{ report.sections[0].text }}</p><div v-if="report.metrics.length" class="report-metrics"><div v-for="metric in report.metrics.slice(0, 4)" :key="metric.key"><span>{{ metric.label }}</span><strong>{{ metric.value }}<small>{{ metric.unit }}</small></strong></div></div><p class="report-evidence">{{ report.evidence }}</p></section>
    <section class="report-section report-advice"><h4>02 <span>Practical advice</span></h4><p>{{ report.sections[1].text }}</p></section>
    <section class="report-section report-scope"><h4>03 <span>Scope</span></h4><p>{{ report.sections[2].text }}</p></section>
    <details class="report-observation"><summary>Observation and tile details</summary><dl><div><dt>Image dimensions</dt><dd>{{ report.observation.spatial.image_size?.join(' × ') || 'Size unavailable' }} px</dd></div><div><dt>City bounding box</dt><dd>{{ report.observation.spatial.city_bbox?.join(', ') || 'Unavailable' }}</dd></div><div><dt>Grid row / column range</dt><dd>{{ pair(report.observation.spatial.tile_row_range) }} / {{ pair(report.observation.spatial.tile_col_range) }}</dd></div><div v-if="report.observation.spatial.tile_size"><dt>Window / stride</dt><dd>{{ report.observation.spatial.tile_size }} / {{ report.observation.spatial.stride }} px</dd></div><div v-for="time in report.observation.frame_times" :key="time"><dt>Input frame</dt><dd>{{ stamp(time) }}</dd></div></dl></details>
    <footer>{{ report.generation.fallback ? 'Template report based on the recognition record' : 'Validated AI explanation with system-generated evidence and scope' }}</footer>
  </article>
</template>

<style scoped>
.report-export{padding:10px 16px;background:#f5fafd;border-bottom:1px solid #e4edf4;text-align:right}.report-export button{border:1px solid #cce1ed;border-radius:6px;background:white;color:#4282a6;padding:7px 11px;font-size:11px}.report-export span{display:block;color:#ad6253;font-size:10px;margin-top:7px}
.regional-report{border:1px solid #dbeaf3;border-radius:11px;background:#fcfeff;margin-top:12px;overflow:hidden;color:#47687f}.regional-report>header{background:linear-gradient(110deg,#edf7fc,#f7fbfe);padding:18px 17px;border-bottom:1px solid #e2edf5}.report-kicker{font-size:8px;letter-spacing:1.7px;color:#8caabb}.regional-report h3{font-size:17px;font-weight:600;color:#37627e;margin:10px 0 12px}.report-status{display:inline-block;font-size:11px;background:#fff;color:#4292b9;padding:5px 9px;border:1px solid #dcecf5;border-radius:5px}.report-meta{padding:10px 17px;margin:0;border-bottom:1px solid #e8f0f6}.report-meta>div{padding:6px 0}.report-meta dt,.report-observation dt{font-size:9px;color:#91a7b7;margin-bottom:4px}.report-meta dd,.report-observation dd{margin:0;font-size:11px;line-height:1.8;color:#5a7b93;overflow-wrap:anywhere}.report-section{margin:0;padding:16px 17px;border-bottom:1px solid #edf2f7}.report-section h4{font-size:9px;color:#8db2c8;font-weight:400;margin:0 0 12px;display:flex;gap:9px;align-items:center}.report-section h4 span{font-size:12px;color:#4f809c;font-weight:600}.report-section>p{font-size:12px;line-height:1.95;white-space:pre-line;margin:0}.report-metrics{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;margin:15px 0;background:#f0f7fb;border-radius:7px;padding:12px}.report-metrics span{font-size:9px;color:#8aa4b6;display:block;margin-bottom:7px}.report-metrics strong{font-size:18px;font-weight:500;color:#3d87ac}.report-metrics small{font-size:9px;font-weight:400;margin-left:3px;color:#81a3b6}.report-section .report-evidence{font-size:10px;color:#8aa0b1;line-height:1.9;margin-top:12px}.report-advice{background:#f6fafc}.report-scope>p{font-size:10px;color:#8a9fb0;line-height:1.95}.report-observation{padding:12px 17px;font-size:10px;color:#7d9bb0}.report-observation summary{cursor:pointer;color:#6f9bb5}.report-observation dl{padding-top:8px;margin:0;display:grid;gap:9px}.regional-report>footer{padding:10px 17px;background:#f7fafc;font-size:8px;line-height:1.8;color:#9aafbd;border-top:1px solid #edf2f7}@media(max-width:650px){.regional-report h3{font-size:16px}.report-section{padding:14px}.report-meta{padding-inline:14px}.regional-report>header{padding:16px 14px}.report-section>p{font-size:12px}.report-metrics{gap:8px}.report-metrics span{font-size:8px}}
</style>
