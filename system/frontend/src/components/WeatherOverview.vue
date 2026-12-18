<script setup>
import { computed, onMounted, onUnmounted, ref } from 'vue'
import { api } from '../api/client'
import WeatherIcon from './WeatherIcon.vue'
const forecast = ref(null)
const cityInput = ref('\u53a6\u95e8\u5e02')
const cityOptions = ref([])
const loading = ref(false)
const error = ref('')
const tab = ref('daily')
const controller = new AbortController()
let requestNumber = 0
const popular = [
  { code: '350200', label: 'Xiamen' }, { code: '110000', label: 'Beijing' },
  { code: '310000', label: 'Shanghai' }, { code: '330100', label: 'Hangzhou' },
  { code: '340100', label: 'Hefei' }, { code: '420100', label: 'Wuhan' },
]
const descriptions = {0:'Clear',1:'Mostly clear',2:'Partly cloudy',3:'Overcast',45:'Fog',48:'Rime fog',51:'Light drizzle',53:'Drizzle',55:'Heavy drizzle',56:'Freezing drizzle',57:'Heavy freezing drizzle',61:'Light rain',63:'Moderate rain',65:'Heavy rain',66:'Freezing rain',67:'Heavy freezing rain',71:'Light snow',73:'Moderate snow',75:'Heavy snow',77:'Snow grains',80:'Light showers',81:'Showers',82:'Heavy showers',85:'Light snow showers',86:'Heavy snow showers',95:'Thunderstorm',96:'Thunderstorm with hail',99:'Severe thunderstorm with hail'}
const condition = code => descriptions[code] || 'Weather description unavailable'
const value = (number, suffix='') => number == null ? '—' : `${Math.round(number)}${suffix}`
const weekDay = date => new Intl.DateTimeFormat('en',{weekday:'short',timeZone:'Asia/Shanghai'}).format(new Date(`${date}T12:00:00+08:00`))
const stamp = date => date?.replace('T',' ').slice(0,16) || '—'
const firstDay = computed(() => forecast.value?.daily?.[0])
const hourly = computed(() => forecast.value?.hourly || [])
const chartPoints = computed(() => {
  const rows = hourly.value
  const temperatures = rows.map(row=>row.temperature).filter(v=>v!=null)
  if (!temperatures.length) return ''
  const min=Math.min(...temperatures)-2, max=Math.max(...temperatures)+2
  return rows.flatMap((row,i)=>row.temperature==null ? [] : [`${20+i*680/Math.max(rows.length-1,1)},${110-(row.temperature-min)*85/(max-min)}`]).join(' ')
})
const tips = computed(() => {
  const day=firstDay.value
  const chance=day?.precipitation_probability_max
  const uv=day?.uv_index_max
  const high=day?.temperature_2m_max
  return [
    {icon:'☂',title:'Travel preparation',text:chance==null?'Rain probability is unavailable. Check the local forecast.':chance>=50?'Rain is possible. Take rain gear and use care on slippery surfaces.':'The rain probability is relatively low. Check the hourly forecast before leaving.'},
    {icon:'☀',title:'Sun protection',text:uv==null?'UV data is unavailable.':uv>=6?'UV is high. Use sun protection and shade.':uv>=3?'Consider a hat or sunscreen for outdoor activity.':'UV is relatively low. Use protection for extended outdoor activity.'},
    {icon:'♧',title:'Clothing',text:high==null?'Temperature data is unavailable.':high>=28?'Light clothing may be suitable in the daytime.':high>=20?'A light jacket may suit mild daytime temperatures.':'Dress warmly for cooler conditions.'},
  ]
})
async function loadWeather(city=cityInput.value) {
  const requested=String(city).trim()
  if(!requested) return
  const run=++requestNumber
  loading.value=true; error.value=''; forecast.value=null
  cityInput.value=requested
  try {
    const {data}=await api.get('weather/forecast/',{params:{city:requested},signal:controller.signal,timeout:20000})
    if(run!==requestNumber) return
    forecast.value=data; cityInput.value=data.city.name
    try { localStorage.setItem('rainfall-weather-city',data.city.name) } catch {}
  } catch(e) {
    if(run===requestNumber && !controller.signal.aborted) error.value=e.response?.data?.error || 'Weather data is temporarily unavailable. Check the network and retry.'
  } finally {if(run===requestNumber) loading.value=false}
}
onMounted(async()=>{
  try {cityInput.value=localStorage.getItem('rainfall-weather-city') || '\u53a6\u95e8\u5e02'} catch {}
  void loadWeather()
  try {const {data}=await api.get('weather/cities/',{signal:controller.signal});cityOptions.value=data.cities} catch {}
})
onUnmounted(()=>{requestNumber++;controller.abort()})
</script>
<template>
  <section id="weather" class="weather-section">
    <div class="weather-toolbar"><div><p class="weather-kicker">YOUR DAILY WEATHER</p><h1>Local weather forecast</h1><p>Check current conditions and the hourly or seven-day forecast.</p></div><form class="weather-search" @submit.prevent="loadWeather()"><label class="sr-only" for="weather-city">Select forecast city</label><input id="weather-city" v-model="cityInput" list="weather-cities" placeholder="Enter a city name or code" maxlength="60"/><datalist id="weather-cities"><option v-for="city in cityOptions" :key="city.code" :value="city.name">{{ city.province }}</option></datalist><button type="submit" class="button primary">Get forecast</button></form></div>
    <div class="popular-cities"><span>Popular cities</span><button v-for="city in popular" :key="city.code" :class="{selected:forecast?.city.code===city.code}" @click="loadWeather(city.code)">{{ city.label }}</button></div>
    <div v-if="loading" class="weather-placeholder" role="status"><span class="loading-dot"></span> Loading weather for {{ cityInput }}...</div>
    <div v-else-if="error" class="weather-placeholder weather-error" role="alert">{{ error }}<button class="button secondary" @click="loadWeather()">Retry</button></div>
    <template v-else-if="forecast">
      <div class="weather-grid">
        <article class="current-weather">
          <div class="weather-location"><div><span class="location-symbol">⌖</span><h2>{{ forecast.city.name }}</h2><small>{{ forecast.city.province === forecast.city.name ? 'Local weather' : forecast.city.province }}</small></div><span class="model-tag">Current model estimate</span></div>
          <p class="weather-observation">{{ stamp(forecast.current.time) }} · Beijing time</p>
          <div class="current-sky"><div><strong>{{ value(forecast.current.temperature_2m) }}<sup>°C</sup></strong><p>{{ condition(forecast.current.weather_code) }}<span>{{ value(firstDay?.temperature_2m_min,'°') }} / {{ value(firstDay?.temperature_2m_max,'°') }}</span></p></div><WeatherIcon :code="forecast.current.weather_code" :night="forecast.current.is_day===0"/></div>
          <div class="weather-readings"><div><span>Feels like</span><strong>{{ value(forecast.current.apparent_temperature,'°C') }}</strong></div><div><span>Humidity</span><strong>{{ value(forecast.current.relative_humidity_2m,'%') }}</strong></div><div><span>Wind speed</span><strong>{{ value(forecast.current.wind_speed_10m,' km/h') }}</strong></div></div>
          <div class="sun-times"><span>☀ Sunrise {{ firstDay?.sunrise?.slice(11,16) || '—' }}</span><span>☽ Sunset {{ firstDay?.sunset?.slice(11,16) || '—' }}</span></div>
        </article>
        <article class="panel forecast-panel"><div class="forecast-heading"><h2>Forecast</h2><div class="forecast-tabs" role="group" aria-label="Forecast interval"><button :class="{active:tab==='daily'}" @click="tab='daily'">Seven days</button><button :class="{active:tab==='hourly'}" @click="tab='hourly'">Next 24 hours</button></div></div>
          <div v-if="tab==='daily'" class="daily-forecast"><div v-for="(day,index) in forecast.daily" :key="day.date" class="forecast-day"><strong>{{ index===0?'Today':index===1?'Tomorrow':weekDay(day.date) }}</strong><span class="forecast-date">{{ day.date.slice(5).replace('-','/') }}</span><WeatherIcon :code="day.weather_code"/><span class="day-condition">{{ condition(day.weather_code) }}</span><p><b>{{ value(day.temperature_2m_max,'°') }}</b><span>{{ value(day.temperature_2m_min,'°') }}</span></p><small title="Maximum daily chance of precipitation">☂ {{ value(day.precipitation_probability_max,'%') }}</small></div></div>
          <div v-else class="hourly-forecast"><svg v-if="chartPoints" viewBox="0 0 720 140" role="img" aria-label="Temperature outlook for the next 24 hours"><path d="M20 115H700M20 70H700M20 25H700" stroke="#e8eff5" stroke-dasharray="4 6"/><polyline :points="chartPoints" fill="none" stroke="#e9ac43" stroke-width="3" stroke-linejoin="round"/></svg><div class="hourly-scroll"><div v-for="hour in hourly" :key="hour.time"><span>{{ hour.time.slice(5,10) }}</span><strong>{{ hour.time.slice(11,16) }}</strong><WeatherIcon :code="hour.weather_code"/><b>{{ value(hour.temperature,'°') }}</b><small>☂ {{ value(hour.rain_probability,'%') }}</small></div></div></div>
          <div class="forecast-source">Data from <a :href="forecast.source.url" target="_blank" rel="noopener noreferrer">{{ forecast.source.name }}</a> · {{ stamp(new Date(forecast.fetched_at).toLocaleString('sv-SE',{timeZone:'Asia/Shanghai'})) }} / fetched in Beijing time / 10-minute cache</div>
        </article>
      </div>
      <div class="life-tips"><article v-for="tip in tips" :key="tip.title"><span class="tip-icon">{{ tip.icon }}</span><div><h3>{{ tip.title }}</h3><p>{{ tip.text }}</p></div></article></div>
    </template>
  </section>
</template>
