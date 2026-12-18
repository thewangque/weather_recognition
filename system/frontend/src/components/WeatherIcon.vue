<script setup>
import { computed } from 'vue'
const props = defineProps({ code: { default: null }, night: Boolean })
const rainy = computed(() => [51,53,55,56,57,61,63,65,66,67,80,81,82,95,96,99].includes(props.code))
const snowy = computed(() => [71,73,75,77,85,86].includes(props.code))
</script>
<template>
  <svg viewBox="0 0 80 70" fill="none" class="weather-icon" aria-hidden="true">
    <g v-if="code === 0 || code === 1 || code === 2">
      <path v-if="night" d="M48 10a20 20 0 1 0 19 29A24 24 0 0 1 48 10Z" fill="#ffe7a1"/>
      <g v-else stroke="#f9bc43" stroke-width="3" stroke-linecap="round"><circle cx="34" cy="28" r="13" fill="#ffcf61"/><path d="M34 5v5m0 36v5M11 28h5m36 0h5M18 12l4 4m24 24 4 4M18 44l4-4m24-24 4-4"/></g>
    </g>
    <path v-if="code !== 0" d="M19 48a11 11 0 0 1-1-22 17 17 0 0 1 32-4 13 13 0 1 1 10 26Z" fill="#d9e9f7" stroke="#a5c9e6" stroke-width="1.5"/>
    <g v-if="rainy" stroke="#56a5e5" stroke-width="3" stroke-linecap="round"><path d="m26 55-3 6m18-6-3 6m18-6-3 6"/></g>
    <g v-if="snowy" fill="#87b8df"><circle cx="26" cy="58" r="2.5"/><circle cx="41" cy="62" r="2.5"/><circle cx="56" cy="58" r="2.5"/></g>
    <path v-if="[95,96,99].includes(code)" d="m43 40-9 15h8l-4 12 17-20h-9l5-7" fill="#ffca57"/>
    <path v-if="[45,48].includes(code)" d="M16 54h49M21 61h39" stroke="#a9c4d9" stroke-width="3" stroke-linecap="round"/>
  </svg>
</template>
