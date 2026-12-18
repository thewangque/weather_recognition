import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
const source = readFileSync('system/frontend/src/views/HomeView.vue', 'utf8').split('<script setup>')[1].split('</script>')[0].replace(/^import .*$/gm, '')
function setup(api) {
  return new Function('api','ref','computed','onMounted','onUnmounted','nextTick', source + '\nreturn {generateRegions,image,records,result,autoFinished,autoFailed,autoGenerating};')(api, value=>({value}), fn=>({get value(){return fn()}}), ()=>{}, ()=>{}, async()=>{})
}
const row = name => ({city:name,adcode:name,statistics:{echo_ratio:.2}})
let active=0, peak=0, calls=0
const app=setup({post:async(_,body)=>{active++;peak=Math.max(peak,active);calls++;return {data:{id:body.question}}},get:async path=>{active--;if(path.includes('\u5357\u4eac'))return {data:{state:'failed',error:'\u6d4b\u8bd5\u8bc6\u522b\u5931\u8d25'}};return {data:{state:'completed',result:{recognition:row(path)}}}}})
app.image.value={id:'first'}
app.result.value=row('\u624b\u52a8\u9009\u62e9')
await app.generateRegions()
assert.equal(calls,6);assert.equal(peak,1);assert.equal(app.records.value.length,5);assert.equal(app.autoFailed.value.length,1);assert.equal(app.autoFinished.value,6);assert.equal(app.autoGenerating.value,false);assert.equal(app.result.value.city,'\u624b\u52a8\u9009\u62e9')
await app.generateRegions()
assert.equal(app.records.value.length,5)
let release
const stale=setup({post:async()=>({data:{id:'old'}}),get:()=>new Promise(resolve=>{release=resolve})})
stale.image.value={id:'old'}
const run=stale.generateRegions()
await Promise.resolve()
stale.image.value={id:'new'}
release({data:{state:'completed',result:{recognition:row('\u65e7\u56fe\u57ce\u5e02')}}})
await run
assert.equal(stale.records.value.length,0)
console.log('PASS: sequential generation, partial failure, progress, selection preservation, deduplication, stale image isolation')
