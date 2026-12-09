import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { measuredReports, speedup, type Benchmark } from './domain'
test('committed report contains independent measured paths and no invented registers', () => {
 const data: Benchmark = JSON.parse(readFileSync('public/benchmark.json','utf8'))
 const reports = measuredReports(data)
 assert.ok(reports.some(r => r.backend === 'cpu'))
 for(const r of reports) for(const row of r.results!){
  assert.equal(row.valid,true); assert.equal(row.unfused.passes,3);assert.equal(row.fused.passes,1)
  assert.equal(row.unfused.samplesMs.length,r.repeats);assert.ok(speedup(row)>0)
  assert.equal(row.unfused.bufferBytes-row.fused.bufferBytes,row.m*row.n*8)
 }
 assert.ok(!JSON.stringify(data).includes('registers'))
})
