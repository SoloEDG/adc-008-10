#!/usr/bin/env node
/**
 * 会话状态层验收负载（无外部依赖，tsx 直接运行）：
 *   npx tsx scripts/session-acceptance.ts [--sessions 16] [--steps 24] [--duplicates 3]
 *
 * 覆盖题面全部验收点并测量三类界限：
 *   A. 交错隔离：A 会话首步被闸门挂起，B 会话先跑完链；放行 A 后，
 *      断言 A 下一步输入依据严格来自 A 自己的已确认输出，且不等于 B 的任何输入；
 *   B. 交错 + 重复 + 重试负载：S 个会话并发跑 C 步链，每步并发 1+D 个相同请求
 *      （合并在途），失败轮次以同 key 重试，确认后再发顺序重复（回放路径）；
 *      每会话每步与独立双精度参考链逐向量比对；
 *   C. 每会话状态占用：负载后与 400 步长跑后 stateBytes 均不超过界限，且记录数有界；
 *   D. 逐请求 p95：成功调用样本 p95、管理器全量样本 p95、零延迟后端开销 p95。
 *
 * 任何界限被突破都以非零退出码结束；完整 JSON 报告写入 reports/session-acceptance.json。
 */
import { mkdirSync, writeFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import {
  SessionManager,
  MockVectorBackend,
  BackendFault,
  modelForward,
  seedModel,
  projectRepeat32To64,
  summarizeSamples,
  mulberry32,
  LatencyRecorder,
  type SubmitResult,
  type VectorBackend,
  type BackendAttempt,
} from '../src/session'

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..')

interface Config {
  sessions: number
  steps: number
  duplicates: number
  replayPerStep: number
  faultRate: number
  maxRetryRounds: number
  latencyMinMs: number
  latencyMaxMs: number
  p95BoundMs: number
  overheadP95BoundMs: number
  stateBytesBound: number
  longSteps: number
  seed: number
  jsonOnly: boolean
}

function parseArgs(argv: string[]): Config {
  const get = (flag: string, env: string, def: number): number => {
    const i = argv.indexOf(flag)
    const raw = i >= 0 ? argv[i + 1] : process.env[env]
    const n = raw === undefined ? def : Number(raw)
    return Number.isFinite(n) ? n : def
  }
  return {
    sessions: get('--sessions', 'ACC_SESSIONS', 16),
    steps: get('--steps', 'ACC_STEPS', 24),
    duplicates: get('--duplicates', 'ACC_DUPLICATES', 3),
    replayPerStep: get('--replay', 'ACC_REPLAY', 2),
    faultRate: get('--fault-rate', 'ACC_FAULT_RATE', 0.12),
    maxRetryRounds: get('--max-rounds', 'ACC_MAX_ROUNDS', 8),
    latencyMinMs: get('--latency-min', 'ACC_LATENCY_MIN_MS', 1),
    latencyMaxMs: get('--latency-max', 'ACC_LATENCY_MAX_MS', 4),
    p95BoundMs: get('--p95-bound', 'ACC_P95_BOUND_MS', 25),
    overheadP95BoundMs: get('--overhead-p95-bound', 'ACC_OVERHEAD_P95_BOUND_MS', 5),
    stateBytesBound: get('--state-bytes-bound', 'ACC_STATE_BYTES_BOUND', 16_384),
    longSteps: get('--long-steps', 'ACC_LONG_STEPS', 400),
    seed: get('--seed', 'ACC_SEED', 20261209),
    jsonOnly: argv.includes('--json'),
  }
}

const sleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms))

/** 字符串 FNV-1a，用于给每个后端尝试派生确定性 RNG（负载可复现）。 */
function hashStr(s: string): number {
  let h = 0x811c9dc5
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i)
    h = Math.imul(h, 0x01000193)
  }
  return h >>> 0
}

/** 每个 (会话,步骤,尝试) 独立的确定性随机源，避免跨会话定时器顺序影响故障序列。 */
function attemptRng(cfg: Config, a: BackendAttempt): () => number {
  return mulberry32((cfg.seed ^ hashStr(`${a.sessionId}/${a.key}/${a.attempt}`)) >>> 0)
}

function sessionInitial(s: number): Float64Array {
  return Float64Array.from({ length: 64 }, (_, k) => Math.sin((s + 1) * (k + 1) * 0.7 + s * 0.13) * 0.5)
}

function oracleChain(initial: ArrayLike<number>, steps: number): Float64Array[] {
  const model = seedModel()
  const outs: Float64Array[] = []
  let x: Float64Array = Float64Array.from(initial)
  for (let i = 0; i < steps; i++) {
    const y = modelForward(x, model, false)
    outs.push(y)
    x = projectRepeat32To64(y)
  }
  return outs
}

function arraysClose(actual: ArrayLike<number>, expected: ArrayLike<number>, tol = 1e-10): boolean {
  if (actual.length !== expected.length) return false
  for (let i = 0; i < expected.length; i++) {
    if (Math.abs(Number(actual[i]) - Number(expected[i])) > tol) return false
  }
  return true
}

interface Check {
  name: string
  ok: boolean
  detail: string
  metrics?: Record<string, number>
}

interface SessionLoadResult {
  sessionId: string
  index: number
  outputs: Float64Array[]
  callLatenciesMs: number[]
  roundsUsed: number[]
}

async function timedSubmit(
  manager: SessionManager,
  req: Parameters<SessionManager['submit']>[0],
  lat: number[],
): Promise<SubmitResult> {
  const t0 = performance.now()
  try {
    const result = await manager.submit(req)
    lat.push(performance.now() - t0)
    return result
  } catch (e) {
    // 失败请求的延迟由管理器全量 recorder 统计；成功样本数组只收已确认请求。
    throw e
  }
}

// ---------------------------------------------------------------------------
// 场景 A：跨会话交错 + “另一会话先完成”的依据隔离
// ---------------------------------------------------------------------------

async function scenarioIsolation(cfg: Config, checks: Check[]): Promise<Record<string, unknown>> {
  const gateA1 = Promise.withResolvers<BackendResult>()
  const vectorsLog: Array<{ session: string; key: string; vector: number[] }> = []
  const backend: VectorBackend = {
    name: 'isolation-gate',
    invoke: async (a: BackendAttempt): Promise<BackendResult> => {
      vectorsLog.push({ session: a.sessionId, key: a.key, vector: Array.from(a.vector) })
      if (a.sessionId === 'iso-A' && a.key === 'a1') return gateA1.promise
      return { output: modelForward(a.vector, seedModel(), false) }
    },
  }
  const manager = new SessionManager({ backend, duplicateWindow: 16 })
  const vA0 = sessionInitial(101)
  const vB0 = sessionInitial(202)

  const tStart = performance.now()
  const pA1 = manager.submit({ sessionId: 'iso-A', key: 'a1', vector: vA0 })
  await sleep(5)
  const a1InFlight = manager.getSession('iso-A')?.getRecord('a1')?.state === 'pending'
  checks.push({ name: 'isolation/A-first-step-pending', ok: a1InFlight, detail: `A/a1 state=${manager.getSession('iso-A')?.getRecord('a1')?.state}` })

  // B 先跑完 8 步链
  const bOutputs: Float64Array[] = []
  let basis: ArrayLike<number> = vB0
  for (let i = 0; i < 8; i++) {
    const r = await manager.submit({ sessionId: 'iso-B', key: `b${i}`, vector: basis })
    bOutputs.push(r.output)
    basis = projectRepeat32To64(r.output)
  }
  const bOracle = oracleChain(vB0, 8)
  const bCorrect = bOutputs.every((o, i) => arraysClose(o, bOracle[i]))
  checks.push({ name: 'isolation/B-completes-correctly-while-A-blocked', ok: bCorrect, detail: `B steps=${bOutputs.length}` })

  const aStillUnconfirmed = manager.getSession('iso-A')?.cursorMeta() === null
  checks.push({ name: 'isolation/A-cursor-unchanged-by-B', ok: aStillUnconfirmed, detail: 'A cursor must stay null before A/a1 confirms' })

  gateA1.resolve({ output: modelForward(vA0, seedModel(), false) })
  const a1 = await pA1
  const aOutputs: Float64Array[] = [a1.output]
  basis = projectRepeat32To64(a1.output)
  for (let i = 2; i <= 8; i++) {
    const r = await manager.submit({ sessionId: 'iso-A', key: `a${i}`, vector: basis })
    aOutputs.push(r.output)
    basis = projectRepeat32To64(r.output)
  }
  const aOracle = oracleChain(vA0, 8)
  const aCorrect = aOutputs.every((o, i) => arraysClose(o, aOracle[i]))
  checks.push({ name: 'isolation/A-chain-correct-after-B-finished-first', ok: aCorrect, detail: `A steps=${aOutputs.length}` })

  const a2Logged = vectorsLog.find((e) => e.session === 'iso-A' && e.key === 'a2')?.vector
  const basisOk = !!a2Logged && arraysClose(a2Logged, projectRepeat32To64(a1.output))
  checks.push({ name: 'isolation/A-next-basis-from-A-confirmed-output', ok: basisOk, detail: 'A/a2 input equals project(A/a1 output)' })

  const bInputs = vectorsLog.filter((e) => e.session === 'iso-B').map((e) => e.vector)
  const noCross = !!a2Logged && bInputs.every((b) => !arraysClose(a2Logged, b))
  checks.push({ name: 'isolation/A-basis-not-any-B-vector', ok: noCross, detail: `compared against ${bInputs.length} B input vectors` })

  return {
    durationMs: performance.now() - tStart,
    aStepCount: aOutputs.length,
    bStepCount: bOutputs.length,
    a2BasisMatches: basisOk,
    noCrossSessionContamination: noCross,
  }
}

// ---------------------------------------------------------------------------
// 场景 B：交错 + 并发重复 + 失败重试负载
// ---------------------------------------------------------------------------

async function scenarioLoad(cfg: Config, checks: Check[]): Promise<Record<string, unknown>> {
  let injectedFaults = 0
  let backendAttempts = 0
  const backend: VectorBackend = {
    name: 'load-reference-with-faults',
    invoke: async (a: BackendAttempt): Promise<BackendResult> => {
      backendAttempts++
      const rng = attemptRng(cfg, a)
      const latency = cfg.latencyMinMs + rng() * (cfg.latencyMaxMs - cfg.latencyMinMs)
      if (latency > 0) await sleep(latency)
      // 确定性脚本故障：每个会话 chain-2 的首次尝试必失败，保证失败推进路径被执行；
      // 其余尝试按 faultRate 由该尝试专属 RNG 决定（全负载可复现）。
      const scripted = a.key === 'chain-2' && a.attempt === 1
      const randomFault = rng() < cfg.faultRate
      if (scripted || randomFault) {
        injectedFaults++
        throw new BackendFault(`injected fault ${a.sessionId}/${a.key}#${a.attempt}${scripted ? ' (scripted)' : ''}`)
      }
      return { output: modelForward(a.vector, seedModel(), false) }
    },
  }
  const manager = new SessionManager({ backend, duplicateWindow: 16, maxSessions: 4096 })
  const successLatencies: number[] = []
  const results: SessionLoadResult[] = []
  const tStart = performance.now()

  async function driveSession(s: number): Promise<SessionLoadResult> {
    const sessionId = `sess-${s}`
    const outputs: Float64Array[] = []
    const inputs: Float64Array[] = []
    const roundsUsed: number[] = []
    const callLatencies: number[] = []
    let basis: ArrayLike<number> = sessionInitial(s)

    for (let i = 0; i < cfg.steps; i++) {
      const key = `chain-${i}`
      // 记录本步实际提交的 64 维输入（重试/重复必须复用同一依据，不能用输出替代）
      const stepInput = Float64Array.from(basis)
      let confirmed: SubmitResult | null = null
      let lastError: unknown

      for (let round = 0; round < cfg.maxRetryRounds; round++) {
        // 同一逻辑请求：1 个主调用 + D 个并发重复调用（同 key 同向量）
        const calls: Promise<SubmitResult>[] = []
        for (let d = 0; d <= cfg.duplicates; d++) {
          calls.push(timedSubmit(manager, { sessionId, key, vector: stepInput }, callLatencies))
        }
        const settled = await Promise.allSettled(calls)
        const fulfilled = settled.filter((x): x is PromiseFulfilledResult<SubmitResult> => x.status === 'fulfilled')
        if (fulfilled.length > 0) {
          const firstOut = fulfilled[0].value.output
          const consistent = fulfilled.every((f) => arraysClose(f.value.output, firstOut))
          if (!consistent) throw new Error(`duplicate results diverged for ${sessionId}/${key}`)
          confirmed = fulfilled[0].value
          roundsUsed.push(round + 1)
          break
        }
        lastError = (settled.find((x) => x.status === 'rejected') as PromiseRejectedResult | undefined)?.reason
      }
      if (!confirmed) throw new Error(`${sessionId}/${key} never confirmed after ${cfg.maxRetryRounds} rounds: ${String(lastError)}`)

      outputs.push(confirmed.output)
      inputs.push(stepInput)
      basis = projectRepeat32To64(confirmed.output)

      // 确认后的顺序重复：必须回放已确认结果（duplicated=true），复用原始输入，不再调用后端
      for (let r = 0; r < cfg.replayPerStep; r++) {
        const replay = await timedSubmit(manager, { sessionId, key, vector: stepInput }, callLatencies)
        if (!replay.duplicated) throw new Error(`post-confirm duplicate not replayed for ${sessionId}/${key}`)
      }
    }

    // 会话尾部重复风暴：同 key 并发 10 个，全部命中确认缓存
    const tail = outputs.length - 1
    const tailKey = `chain-${tail}`
    const tailInput = inputs[tail]
    const tailCalls = await Promise.all(
      Array.from({ length: 10 }, () => timedSubmit(manager, { sessionId, key: tailKey, vector: tailInput }, callLatencies)),
    )
    if (!tailCalls.every((c) => c.duplicated)) throw new Error(`tail duplicate storm not all replayed for ${sessionId}`)

    successLatencies.push(...callLatencies)
    return { sessionId, index: s, outputs, callLatencies, roundsUsed }
  }

  const drivers = Array.from({ length: cfg.sessions }, (_, s) => driveSession(s))
  const settledDrivers = await Promise.allSettled(drivers)
  const failedDriver = settledDrivers.find((d): d is PromiseRejectedResult => d.status === 'rejected')
  if (failedDriver) throw failedDriver.reason
  results.push(...(settledDrivers.filter((d): d is PromiseFulfilledResult<SessionLoadResult> => d.status === 'fulfilled').map((d) => d.value)))

  const wallMs = performance.now() - tStart
  const metrics = manager.metrics()
  const p95 = summarizeSamples(successLatencies)
  const managerLatency = metrics.latency

  // 正确性：每会话每步对独立参考链
  let mismatches = 0
  let checkedVectors = 0
  for (const r of results) {
    const oracle = oracleChain(sessionInitial(r.index), cfg.steps)
    for (let i = 0; i < cfg.steps; i++) {
      checkedVectors++
      if (!arraysClose(r.outputs[i], oracle[i])) mismatches++
    }
  }
  checks.push({ name: 'load/final-and-each-step-match-reference-chain', ok: mismatches === 0, detail: `checked=${checkedVectors} mismatches=${mismatches}` })

  const expectedSteps = cfg.sessions * cfg.steps
  checks.push({
    name: 'load/all-logical-steps-confirmed-exactly-once',
    ok: metrics.totalConfirmed === expectedSteps,
    detail: `confirmed=${metrics.totalConfirmed} expected=${expectedSteps}`,
    metrics: { confirmed: metrics.totalConfirmed },
  })
  checks.push({ name: 'load/failures-exercised-and-recovered', ok: metrics.totalFailed >= cfg.sessions && injectedFaults > 0, detail: `failedRounds=${metrics.totalFailed} injectedFaults=${injectedFaults} backendAttempts=${backendAttempts}` })
  checks.push({ name: 'load/concurrent-duplicates-coalesced', ok: metrics.totalCoalesced > 0, detail: `coalescedCalls=${metrics.totalCoalesced}` })
  checks.push({ name: 'load/confirmed-duplicates-replayed', ok: metrics.totalDuplicates >= expectedSteps * cfg.replayPerStep + cfg.sessions * 10, detail: `duplicatedCalls=${metrics.totalDuplicates}` })
  checks.push({
    name: 'load/per-request-success-p95-within-bound',
    ok: p95.p95Ms <= cfg.p95BoundMs,
    detail: `successP95=${p95.p95Ms.toFixed(3)}ms bound=${cfg.p95BoundMs} successCount=${p95.count}`,
    metrics: { p50Ms: p95.p50Ms, p95Ms: p95.p95Ms, p99Ms: p95.p99Ms, maxMs: p95.maxMs },
  })
  checks.push({
    name: 'load/manager-all-call-p95-within-bound',
    ok: managerLatency.p95Ms <= cfg.p95BoundMs * 2,
    detail: `allCallP95=${managerLatency.p95Ms.toFixed(3)}ms count=${managerLatency.count}`,
  })

  return {
    wallMs,
    sessions: cfg.sessions,
    stepsPerSession: cfg.steps,
    logicalSteps: expectedSteps,
    submittedCalls: metrics.totalSubmitted,
    confirmedCommits: metrics.totalConfirmed,
    failedRounds: metrics.totalFailed,
    duplicateReplays: metrics.totalDuplicates,
    coalescedCalls: metrics.totalCoalesced,
    injectedFaults,
    backendAttempts,
    successLatency: p95,
    managerAllCallLatency: managerLatency,
    correctness: { checkedVectors, mismatches },
    maxRoundsUsed: Math.max(...results.flatMap((r) => r.roundsUsed)),
  }
}

// ---------------------------------------------------------------------------
// 场景 C：每会话状态占用界限（负载后 + 长跑稳态）
// ---------------------------------------------------------------------------

async function scenarioFootprint(cfg: Config, checks: Check[]): Promise<Record<string, unknown>> {
  const backend = new MockVectorBackend({ compute: (x) => modelForward(x, seedModel(), false) })
  const manager = new SessionManager({ backend, duplicateWindow: 8, maxSessions: 4096 })

  // 负载结束后的全部会话占用（复用 B 的会话已在另一个 manager；这里独立构造长跑）
  const sid = 'long-session'
  const session = manager.createSession(sid)
  let basis: ArrayLike<number> = sessionInitial(7)
  const checkpoints: Record<number, number> = {}
  for (let i = 0; i < cfg.longSteps; i++) {
    await manager.submit({ sessionId: sid, key: `long-${i}`, vector: basis })
    basis = projectRepeat32To64(session.getRecord(`long-${i}`)!.entry!.output)
    if (i === 63 || i === 127 || i === 255 || i === cfg.longSteps - 1) {
      checkpoints[i + 1] = session.usage().stateBytes
    }
  }
  const usage = session.usage()
  const bounded = usage.stateBytes <= cfg.stateBytesBound && usage.records <= 8
  checks.push({
    name: 'footprint/long-session-state-bounded',
    ok: bounded,
    detail: `steps=${cfg.longSteps} stateBytes=${usage.stateBytes} records=${usage.records} bound=${cfg.stateBytesBound}`,
    metrics: { stateBytes: usage.stateBytes, records: usage.records, ...checkpoints },
  })

  // 多会话占用最大值（模拟 B 负载规模的轻量版：32 会话 × 24 步）
  const m2 = new SessionManager({ backend: new MockVectorBackend(), duplicateWindow: 8 })
  let maxBytes = 0
  for (let s = 0; s < 32; s++) {
    const id = `fp-${s}`
    let b: ArrayLike<number> = sessionInitial(s + 100)
    for (let i = 0; i < 24; i++) {
      const r = await m2.submit({ sessionId: id, key: `k-${i}`, vector: b })
      b = projectRepeat32To64(r.output)
    }
    maxBytes = Math.max(maxBytes, m2.sessionStateBytes(id) ?? 0)
  }
  const multiOk = maxBytes <= cfg.stateBytesBound
  checks.push({ name: 'footprint/many-sessions-per-session-bound', ok: multiOk, detail: `maxPerSessionBytes=${maxBytes} bound=${cfg.stateBytesBound}` })

  return { longSession: { stateBytes: usage.stateBytes, records: usage.records, checkpoints }, maxPerSessionBytes32: maxBytes }
}

// ---------------------------------------------------------------------------
// 场景 D：零延迟后端下的管理器开销 p95
// （串行单次成本 + 有界并发 64；不采用 4000 个调用在同一同步 tick 全部发起的
//  极端突发——那种测到的是分发循环本身的同步时长，而非会话层逐请求开销。）
// ---------------------------------------------------------------------------

async function scenarioOverhead(cfg: Config, checks: Check[]): Promise<Record<string, unknown>> {
  const backend: VectorBackend = { name: 'instant', invoke: async () => ({ output: new Float64Array(32) }) }

  // D1：串行 2000 次，测纯会话层单次开销
  const serialRecorder = new LatencyRecorder()
  const serialManager = new SessionManager({ backend, recorder: serialRecorder, duplicateWindow: 16 })
  const serialT0 = performance.now()
  for (let i = 0; i < 2000; i++) {
    await serialManager.submit({ sessionId: `oh-s${i % 16}`, key: `k-${i}`, vector: zeroVector() })
  }
  const serialWall = performance.now() - serialT0
  const serial = serialRecorder.summary()

  // D2：有界并发 64、共 4000 请求，模拟真实客户端连接池/调度节奏
  const recorder = new LatencyRecorder()
  const manager = new SessionManager({ backend, recorder, duplicateWindow: 16 })
  const N = 4000
  const CONCURRENCY = 64
  let next = 0
  const worker = async (): Promise<void> => {
    for (;;) {
      const i = next++
      if (i >= N) return
      await manager.submit({ sessionId: `oh-c${i % 16}`, key: `k-${i}`, vector: zeroVector() })
    }
  }
  const t0 = performance.now()
  await Promise.all(Array.from({ length: CONCURRENCY }, () => worker()))
  const wallMs = performance.now() - t0
  const summary = recorder.summary()
  const ok = summary.p95Ms <= cfg.overheadP95BoundMs
  checks.push({
    name: 'overhead/bounded-concurrency-p95-within-bound',
    ok,
    detail: `n=${N} concurrency=${CONCURRENCY} p50=${summary.p50Ms.toFixed(3)}ms p95=${summary.p95Ms.toFixed(3)}ms bound=${cfg.overheadP95BoundMs} wall=${wallMs.toFixed(1)}ms`,
    metrics: { p50Ms: summary.p50Ms, p95Ms: summary.p95Ms, p99Ms: summary.p99Ms, maxMs: summary.maxMs },
  })
  checks.push({
    name: 'overhead/serial-per-call-p95-negligible',
    ok: serial.p95Ms <= 1,
    detail: `serial n=2000 p95=${serial.p95Ms.toFixed(4)}ms mean=${serial.meanMs.toFixed(4)}ms wall=${serialWall.toFixed(1)}ms`,
    metrics: { serialP95Ms: serial.p95Ms, serialMeanMs: serial.meanMs },
  })
  return { requests: N, concurrency: CONCURRENCY, wallMs, latency: summary, serial: { wallMs: serialWall, ...serial } }
}

function zeroVector(): Float64Array {
  return new Float64Array(64)
}

// ---------------------------------------------------------------------------
// 主流程
// ---------------------------------------------------------------------------

async function main(): Promise<void> {
  const cfg = parseArgs(process.argv.slice(2))
  const startedAt = new Date().toISOString()
  const checks: Check[] = []

  const isolation = await scenarioIsolation(cfg, checks)
  const load = await scenarioLoad(cfg, checks)
  const footprint = await scenarioFootprint(cfg, checks)
  const overhead = await scenarioOverhead(cfg, checks)

  const passed = checks.every((c) => c.ok)
  const report = {
    schema: 'session-acceptance/v1',
    generatedAt: startedAt,
    finishedAt: new Date().toISOString(),
    environment: { node: process.version, platform: process.platform, arch: process.arch },
    config: cfg,
    bounds: {
      p95SuccessMs: cfg.p95BoundMs,
      overheadP95Ms: cfg.overheadP95BoundMs,
      perSessionStateBytes: cfg.stateBytesBound,
    },
    pass: passed,
    checks,
    scenarios: { isolation, load, footprint, overhead },
  }

  const reportDir = resolve(root, 'reports')
  mkdirSync(reportDir, { recursive: true })
  const reportPath = resolve(reportDir, 'session-acceptance.json')
  writeFileSync(reportPath, JSON.stringify(report, null, 2) + '\n')

  if (cfg.jsonOnly) {
    process.stdout.write(JSON.stringify(report, null, 2) + '\n')
  } else {
    process.stdout.write('\n===== 会话层验收负载 =====\n')
    for (const c of checks) {
      process.stdout.write(`${c.ok ? 'PASS' : 'FAIL'}  ${c.name}\n      ${c.detail}\n`)
    }
    const l = load as any
    process.stdout.write(
      [
        '',
        `负载：${cfg.sessions} 会话 × ${cfg.steps} 步 = ${l.logicalSteps} 逻辑步骤；提交调用 ${l.submittedCalls}；后端尝试 ${l.backendAttempts}；注入故障 ${l.injectedFaults}；失败轮次 ${l.failedRounds}（全部恢复）`,
        `延迟：成功 p50=${(l.successLatency as any).p50Ms.toFixed(3)}ms p95=${(l.successLatency as any).p95Ms.toFixed(3)}ms p99=${(l.successLatency as any).p99Ms.toFixed(3)}ms（界限 ${cfg.p95BoundMs}ms）`,
        `占用：长跑 ${cfg.longSteps} 步后每会话 ${(footprint.longSession as any).stateBytes} 字节（界限 ${cfg.stateBytesBound}）；32 会话最大 ${footprint.maxPerSessionBytes32} 字节`,
        `开销：${overhead.requests} 请求 p95=${(overhead.latency as any).p95Ms.toFixed(3)}ms（界限 ${cfg.overheadP95BoundMs}ms）`,
        `报告：${reportPath}`,
        `结果：${passed ? 'ALL CHECKS PASSED' : 'BOUND/CHECK FAILURE'}`,
        '',
      ].join('\n'),
    )
  }
  if (!passed) process.exitCode = 1
}

main().catch((e) => {
  console.error('[session-acceptance] fatal:', e)
  process.exit(1)
})
