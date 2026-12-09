import { test, describe } from 'node:test'
import assert from 'node:assert/strict'
import {
  SessionManager,
  SessionError,
  BackendFault,
  ReferenceVectorBackend,
  MockVectorBackend,
  modelForward,
  seedModel,
  projectRepeat32To64,
  summarizeSamples,
  percentileSorted,
  type VectorBackend,
  type BackendAttempt,
  type BackendResult,
  type SubmitResult,
  runSessionChain,
} from './session'
import { createSessionServer, startSessionServer } from './session-server'
import http from 'node:http'

// ---------------------------------------------------------------------------
// 测试夹具
// ---------------------------------------------------------------------------

function vec64(seed: number): Float64Array {
  return Float64Array.from({ length: 64 }, (_, k) => Math.sin((seed + 1) * (k + 1) * 0.7) * 0.5)
}

function zero64(): Float64Array {
  return new Float64Array(64)
}

/** 独立双精度参考链（不经过会话层），用于最终结果正确性比对。 */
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

function deferred<T>(): { promise: Promise<T>; resolve: (v: T) => void; reject: (e: unknown) => void } {
  let resolve!: (v: T) => void
  let reject!: (e: unknown) => void
  const promise = new Promise<T>((res, rej) => {
    resolve = res
    reject = rej
  })
  return { promise, resolve, reject }
}

/** 可编程后端：记录每次尝试，handler 决定结果/延迟/故障。 */
class ScriptedBackend implements VectorBackend {
  readonly name = 'scripted'
  readonly calls: BackendAttempt[] = []
  constructor(
    private readonly handler: (a: BackendAttempt) => Promise<BackendResult> | BackendResult,
    readonly label = 'scripted',
  ) {}
  invoke(a: BackendAttempt): Promise<BackendResult> {
    this.calls.push(a)
    return Promise.resolve(this.handler(a))
  }
  callsFor(sessionId: string, key: string): BackendAttempt[] {
    return this.calls.filter((c) => c.sessionId === sessionId && c.key === key)
  }
  inputVectors(sessionId: string, key: string): Float64Array[] {
    return this.callsFor(sessionId, key).map((c) => Float64Array.from(c.vector))
  }
}

const constantOutput32 = (fill = 0): BackendResult => ({ output: new Float64Array(32).fill(fill) })

function assertFloatArrayEqual(actual: ArrayLike<number>, expected: ArrayLike<number>, msg?: string): void {
  assert.equal(actual.length, expected.length, `${msg ?? 'vector'} length`)
  for (let i = 0; i < expected.length; i++) {
    assert.ok(Math.abs(Number(actual[i]) - Number(expected[i])) <= 1e-12, `${msg ?? 'vector'}[${i}]`)
  }
}

async function listenOnEphemeral(manager: SessionManager): Promise<{ server: http.Server; port: number; close: () => Promise<void> }> {
  const server = createSessionServer({ manager })
  await new Promise<void>((resolve, reject) => {
    server.once('error', reject)
    server.listen(0, '127.0.0.1', () => resolve())
  })
  const addr = server.address()
  const port = typeof addr === 'object' && addr ? addr.port : 0
  return { server, port, close: () => new Promise<void>((r) => server.close(() => r())) }
}

// ---------------------------------------------------------------------------
// 1. 基础演进与幂等
// ---------------------------------------------------------------------------

describe('session confirmed-order evolution', () => {
  test('first submit confirms and advances the session cursor', async () => {
    const backend = new ScriptedBackend(() => constantOutput32(1))
    const manager = new SessionManager({ backend })
    const session = manager.createSession('s1')
    const result = await manager.submit({ sessionId: 's1', key: 'k1', vector: zero64() })
    assert.equal(result.ok, true)
    assert.equal(result.state, 'confirmed')
    assert.equal(result.seq, 0)
    assert.equal(result.key, 'k1')
    assert.equal(result.output.length, 32)
    assert.equal(result.output[0], 1)
    assert.equal(result.duplicated, false)
    assert.equal(result.coalesced, false)
    assert.equal(result.attempts, 1)
    assert.equal(session.cursorMeta()?.key, 'k1')
    assert.equal(session.cursorMeta()?.seq, 0)
    assert.ok(session.cursorOutput()!.every((v) => v === 1))
    const usage = session.usage()
    assert.equal(usage.counters.confirmed, 1)
    assert.equal(usage.cursorKey, 'k1')
    assert.ok(usage.stateBytes > 0)
  })

  test('sequential duplicate of a confirmed request replays the stored result without a backend call', async () => {
    let invocations = 0
    const backend = new ScriptedBackend(() => {
      invocations++
      return constantOutput32(42)
    })
    const manager = new SessionManager({ backend })
    const vector = vec64(3)
    const first = await manager.submit({ sessionId: 's', key: 'dup', vector })
    const second = await manager.submit({ sessionId: 's', key: 'dup', vector: Float64Array.from(vector) })
    assert.equal(invocations, 1)
    assert.equal(second.duplicated, true)
    assert.equal(second.coalesced, false)
    assert.equal(second.seq, first.seq)
    assert.deepEqual(Array.from(second.output), Array.from(first.output))
    assert.equal(manager.getSession('s')!.counters.duplicates, 1)
  })

  test('concurrent duplicates coalesce into exactly one in-flight backend attempt', async () => {
    let invocations = 0
    const backend = new ScriptedBackend(async () => {
      invocations++
      await new Promise((r) => setTimeout(r, 15))
      return constantOutput32(7)
    })
    const manager = new SessionManager({ backend })
    const vector = vec64(1)
    const results = await Promise.all(
      Array.from({ length: 6 }, () => manager.submit({ sessionId: 's', key: 'burst', vector: Float64Array.from(vector) })),
    )
    assert.equal(invocations, 1)
    assert.equal(backend.callsFor('s', 'burst').length, 1)
    const coalesced = results.filter((r) => r.coalesced)
    const initiators = results.filter((r) => !r.coalesced)
    assert.equal(coalesced.length, 5)
    assert.equal(initiators.length, 1)
    for (const r of results) {
      assert.equal(r.output[0], 7)
      assert.equal(r.seq, 0)
    }
    assert.equal(manager.getSession('s')!.counters.coalesced, 5)
  })

  test('duplicate after another session completes still uses this session own basis', async () => {
    // 显式覆盖题面“另一会话先完成”场景：A 的首步被闸门挂起，B 跑完整条链，
    // 随后放行 A；A 的下一步输入必须来自 A 自己的确认输出。
    const gateA1 = deferred<BackendResult>()
    const log: Array<{ session: string; key: string; vector: number[] }> = []
    const backend = new ScriptedBackend((a) => {
      log.push({ session: a.sessionId, key: a.key, vector: Array.from(a.vector) })
      if (a.sessionId === 'A' && a.key === 'a1') return gateA1.promise
      return { output: modelForward(a.vector, seedModel(), false) }
    })
    const manager = new SessionManager({ backend, duplicateWindow: 16 })

    const vA0 = vec64(11)
    const vB0 = vec64(29)
    const pA1 = manager.submit({ sessionId: 'A', key: 'a1', vector: vA0 })
    // 等 A/a1 确实进入后端在途
    await new Promise((r) => setTimeout(r, 5))
    assert.equal(backend.callsFor('A', 'a1').length, 1)

    // B 会话在 A 挂起期间交错完成 6 步链
    const bReport = await runChainLike(manager, 'B', vB0, 6, 'b-')
    const bOracle = oracleChain(vB0, 6)
    bReport.steps.forEach((s, i) => assertFloatArrayEqual(s.output, bOracle[i], `B step ${i}`))
    assert.equal(manager.getSession('B')!.cursorMeta()?.key, 'b-5')

    // A 仍停在未确认状态，游标为空
    const sessionA = manager.getSession('A')!
    assert.equal(sessionA.usage().pending, 1)
    assert.equal(sessionA.cursorMeta(), null)

    // 放行 A 首步
    gateA1.resolve({ output: modelForward(vA0, seedModel(), false) })
    const a1 = await pA1
    assert.equal(a1.output.length, 32)

    // A 后续步骤：输入严格由 A 自己的已确认输出投影得到
    const aOutputs: Float64Array[] = [a1.output]
    let basis = projectRepeat32To64(a1.output)
    for (let i = 2; i <= 6; i++) {
      const r = await manager.submit({ sessionId: 'A', key: `a${i}`, vector: basis })
      aOutputs.push(r.output)
      basis = projectRepeat32To64(r.output)
    }
    const aOracle = oracleChain(vA0, 6)
    aOutputs.forEach((out, i) => assertFloatArrayEqual(out, aOracle[i], `A step ${i + 1}`))
    assert.equal(sessionA.cursorMeta()?.key, 'a6')

    // 关键依据断言：A/a2 发送给后端的向量 == project(A/a1 确认输出)
    const a2Logged = backend.inputVectors('A', 'a2')[0]
    assert.ok(a2Logged, 'A/a2 must reach backend')
    assertFloatArrayEqual(a2Logged, projectRepeat32To64(a1.output), 'A a2 input basis')

    // 且 A/a2 的依据不等于 B 链上任何一步的输入（无跨会话污染）
    const bInputs = log.filter((e) => e.session === 'B').map((e) => e.vector)
    for (const bInput of bInputs) {
      assert.notDeepEqual(Array.from(a2Logged), bInput, 'A next basis must not be any B vector')
    }
    // 两个会话是独立记录空间
    assert.notEqual(manager.getSession('A'), manager.getSession('B'))
    assert.equal(manager.sessionStateBytes('A')! > 0, true)
    assert.equal(manager.sessionStateBytes('B')! > 0, true)
  })
})

// 本地链运行器（与 src/session 的 runSessionChain 等价的测试内驱动，便于细粒度断言）
async function runChainLike(
  manager: SessionManager,
  sessionId: string,
  initial: Float64Array,
  steps: number,
  prefix: string,
): Promise<{ steps: SubmitResult[] }> {
  const stepsOut: SubmitResult[] = []
  let basis: ArrayLike<number> = initial
  for (let i = 0; i < steps; i++) {
    const r = await manager.submit({ sessionId, key: `${prefix}${i}`, vector: basis })
    stepsOut.push(r)
    basis = projectRepeat32To64(r.output)
  }
  return { steps: stepsOut }
}

// ---------------------------------------------------------------------------
// 2. 失败、重试与状态不推进
// ---------------------------------------------------------------------------

describe('failure and retry semantics', () => {
  test('failed attempt rejects, does not advance cursor, and same-key retry succeeds with a fresh attempt', async () => {
    const backend = new ScriptedBackend((a) => {
      if (a.attempt === 1) throw new BackendFault('transient GPU failure')
      return constantOutput32(9)
    })
    const manager = new SessionManager({ backend })
    const vector = vec64(5)
    await assert.rejects(
      manager.submit({ sessionId: 's', key: 'step', vector }),
      /transient GPU failure/,
    )
    const session = manager.getSession('s')!
    assert.equal(session.cursorMeta(), null)
    const failedRecord = session.getRecord('step')!
    assert.equal(failedRecord.state, 'failed')
    assert.equal(failedRecord.attempts, 1)
    assert.equal(session.usage().counters.failed, 1)

    const retry = await manager.submit({ sessionId: 's', key: 'step', vector: Float64Array.from(vector) })
    assert.equal(retry.state, 'confirmed')
    assert.equal(retry.attempts, 2)
    assert.equal(retry.output[0], 9)
    assert.equal(session.cursorMeta()?.key, 'step')
    const attempts = backend.callsFor('s', 'step')
    assert.equal(attempts.length, 2)
    assert.notEqual(attempts[0].id, attempts[1].id, 'retry must use a fresh backend attempt id')
    assert.equal(attempts[1].attempt, 2)
  })

  test('failure after a confirmed step leaves the cursor on the last confirmed output; retry then advances', async () => {
    const backend = new ScriptedBackend((a) => {
      if (a.key === 'k2' && a.attempt === 1) throw new BackendFault('k2 first attempt down')
      return { output: new Float64Array(32).fill(a.key === 'k1' ? 11 : 22) }
    })
    const manager = new SessionManager({ backend })
    await manager.submit({ sessionId: 's', key: 'k1', vector: zero64() })
    await assert.rejects(manager.submit({ sessionId: 's', key: 'k2', vector: zero64() }), /k2 first attempt down/)
    const session = manager.getSession('s')!
    assert.equal(session.cursorMeta()?.key, 'k1')
    assert.equal(session.cursorOutput()![0], 11)

    // 同 key 重试成功后，游标才推进到 k2
    const retry = await manager.submit({ sessionId: 's', key: 'k2', vector: zero64() })
    assert.equal(retry.attempts, 2)
    assert.equal(retry.output[0], 22)
    assert.equal(session.cursorMeta()?.key, 'k2')
    assert.equal(session.cursorOutput()![0], 22)
  })

  test('concurrent duplicates of a failing attempt all reject together and coalesce to one call', async () => {
    let invocations = 0
    const backend = new ScriptedBackend(async (a) => {
      invocations++
      await new Promise((r) => setTimeout(r, 5))
      if (a.attempt === 1) throw new BackendFault('boom')
      return constantOutput32(3)
    })
    const manager = new SessionManager({ backend })
    const ps = Array.from({ length: 4 }, () => manager.submit({ sessionId: 's', key: 'k', vector: zero64() }))
    const settled = await Promise.allSettled(ps)
    assert.equal(settled.filter((x) => x.status === 'rejected').length, 4)
    assert.equal(invocations, 1)
    const retry = await manager.submit({ sessionId: 's', key: 'k', vector: zero64() })
    assert.equal(retry.output[0], 3)
    assert.equal(invocations, 2)
  })

  test('manager-level automatic retries exhaust then succeed without state advance in between', async () => {
    const backend = new ScriptedBackend((a) => {
      if (a.attempt < 3) throw new BackendFault(`fail ${a.attempt}`)
      return constantOutput32(5)
    })
    const manager = new SessionManager({ backend, maxAttempts: 3, retryBackoffMs: 0 })
    const r = await manager.submit({ sessionId: 's', key: 'k', vector: zero64() })
    assert.equal(r.attempts, 3)
    assert.equal(r.output[0], 5)
    assert.equal(backend.callsFor('s', 'k').length, 3)
  })

  test('non-retryable backend error fails the step immediately', async () => {
    const backend = new ScriptedBackend(() => {
      throw new SessionError('bad request', { code: 'invalid_vector', retryable: false })
    })
    const manager = new SessionManager({ backend, maxAttempts: 5 })
    await assert.rejects(manager.submit({ sessionId: 's', key: 'k', vector: zero64() }), /bad request/)
    assert.equal(backend.calls.length, 1)
  })

  test('runSessionChain resumes from cached confirmed prefix after a mid-chain failure', async () => {
    const backend = new ScriptedBackend((a) => {
      if (a.key === 'chain-2' && a.attempt === 1) throw new BackendFault('scripted mid-chain fault')
      return { output: modelForward(a.vector, seedModel(), false) }
    })
    const manager = new SessionManager({ backend, duplicateWindow: 16 })
    const initial = vec64(77)
    await assert.rejects(
      runSessionChain(manager, 'r', { steps: 5, initial }),
      /scripted mid-chain fault/,
    )
    const session = manager.getSession('r')!
    assert.equal(session.cursorMeta()?.key, 'chain-1')

    // 用相同 key 前缀重跑：已确认的 chain-0/1 回放，chain-2 同 key 重试，后续继续
    const report = await runSessionChain(manager, 'r', { steps: 5, initial: Float64Array.from(initial) })
    assert.equal(report.steps.length, 5)
    const oracle = oracleChain(initial, 5)
    report.steps.forEach((s, i) => assertFloatArrayEqual(s.result.output, oracle[i], `resumed chain ${i}`))
    assert.equal(backend.callsFor('r', 'chain-0').length, 1)
    assert.equal(backend.callsFor('r', 'chain-1').length, 1)
    assert.equal(backend.callsFor('r', 'chain-2').length, 2)
    assert.equal(backend.callsFor('r', 'chain-3').length, 1)
    assert.equal(backend.callsFor('r', 'chain-4').length, 1)
    assert.equal(report.steps[0].result.duplicated, true)
    assert.equal(report.steps[1].result.duplicated, true)
    assert.equal(report.steps[2].result.attempts, 2)
  })
})

// ---------------------------------------------------------------------------
// 3. 身份、冲突与输入校验
// ---------------------------------------------------------------------------

describe('identity and validation', () => {
  test('same key with a different vector is a conflict and never overwrites the basis', async () => {
    const backend = new ScriptedBackend(() => constantOutput32(1))
    const manager = new SessionManager({ backend })
    await manager.submit({ sessionId: 's', key: 'k', vector: vec64(1) })
    await assert.rejects(
      manager.submit({ sessionId: 's', key: 'k', vector: vec64(2) }),
      /different vector/,
    )
    assert.equal(backend.calls.length, 1)

    // 在途载荷不一致也立即冲突
    const gate = deferred<BackendResult>()
    const slow = new ScriptedBackend((a) => (a.key === 'slow' ? gate.promise : constantOutput32()))
    const m2 = new SessionManager({ backend: slow })
    const p = m2.submit({ sessionId: 's2', key: 'slow', vector: vec64(1) })
    await new Promise((r) => setTimeout(r, 5))
    await assert.rejects(m2.submit({ sessionId: 's2', key: 'slow', vector: vec64(2) }), /already in flight/)
    gate.resolve(constantOutput32())
    await p
  })

  test('invalid vectors are rejected and leave no state advance', async () => {
    const backend = new ScriptedBackend(() => constantOutput32())
    const manager = new SessionManager({ backend, inputDim: 64, outputDim: 32 })
    for (const bad of [new Float64Array(63), new Float64Array(65), (() => { const a = new Float64Array(64); a[3] = Number.NaN; return a })(), (() => { const a = new Float64Array(64); a[9] = Infinity; return a })()]) {
      await assert.rejects(manager.submit({ sessionId: 's', key: `bad-${Math.random()}`, vector: bad }), /vector/)
    }
    const session = manager.getSession('s')!
    assert.equal(session.records.size, 0)
    assert.equal(session.cursorMeta(), null)
    assert.equal(backend.calls.length, 0)
  })

  test('backend output with wrong dimension or non-finite values fails the step', async () => {
    const manager1 = new SessionManager({ backend: new ScriptedBackend(() => ({ output: new Float64Array(31) })), outputDim: 32 })
    await assert.rejects(manager1.submit({ sessionId: 's', key: 'k', vector: zero64() }), /output length mismatch/)
    const manager2 = new SessionManager({
      outputDim: 32,
      backend: new ScriptedBackend(() => {
        const out = new Float64Array(32)
        out[0] = Number.NaN
        return { output: out }
      }),
    })
    await assert.rejects(manager2.submit({ sessionId: 's', key: 'k', vector: zero64() }), /non-finite/)
  })

  test('basisSeq guard rejects a stale input basis', async () => {
    const backend = new ScriptedBackend(() => constantOutput32(1))
    const manager = new SessionManager({ backend })
    await manager.submit({ sessionId: 's', key: 'k0', vector: zero64() }) // seq 0
    await manager.submit({ sessionId: 's', key: 'k1', vector: zero64() }) // seq 1 -> cursor seq1
    await assert.rejects(
      manager.submit({ sessionId: 's', key: 'stale', vector: zero64(), basisSeq: 0 }),
      /stale input basis/,
    )
    assert.equal(backend.calls.length, 2)
  })
})

// ---------------------------------------------------------------------------
// 4. 顺序提交与有界状态
// ---------------------------------------------------------------------------

describe('ordered commit and bounded footprint', () => {
  test('out-of-order backend completion still commits the contiguous confirmed prefix in order', async () => {
    const gate0 = deferred<BackendResult>()
    const backend = new ScriptedBackend((a) => {
      if (a.key === 'o0') return gate0.promise
      return constantOutput32(a.key === 'o1' ? 1 : 0)
    })
    const manager = new SessionManager({ backend })
    const session = manager.createSession('s')
    const p0 = manager.submit({ sessionId: 's', key: 'o0', vector: zero64() })
    const r1 = await manager.submit({ sessionId: 's', key: 'o1', vector: zero64() })
    assert.equal(r1.seq, 1)
    // o1 先完成，但前驱 o0 未确认 -> 游标仍为空（顺序演进）
    assert.equal(session.cursorMeta(), null)
    gate0.resolve(constantOutput32(0))
    const r0 = await p0
    assert.equal(r0.seq, 0)
    assert.equal(session.cursorMeta()?.seq, 1)
    assert.equal(session.cursorMeta()?.key, 'o1')
  })

  test('per-session retained state is bounded by the LRU confirmed window', async () => {
    const backend = new ScriptedBackend((a) => ({ output: new Float64Array(32).fill(a.seq) }))
    const manager = new SessionManager({ backend, duplicateWindow: 4 })
    const session = manager.createSession('s')
    for (let i = 0; i < 30; i++) {
      await manager.submit({ sessionId: 's', key: `step-${i}`, vector: zero64() })
    }
    const usage = session.usage()
    assert.equal(usage.records, 4)
    assert.equal(usage.confirmedRetained, 4)
    assert.equal(usage.cursorKey, 'step-29')
    assert.ok(usage.stateBytes < 4096, `stateBytes=${usage.stateBytes}`)
    // 最新游标步骤的重复请求仍可回放
    const replay = await manager.submit({ sessionId: 's', key: 'step-29', vector: zero64() })
    assert.equal(replay.duplicated, true)
    // 长期运行后占用不随步数增长（再跑 200 步）
    for (let i = 30; i < 230; i++) {
      await manager.submit({ sessionId: 's', key: `step-${i}`, vector: zero64() })
    }
    const usage2 = session.usage()
    assert.equal(usage2.records, 4)
    assert.ok(usage2.stateBytes < 4096)
  })

  test('manager evicts least-recently-used sessions beyond maxSessions', async () => {
    const manager = new SessionManager({ backend: new ScriptedBackend(() => constantOutput32()), maxSessions: 3 })
    manager.createSession('a')
    manager.createSession('b')
    manager.createSession('c')
    manager.createSession('d')
    assert.equal(manager.getSession('a'), undefined)
    assert.ok(manager.getSession('b'))
    assert.ok(manager.getSession('c'))
    assert.ok(manager.getSession('d'))
    assert.equal(manager.sessionIds().length, 3)
    assert.equal(manager.closeSession('d'), true)
    assert.equal(manager.closeSession('d'), false)
  })

  test('evictIdle removes sessions past TTL using monotonic clock', async () => {
    let t = 1000
    const manager = new SessionManager({
      backend: new ScriptedBackend(() => constantOutput32()),
      now: () => t,
    })
    manager.createSession('old')
    t += 10_000
    manager.createSession('fresh')
    t += 100
    const evicted = manager.evictIdle(1000)
    assert.deepEqual(evicted, ['old'])
    assert.ok(manager.getSession('fresh'))
  })
})

// ---------------------------------------------------------------------------
// 5. 并发性能与延迟统计
// ---------------------------------------------------------------------------

describe('concurrency and latency', () => {
  test('2000 interleaved requests across 8 sessions stay correct with small p95 overhead', async () => {
    const backend = new ScriptedBackend(() => constantOutput32(1))
    const manager = new SessionManager({ backend, duplicateWindow: 16 })
    const N = 2000
    const S = 8
    const tasks: Promise<SubmitResult>[] = []
    for (let i = 0; i < N; i++) {
      tasks.push(manager.submit({ sessionId: `c${i % S}`, key: `k${i}`, vector: zero64() }))
    }
    const results = await Promise.all(tasks)
    assert.equal(results.length, N)
    for (const r of results) assert.equal(r.output.length, 32)
    const summary = manager.recorder.summary()
    assert.equal(summary.count, N)
    assert.ok(summary.p95Ms < 50, `manager p95 overhead too high: ${summary.p95Ms}ms`)
    const metrics = manager.metrics()
    assert.equal(metrics.totalSubmitted, N)
    assert.equal(metrics.totalConfirmed, N)
    assert.equal(metrics.sessions, S)
  })

  test('percentile helper matches nearest-rank expectation', () => {
    const samples = [1, 2, 3, 4, 5, 6, 7, 8, 9, 100]
    const s = summarizeSamples(samples)
    assert.equal(s.p95Ms, percentileSorted([...samples].sort((a, b) => a - b), 0.95))
    assert.ok(s.p95Ms >= 9 && s.p95Ms <= 100)
    assert.equal(s.count, 10)
  })
})

// ---------------------------------------------------------------------------
// 6. 模型端口与链式接线
// ---------------------------------------------------------------------------

describe('fixed seed model and projection', () => {
  test('TS model port matches the recorded seed=20261209 weights and Python reference', () => {
    const m = seedModel()
    assert.equal(m.weights[0], -0.587)
    assert.equal(m.weights[31], -0.384)
    assert.equal(m.weights[m.weights.length - 1], -0.523)
    assert.equal(m.bias[0], -0.264)
    assert.equal(m.bias[31], 0.388)
    const zero = modelForward(new Float64Array(64), m)
    assertFloatArrayEqual(zero, [0, 0.042, 0, 0.195, 0, 0.619, 0, 0, 0.993, 0, 0, 0, 0, 0.227, 0, 0.321, 0.317, 0.817, 0, 0, 0, 0.133, 0, 0, 0.131, 0.701, 0.307, 0.457, 0, 0.054, 0, 0.388])
    const one = modelForward(new Float64Array(64).fill(1), m)
    assert.ok(Math.abs(one[8] - 10.994) < 1e-9)
    assert.ok(Math.abs(one[1] - 3.484) < 1e-9)
  })

  test('advance derives the next input from the confirmed cursor via projection', async () => {
    const backend = new ScriptedBackend((a) => ({ output: modelForward(a.vector, seedModel(), false) }))
    const manager = new SessionManager({ backend })
    await manager.submit({ sessionId: 's', key: 'init', vector: vec64(3) })
    const advanced = await manager.advance({ sessionId: 's', key: 'next' })
    const initOutput = manager.getSession('s')!.getRecord('init')!.entry!.output
    assertFloatArrayEqual(backend.inputVectors('s', 'next')[0], projectRepeat32To64(initOutput))
    assert.equal(advanced.seq, 1)
    // 无游标且未给向量时 advance 报错
    await assert.rejects(manager.advance({ sessionId: 'empty', key: 'x' }), /no confirmed output/)
  })

  test('ReferenceVectorBackend drives a full deterministic chain end to end', async () => {
    const manager = new SessionManager({ backend: new ReferenceVectorBackend(), duplicateWindow: 16 })
    const initial = vec64(123)
    const report = await runSessionChain(manager, 'chain-s', { steps: 8, initial })
    const oracle = oracleChain(initial, 8)
    report.steps.forEach((s, i) => assertFloatArrayEqual(s.result.output, oracle[i], `e2e chain ${i}`))
  })
})

// ---------------------------------------------------------------------------
// 7. HTTP 网关
// ---------------------------------------------------------------------------

describe('HTTP JSON gateway', () => {
  test('session submit / duplicate / validation / snapshot / metrics over HTTP', async () => {
    const manager = new SessionManager({ backend: new MockVectorBackend(), duplicateWindow: 8 })
    const { server, port, close } = await listenOnEphemeral(manager)
    try {
      const base = `http://127.0.0.1:${port}`
      const health = await fetch(`${base}/health`)
      assert.equal(health.status, 200)
      assert.equal((await health.json()).ok, true)

      const created = await fetch(`${base}/v1/sessions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ sessionId: 'http-s' }),
      })
      assert.equal(created.status, 201)

      const submit = await fetch(`${base}/v1/sessions/http-s/submit`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ key: 'k1', vector: Array(64).fill(0) }),
      })
      assert.equal(submit.status, 200)
      const submitBody = await submit.json()
      assert.equal(submitBody.ok, true)
      assert.equal(submitBody.result.output.length, 32)

      const again = await fetch(`${base}/v1/sessions/http-s/submit`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ key: 'k1', vector: Array(64).fill(0) }),
      })
      const againBody = await again.json()
      assert.equal(againBody.result.duplicated, true)

      const bad = await fetch(`${base}/v1/sessions/http-s/submit`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ key: 'bad', vector: [1, 2, 3] }),
      })
      assert.equal(bad.status, 422)
      assert.equal((await bad.json()).ok, false)

      const snap = await fetch(`${base}/v1/sessions/http-s`)
      assert.equal(snap.status, 200)
      const snapBody = await snap.json()
      assert.equal(snapBody.session.cursorKey, 'k1')
      assert.ok(snapBody.session.stateBytes > 0)

      const cursor = await fetch(`${base}/v1/sessions/http-s/cursor`)
      const cursorBody = await cursor.json()
      assert.equal(cursorBody.cursor.key, 'k1')
      assert.equal(cursorBody.cursor.output.length, 32)

      const metrics = await fetch(`${base}/metrics`)
      const metricsBody = await metrics.json()
      assert.ok(metricsBody.latency.count >= 3)
      assert.ok(typeof metricsBody.latency.p95Ms === 'number')

      const missing = await fetch(`${base}/v1/sessions/nope`)
      assert.equal(missing.status, 404)
    } finally {
      await close()
      server.closeAllConnections?.()
    }
  })

  test('HTTP maps backend failure to 502 and retry works through the gateway', async () => {
    let n = 0
    const backend = new ScriptedBackend((a) => {
      n++
      if (a.attempt === 1) throw new BackendFault('http injected failure')
      return constantOutput32(4)
    })
    const started = await startSessionServer({ backend, port: 0 })
    try {
      const base = `http://127.0.0.1:${started.port}`
      const body = { key: 'k', vector: Array(64).fill(0) }
      const first = await fetch(`${base}/v1/sessions/http-f/submit`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(body),
      })
      assert.equal(first.status, 502)
      const errBody = await first.json()
      assert.equal(errBody.error.code, 'backend_error')
      assert.equal(errBody.error.retryable, true)
      const retry = await fetch(`${base}/v1/sessions/http-f/submit`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(body),
      })
      assert.equal(retry.status, 200)
      const retryBody = await retry.json()
      assert.equal(retryBody.result.attempts, 2)
      assert.equal(retryBody.result.output[0], 4)
    } finally {
      await started.close()
    }
  })
})

// ---------------------------------------------------------------------------
// 8. 接口兼容与健壮性
// ---------------------------------------------------------------------------

describe('API compatibility and hardening', () => {
  test('core is dimension-agnostic by default (generic small vectors work)', async () => {
    const manager = new SessionManager({
      backend: { name: 'tiny', invoke: async (a) => ({ output: Float64Array.from(a.vector).map((v) => v * 2) }) },
    })
    const r = await manager.submit({ sessionId: 'g', key: 'k', vector: [1, 2, 3] })
    assert.deepEqual(Array.from(r.output), [2, 4, 6])
    const r2 = await manager.submit({ sessionId: 'g', key: 'k', vector: [1, 2, 3] })
    assert.equal(r2.duplicated, true)
  })

  test('function backend returning a bare vector is accepted', async () => {
    const manager = new SessionManager({
      backend: (a: BackendAttempt) => new Float64Array(32).fill(a.attempt),
    })
    const r = await manager.send({ sessionId: 'f', key: 'k', vector: zero64() })
    assert.equal(r.output.length, 32)
    assert.equal(r.output[0], 1)
    // 别名 request / Session.send 同样可用
    const r2 = await manager.getSession('f')!.request({ sessionId: 'f', key: 'k2', vector: zero64() })
    assert.equal(r2.seq, 1)
    assert.equal(manager.latestConfirmedOutput('f')![0], 1)
    assert.equal(manager.snapshot('f')?.cursorKey, 'k2')
    assert.equal(manager.deleteSession('f'), true)
    assert.equal(manager.snapshot('f'), null)
  })

  test('timeout is a retryable failure and same-key retry succeeds', async () => {
    let calls = 0
    const manager = new SessionManager({
      backend: {
        name: 'slow',
        invoke: () =>
          new Promise<BackendResult>((resolve) => {
            calls++
            setTimeout(() => resolve(constantOutput32(6)), 200)
          }),
      },
    })
    await assert.rejects(
      manager.submit({ sessionId: 't', key: 'k', vector: zero64(), timeoutMs: 30 }),
      /timeout after 30ms/,
    )
    assert.equal(manager.getSession('t')!.cursorMeta(), null)
    const retry = await manager.submit({ sessionId: 't', key: 'k', vector: zero64(), timeoutMs: 500 })
    assert.equal(retry.state, 'confirmed')
    assert.equal(retry.output[0], 6)
    assert.equal(calls, 2)
  })

  test('default export and store/orchestrator aliases point at the same implementation', async () => {
    const mod = await import('./session')
    assert.equal(mod.SessionStore, mod.SessionManager)
    assert.equal(mod.SessionOrchestrator, mod.SessionManager)
    assert.equal(typeof mod.createSessionStore, 'function')
    assert.equal(mod.default.SessionManager, mod.SessionManager)
    const m = mod.createSessionStore({ backend: new ScriptedBackend(() => constantOutput32()) })
    assert.ok(m instanceof mod.SessionManager)
    const r = await m.submit({ sessionId: 'a', key: 'k', vector: zero64() })
    assert.equal(r.state, 'confirmed')
  })
})
