/**
 * SessionManager —— 有状态会话层，把“无状态向量请求”组织成“按已确认顺序演进”的会话链。
 *
 * 核心不变量（对应任务验收）：
 *  1. 每个 sessionId 拥有独立的游标 / 逻辑步骤表 / 幂等缓存，会话之间不共享任何可变状态；
 *  2. 一个逻辑步骤 (sessionId, key) 只有在后端成功返回并被提交后才是 confirmed，
 *     会话游标只沿“已确认连续前缀”前进；失败 / 超时 / 非法结果绝不推进状态；
 *  3. 同一逻辑请求的并发重复调用合并到同一个在途尝试（coalesce）；已确认的重复请求
 *     直接回放已确认结果（duplicated），不会再次调用后端、不会二次推进；
 *  4. 失败后的同 key 重试开启新的后端尝试（后端 attempt id 全局唯一，兼容原生服务
 *     “同次运行 id 不得重复”的约束），但逻辑步骤的 seq / 输入依据保持不变；
 *  5. 每个会话只保留有界的已确认结果窗口（LRU）+ 游标，状态占用 O(window)，
 *     管理器侧会话数也有 LRU 上限；
 *  6. 后端调用在会话之间完全并发，状态提交为同步临界区，没有全局串行锁，
 *     因此交错负载下额外开销为 O(1) 次 Map/哈希操作。
 *
 * 后端只需实现 {@link VectorBackend}；仓库内提供：
 *  - {@link ReferenceVectorBackend}：固定 seed=20261209 的双精度参考模型 + 可注入延迟/故障，
 *    用于 Linux/CI 与验收负载（与 native/service 的模型、种子、布局一致）；
 *  - {@link Fp32ModelBackend}：Float32 累加的模型镜像；
 *  - {@link JsonlServiceBackend}：对接 native/service --mode stdin 的真实 JSONL 进程
 *    （需要 macOS/Metal；Linux 上用参考后端即可）。
 */

// ============================================================================
// 基础类型与向量工具
// ============================================================================

/** 任意可按下标读取的数值向量（number[] / Float32Array / Float64Array 等）。 */
export type VectorLike = ArrayLike<number> | Iterable<number>

/** 后端一次无状态调用的描述。id 为本次尝试的全局唯一后端请求 id。 */
export interface BackendAttempt {
  id: string
  sessionId: string
  /** 会话内逻辑步骤的幂等键。 */
  key: string
  /** 逻辑步骤在该会话中的首次提交序号（从 0 开始，永不复用）。 */
  seq: number
  /** 该逻辑步骤的第几次后端尝试（跨调用重试累计）。 */
  attempt: number
  /** 归一化后的输入向量（Float64，仅本层内部使用）。 */
  vector: Float64Array
  signal?: AbortSignal
}

/** 后端返回的向量结果。 */
export interface BackendResult {
  output: VectorLike
  /** 后端自报耗时（可选，仅用于观测）。 */
  latencyMs?: number
}

/** 无状态向量后端：一次调用完成一次 向量 -> 向量 推理，不持有任何会话状态。 */
export interface VectorBackend {
  readonly name: string
  invoke(attempt: BackendAttempt): Promise<BackendResult> | BackendResult
  /** 可选：释放进程/连接资源。 */
  close?(): Promise<void> | void
}

/** 函数式后端：直接接收尝试描述并返回 {output} 或裸向量。 */
export type BackendFunction = (
  attempt: BackendAttempt,
) => Promise<BackendResult | VectorLike> | BackendResult | VectorLike

/** 管理器接受的后端形态：对象后端或函数后端。 */
export type BackendLike = VectorBackend | BackendFunction

/** 把函数式后端包装为 {@link VectorBackend}；对象后端原样返回。 */
export function normalizeBackend(backend: BackendLike): VectorBackend {
  if (typeof backend === 'function') {
    const fn = backend as BackendFunction
    return {
      name: 'function-vector-backend',
      invoke: (attempt: BackendAttempt) => Promise.resolve(fn(attempt)) as Promise<BackendResult>,
    }
  }
  return backend
}

export type SessionErrorCode =
  | 'invalid_vector'
  | 'invalid_backend_result'
  | 'unknown_session'
  | 'key_conflict'
  | 'step_failed'
  | 'timeout'
  | 'aborted'
  | 'backend_error'
  | 'session_closed'

/** 会话层统一错误；retryable 表示同 key 重试是否可能成功。 */
export class SessionError extends Error {
  readonly code: SessionErrorCode
  readonly sessionId?: string
  readonly key?: string
  readonly retryable: boolean
  override readonly cause?: unknown
  constructor(
    message: string,
    init: { code: SessionErrorCode; sessionId?: string; key?: string; retryable?: boolean; cause?: unknown },
  ) {
    super(message)
    this.name = 'SessionError'
    this.code = init.code
    this.sessionId = init.sessionId
    this.key = init.key
    this.retryable = init.retryable ?? false
    if (init.cause !== undefined) this.cause = init.cause
  }
}

export function isSessionError(value: unknown): value is SessionError {
  return value instanceof SessionError
}

/** 把任意向量输入复制为 Float64Array，并做有限值校验。 */
export function toFloat64Vector(input: VectorLike, expectedLength?: number, label = 'vector'): Float64Array {
  const arr = typeof (input as ArrayLike<number>).length === 'number'
    ? (input as ArrayLike<number>)
    : Array.from(input as Iterable<number>)
  const len = arr.length
  if (!Number.isInteger(len) || len <= 0) {
    throw new SessionError(`${label} must be a non-empty vector`, { code: 'invalid_vector', retryable: false })
  }
  if (expectedLength !== undefined && len !== expectedLength) {
    throw new SessionError(`${label} length mismatch: expected ${expectedLength}, got ${len}`, {
      code: 'invalid_vector',
      retryable: false,
    })
  }
  const out = new Float64Array(len)
  for (let i = 0; i < len; i++) {
    const v = Number(arr[i])
    if (!Number.isFinite(v)) {
      throw new SessionError(`${label} contains non-finite value at index ${i}`, {
        code: 'invalid_vector',
        retryable: false,
      })
    }
    out[i] = v
  }
  return out
}

/** 计算向量内容指纹（FNV-1a over Float64 字节 + 长度），用于识别同 key 的不同载荷。 */
export function vectorFingerprint(v: Float64Array): number {
  let h = 0x811c9dc5
  const bytes = new Uint8Array(v.buffer, v.byteOffset, v.byteLength)
  for (let i = 0; i < bytes.length; i++) {
    h ^= bytes[i]
    h = Math.imul(h, 0x01000193)
  }
  return (h ^ Math.imul(v.length, 0x9e3779b9)) >>> 0
}

/** 把后端输出归一化为 Float64Array，并校验维度/有限值。 */
export function normalizeOutput(raw: VectorLike, expectedDim?: number): Float64Array {
  const arr = typeof (raw as ArrayLike<number>).length === 'number'
    ? (raw as ArrayLike<number>)
    : Array.from(raw as Iterable<number>)
  const len = arr.length
  if (expectedDim !== undefined && len !== expectedDim) {
    throw new SessionError(`backend output length mismatch: expected ${expectedDim}, got ${len}`, {
      code: 'invalid_backend_result',
      retryable: true,
    })
  }
  const out = new Float64Array(len)
  for (let i = 0; i < len; i++) {
    const v = Number(arr[i])
    if (!Number.isFinite(v)) {
      throw new SessionError(`backend output contains non-finite value at index ${i}`, {
        code: 'invalid_backend_result',
        retryable: true,
      })
    }
    out[i] = v
  }
  return out
}

// ============================================================================
// 百分位与延迟记录
// ============================================================================

export interface LatencySummary {
  count: number
  meanMs: number
  p50Ms: number
  p95Ms: number
  p99Ms: number
  maxMs: number
  minMs: number
}

export function percentileSorted(sortedAsc: ArrayLike<number>, q: number): number {
  const n = sortedAsc.length
  if (n === 0) return 0
  if (n === 1) return sortedAsc[0]
  // 与 native/service 相同的最近秩定义：index = q*(n-1)，非整数线性插值。
  const pos = Math.min(n - 1, Math.max(0, q * (n - 1)))
  const lo = Math.floor(pos)
  const hi = Math.ceil(pos)
  if (lo === hi) return sortedAsc[lo]
  const frac = pos - lo
  return sortedAsc[lo] * (1 - frac) + sortedAsc[hi] * frac
}

export function summarizeSamples(samples: Iterable<number>): LatencySummary {
  const s = Array.from(samples).filter((x) => Number.isFinite(x) && x >= 0).sort((a, b) => a - b)
  if (s.length === 0) {
    return { count: 0, meanMs: 0, p50Ms: 0, p95Ms: 0, p99Ms: 0, maxMs: 0, minMs: 0 }
  }
  let sum = 0
  for (const x of s) sum += x
  return {
    count: s.length,
    meanMs: sum / s.length,
    p50Ms: percentileSorted(s, 0.5),
    p95Ms: percentileSorted(s, 0.95),
    p99Ms: percentileSorted(s, 0.99),
    maxMs: s[s.length - 1],
    minMs: s[0],
  }
}

/** 有界环形延迟样本记录器（默认保留最近 200k 条，避免长跑内存增长）。 */
export class LatencyRecorder {
  private samples: number[] = []
  constructor(private readonly cap = 200_000) {}
  record(ms: number): void {
    if (!Number.isFinite(ms) || ms < 0) return
    this.samples.push(ms)
    if (this.samples.length > this.cap) this.samples.splice(0, Math.floor(this.cap / 2))
  }
  summary(): LatencySummary {
    return summarizeSamples(this.samples)
  }
  get size(): number {
    return this.samples.length
  }
  reset(): void {
    this.samples.length = 0
  }
}

// ============================================================================
// 固定 seed=20261209 模型（与 native/service、scripts/test-service.py 同一规则）
// ============================================================================

export const ADC_MODEL_SEED = 20261209
export const ADC_INPUT_DIM = 64
export const ADC_OUTPUT_DIM = 32

/** 复现 C++ Input 构造中的 xorshift32 序列（含 64 个被模型输入占位消耗的 a）。 */
export function xorshiftValues(count: number, seed: number = ADC_MODEL_SEED): number[] {
  let state = seed >>> 0
  const values: number[] = []
  for (let i = 0; i < count; i++) {
    state = (state ^ (state << 13)) >>> 0
    state = (state ^ (state >>> 17)) >>> 0
    state = (state ^ (state << 5)) >>> 0
    values.push(((state % 2001) - 1000) / 1000)
  }
  return values
}

export interface SeedModel {
  seed: number
  inputDim: number
  outputDim: number
  /** 权重 b[k*n + c]，长度 64*32。 */
  weights: Float64Array
  bias: Float64Array
}

let cachedSeedModel: SeedModel | undefined

/** 加载固定权重：前 64 个值是 C++ 中 Input.a（形状 1x64 的占位输入），随后 64*32 为 b，最后 32 为 bias。 */
export function seedModel(seed: number = ADC_MODEL_SEED): SeedModel {
  if (seed === ADC_MODEL_SEED && cachedSeedModel) return cachedSeedModel
  const values = xorshiftValues(ADC_INPUT_DIM + ADC_INPUT_DIM * ADC_OUTPUT_DIM + ADC_OUTPUT_DIM, seed)
  const weights = Float64Array.from(values.slice(ADC_INPUT_DIM, ADC_INPUT_DIM + ADC_INPUT_DIM * ADC_OUTPUT_DIM))
  const bias = Float64Array.from(values.slice(ADC_INPUT_DIM + ADC_INPUT_DIM * ADC_OUTPUT_DIM))
  const model: SeedModel = { seed, inputDim: ADC_INPUT_DIM, outputDim: ADC_OUTPUT_DIM, weights, bias }
  if (seed === ADC_MODEL_SEED) cachedSeedModel = model
  return model
}

/**
 * 模型前向：out[n] = ReLU(sum_k x[k] * W[k*32+n] + bias[n])。
 * f32=true 时按 FP32 逐次舍入累加，镜像 Metal/C++ 基线的数值行为；
 * 默认双精度，作为独立参考预言机。
 */
export function modelForward(x: ArrayLike<number>, model: SeedModel = seedModel(), f32 = false): Float64Array {
  const { inputDim: k, outputDim: n, weights, bias } = model
  if (x.length !== k) throw new SessionError(`model expects ${k} inputs, got ${x.length}`, { code: 'invalid_vector' })
  const out = new Float64Array(n)
  const round = f32 ? (v: number) => Math.fround(v) : (v: number) => v
  for (let c = 0; c < n; c++) {
    let acc = 0
    if (f32) acc = Math.fround(acc)
    for (let r = 0; r < k; r++) {
      const prod = f32 ? Math.fround(Math.fround(x[r]) * Math.fround(weights[r * n + c])) : x[r] * weights[r * n + c]
      acc = f32 ? Math.fround(acc + prod) : acc + prod
    }
    const biased = f32 ? Math.fround(acc + Math.fround(bias[c])) : acc + bias[c]
    out[c] = f32 ? Math.fround(Math.max(0, biased)) : Math.max(0, biased)
  }
  return out
}

/**
 * 把 32 维已确认输出投影回 64 维输入（循环重复），用于会话链的下一步输入依据。
 * 这是默认的“输出 -> 下一步输入”接线规则；调用方也可以传入自定义 project。
 */
export function projectRepeat32To64(y: ArrayLike<number>): Float64Array {
  if (y.length === 0) throw new SessionError('cannot project empty output', { code: 'invalid_vector' })
  const x = new Float64Array(ADC_INPUT_DIM)
  for (let k = 0; k < ADC_INPUT_DIM; k++) x[k] = Number(y[k % y.length])
  return x
}

/** 确定性伪随机数（mulberry32），让验收负载可复现。 */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0
  return () => {
    a |= 0
    a = (a + 0x6d2b79f5) | 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

const sleep = (ms: number, signal?: AbortSignal): Promise<void> =>
  new Promise((resolve, reject) => {
    if (ms <= 0) return resolve()
    if (signal?.aborted) return reject(new SessionError('attempt aborted before delay', { code: 'aborted', retryable: false }))
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort)
      resolve()
    }, ms)
    const onAbort = () => {
      clearTimeout(timer)
      reject(new SessionError('attempt aborted', { code: 'aborted', retryable: false }))
    }
    signal?.addEventListener('abort', onAbort, { once: true })
  })

// ============================================================================
// 内置后端
// ============================================================================

/** 可注入故障的后端错误（默认 retryable）。 */
export class BackendFault extends SessionError {
  constructor(message: string, opts: { retryable?: boolean; cause?: unknown } = {}) {
    super(message, { code: 'backend_error', retryable: opts.retryable ?? true, cause: opts.cause })
    this.name = 'BackendFault'
  }
}

export interface MockBackendOptions {
  name?: string
  /** 每次调用的模拟延迟区间（毫秒），或自定义延迟策略。 */
  latencyMs?: { min: number; max: number } | ((a: BackendAttempt) => number | Promise<number>)
  /** 故障策略：返回 true 则本次尝试失败（可用于确定性脚本故障 + 随机故障）。 */
  fault?: (a: BackendAttempt) => boolean | Promise<boolean>
  /** 故障前等待毫秒（默认 0，快速失败以压缩重试负载时长）。 */
  faultDelayMs?: number | ((a: BackendAttempt) => number)
  /** 计算模型：seed-double（默认，独立预言机）/ seed-float32 / identity / 自定义。 */
  compute?: (x: Float64Array, a: BackendAttempt) => VectorLike | Promise<VectorLike>
  rng?: () => number
}

/**
 * 内存模拟向量后端：不依赖 Metal / 子进程，可在任意平台跑交错、重试、p95 验收。
 * 它是无状态的：同样的 (vector) 永远得到同样的结果；延迟与故障只作用于“尝试”。
 */
export class MockVectorBackend implements VectorBackend {
  readonly name: string
  private readonly opts: MockBackendOptions
  private readonly rng: () => number
  readonly invokeLog: BackendAttempt[] = []

  constructor(opts: MockBackendOptions = {}) {
    this.name = opts.name ?? 'mock-vector'
    this.opts = opts
    this.rng = opts.rng ?? mulberry32(0x5e5510)
  }

  async invoke(a: BackendAttempt): Promise<BackendResult> {
    this.invokeLog.push(a)
    const latency =
      typeof this.opts.latencyMs === 'function'
        ? await this.opts.latencyMs(a)
        : this.opts.latencyMs
          ? this.opts.latencyMs.min + this.rng() * (this.opts.latencyMs.max - this.opts.latencyMs.min)
          : 0
    if (latency > 0) await sleep(latency, a.signal)

    const shouldFault = this.opts.fault ? await this.opts.fault(a) : false
    if (shouldFault) {
      const delay =
        typeof this.opts.faultDelayMs === 'function' ? this.opts.faultDelayMs(a) : (this.opts.faultDelayMs ?? 0)
      if (delay > 0) await sleep(delay, a.signal)
      throw new BackendFault(`injected backend failure for ${a.sessionId}/${a.key}#${a.attempt}`)
    }

    const output = this.opts.compute
      ? await this.opts.compute(a.vector, a)
      : modelForward(a.vector, seedModel(), false)
    return { output, latencyMs: latency }
  }
}

/** 双精度固定 seed 模型后端（验收默认；与独立参考链逐位一致）。 */
export class ReferenceVectorBackend extends MockVectorBackend {
  constructor(opts: Omit<MockBackendOptions, 'compute'> = {}) {
    super({ ...opts, name: opts.name ?? 'reference-seed-double', compute: (x) => modelForward(x, seedModel(), false) })
  }
}

/** FP32 累加模型后端（数值行为贴近真实 Metal 服务，容差校验用）。 */
export class Fp32ModelBackend extends MockVectorBackend {
  constructor(opts: Omit<MockBackendOptions, 'compute'> = {}) {
    super({ ...opts, name: opts.name ?? 'seed-fp32', compute: (x) => modelForward(x, seedModel(), true) })
  }
}

// ============================================================================
// 会话状态机
// ============================================================================

export type StepState = 'pending' | 'confirmed' | 'failed'

/** 已提交的确认结果（同时是幂等回放缓存项）。 */
export interface ConfirmedEntry {
  seq: number
  key: string
  output: Float64Array
  fingerprint: number
  inputLength: number
  confirmedAt: number
  backendMs?: number
}

/** 一个逻辑步骤 (session,key) 的完整生命周期记录。 */
export interface StepRecord {
  key: string
  seq: number
  state: StepState
  fingerprint: number
  inputLength: number
  /** 跨调用累计的后端尝试次数。 */
  attempts: number
  createdAt: number
  updatedAt: number
  confirmedAt?: number
  /** 成功提交后的确认项（保留在有界窗口内；窗口淘汰后记录整体删除）。 */
  entry?: ConfirmedEntry
  lastError?: SessionError
  /** 当前在途尝试的共享 Promise（并发重复请求合并到它）。 */
  inflight?: Promise<ConfirmedEntry>
  /** 发起在途尝试的调用方信号对应的控制器。 */
  attemptController?: AbortController
}

export interface SessionCounters {
  submitted: number
  confirmed: number
  failed: number
  duplicates: number
  coalesced: number
  retries: number
  invalid: number
}

export interface SessionUsage {
  sessionId: string
  createdAt: number
  lastUsedAt: number
  nextSeq: number
  cursorSeq: number | null
  cursorKey: string | null
  stateBytes: number
  records: number
  confirmedRetained: number
  pending: number
  failed: number
  counters: SessionCounters
}

export interface SessionEvent {
  type:
    | 'session-created'
    | 'session-closed'
    | 'step-started'
    | 'step-confirmed'
    | 'step-failed'
    | 'duplicate-replayed'
    | 'duplicate-coalesced'
    | 'key-conflict'
    | 'session-evicted'
  sessionId: string
  key?: string
  seq?: number
  attempts?: number
  at: number
  detail?: Record<string, unknown>
}

export interface SessionManagerOptions {
  /** 必需：无状态向量后端（对象或函数均可）。 */
  backend: BackendLike
  /** 期望输入维度；不传则不校验（核心保持通用）。ADC HTTP 网关默认传 64。 */
  inputDim?: number
  /** 期望输出维度；不传则不校验。ADC HTTP 网关默认传 32。 */
  outputDim?: number
  /**
   * 每个会话保留多少个最近已确认结果用于重复请求回放（LRU）。
   * 默认 8；游标始终保留。状态占用 O(duplicateWindow * outputDim)。
   */
  duplicateWindow?: number
  /** 管理器最多保留多少个会话（LRU 淘汰）；默认 512。 */
  maxSessions?: number
  /** 空闲会话 TTL 毫秒；0（默认）表示不按时间淘汰，可用 evictIdle 手动清扫。 */
  sessionTtlMs?: number
  /** 单次后端尝试超时毫秒；0（默认）不超时。 */
  requestTimeoutMs?: number
  /** 单次 submit 调用内部自动重试次数（含首次）；默认 1，即重试由调用方以同 key 发起。 */
  maxAttempts?: number
  /** 内部重试退避：固定毫秒或按已用尝试次数返回；默认 0（立即重试，避免推高 p95）。 */
  retryBackoffMs?: number | ((completedAttempts: number) => number)
  /** advance 在调用方未给向量时，如何从游标输出构造下一步输入；默认循环投影 32->64。 */
  projectOutput?: (output: ArrayLike<number>, ctx: { sessionId: string; key: string; seq: number }) => VectorLike
  /** 延迟记录器（可注入共享实例）。 */
  recorder?: LatencyRecorder
  /** 时钟（毫秒），默认 performance.now。 */
  now?: () => number
  /** 时间戳时钟，默认 Date.now。 */
  wallNow?: () => number
  /** submit 到未知会话时是否自动创建；默认 true。 */
  autoCreateSession?: boolean
  /** 事件回调（监听器异常不影响状态机）。 */
  onEvent?: (event: SessionEvent) => void
}

/** submit 的输入请求。id 是 key 的别名（贴合原生服务 {"id","vector"} 协议习惯）。 */
export interface SubmitRequest {
  sessionId: string
  /** 逻辑步骤幂等键；同会话同 key 即同一逻辑请求。缺省生成 step-<seq>。 */
  key?: string
  /** key 的别名。 */
  id?: string
  vector: VectorLike
  /** 调用方取消信号（只取消该次等待；共享在途尝试由发起调用的信号/超时控制）。 */
  signal?: AbortSignal
  /** 覆盖管理器的单次调用自动尝试数。 */
  maxAttempts?: number
  /** 覆盖单次尝试超时。 */
  timeoutMs?: number
  /**
   * 可选输入依据守卫：声明本向量是从哪个 cursorSeq 的已确认输出构造的。
   * 提交时若会话游标连续前缀已超过该 seq，则拒绝（basis_stale），
   * 防止调用方持有旧依据误推进。正常链式流程不传即可。
   */
  basisSeq?: number
}

/** submit 的成功结果。 */
export interface SubmitResult {
  ok: true
  sessionId: string
  key: string
  seq: number
  /** 本次确认的输出（管理器内部为 Float64Array，调用方可只读使用）。 */
  output: Float64Array
  state: 'confirmed'
  /** true = 命中已确认缓存，未调用后端。 */
  duplicated: boolean
  /** true = 合并到了其他并发调用发起的在途尝试。 */
  coalesced: boolean
  /** 该逻辑步骤累计后端尝试次数。 */
  attempts: number
  /** 该次调用观测到的端到端等待毫秒。 */
  latencyMs: number
  /** 胜出尝试的后端耗时（若有）。 */
  backendMs?: number
  confirmedAt: number
  basisSeq?: number
}

interface NormalizedSubmit {
  sessionId: string
  key: string
  vector: Float64Array
  fingerprint: number
  signal?: AbortSignal
  maxAttempts: number
  timeoutMs: number
  basisSeq?: number
  tStart: number
}

let managerBackendSeq = 0

/**
 * 单个会话：独立的序号空间、游标、步骤表与有界确认窗口。
 * 不直接持有后端；所有尝试通过所属 {@link SessionManager} 发起。
 */
export class Session {
  readonly id: string
  readonly createdAt: number
  lastUsedAt: number
  /** 下一个逻辑步骤 seq。 */
  private nextSeqValue = 0
  /** 连续已确认前缀的游标（最高 contiguous seq）；无确认时为 null。 */
  cursorEntry: ConfirmedEntry | null = null
  /** seq -> 已完成但前驱尚未提交的确认项（严格顺序提交用）。 */
  private readonly outOfOrder = new Map<number, ConfirmedEntry>()
  /** key -> 步骤记录（确认输出在窗口淘汰后整条删除，因此本表有界）。 */
  readonly records = new Map<string, StepRecord>()
  readonly counters: SessionCounters = {
    submitted: 0,
    confirmed: 0,
    failed: 0,
    duplicates: 0,
    coalesced: 0,
    retries: 0,
    invalid: 0,
  }
  closed = false

  constructor(id: string, createdAt: number, private readonly manager: SessionManager) {
    this.id = id
    // createdAt / lastUsedAt 统一使用单调时钟（manager.now），供 LRU/TTL 比较。
    this.createdAt = createdAt
    this.lastUsedAt = createdAt
  }

  get nextSeq(): number {
    return this.nextSeqValue
  }

  touch(now: number): void {
    this.lastUsedAt = now
  }

  /** 会话当前游标快照（不含输出向量；输出用 {@link cursorOutput}）。 */
  cursorMeta(): { seq: number; key: string; confirmedAt: number } | null {
    const c = this.cursorEntry
    return c ? { seq: c.seq, key: c.key, confirmedAt: c.confirmedAt } : null
  }

  cursorOutput(): Float64Array | null {
    return this.cursorEntry ? Float64Array.from(this.cursorEntry.output) : null
  }

  getRecord(key: string): StepRecord | undefined {
    return this.records.get(key)
  }

  usage(now: number = Date.now()): SessionUsage {
    let stateBytes = 0
    let confirmedRetained = 0
    let pending = 0
    let failed = 0
    for (const r of this.records.values()) {
      stateBytes += 72 + r.key.length * 3
      if (r.entry) {
        stateBytes += r.entry.output.byteLength + 48
        confirmedRetained++
      }
      if (r.lastError) stateBytes += Math.min(r.lastError.message.length, 256) * 2
      if (r.state === 'pending') pending++
      else if (r.state === 'failed') failed++
    }
    stateBytes += this.records.size * 24 + 128 // Map 槽位与会话固定开销估算
    return {
      sessionId: this.id,
      createdAt: this.createdAt,
      lastUsedAt: this.lastUsedAt || now,
      nextSeq: this.nextSeqValue,
      cursorSeq: this.cursorEntry?.seq ?? null,
      cursorKey: this.cursorEntry?.key ?? null,
      stateBytes,
      records: this.records.size,
      confirmedRetained,
      pending,
      failed,
      counters: { ...this.counters },
    }
  }

  /**
   * 提交一个逻辑请求。这是状态机入口；同步前缀内完成登记/合并决策，
   * 保证同一 tick 内的并发重复调用一定合并到同一条记录。
   */
  async submit(raw: SubmitRequest): Promise<SubmitResult> {
    const m = this.manager
    const cfg = m.options
    const nowMs = m.now()
    this.touch(nowMs)
    this.counters.submitted++

    const key = raw.key ?? raw.id ?? `step-${this.nextSeqValue}`
    if (typeof key !== 'string' || key.length === 0 || key.length > 200) {
      this.counters.invalid++
      throw new SessionError('session step key must be a non-empty string of at most 200 chars', {
        code: 'invalid_vector',
        sessionId: this.id,
      })
    }

    // 1) 输入校验（失败不登记、不推进）。
    let vector: Float64Array
    try {
      vector = toFloat64Vector(raw.vector, cfg.inputDim, `session ${this.id} step ${key} vector`)
    } catch (e) {
      this.counters.invalid++
      throw e
    }
    const fingerprint = vectorFingerprint(vector)

    // 2) basis 守卫：调用方声明的输入依据不能落后于当前已确认游标。
    if (raw.basisSeq !== undefined && this.cursorEntry && raw.basisSeq < this.cursorEntry.seq) {
      throw new SessionError(
        `stale input basis: request built from cursor seq ${raw.basisSeq}, session ${this.id} has confirmed through seq ${this.cursorEntry.seq}`,
        { code: 'key_conflict', sessionId: this.id, key, retryable: false },
      )
    }

    const normalized: NormalizedSubmit = {
      sessionId: this.id,
      key,
      vector,
      fingerprint,
      signal: raw.signal,
      maxAttempts: raw.maxAttempts ?? cfg.maxAttempts ?? 1,
      timeoutMs: raw.timeoutMs ?? cfg.requestTimeoutMs ?? 0,
      basisSeq: raw.basisSeq,
      tStart: nowMs,
    }

    const existing = this.records.get(key)

    // 3) 已确认：同载荷直接回放；不同载荷判定为同 key 冲突（防止误用状态）。
    if (existing && existing.state === 'confirmed' && existing.entry) {
      if (existing.fingerprint !== fingerprint || existing.inputLength !== vector.length) {
        this.counters.invalid++
        m.emit({ type: 'key-conflict', sessionId: this.id, key, at: m.wallNow(), detail: { reason: 'confirmed payload mismatch' } })
        throw new SessionError(
          `duplicate key ${key} in session ${this.id} carries a different vector than the confirmed request`,
          { code: 'key_conflict', sessionId: this.id, key, retryable: false },
        )
      }
      this.counters.duplicates++
      m.emit({ type: 'duplicate-replayed', sessionId: this.id, key, seq: existing.seq, at: m.wallNow() })
      return this.toResult(existing.entry, { duplicated: true, coalesced: false, attempts: existing.attempts, latencyMs: m.now() - normalized.tStart, basisSeq: raw.basisSeq })
    }

    // 4) 在途：合并到共享尝试；载荷不一致直接冲突。
    if (existing && existing.state === 'pending' && existing.inflight) {
      if (existing.fingerprint !== fingerprint || existing.inputLength !== vector.length) {
        this.counters.invalid++
        m.emit({ type: 'key-conflict', sessionId: this.id, key, at: m.wallNow(), detail: { reason: 'pending payload mismatch' } })
        throw new SessionError(
          `duplicate key ${key} in session ${this.id} is already in flight with a different vector`,
          { code: 'key_conflict', sessionId: this.id, key, retryable: false },
        )
      }
      this.counters.coalesced++
      m.emit({ type: 'duplicate-coalesced', sessionId: this.id, key, seq: existing.seq, at: m.wallNow() })
      const entry = await this.waitForEntry(existing.inflight, raw.signal, this.id, key)
      return this.toResult(entry, {
        duplicated: false,
        coalesced: true,
        attempts: existing.attempts,
        latencyMs: m.now() - normalized.tStart,
        basisSeq: raw.basisSeq,
      })
    }

    // 5) 失败后的同 key 重试，或全新步骤：登记/复用记录并启动尝试。
    let record: StepRecord
    let isRetry = false
    if (existing && existing.state === 'failed') {
      if (existing.fingerprint !== fingerprint || existing.inputLength !== vector.length) {
        this.counters.invalid++
        m.emit({ type: 'key-conflict', sessionId: this.id, key, at: m.wallNow(), detail: { reason: 'retry payload mismatch' } })
        throw new SessionError(
          `retry key ${key} in session ${this.id} carries a different vector than the failed request`,
          { code: 'key_conflict', sessionId: this.id, key, retryable: false },
        )
      }
      record = existing
      isRetry = true
      this.counters.retries++
    } else {
      record = {
        key,
        seq: this.nextSeqValue++,
        state: 'pending',
        fingerprint,
        inputLength: vector.length,
        attempts: 0,
        createdAt: m.wallNow(),
        updatedAt: m.wallNow(),
      }
      this.records.set(key, record)
      m.emit({ type: 'step-started', sessionId: this.id, key, seq: record.seq, at: m.wallNow() })
    }

    record.fingerprint = fingerprint
    record.inputLength = vector.length
    record.state = 'pending'
    record.lastError = undefined
    record.updatedAt = m.wallNow()

    const inflight = this.runAttempts(record, normalized)
    record.inflight = inflight
    // 避免极端情况下无人 await 时的 unhandled rejection（发起调用一定会 await）。
    inflight.catch(() => {})

    const entry = await this.waitForEntry(inflight, raw.signal, this.id, key)
    return this.toResult(entry, {
      duplicated: false,
      coalesced: false,
      attempts: record.attempts,
      latencyMs: m.now() - normalized.tStart,
      basisSeq: raw.basisSeq,
    })
  }

  /** 链式推进：未显式给向量时，用本会话游标输出经 projectOutput 构造下一步输入。 */
  async advance(req: Omit<SubmitRequest, 'vector'> & { vector?: VectorLike }): Promise<SubmitResult> {
    const m = this.manager
    let vector = req.vector
    if (vector === undefined) {
      const cursor = this.cursorEntry
      if (!cursor) {
        throw new SessionError(`session ${this.id} has no confirmed output yet; provide an initial vector`, {
          code: 'invalid_vector',
          sessionId: this.id,
          retryable: false,
        })
      }
      const key = req.key ?? req.id ?? `step-${this.nextSeqValue}`
      const projected = m.options.projectOutput
        ? m.options.projectOutput(cursor.output, { sessionId: this.id, key, seq: cursor.seq + 1 })
        : projectRepeat32To64(cursor.output)
      vector = projected
    }
    return this.submit({ ...req, vector })
  }

  /** {@link submit} 的别名（贴合 “send a request” 命名习惯）。 */
  send(req: SubmitRequest): Promise<SubmitResult> {
    return this.submit(req)
  }

  /** {@link submit} 的别名。 */
  request(req: SubmitRequest): Promise<SubmitResult> {
    return this.submit(req)
  }

  /** 最新已确认游标输出的副本（无确认时 null）。 */
  latestOutput(): Float64Array | null {
    return this.cursorOutput()
  }

  private toResult(
    entry: ConfirmedEntry,
    flags: { duplicated: boolean; coalesced: boolean; attempts: number; latencyMs: number; basisSeq?: number },
  ): SubmitResult {
    return {
      ok: true,
      sessionId: this.id,
      key: entry.key,
      seq: entry.seq,
      output: Float64Array.from(entry.output),
      state: 'confirmed',
      duplicated: flags.duplicated,
      coalesced: flags.coalesced,
      attempts: flags.attempts,
      latencyMs: flags.latencyMs,
      backendMs: entry.backendMs,
      confirmedAt: entry.confirmedAt,
      basisSeq: flags.basisSeq,
    }
  }

  private waitForEntry(
    inflight: Promise<ConfirmedEntry>,
    signal: AbortSignal | undefined,
    sessionId: string,
    key: string,
  ): Promise<ConfirmedEntry> {
    if (!signal) return inflight
    if (signal.aborted) {
      return Promise.reject(new SessionError(`call aborted while waiting for ${sessionId}/${key}`, { code: 'aborted', sessionId, key }))
    }
    return new Promise<ConfirmedEntry>((resolve, reject) => {
      const onAbort = () => {
        signal.removeEventListener('abort', onAbort)
        reject(new SessionError(`call aborted while waiting for ${sessionId}/${key}`, { code: 'aborted', sessionId, key }))
      }
      signal.addEventListener('abort', onAbort, { once: true })
      inflight.then(
        (v) => {
          signal.removeEventListener('abort', onAbort)
          resolve(v)
        },
        (e) => {
          signal.removeEventListener('abort', onAbort)
          reject(e)
        },
      )
    })
  }

  /** 执行一个逻辑步骤的全部尝试（含单次调用内自动重试），成功则提交，失败则置 failed。 */
  private async runAttempts(record: StepRecord, norm: NormalizedSubmit): Promise<ConfirmedEntry> {
    const m = this.manager
    const cfg = m.options
    let lastError: SessionError | undefined

    for (let round = 0; round < norm.maxAttempts; round++) {
      if (round > 0) {
        const backoff = typeof cfg.retryBackoffMs === 'function' ? cfg.retryBackoffMs(round) : (cfg.retryBackoffMs ?? 0)
        if (backoff > 0) await sleep(backoff)
      }

      record.attempts += 1
      const attemptNo = record.attempts
      const safeSessionId = this.id.replace(/[^A-Za-z0-9_-]/g, '_').slice(0, 24)
      const attemptId = `att-${++managerBackendSeq}-${safeSessionId}-${record.seq}-${attemptNo}`
      const controller = new AbortController()
      record.attemptController = controller
      const onCallerAbort = () => controller.abort(norm.signal?.reason)
      norm.signal?.addEventListener('abort', onCallerAbort, { once: true })

      // 超时竞赛：即使后端不响应 AbortSignal，超时也会让本次尝试以可重试 timeout 失败。
      let timer: ReturnType<typeof setTimeout> | undefined
      let rejectTimeout: ((e: SessionError) => void) | undefined
      const timeoutPromise =
        norm.timeoutMs > 0
          ? new Promise<never>((_, reject) => {
              rejectTimeout = reject
              timer = setTimeout(() => {
                controller.abort()
                reject(new SessionError(`attempt timeout after ${norm.timeoutMs}ms`, { code: 'timeout', sessionId: this.id, key: record.key, retryable: true }))
              }, norm.timeoutMs)
            })
          : undefined

      const t0 = m.now()
      try {
        const attempt: BackendAttempt = {
          id: attemptId,
          sessionId: this.id,
          key: record.key,
          seq: record.seq,
          attempt: attemptNo,
          vector: norm.vector,
          signal: controller.signal,
        }
        const backendPromise = Promise.resolve(cfg.backend.invoke(attempt))
        const result: BackendResult | VectorLike = timeoutPromise
          ? (await Promise.race([backendPromise, timeoutPromise])) as BackendResult
          : await backendPromise
        if (timer) clearTimeout(timer)
        norm.signal?.removeEventListener('abort', onCallerAbort)

        // 兼容简化后端：可直接返回向量（数组/TypedArray/可迭代）或 { output }。
        const resultRecord = result as unknown as Record<string, unknown> | null
        const rawOutput: VectorLike =
          result && typeof result === 'object' && !Array.isArray(result) && resultRecord && 'output' in resultRecord
            ? (result as BackendResult).output
            : (result as unknown as VectorLike)
        const output = normalizeOutput(rawOutput, cfg.outputDim)
        const backendMs = m.now() - t0

        return this.commit(record, output, backendMs)
      } catch (e) {
        if (timer) clearTimeout(timer)
        norm.signal?.removeEventListener('abort', onCallerAbort)
        if (rejectTimeout) rejectTimeout = undefined
        lastError = toSessionError(e, this.id, record.key, attemptNo)
        record.lastError = lastError
        m.emit({
          type: 'step-failed',
          sessionId: this.id,
          key: record.key,
          seq: record.seq,
          attempts: attemptNo,
          at: m.wallNow(),
          detail: { code: lastError.code, retryable: lastError.retryable, round },
        })
        // 不可重试或已到最后一轮：结束本逻辑步骤（状态停留 failed，游标不动）。
        if (!lastError.retryable || round + 1 >= norm.maxAttempts) break
      }
    }

    record.state = 'failed'
    record.updatedAt = m.wallNow()
    this.counters.failed++
    throw lastError ?? new SessionError(`step ${record.key} failed without error`, { code: 'step_failed', sessionId: this.id, key: record.key, retryable: true })
  }

  /** 成功提交：标记记录、按连续顺序推进游标、维护有界确认窗口。同步临界区。 */
  private commit(record: StepRecord, output: Float64Array, backendMs: number): ConfirmedEntry {
    const m = this.manager
    const entry: ConfirmedEntry = {
      seq: record.seq,
      key: record.key,
      output,
      fingerprint: record.fingerprint,
      inputLength: record.inputLength,
      confirmedAt: m.wallNow(),
      backendMs,
    }
    record.state = 'confirmed'
    record.entry = entry
    record.confirmedAt = entry.confirmedAt
    record.updatedAt = entry.confirmedAt
    record.inflight = undefined
    record.attemptController = undefined

    this.outOfOrder.set(record.seq, entry)
    this.drainContiguous()

    this.counters.confirmed++
    m.emit({ type: 'step-confirmed', sessionId: this.id, key: record.key, seq: record.seq, attempts: record.attempts, at: entry.confirmedAt, detail: { backendMs } })

    this.compactConfirmedWindow()
    return entry
  }

  /** 从 seq=-1 开始排空连续确认前缀，更新游标。 */
  private drainContiguous(): void {
    let nextSeq = this.cursorEntry ? this.cursorEntry.seq + 1 : 0
    for (;;) {
      const entry = this.outOfOrder.get(nextSeq)
      if (!entry) break
      this.cursorEntry = entry
      this.outOfOrder.delete(nextSeq)
      nextSeq++
    }
  }

  /**
   * 有界确认窗口：仅保留最近 duplicateWindow 个带输出的确认记录，
   * 游标记录始终保留；超量时删除最旧记录（连同其幂等缓存），保证每会话状态 O(window)。
   */
  private compactConfirmedWindow(): void {
    const window = Math.max(1, this.manager.options.duplicateWindow ?? 8)
    const confirmed = [...this.records.values()].filter((r) => r.state === 'confirmed' && r.entry)
    if (confirmed.length <= window) return
    const cursorKey = this.cursorEntry?.key
    confirmed.sort((a, b) => a.seq - b.seq)
    let excess = confirmed.length - window
    for (const r of confirmed) {
      if (excess <= 0) break
      if (r.key === cursorKey) continue // 游标输出是下一步输入依据，必须保留
      this.records.delete(r.key)
      excess--
    }
  }

  /** 关闭会话：标记关闭并丢弃状态（在途尝试的 Promise 仍会结算给调用方）。 */
  dispose(): void {
    this.closed = true
    this.records.clear()
    this.outOfOrder.clear()
    this.cursorEntry = null
  }
}

function toSessionError(e: unknown, sessionId: string, key: string, attempt: number): SessionError {
  if (e instanceof SessionError) {
    return e.sessionId ? e : new SessionError(e.message, { code: e.code, sessionId, key, retryable: e.retryable, cause: e.cause ?? e })
  }
  const aborted = e instanceof Error && /abort/i.test(e.message)
  return new SessionError(`backend attempt ${attempt} failed: ${e instanceof Error ? e.message : String(e)}`, {
    code: aborted ? 'aborted' : 'backend_error',
    sessionId,
    key,
    retryable: !aborted,
    cause: e,
  })
}

// ============================================================================
// SessionManager —— 多会话注册表 + 门面
// ============================================================================

export interface ManagerMetrics {
  latency: LatencySummary
  sessions: number
  totalSubmitted: number
  totalConfirmed: number
  totalFailed: number
  totalDuplicates: number
  totalCoalesced: number
  totalRetries: number
}

/** 归一化后的管理器配置（所有可选值都有默认）。 */
export interface ResolvedSessionOptions {
  backend: VectorBackend
  /** undefined 表示不校验维度。 */
  inputDim?: number
  outputDim?: number
  duplicateWindow: number
  maxSessions: number
  sessionTtlMs: number
  requestTimeoutMs: number
  maxAttempts: number
  retryBackoffMs: number | ((completedAttempts: number) => number)
  autoCreateSession: boolean
  projectOutput?: (output: ArrayLike<number>, ctx: { sessionId: string; key: string; seq: number }) => VectorLike
  recorder?: LatencyRecorder
  now?: () => number
  wallNow?: () => number
  onEvent?: (event: SessionEvent) => void
}

/**
 * 会话管理器：独立会话的创建 / 查找 / LRU 淘汰 / 用量统计，以及 submit 门面。
 * 所有会话共享一个无状态后端；会话之间不共享任何可变状态。
 */
export class SessionManager {
  readonly options: ResolvedSessionOptions
  readonly recorder: LatencyRecorder
  private readonly sessionsMap = new Map<string, Session>()
  private sessionCounter = 0
  private readonly eventListener?: (e: SessionEvent) => void
  private readonly nowFn: () => number
  private readonly wallNowFn: () => number

  constructor(options: SessionManagerOptions) {
    if (!options || !options.backend) throw new SessionError('SessionManager requires a VectorBackend', { code: 'backend_error' })
    const backend = normalizeBackend(options.backend)
    this.nowFn = options.now ?? (() => performance.now())
    this.wallNowFn = options.wallNow ?? (() => Date.now())
    this.recorder = options.recorder ?? new LatencyRecorder()
    this.eventListener = options.onEvent
    this.options = {
      backend,
      ...(options.inputDim !== undefined ? { inputDim: options.inputDim } : {}),
      ...(options.outputDim !== undefined ? { outputDim: options.outputDim } : {}),
      duplicateWindow: options.duplicateWindow ?? 8,
      maxSessions: options.maxSessions ?? 512,
      sessionTtlMs: options.sessionTtlMs ?? 0,
      requestTimeoutMs: options.requestTimeoutMs ?? 0,
      maxAttempts: options.maxAttempts ?? 1,
      retryBackoffMs: options.retryBackoffMs ?? 0,
      autoCreateSession: options.autoCreateSession ?? true,
      ...(options.projectOutput ? { projectOutput: options.projectOutput } : {}),
      ...(options.recorder ? { recorder: options.recorder } : {}),
      ...(options.now ? { now: options.now } : {}),
      ...(options.wallNow ? { wallNow: options.wallNow } : {}),
      ...(options.onEvent ? { onEvent: options.onEvent } : {}),
    }
  }

  now(): number {
    return this.nowFn()
  }
  wallNow(): number {
    return this.wallNowFn()
  }

  emit(event: SessionEvent): void {
    if (!this.eventListener) return
    try {
      this.eventListener(event)
    } catch {
      /* 监听器异常不得影响状态机 */
    }
  }

  /** 创建会话；指定已存在 id 时返回既有会话（幂等）。 */
  createSession(sessionId?: string): Session {
    const id = sessionId ?? `sess-${++this.sessionCounter}-${(this.wallNowFn() % 1_000_000).toString(36)}${Math.random().toString(36).slice(2, 8)}`
    const existing = this.sessionsMap.get(id)
    if (existing) return existing
    if (this.sessionsMap.size >= this.options.maxSessions) this.evictLru()
    const session = new Session(id, this.nowFn(), this)
    this.sessionsMap.set(id, session)
    this.emit({ type: 'session-created', sessionId: id, at: this.wallNowFn() })
    return session
  }

  getSession(sessionId: string): Session | undefined {
    const s = this.sessionsMap.get(sessionId)
    if (s) s.touch(this.nowFn())
    return s
  }

  requireSession(sessionId: string): Session {
    const s = this.getSession(sessionId)
    if (!s) throw new SessionError(`unknown session ${sessionId}`, { code: 'unknown_session', sessionId })
    return s
  }

  sessionIds(): string[] {
    return [...this.sessionsMap.keys()]
  }

  listSessions(): Session[] {
    return [...this.sessionsMap.values()]
  }

  /** 关闭并删除会话；返回是否存在。 */
  closeSession(sessionId: string): boolean {
    const s = this.sessionsMap.get(sessionId)
    if (!s) return false
    s.dispose()
    this.sessionsMap.delete(sessionId)
    this.emit({ type: 'session-closed', sessionId, at: this.wallNowFn() })
    return true
  }

  closeAll(): void {
    for (const id of [...this.sessionsMap.keys()]) this.closeSession(id)
  }

  /** 按 LRU 淘汰最久未使用的会话（保留刚 touch 的）。 */
  private evictLru(): void {
    let oldestId: string | undefined
    let oldestUsed = Infinity
    for (const [id, s] of this.sessionsMap) {
      if (s.lastUsedAt < oldestUsed) {
        oldestUsed = s.lastUsedAt
        oldestId = id
      }
    }
    if (oldestId !== undefined) {
      const s = this.sessionsMap.get(oldestId)
      s?.dispose()
      this.sessionsMap.delete(oldestId)
      this.emit({ type: 'session-evicted', sessionId: oldestId, at: this.wallNowFn() })
    }
  }

  /** 清扫超过 ttlMs 未活动的空闲会话；返回被淘汰的 id 列表。 */
  evictIdle(ttlMs: number = this.options.sessionTtlMs): string[] {
    if (ttlMs <= 0) return []
    const now = this.nowFn()
    const evicted: string[] = []
    for (const [id, s] of this.sessionsMap) {
      if (now - s.lastUsedAt > ttlMs) {
        s.dispose()
        this.sessionsMap.delete(id)
        evicted.push(id)
        this.emit({ type: 'session-evicted', sessionId: id, at: this.wallNowFn(), detail: { reason: 'ttl' } })
      }
    }
    return evicted
  }

  /** 某会话的状态占用估算（字节）；会话不存在返回 null。 */
  sessionStateBytes(sessionId: string): number | null {
    return this.sessionsMap.get(sessionId)?.usage().stateBytes ?? null
  }

  /** 全部会话的用量快照。 */
  usage(): SessionUsage[] {
    return [...this.sessionsMap.values()].map((s) => s.usage())
  }

  /** 聚合指标（含逐请求延迟分布与各计数器）。 */
  metrics(): ManagerMetrics {
    let submitted = 0
    let confirmed = 0
    let failed = 0
    let duplicates = 0
    let coalesced = 0
    let retries = 0
    for (const s of this.sessionsMap.values()) {
      submitted += s.counters.submitted
      confirmed += s.counters.confirmed
      failed += s.counters.failed
      duplicates += s.counters.duplicates
      coalesced += s.counters.coalesced
      retries += s.counters.retries
    }
    return {
      latency: this.recorder.summary(),
      sessions: this.sessionsMap.size,
      totalSubmitted: submitted,
      totalConfirmed: confirmed,
      totalFailed: failed,
      totalDuplicates: duplicates,
      totalCoalesced: coalesced,
      totalRetries: retries,
    }
  }

  /**
   * 提交请求到指定会话（管理器门面）。延迟样本在管理器边界记录，
   * 成功与失败调用都计入（验收可分别统计）。
   */
  async submit(req: SubmitRequest): Promise<SubmitResult> {
    let session = this.sessionsMap.get(req.sessionId)
    if (!session) {
      if (this.options.autoCreateSession) session = this.createSession(req.sessionId)
      else throw new SessionError(`unknown session ${req.sessionId}`, { code: 'unknown_session', sessionId: req.sessionId })
    }
    const t0 = this.nowFn()
    try {
      const result = await session.submit(req)
      this.recorder.record(this.nowFn() - t0)
      return result
    } catch (e) {
      this.recorder.record(this.nowFn() - t0)
      throw e
    }
  }

  /** 链式推进门面，见 {@link Session.advance}。 */
  async advance(req: Omit<SubmitRequest, 'vector'> & { vector?: VectorLike }): Promise<SubmitResult> {
    let session = this.sessionsMap.get(req.sessionId)
    if (!session) {
      if (this.options.autoCreateSession) session = this.createSession(req.sessionId)
      else throw new SessionError(`unknown session ${req.sessionId}`, { code: 'unknown_session', sessionId: req.sessionId })
    }
    const t0 = this.nowFn()
    try {
      const result = await session.advance(req)
      this.recorder.record(this.nowFn() - t0)
      return result
    } catch (e) {
      this.recorder.record(this.nowFn() - t0)
      throw e
    }
  }

  /** {@link submit} 的别名。 */
  send(req: SubmitRequest): Promise<SubmitResult> {
    return this.submit(req)
  }

  /** {@link submit} 的别名。 */
  request(req: SubmitRequest): Promise<SubmitResult> {
    return this.submit(req)
  }

  /** 关闭并删除会话（{@link closeSession} 的别名）。 */
  deleteSession(sessionId: string): boolean {
    return this.closeSession(sessionId)
  }

  /** 会话用量快照；不存在返回 null。 */
  snapshot(sessionId: string): SessionUsage | null {
    return this.sessionsMap.get(sessionId)?.usage() ?? null
  }

  /** 某会话最新已确认输出的副本；会话不存在或尚无确认返回 null。 */
  latestConfirmedOutput(sessionId: string): Float64Array | null {
    return this.sessionsMap.get(sessionId)?.cursorOutput() ?? null
  }

  async closeBackend(): Promise<void> {
    await this.options.backend.close?.()
  }
}

/** 工厂函数（语义同 new SessionManager）。 */
export function createSessionManager(options: SessionManagerOptions): SessionManager {
  return new SessionManager(options)
}

/** 工厂别名（store 命名习惯）。 */
export function createSessionStore(options: SessionManagerOptions): SessionManager {
  return new SessionManager(options)
}

/** 别名，便于按 “store / orchestrator” 命名习惯引用同一实现。 */
export const SessionStore = SessionManager
export const SessionOrchestrator = SessionManager

/** 步骤状态的对外别名。 */
export type SessionStatus = StepState

// ============================================================================
// 高层链式运行器（正确接线示范 + 验收/调用方直接使用）
// ============================================================================

export interface ChainStepReport {
  index: number
  key: string
  result: SubmitResult
  /** 该步是否经过调用方内部自动重试。 */
  internalAttempts: number
}

export interface ChainReport {
  sessionId: string
  steps: ChainStepReport[]
  finalOutput: Float64Array
  totalLatencyMs: number
}

export interface RunChainOptions {
  /** 步骤数。 */
  steps: number
  /** 初始 64 维向量。 */
  initial: VectorLike
  /** key 前缀，默认 chain-；实际 key 为 `${prefix}${i}`，重试时保持稳定。 */
  keyPrefix?: string
  /** 每步内部自动尝试数（默认用管理器配置）。 */
  maxAttempts?: number
  /** 自定义 输出->下一步输入 接线；默认循环投影 32->64。 */
  project?: (output: Float64Array, index: number) => VectorLike
  signal?: AbortSignal
  /** 每步完成回调（可用于收集逐步骤结果）。 */
  onStep?: (report: ChainStepReport) => void
}

/**
 * 在一个会话中顺序运行一条链：第 0 步使用 initial；之后每一步的输入都来自
 * 上一步“已确认”的输出（经 project）。任一步在所有尝试后失败则抛出，
 * 会话游标停在最后一个已确认步骤，可用同 key 重试续跑。
 */
export async function runSessionChain(manager: SessionManager, sessionId: string, opts: RunChainOptions): Promise<ChainReport> {
  const keyPrefix = opts.keyPrefix ?? 'chain-'
  const project = opts.project ?? ((y: Float64Array) => projectRepeat32To64(y))
  const steps: ChainStepReport[] = []
  const t0 = manager.now()
  let basis: VectorLike = opts.initial
  let lastOutput: Float64Array | null = null

  for (let i = 0; i < opts.steps; i++) {
    const key = `${keyPrefix}${i}`
    const result = await manager.submit({
      sessionId,
      key,
      vector: basis,
      maxAttempts: opts.maxAttempts,
      signal: opts.signal,
    })
    const report: ChainStepReport = { index: i, key, result, internalAttempts: result.attempts }
    steps.push(report)
    opts.onStep?.(report)
    lastOutput = result.output
    if (i + 1 < opts.steps) basis = project(result.output, i)
  }

  return {
    sessionId,
    steps,
    finalOutput: Float64Array.from(lastOutput!),
    totalLatencyMs: manager.now() - t0,
  }
}

// ============================================================================
// 真实 native/service JSONL 后端（macOS/Metal；Linux 上构造可用但启动会失败）
// ============================================================================

export interface JsonlServiceBackendOptions {
  /** 可执行文件路径，默认 <repo>/native/service（按 cwd 解析为 native/service）。 */
  command?: string
  args?: string[]
  /** 启动等待超时毫秒。 */
  startTimeoutMs?: number
  /** 单次请求等待响应超时毫秒（默认 30000）。 */
  responseTimeoutMs?: number
  /** 子进程 stderr 回调。 */
  onStderr?: (line: string) => void
}

interface PendingJsonl {
  resolve: (r: BackendResult) => void
  reject: (e: SessionError) => void
  timer?: ReturnType<typeof setTimeout>
}

/**
 * 以 JSONL 方式对接 `native/service --mode stdin`：
 * 每行发送 {"id","vector"}，按响应中的 id 关联 result/reject/failure。
 * 每次逻辑尝试使用全局唯一 id，规避服务端“同次运行 id 不得重复”。
 */
export class JsonlServiceBackend implements VectorBackend {
  readonly name = 'native-jsonl-service'
  private child?: import('node:child_process').ChildProcessWithoutNullStreams
  private readonly pending = new Map<string, PendingJsonl>()
  private lineBuffer = ''
  private started: Promise<void> | null = null
  private seq = 0

  constructor(private readonly opts: JsonlServiceBackendOptions = {}) {}

  async start(): Promise<void> {
    if (this.started) return this.started
    this.started = (async () => {
      const { spawn } = await import('node:child_process')
      const command = this.opts.command ?? 'native/service'
      const args = this.opts.args ?? ['--mode', 'stdin', '--batch', '16']
      const child = spawn(command, args, { cwd: process.cwd(), stdio: ['pipe', 'pipe', 'pipe'] })
      this.child = child
      child.stdout.setEncoding('utf8')
      child.stdout.on('data', (chunk: string) => this.onStdout(chunk))
      child.stderr.setEncoding('utf8')
      child.stderr.on('data', (chunk: string) => {
        for (const line of chunk.split(/\r?\n/)) if (line.trim()) this.opts.onStderr?.(line)
      })
      child.on('exit', (code, signal) => {
        const err = new SessionError(`native service exited (code=${code}, signal=${signal})`, { code: 'backend_error', retryable: false })
        for (const [id, p] of this.pending) {
          clearTimeout(p.timer)
          p.reject(err)
          this.pending.delete(id)
        }
      })
      await new Promise<void>((resolve, reject) => {
        const timer = setTimeout(() => reject(new SessionError('native service start timeout', { code: 'timeout', retryable: false })), this.opts.startTimeoutMs ?? 10_000)
        child.once('spawn', () => {
          clearTimeout(timer)
          resolve()
        })
        child.once('error', (e) => {
          clearTimeout(timer)
          reject(new SessionError(`failed to spawn ${command}: ${(e as Error).message}`, { code: 'backend_error', retryable: false, cause: e }))
        })
      })
    })()
    return this.started
  }

  private onStdout(chunk: string): void {
    this.lineBuffer += chunk
    let idx: number
    while ((idx = this.lineBuffer.indexOf('\n')) >= 0) {
      const line = this.lineBuffer.slice(0, idx).trim()
      this.lineBuffer = this.lineBuffer.slice(idx + 1)
      if (!line) continue
      let msg: any
      try {
        msg = JSON.parse(line)
      } catch {
        continue
      }
      if (msg.type === 'result' && this.pending.has(msg.id)) {
        const p = this.pending.get(msg.id)!
        clearTimeout(p.timer)
        this.pending.delete(msg.id)
        p.resolve({ output: msg.output as number[], latencyMs: msg.latencyMs })
      } else if ((msg.type === 'reject' || msg.type === 'failure') && this.pending.has(msg.id)) {
        const p = this.pending.get(msg.id)!
        clearTimeout(p.timer)
        this.pending.delete(msg.id)
        p.reject(new SessionError(`native service ${msg.type}: ${msg.reason ?? 'unknown'}`, {
          code: msg.type === 'failure' ? 'backend_error' : 'invalid_vector',
          retryable: msg.type === 'failure',
        }))
      }
      // report 行（EOF 时才有）与本后端无关，忽略。
    }
  }

  async invoke(a: BackendAttempt): Promise<BackendResult> {
    await this.start()
    const child = this.child
    if (!child || child.killed) throw new SessionError('native service is not running', { code: 'backend_error', retryable: false })
    const id = `js-${++this.seq}-${a.id}`.replace(/[^A-Za-z0-9_-]/g, '_').slice(0, 80)
    const payload = JSON.stringify({ id, vector: Array.from(a.vector) })
    return await new Promise<BackendResult>((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id)
        reject(new SessionError(`native service response timeout for ${id}`, { code: 'timeout', sessionId: a.sessionId, key: a.key, retryable: true }))
      }, this.opts.responseTimeoutMs ?? 30_000)
      this.pending.set(id, { resolve, reject, timer })
      child.stdin.write(payload + '\n', (err) => {
        if (err) {
          clearTimeout(timer)
          this.pending.delete(id)
          reject(new SessionError(`failed writing to native service: ${err.message}`, { code: 'backend_error', retryable: true, cause: err }))
        }
      })
    })
  }

  async close(): Promise<void> {
    const child = this.child
    if (!child) return
    try {
      child.stdin.end()
    } catch {
      /* ignore */
    }
    await new Promise<void>((resolve) => {
      const t = setTimeout(() => {
        child.kill('SIGKILL')
        resolve()
      }, 3000)
      child.once('exit', () => {
        clearTimeout(t)
        resolve()
      })
    })
    this.child = undefined
  }
}

// ----------------------------------------------------------------------------
// 默认导出：主类与常用工厂/工具，方便 `import session from './session'` 风格引用
// （必须放在所有 class/function 声明之后，避免类的 TDZ 问题）
// ----------------------------------------------------------------------------

const sessionApi = {
  SessionManager,
  Session,
  SessionStore,
  SessionOrchestrator,
  createSessionManager,
  createSessionStore,
  normalizeBackend,
  SessionError,
  BackendFault,
  LatencyRecorder,
  ReferenceVectorBackend,
  Fp32ModelBackend,
  MockVectorBackend,
  JsonlServiceBackend,
  runSessionChain,
  seedModel,
  modelForward,
  projectRepeat32To64,
  summarizeSamples,
  percentileSorted,
}

export default sessionApi
