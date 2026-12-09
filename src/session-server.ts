/**
 * SessionManager 的零依赖 HTTP/JSON 网关（Node 内置 http）。
 *
 * 路由：
 *   GET  /health                         健康检查
 *   GET  /metrics                        延迟分布与计数器
 *   GET  /v1/sessions                     会话用量列表
 *   POST /v1/sessions                    创建会话  body: {sessionId?}
 *   GET  /v1/sessions/:id                 会话快照（状态/计数/占用）
 *   GET  /v1/sessions/:id/cursor         当前已确认游标输出
 *   POST /v1/sessions/:id/submit          提交逻辑步骤  body: {key?|id?, vector, basisSeq?, maxAttempts?, timeoutMs?}
 *   POST /v1/sessions/:id/advance         链式推进（缺省 vector 时由游标投影）
 *   POST /v1/sessions/:id/close           关闭会话
 *
 * 错误响应：{ ok:false, error:{ code, message, retryable } }，HTTP 状态按错误类别映射。
 *
 * 直接运行：
 *   npx tsx src/session-server.ts --port 8787 --backend reference \
 *     --latency-min 1 --latency-max 4 --fault-rate 0.12
 */
import http from 'node:http'
import { URL } from 'node:url'
import {
  SessionManager,
  MockVectorBackend,
  ReferenceVectorBackend,
  Fp32ModelBackend,
  JsonlServiceBackend,
  type SessionManagerOptions,
  type SubmitRequest,
  type VectorBackend,
  type SessionError,
  mulberry32,
} from './session'

export interface SessionServerOptions {
  manager: SessionManager
  host?: string
  /** 不传则由 startSessionServer 监听随机端口（测试用）。 */
  port?: number
}

const MAX_BODY_BYTES = 4 * 1024 * 1024

function statusForError(code: string): number {
  switch (code) {
    case 'invalid_vector':
    case 'invalid_backend_result':
      return 422
    case 'key_conflict':
      return 409
    case 'unknown_session':
      return 404
    case 'timeout':
      return 504
    case 'aborted':
      return 499
    case 'session_closed':
      return 410
    default:
      return 502
  }
}

function sendJson(res: http.ServerResponse, status: number, body: unknown): void {
  const payload = JSON.stringify(body)
  res.writeHead(status, {
    'content-type': 'application/json; charset=utf-8',
    'content-length': Buffer.byteLength(payload),
    'cache-control': 'no-store',
  })
  res.end(payload)
}

async function readJsonBody(req: http.IncomingMessage): Promise<any> {
  return await new Promise((resolve, reject) => {
    const chunks: Buffer[] = []
    let size = 0
    req.on('data', (chunk: Buffer) => {
      size += chunk.length
      if (size > MAX_BODY_BYTES) {
        reject(new Error('request body too large'))
        req.destroy()
        return
      }
      chunks.push(chunk)
    })
    req.on('end', () => {
      if (chunks.length === 0) return resolve({})
      try {
        resolve(JSON.parse(Buffer.concat(chunks).toString('utf8')))
      } catch (e) {
        reject(new Error(`invalid JSON body: ${(e as Error).message}`))
      }
    })
    req.on('error', reject)
  })
}

/** 创建 HTTP 服务器（不监听），便于测试与复用。 */
export function createSessionServer(options: SessionServerOptions): http.Server {
  const { manager } = options
  const server = http.createServer((req, res) => {
    void handleRequest(manager, req, res).catch((e) => {
      if (!res.headersSent) sendJson(res, 500, { ok: false, error: { code: 'internal', message: String(e?.message ?? e) } })
      else res.destroy()
    })
  })
  return server
}

async function handleRequest(manager: SessionManager, req: http.IncomingMessage, res: http.ServerResponse): Promise<void> {
  const url = new URL(req.url ?? '/', 'http://session.local')
  const path = url.pathname.replace(/\/+$/, '') || '/'
  const method = req.method ?? 'GET'

  if (method === 'GET' && path === '/health') {
    return sendJson(res, 200, { ok: true, service: 'session-manager', sessions: manager.sessionIds().length, uptimeMs: process.uptime() * 1000 })
  }
  if (method === 'GET' && path === '/metrics') {
    const m = manager.metrics()
    return sendJson(res, 200, { ok: true, ...m })
  }
  if (method === 'GET' && path === '/v1/sessions') {
    return sendJson(res, 200, { ok: true, sessions: manager.usage() })
  }

  const sessionMatch = path.match(/^\/v1\/sessions\/([^/]+)(?:\/(submit|advance|cursor|close))?$/)
  if (sessionMatch) {
    const sessionId = decodeURIComponent(sessionMatch[1])
    const action = sessionMatch[2] ?? ''

    if (method === 'POST' && path === '/v1/sessions') {
      const body = await readJsonBody(req)
      const id = typeof body?.sessionId === 'string' && body.sessionId ? body.sessionId : undefined
      const session = manager.createSession(id)
      return sendJson(res, 201, { ok: true, session: session.usage() })
    }

    if (method === 'GET' && !action) {
      const session = manager.getSession(sessionId)
      if (!session) return sendJson(res, 404, { ok: false, error: { code: 'unknown_session', message: `unknown session ${sessionId}`, retryable: false } })
      return sendJson(res, 200, { ok: true, session: session.usage() })
    }

    if (method === 'GET' && action === 'cursor') {
      const session = manager.getSession(sessionId)
      if (!session) return sendJson(res, 404, { ok: false, error: { code: 'unknown_session', message: `unknown session ${sessionId}`, retryable: false } })
      const meta = session.cursorMeta()
      const output = session.cursorOutput()
      return sendJson(res, 200, { ok: true, cursor: meta ? { ...meta, output: output ? Array.from(output) : null } : null })
    }

    if (method === 'POST' && action === 'close') {
      const existed = manager.closeSession(sessionId)
      return sendJson(res, existed ? 200 : 404, { ok: existed, sessionId })
    }

    if (method === 'POST' && (action === 'submit' || action === 'advance')) {
      const body = await readJsonBody(req)
      const extra = {
        ...(body.key !== undefined ? { key: String(body.key) } : {}),
        ...(body.id !== undefined ? { id: String(body.id) } : {}),
        ...(body.basisSeq !== undefined ? { basisSeq: Number(body.basisSeq) } : {}),
        ...(body.maxAttempts !== undefined ? { maxAttempts: Number(body.maxAttempts) } : {}),
        ...(body.timeoutMs !== undefined ? { timeoutMs: Number(body.timeoutMs) } : {}),
      }
      try {
        if (action === 'submit') {
          if (!Array.isArray(body.vector)) {
            return sendJson(res, 422, { ok: false, error: { code: 'invalid_vector', message: 'body.vector must be an array of numbers', retryable: false } })
          }
          const result = await manager.submit({ sessionId, vector: body.vector, ...extra })
          return sendJson(res, 200, { ok: true, result: { ...result, output: Array.from(result.output) } })
        }
        const result = await manager.advance({ sessionId, ...extra, ...(Array.isArray(body.vector) ? { vector: body.vector } : {}) })
        return sendJson(res, 200, { ok: true, result: { ...result, output: Array.from(result.output) } })
      } catch (e) {
        return sendSessionError(res, e)
      }
    }
  }

  if (method === 'POST' && path === '/v1/sessions') {
    const body = await readJsonBody(req)
    const id = typeof body?.sessionId === 'string' && body.sessionId ? body.sessionId : undefined
    const session = manager.createSession(id)
    return sendJson(res, 201, { ok: true, session: session.usage() })
  }

  return sendJson(res, 404, { ok: false, error: { code: 'not_found', message: `no route for ${method} ${path}`, retryable: false } })
}

function sendSessionError(res: http.ServerResponse, e: unknown): void {
  const se = e as SessionError
  const code = se?.code ?? 'backend_error'
  const status = statusForError(code)
  sendJson(res, status, {
    ok: false,
    error: {
      code,
      message: se?.message ?? String(e),
      retryable: Boolean(se?.retryable),
      ...(se?.sessionId ? { sessionId: se.sessionId } : {}),
      ...(se?.key ? { key: se.key } : {}),
    },
  })
}

// ----------------------------------------------------------------------------
// 后端装配与 CLI
// ----------------------------------------------------------------------------

export interface StartServerOptions extends Omit<SessionManagerOptions, 'backend'> {
  backend?: VectorBackend
  host?: string
  port?: number
  backendKind?: 'reference' | 'fp32' | 'mock' | 'service'
  latencyMinMs?: number
  latencyMaxMs?: number
  faultRate?: number
  faultSeed?: number
  serviceCommand?: string
  serviceArgs?: string[]
}

export function buildBackend(opts: StartServerOptions): VectorBackend {
  switch (opts.backendKind ?? 'reference') {
    case 'fp32':
      return new Fp32ModelBackend({
        latencyMs: { min: opts.latencyMinMs ?? 0, max: opts.latencyMaxMs ?? 0 },
        fault: opts.faultRate ? (() => {
          const rng = mulberry32(opts.faultSeed ?? 20261209)
          return () => rng() < (opts.faultRate as number)
        })() : undefined,
      })
    case 'mock':
      return new MockVectorBackend({
        latencyMs: { min: opts.latencyMinMs ?? 0, max: opts.latencyMaxMs ?? 0 },
        fault: opts.faultRate ? (() => {
          const rng = mulberry32(opts.faultSeed ?? 20261209)
          return () => rng() < (opts.faultRate as number)
        })() : undefined,
      })
    case 'service':
      return new JsonlServiceBackend({ command: opts.serviceCommand, args: opts.serviceArgs })
    case 'reference':
    default:
      return new ReferenceVectorBackend({
        latencyMs: { min: opts.latencyMinMs ?? 0, max: opts.latencyMaxMs ?? 0 },
        fault: opts.faultRate ? (() => {
          const rng = mulberry32(opts.faultSeed ?? 20261209)
          return () => rng() < (opts.faultRate as number)
        })() : undefined,
      })
  }
}

export interface StartedServer {
  server: http.Server
  manager: SessionManager
  port: number
  host: string
  close(): Promise<void>
}

export async function startSessionServer(opts: StartServerOptions): Promise<StartedServer> {
  const backend = opts.backend ?? buildBackend(opts)
  // HTTP 网关面向 ADC 向量服务契约：默认校验 64 输入 / 32 输出（调用方可覆盖）。
  const manager = new SessionManager({
    ...opts,
    backend,
    inputDim: opts.inputDim ?? 64,
    outputDim: opts.outputDim ?? 32,
  })
  const server = createSessionServer({ manager, host: opts.host ?? '127.0.0.1', port: opts.port })
  await new Promise<void>((resolve, reject) => {
    server.once('error', reject)
    server.listen(opts.port ?? 0, opts.host ?? '127.0.0.1', () => {
      server.removeListener('error', reject)
      resolve()
    })
  })
  const address = server.address()
  const port = typeof address === 'object' && address ? address.port : (opts.port ?? 0)
  return {
    server,
    manager,
    port,
    host: opts.host ?? '127.0.0.1',
    close: async () => {
      await new Promise<void>((resolve) => server.close(() => resolve()))
      await manager.closeBackend()
    },
  }
}

function parseArgs(argv: string[]): Record<string, string | boolean> {
  const out: Record<string, string | boolean> = {}
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i]
    if (arg.startsWith('--')) {
      const key = arg.slice(2)
      const next = argv[i + 1]
      if (next !== undefined && !next.startsWith('--')) {
        out[key] = next
        i++
      } else {
        out[key] = true
      }
    }
  }
  return out
}

async function main(): Promise<void> {
  const args = parseArgs(process.argv.slice(2))
  const num = (k: string, d: number): number => {
    const v = args[k]
    if (v === undefined || v === true) return d
    const n = Number(v)
    return Number.isFinite(n) ? n : d
  }
  const backendKind = String(args.backend ?? process.env.SESSION_BACKEND ?? 'reference') as StartServerOptions['backendKind']
  const started = await startSessionServer({
    backendKind,
    host: String(args.host ?? process.env.SESSION_HOST ?? '127.0.0.1'),
    port: num('port', Number(process.env.PORT ?? 8787)),
    latencyMinMs: num('latency-min', Number(process.env.MOCK_LATENCY_MIN_MS ?? 0)),
    latencyMaxMs: num('latency-max', Number(process.env.MOCK_LATENCY_MAX_MS ?? 0)),
    faultRate: num('fault-rate', Number(process.env.MOCK_FAULT_RATE ?? 0)),
    faultSeed: num('fault-seed', 20261209),
    duplicateWindow: num('window', 8),
    maxSessions: num('max-sessions', 512),
    requestTimeoutMs: num('timeout-ms', 0),
    serviceCommand: args.service ? String(args.service) : process.env.SERVICE_BIN,
  })
  const url = `http://${started.host}:${started.port}`
  process.stderr.write(`[session-server] backend=${backendKind} listening on ${url}\n`)
  const shutdown = async () => {
    process.stderr.write('[session-server] shutting down\n')
    await started.close()
    process.exit(0)
  }
  process.on('SIGINT', () => void shutdown())
  process.on('SIGTERM', () => void shutdown())
  // 保持事件循环存活（server 本身已保持）。
  await new Promise<void>(() => {})
}

// 仅在直接运行时启动 CLI（被测试 import 时不启动）。
if (import.meta.url === `file://${process.argv[1]?.replace(/\\/g, '/')}` || process.argv[1]?.endsWith('session-server.ts')) {
  main().catch((e) => {
    process.stderr.write(`[session-server] fatal: ${e?.stack ?? e}\n`)
    process.exit(1)
  })
}
