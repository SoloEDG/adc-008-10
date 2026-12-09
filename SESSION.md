# 会话状态层 · Session Manager

在 ADC-008 的**无状态向量服务**（`native/service`：`{"id","vector[64]}` → `output[32]` ReLU 模型）
之上，提供一个**会话内结果按已确认顺序演进**的状态编排层。它解决题面指出的问题：

- 每个后端请求本身无状态；同一会话连续多步时，下一步无法安全引用上一步**已确认**的输出；
- 调用方自行拼接状态，会在**多会话交错**时被别的会话的完成结果覆盖输入依据，
  或在**请求失败 / 重试 / 重复投递**后把未确认结果当成已确认状态推进；
- 原生服务要求同次运行 `id` 唯一、重复 `id` 直接 `reject duplicate_id`，
  重试需要新的后端尝试身份，而逻辑步骤身份必须保持稳定。

实现位于 [`src/session.ts`](../src/session.ts)（单文件核心，无运行时依赖），
测试在 [`src/session.test.ts`](../src/session.test.ts)（29 个 node:test 用例），
验收负载在 [`scripts/session-acceptance.ts`](../scripts/session-acceptance.ts)，
黑盒 HTTP 负载在 [`scripts/session_load.py`](../scripts/session_load.py)，
HTTP 网关在 [`src/session-server.ts`](../src/session-server.ts)。

## 语义契约（验收点 → 实现保证）

| 验收要求 | 实现机制 |
| --- | --- |
| 会话内结果按已确认顺序演进 | 每个会话有单调 `seq`（首次提交顺序）与**连续确认前缀游标** `cursor`；后端成功只提交到步骤记录，`drainContiguous()` 按 seq 排空，游标只前进到连续前缀的最新确认项。链式 `advance`/`runSessionChain` 永远用**上一步返回的已确认输出**构造下一步输入。 |
| 失败请求不得推进状态 | 后端失败 / 超时 / 非法输出使该逻辑步骤进入 `failed`，游标与已确认窗口不变；错误以 `SessionError` 抛出（带 `code`/`retryable`）。只有成功提交才会 `confirmed++` 并移动游标。 |
| 独立会话互不污染 | 每个 `Session` 持有独立的 `records`/`cursor`/计数器/序号；`SessionManager` 只保存 `Map<sessionId, Session>` 注册表，后端是共享的无状态函数。跨会话没有任何共享可变游标或“上一结果”全局变量。 |
| 重复请求区分已确认 / 未确认 | 逻辑身份为 `(sessionId, key)`。① 已确认且同载荷 → 直接回放缓存结果，`duplicated:true`，**不调用后端**；② 在途且同载荷 → 合并到同一个共享 Promise，`coalesced:true`，后端只执行一次；③ 失败后同 key 重试 → 复用逻辑记录但开启新的后端尝试（全局唯一 `att-…` id，规避原生服务 duplicate_id），`attempts` 累计。同 key 不同向量一律 `key_conflict`（409），防止错误依据覆盖。 |
| 另一会话先完成不改变本会话下一步依据 | 依据来自本会话 `cursor.output`（或调用方从本会话确认结果构造的向量）；测试与验收中的闸门场景显式验证：A 首步挂起、B 跑完整链后，A 下一步发送给后端的向量仍等于 `project(A 自己的首步输出)`，且不等于 B 的任何输入。 |
| 交错与重试负载下最终结果正确 | 验收负载：16 会话 × 24 步、每步 1+3 并发重复、12% 随机故障 + 每会话 `chain-2` 首试脚本故障、失败轮同 key 重试；384 个逻辑步骤的每一步输出与独立双精度参考链（同一 seed=20261209 模型）逐向量一致，0 不匹配。 |
| 每会话状态占用有界 | 默认仅保留最近 `duplicateWindow=8` 个已确认输出（LRU，游标始终保留）+ 在途/失败记录；窗口外记录整条淘汰。实测 400 步长跑后每会话 `stateBytes = 3520`（64/128/256/400 步检查点 3496/3520/3520/3520，稳态不增长）；32 会话 × 24 步最大 3424 B。管理器会话数默认上限 512，LRU 淘汰 + 可选 TTL 清扫。 |
| 逐请求 p95 延迟满足界限 | 状态机临界区全同步、无全局锁；后端调用跨会话并发。验收（模拟后端 1–4 ms 延迟）成功调用 p95 ≈ **5.9 ms**（界限 25 ms），管理器全量调用 p95 ≈ 6.0 ms；零延迟后端下 64 并发 4000 请求 p95 ≈ **0.45 ms**，串行单次开销 p95 ≈ 0.008 ms。HTTP 黑盒（Python 客户端、真实 JSON 编解码、12×12 负载）客户端 p95 ≈ **4.9–5.3 ms**（默认界限 100 ms）。 |

> 上述数值来自本机（Linux aarch64 容器，Node 22）当前快照，报告见
> [`reports/session-acceptance.json`](../reports/session-acceptance.json) 与
> [`reports/session-load.json`](../reports/session-load.json)。
> 界限均可通过命令行参数 / 环境变量覆盖；实现本身不依赖这些阈值。

## 快速使用

```ts
import { SessionManager, ReferenceVectorBackend, projectRepeat32To64 } from './src/session'

// 后端可以是内置双精度参考模型（与 native/service 同 seed/权重布局）、
// FP32 镜像、任意实现 VectorBackend 的对象，或 (attempt) => vector 的函数。
const manager = new SessionManager({
  backend: new ReferenceVectorBackend({ latencyMs: { min: 1, max: 4 }, fault: ... }),
  // inputDim/outputDim 不传则核心不校验维度（通用状态机）；
  // HTTP 网关 src/session-server.ts 默认按 ADC 契约传 64 / 32。
  duplicateWindow: 8,     // 每会话保留的已确认结果窗口
  maxSessions: 512,       // 管理器 LRU 会话上限
  requestTimeoutMs: 0,    // 单次尝试超时（0 关闭）；超时为可重试错误
  maxAttempts: 1,         // 单次 submit 内自动尝试数；重试通常由调用方以同 key 发起
  // projectOutput: (y) => ..., // advance 缺省输入接线；默认循环投影 32 -> 64
})

// 方式一：显式链式（输入依据由调用方从“已确认结果”构造）
const s = manager.createSession('session-A')
let input = initialVector64
for (let i = 0; i < 10; i++) {
  const r = await manager.submit({ sessionId: 'session-A', key: `step-${i}`, vector: input })
  // 并发重复 / 重试都用同一个 key；失败时 await 抛 SessionError，游标不前进
  input = projectRepeat32To64(r.output)
}

// 方式二：服务端链式推进（未给 vector 时，由本会话游标输出投影）
await manager.submit({ sessionId: 'A', key: 'init', vector: initial })
const next = await manager.advance({ sessionId: 'A', key: 'step-1' })

// 重复请求的两种结果
await manager.submit({ sessionId: 'A', key: 'step-1', vector: sameInput }) // duplicated=true

// 观测
manager.usage()          // 每会话 stateBytes / records / 计数 / 游标
manager.metrics()        // p50/p95/p99 + 提交/确认/失败/合并/回放计数
manager.closeSession('A')
```

`SubmitResult` 关键字段：`{ ok, sessionId, key, seq, output: Float64Array, duplicated,
coalesced, attempts, latencyMs, backendMs?, confirmedAt }`。
失败时 `submit` reject `SessionError`：`code` 取值
`invalid_vector | invalid_backend_result | key_conflict | step_failed | timeout | aborted |
backend_error | unknown_session | session_closed`，并带 `retryable`。

## 对接真实 native/service（macOS + Metal）

```ts
import { SessionManager, JsonlServiceBackend } from './src/session'
const backend = new JsonlServiceBackend({
  command: 'native/service',          // 或绝对路径
  args: ['--mode', 'stdin', '--batch', '16'],
  responseTimeoutMs: 30_000,
})
const manager = new SessionManager({ backend })
await backend.start()                  // 拉起 JSONL 子进程并按 id 关联响应
// ... 与上面相同的会话 API；每次尝试使用唯一后端 id，重试不会触发 duplicate_id
await manager.closeBackend()          // 结束 stdin 并等待退出
```

Linux 容器无 Metal/Foundation，无法构建 `native/service`；会话层核心与验收使用
`ReferenceVectorBackend`（固定 seed 双精度模型）或自定义后端，跨平台可测。
`scripts/test-all.sh` 在 Linux 上会跳过 Metal 原生步骤，改用 g++ + ASan/UBSan
运行标准 C++ CPU 算法测试，并执行全部 TS 测试、会话验收与 Python HTTP 负载；
在 macOS 上保持原有 `test:native` / `test-service.py` / clang ASan 路径。

## HTTP 网关

```sh
npm run serve:session -- --port 8787 --backend reference \
  --latency-min 1 --latency-max 4 --fault-rate 0.12
# 或：PORT=8787 npx tsx src/session-server.ts
```

| 方法/路径 | 说明 |
| --- | --- |
| `GET /health` | 健康检查 |
| `GET /metrics` | 延迟分布与聚合计数器 |
| `GET /v1/sessions` | 全部会话用量（含 `stateBytes`） |
| `POST /v1/sessions` | 创建会话 `{sessionId?}` → 201 |
| `GET /v1/sessions/:id` | 会话快照（游标序号/key、记录数、计数、占用） |
| `GET /v1/sessions/:id/cursor` | 当前已确认游标与输出向量 |
| `POST /v1/sessions/:id/submit` | `{key?|id?, vector[64], basisSeq?, maxAttempts?, timeoutMs?}` |
| `POST /v1/sessions/:id/advance` | 链式推进；省略 `vector` 时由游标投影 |
| `POST /v1/sessions/:id/close` | 关闭并删除会话 |

错误映射：校验/维度错误 422；同 key 载荷冲突 409；会话不存在 404；超时 504；
取消 499；后端失败 502（响应体含 `error.code/retryable`）。

黑盒负载（自动拉起网关 + 独立 Python 参考预言机）：

```sh
npm run load:session                 # python3 scripts/session_load.py
python3 scripts/session_load.py --base-url http://127.0.0.1:8787
```

## 运行全部验证

```sh
npm run typecheck       # tsc --noEmit（严格模式，含会话模块与测试）
npm test                # tsx --test src/*.test.ts（domain + 29 个会话用例，共 30）
npm run test:session     # 仅会话测试（29 个）
npm run build           # vite 构建（前端不受影响）
npm run accept:session  # 交错/重试/重复负载 + 三类界限，写 reports/session-acceptance.json
npm run load:session    # Python HTTP 黑盒负载，写 reports/session-load.json
npm run test:all        # 以上全部 + 平台相关原生检查
```

## 设计取舍

- **有界幂等窗口而非全量历史**：会话状态占用是验收指标，因此只保留游标 + 最近
  `duplicateWindow` 个确认结果；窗口外的旧 key 再次出现会被当作新步骤（重新执行
  确定性后端，结果一致）。题面场景中的重复/重试都针对当前或最近步骤，窗口默认 8
  已覆盖验收负载；需要更长回放记忆可调大 `duplicateWindow`（占用线性增长但仍有界）。
- **重试身份与尝试身份分离**：`(sessionId,key,seq)` 是逻辑身份（状态机/幂等依据），
  `att-<全局序号>-<会话>-<seq>-<attempt>` 是后端请求身份（满足原生服务 id 唯一）。
- **不做全局串行化**：每会话的状态提交是同步临界区；后端等待在 Promise 层并发，
  跨会话与同会话不同步骤都不被全局锁阻塞。依赖链本身天然串行（下一步输入依赖上一步确认）。
- **阈值在验收脚本而非核心**：核心不内置任何 sleep/限流/p95 假设；延迟界限由
  负载脚本测量并断言，后端延迟与故障完全可注入，便于审计复现。
