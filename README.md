# ADC-008 · Native GEMM Fusion Lab

真实 C++/Metal FP32 `A[M,K] × B[K,N] + bias[N] → ReLU` 基线。未融合路径保存 GEMM、Bias、ReLU 三个输出，融合路径在 GEMM epilogue 写最终结果；两者均对独立 double 累加参考做校验。保留 GPU 题材，无浏览器模拟 GPU 数值。

## 运行

本次验证环境：macOS 26 / Darwin 25.5、Apple M4、Apple clang 21、Node/Vite。安装 Xcode Command Line Tools，`npm ci` 后：

```sh
npm run test:all
npm run bench:native
npm run dev -- --host 127.0.0.1
./native/bench --backend cpu --shape 127,65,131 --repeats 11
./native/bench --backend metal --shape 127,65,131 --repeats 11
./native/service --mode replay --trace burst --batch 16 --summary-only
./native/service --mode replay --trace sparse --batch 16 --summary-only
```

`--shape M,K,N` 为正整数，各维度最大 2048；默认三个形状含 127×65×131 尾部。`--repeats` 允许 2–1000。未知选项/非法形状返回非零。输入为固定 seed=20261209 的 xorshift32、有正负数。每条路径预热 3 次，逐次样本校验、输出所有耗时样本、中位数（偶数样本取中间两项平均）、误差和 checksum。误差检查采用 `abs(actual-reference) <= 1e-4*(1+abs(reference))`，仅为 FP32 基线的测试容差，不宣称覆盖极端消减或任意规模的数值保证。

`npm run bench:native` 生成 `public/benchmark.json`；网页只读取这份可复现测量快照，CPU 与 Metal 分开展示。GPU 数值校验失败立即失败；GPU 初始化/编译/执行失败时记录 `blocked` 和原因，绝不回退为 CPU 并标为 GPU。直接 Metal CLI 同时以非零退出。原根目录题面尚未重写，不代表本次基线能力或验收通过。

## 指标边界

CPU 为 steady_clock 真实批量内核墙钟时间：每组调用次数倍增到累计至少 0.1ms，除以实际调用数得到单次耗时，JSON 的 batchIterations 记录每组次数，避免极小矩阵落到时钟分辨率以下而导出零耗时；Metal 为完成 command buffer 的真实 GPUStartTime/GPUEndTime，包含其中的三个或一个 dispatch。分配、管线编译、host 上传和结果读取不在内核计时内。每个样本都等待完成后比对参考。基线先测未融合后测融合，未做交错随机化或统计置信推断，不把单批中位数差异当作普适加速结论。

`bufferBytes` 是每次执行所需输入和输出/中间张量的逻辑容量计算，不是实测 GPU 内存峰值；独立参考和 host 读回数组不计入它。`processPeakRssBytes` 是 getrusage 获取的整个进程 RSS 高水位，包括参考、host staging 和运行时，不能解释为单个 kernel 或显存峰值。寄存器数未测量，页面不提供代理值。GPU 时间不包含端到端调度/拷贝延迟。

当前 Metal 实现是一线程一输出的直接 GEMM，CPU 为行连续累加；服务可把同模型向量请求组成一次提交，但没有 autotune、tensor core、低精度量化、稀疏、异形矩阵批处理、stride、反向梯度或异步流水线。CPU 算法头文件是标准 C++，当前 CLI 依赖 macOS Foundation/Metal，其他系统需另接构建入口，不宣称跨平台验证完成。

## 最小请求服务

`native/service` 是常驻的真实 Metal 推理进程。启动时固定加载 seed=20261209 的一套 FP32 权重和偏置，接收长度 64 的向量，返回长度 32 的 ReLU 输出。`--mode stdin` 从 JSONL 逐行接收 `{"id":"req-1","vector":[64 个有限数值]}`；同次运行 id 不得重复。接纳时记录单调时钟、复制输入并放入有界队列，设备空闲就从队列取至多 `--batch` 个请求，使用现有 fused 核提交一个真实 Metal command buffer，完成后按 id 回填。默认批上限 16（允许 1–32）、等待队列上限 256（`--queue` 可调）；不主动等满批。非法输入、重复 id 与队列满会返回带原因的 `reject`，GPU 失败返回 `failure`，EOF 时排空已接纳请求。`--summary-only` 仅省略成功请求的逐项输出，数值参考校验由 `--verify` 单独控制。

回放模式 `--mode replay --trace burst|sparse` 走同一队列与 Metal 路径：burst 为 128 个请求、计划间隔 0.025 ms；sparse 为 20 个请求、计划间隔 1 ms。向量由固定规则生成；报告附 `traceVersion`、模型和已接纳输入的 SHA-256。`--verify` 逐项与独立 double 累加参考核对，报告最大缩放误差；稳态性能测量不启用时 `verified=false` 且误差为 `null`，避免把参考计算放进服务关键路径。报告包含接纳/完成/拒绝/失败数、批次数与批大小、队列高水位、吞吐、p50/p95/p99 端到端延迟及原始样本、队列等待、GPU 时间。端到端延迟从实际接纳到 GPU 完成，含打包、提交、等待与读回，不含启动时模型/管线编译。进程报告的 `ownedMetalPeakBytes` 是服务自有 Metal 资源的 `allocatedSize` 合计，`sampledDevicePeakBytes` 是 `MTLDevice.currentAllocatedSize` 在创建和批完成处的采样高水位，`processPeakRssBytes` 是整个进程 RSS 高水位；三者均不等于物理显存驻留峰值。回放到达时间是实验负载，不是产品 SLO；尚无可用于题面的延迟或资源阈值。

## 会话状态层（Session Manager）

在无状态向量服务之上新增了会话编排层 `src/session.ts`（零运行时依赖的 TypeScript 核心）、HTTP/JSON 网关 `src/session-server.ts`、29 个 node:test 用例 `src/session.test.ts`、验收负载 `scripts/session-acceptance.ts` 与 Python 黑盒负载 `scripts/session_load.py`，完整契约与实测界限见 [SESSION.md](SESSION.md)。

它保证：会话内结果按连续确认顺序演进；失败/超时/非法结果不推进游标；`(sessionId,key)` 逻辑身份下的并发重复合并为一次在途尝试、已确认重复直接回放且不调用后端、失败后同 key 重试使用新的唯一后端尝试 id；独立会话状态完全隔离，另一会话先完成不会改变本会话下一步的输入依据；每会话状态为有界 LRU 窗口（400 步长跑后约 3.5 KB），交错+重试负载下 384 个链步骤与独立双精度参考逐向量一致，成功请求 p95 约 6 ms（界限 25 ms）、层开销 p95 约 0.45 ms。

```sh
npm run test:session     # 会话状态机 29 个用例
npm run accept:session   # 交错/重复/重试/占用/p95 验收，写 reports/session-acceptance.json
npm run load:session     # 拉起 HTTP 网关并跑 Python 黑盒负载，写 reports/session-load.json
npm run serve:session    # 启动会话 HTTP 网关（默认 127.0.0.1:8787，reference 后端）
```

`scripts/test-all.sh` 已改为跨平台：Linux 上运行 typecheck、全部 node:test、vite build、会话验收、g+++ASan/UBSan 的 CPU 算法测试与 Python HTTP 负载；macOS 上额外执行原有 `test:native`、`test-service.py` 与 clang ASan 路径。

## 验证与候选状态

`npm run test:all` 覆盖手算矩阵、输入敏感性、重复执行、单元素/尾部、CPU ASan/UBSan、CPU/Metal double 参考差分、固定 seed、非法输入、请求身份与数值、突发/稀疏回放、前端类型/报告契约/构建。GPU 路径需要可访问的 Metal 设备；无设备时该项 blocked，不算通过。

外部审计在 `../.pinru-audits/adjustment-20261209/adc-008/`，含 RED/GREEN、sanitizer、真实 JSON、CLI 缺口探测和服务基线复测。原 G8 的请求服务能力已成为工程基线；其余研究方向须按新快照重新核验，不能沿用旧题证据。未修改共享题库或 acceptance。

项目根目录已有[10 条 0-1 与 5 条 Feature 提示词文档](adc-008_提示词_1209.md)，按当前真实 Metal 服务整理，采用可直接使用的标准题面版式。验收状态、预算与 P5/P6 证据单独记录在项目外审计。
