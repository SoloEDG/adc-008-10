/**
 * 项目公共入口桶：领域报告工具 + 会话状态层。
 * 应用本体走 src/main.tsx；本文件供外部测试 / 审计以 `../src` 或 `./index` 引用。
 */
export * from './domain'
export * from './session'
export { createSessionServer, startSessionServer, buildBackend } from './session-server'
export type { SessionServerOptions, StartedServer, StartServerOptions } from './session-server'
