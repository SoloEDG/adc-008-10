/**
 * 路径兼容桶：`import ... from './session'` 解析到 ../session.ts（主实现）；
 * 本文件允许 `import ... from './session/index'` 或 `./session/` 形式引用同一实现。
 */
export * from '../session'
