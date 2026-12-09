export type Stats = { samplesMs: number[]; medianMs: number; bufferBytes: number; passes: number; maxAbsError: number; maxScaledError: number }
export type Row = { m: number; k: number; n: number; valid: boolean; checksum: number; unfused: Stats; fused: Stats }
export type Report = { backend: 'cpu' | 'metal'; status: 'measured' | 'blocked'; reason?: string; device?: string; compiler?: string; os?: string; seed?: number; warmups?: number; repeats?: number; timingScope?: string; memoryScope?: string; processPeakRssBytes?: number; results?: Row[] }
export type Benchmark = { generatedAt?: string; reports: Report[] }
export function measuredReports(data: Benchmark): Report[] { return data.reports.filter(r => r.status === 'measured' && r.results?.length) }
export function speedup(row: Row): number { return row.unfused.medianMs / row.fused.medianMs }
