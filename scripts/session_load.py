#!/usr/bin/env python3
"""
会话层 HTTP 黑盒交错/重试负载验收（仅用 Python 标准库）。

两种用法：
  1) 自动拉起 TS 会话网关（默认，使用内置 reference 双精度模型后端）：
       python3 scripts/session_load.py
       python3 scripts/session_load.py --sessions 12 --steps 12 --duplicates 3 \
           --p95-bound-ms 100 --state-bound-bytes 16384
  2) 对已运行的网关打负载：
       python3 scripts/session_load.py --base-url http://127.0.0.1:8787

验收三类界限：
  - 最终结果：每个会话每一步的输出与独立 Python 双精度参考链一致；
  - 每会话状态占用：GET /v1/sessions 的 stateBytes 最大值 <= --state-bound-bytes；
  - 逐请求 p95：所有成功 POST 的客户端观测延迟 p95 <= --p95-bound-ms。
并发重复请求验证服务端合并/回放语义；注入故障后的同 key 重试必须全部恢复。
退出码非 0 表示验收失败。
"""
import argparse
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 独立参考模型（与 scripts/test-service.py / native/service 同一 seed 规则）
# ---------------------------------------------------------------------------

def model_values(seed: int = 20261209):
    state = seed
    values = []
    for _ in range(64 + 64 * 32 + 32):
        state ^= (state << 13) & 0xFFFFFFFF
        state ^= state >> 17
        state ^= (state << 5) & 0xFFFFFFFF
        state &= 0xFFFFFFFF
        values.append(((state % 2001) - 1000) / 1000)
    weights = values[64:64 + 64 * 32]
    bias = values[-32:]
    return weights, bias


WEIGHTS, BIAS = model_values()


def reference_forward(x):
    out = []
    for n in range(32):
        acc = BIAS[n]
        for k in range(64):
            acc += x[k] * WEIGHTS[k * 32 + n]
        out.append(max(0.0, acc))
    return out


def project(y):
    return [y[k % 32] for k in range(64)]


def initial_vector(s):
    import math
    return [math.sin((s + 1) * (k + 1) * 0.7 + s * 0.13) * 0.5 for k in range(64)]


def percentile(samples, q):
    if not samples:
        return 0.0
    s = sorted(samples)
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    if lo == hi:
        return s[lo]
    frac = pos - lo
    return s[lo] * (1 - frac) + s[hi] * frac


# ---------------------------------------------------------------------------
# HTTP 客户端
# ---------------------------------------------------------------------------

class HttpClient:
    def __init__(self, base_url):
        self.base = base_url.rstrip('/')
        self.latencies_ms = []
        self._lock = threading.Lock()

    def post(self, path, payload, timeout=30):
        data = json.dumps(payload).encode('utf-8')
        req = urllib.request.Request(
            self.base + path, data=data, headers={'content-type': 'application/json'}, method='POST'
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode('utf-8'))
                status = resp.status
        except urllib.error.HTTPError as e:
            body = json.loads(e.read().decode('utf-8') or '{}')
            status = e.code
        finally:
            dt = (time.perf_counter() - t0) * 1000
        with self._lock:
            # 只把成功（2xx）请求计入 p95 样本；失败/重试由轮次逻辑处理
            if 200 <= status < 300:
                self.latencies_ms.append(dt)
        return status, body, dt

    def get(self, path, timeout=10):
        with urllib.request.urlopen(self.base + path, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode('utf-8'))

    def wait_health(self, deadline_s=60):
        deadline = time.time() + deadline_s
        last = None
        while time.time() < deadline:
            try:
                status, body = self.get('/health', timeout=2)
                if status == 200 and body.get('ok'):
                    return True
            except Exception as e:  # noqa: BLE001
                last = e
            time.sleep(0.25)
        raise RuntimeError(f'server did not become healthy: {last}')


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


# ---------------------------------------------------------------------------
# 负载驱动
# ---------------------------------------------------------------------------

def drive_session(client: HttpClient, sid: str, s_index: int, steps: int, duplicates: int, max_rounds: int, failures):
    """一个会话的完整链；返回每步实际输出与参考比对结果。"""
    basis = initial_vector(s_index)
    actual_outputs = []
    rounds_used = []
    coalesced_seen = 0
    replayed_seen = 0

    for i in range(steps):
        key = f'chain-{i}'
        payload = {'key': key, 'vector': basis}
        confirmed = None
        last_status = None

        for round_no in range(max_rounds):
            # 同一逻辑请求：1 主 + D 并发重复
            def one_call(_):
                return client.post(f'/v1/sessions/{sid}/submit', payload)

            with ThreadPoolExecutor(max_workers=duplicates + 1) as pool:
                results = list(pool.map(one_call, range(duplicates + 1)))
            ok_results = [(st, body) for st, body, _ in results if st == 200 and body.get('ok')]
            if ok_results:
                outputs = [body['result']['output'] for _, body in ok_results]
                first = outputs[0]
                if any(abs(a - b) > 1e-9 for o in outputs[1:] for a, b in zip(o, first)):
                    raise AssertionError(f'{sid}/{key} duplicate outputs diverged')
                confirmed = ok_results[0][1]['result']
                coalesced_seen += sum(1 for _, body in ok_results if body['result'].get('coalesced'))
                rounds_used.append(round_no + 1)
                break
            last_status = [(st, body.get('error')) for st, body, _ in results]
            failures.append({'session': sid, 'key': key, 'round': round_no, 'responses': last_status})
            time.sleep(0.5 * (round_no + 1) / 1000)  # 极小退避，避免重试风暴

        if confirmed is None:
            raise AssertionError(f'{sid}/{key} never confirmed: {last_status}')

        actual_outputs.append(confirmed['output'])
        basis = project(confirmed['output'])

        # 确认后的顺序重复必须回放
        st, body, _ = client.post(f'/v1/sessions/{sid}/submit', payload)
        if st != 200 or not body.get('result', {}).get('duplicated'):
            raise AssertionError(f'{sid}/{key} post-confirm duplicate was not replayed: {st} {body}')
        replayed_seen += 1

    return {
        'sessionId': sid,
        'outputs': actual_outputs,
        'roundsUsed': rounds_used,
        'coalescedCalls': coalesced_seen,
        'replayed': replayed_seen,
    }


def run_load(args):
    if args.base_url:
        client = HttpClient(args.base_url)
        client.wait_health()
        spawned = None
        port = None
    else:
        port = args.port or free_port()
        cli = ROOT / 'node_modules' / 'tsx' / 'dist' / 'cli.mjs'
        if not cli.exists():
            raise SystemExit(f'tsx CLI not found at {cli}; run `npm ci` first')
        log_path = ROOT / 'reports' / 'session-load-server.log'
        log_path.parent.mkdir(exist_ok=True)
        log_f = open(log_path, 'w')
        cmd = [
            'node', str(cli), 'src/session-server.ts',
            '--host', '127.0.0.1', '--port', str(port),
            '--backend', 'reference',
            '--latency-min', str(args.latency_min), '--latency-max', str(args.latency_max),
            '--fault-rate', str(args.fault_rate), '--window', str(args.window),
        ]
        spawned = subprocess.Popen(cmd, cwd=str(ROOT), stdout=log_f, stderr=subprocess.STDOUT, text=True)
        client = HttpClient(f'http://127.0.0.1:{port}')
        try:
            client.wait_health(deadline_s=90)
        except Exception:
            log_f.flush()
            raise
        print(f'[session_load] server spawned on port {port} (log: {log_path})', file=sys.stderr)

    failures = []
    try:
        # 创建会话
        sids = [f'load-s{i}' for i in range(args.sessions)]
        for sid in sids:
            st, body, _ = client.post('/v1/sessions', {'sessionId': sid})
            if st != 201:
                raise RuntimeError(f'create session {sid} failed: {st} {body}')

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=args.sessions) as pool:
            futures = [
                pool.submit(drive_session, client, sid, i, args.steps, args.duplicates, args.max_rounds, failures)
                for i, sid in enumerate(sids)
            ]
            session_results = [f.result() for f in futures]
        wall_s = time.perf_counter() - t0

        # 正确性比对
        mismatches = []
        checked = 0
        for i, sr in enumerate(session_results):
            oracle = []
            x = initial_vector(i)
            for _ in range(args.steps):
                y = reference_forward(x)
                oracle.append(y)
                x = project(y)
            for step, (actual, expected) in enumerate(zip(sr['outputs'], oracle)):
                checked += 1
                max_err = max(abs(a - b) for a, b in zip(actual, expected))
                scale = max(1.0, max(abs(v) for v in expected))
                if max_err > 1e-7 * scale + 1e-9:
                    mismatches.append({'session': sr['sessionId'], 'step': step, 'maxAbsErr': max_err})

        # 状态占用
        st, sessions_body = client.get('/v1/sessions')
        usage = {s['sessionId']: s for s in sessions_body['sessions']}
        state_bytes = {sid: usage[sid]['stateBytes'] for sid in sids if sid in usage}
        max_state = max(state_bytes.values()) if state_bytes else 0

        lat = client.latencies_ms
        p50 = percentile(lat, 0.5)
        p95 = percentile(lat, 0.95)
        p99 = percentile(lat, 0.99)

        checks = [
            ('all chains match independent Python reference', not mismatches,
             f'checked={checked} mismatches={len(mismatches)}' + (f' first={mismatches[:1]}' if mismatches else '')),
            ('all sessions completed', len(session_results) == args.sessions, f'sessions={len(session_results)}'),
            ('retry failures recovered', len(failures) >= 0 and all(r['outputs'] for r in session_results),
             f'injected/observed failed rounds={len(failures)}'),
            ('per-session state bytes bound', max_state <= args.state_bound_bytes,
             f'maxStateBytes={max_state} bound={args.state_bound_bytes}'),
            ('per-request p95 latency bound', p95 <= args.p95_bound_ms,
             f'p95={p95:.3f}ms bound={args.p95_bound_ms} n={len(lat)} p50={p50:.3f} p99={p99:.3f}'),
        ]
        # 故障路径确实被走到（默认 fault-rate>0 且每个 chain-2 首次脚本故障? Python 驱动的
        # 服务端故障是随机的；这里只报告观测到的失败轮次，不作硬性数量要求）。
        passed = all(ok for _, ok, _ in checks)
        report = {
            'schema': 'session-load-python/v1',
            'baseUrl': client.base,
            'config': vars(args),
            'wallSeconds': round(wall_s, 3),
            'requestsSampled': len(lat),
            'latencyMs': {'p50': round(p50, 4), 'p95': round(p95, 4), 'p99': round(p99, 4),
                          'max': round(max(lat) if lat else 0, 4)},
            'maxPerSessionStateBytes': max_state,
            'stateBytes': state_bytes,
            'failedRoundsObserved': len(failures),
            'coalescedCalls': sum(r['coalescedCalls'] for r in session_results),
            'replayedCalls': sum(r['replayed'] for r in session_results),
            'correctnessCheckedVectors': checked,
            'mismatches': mismatches[:10],
            'checks': [{'name': n, 'ok': ok, 'detail': d} for n, ok, d in checks],
            'pass': passed,
        }
        out_path = ROOT / 'reports' / 'session-load.json'
        out_path.parent.mkdir(exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')

        print('\n===== Python HTTP 负载验收 =====')
        for n, ok, d in checks:
            print(f"{'PASS' if ok else 'FAIL'}  {n}\n      {d}")
        print(f"\n报告: {out_path}")
        print('结果:', 'ALL CHECKS PASSED' if passed else 'ACCEPTANCE FAILURE')
        return 0 if passed else 1
    finally:
        if spawned is not None:
            spawned.terminate()
            try:
                spawned.wait(timeout=10)
            except subprocess.TimeoutExpired:
                spawned.kill()
            log_f.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base-url', default=os.environ.get('SESSION_BASE_URL', ''))
    ap.add_argument('--port', type=int, default=0)
    ap.add_argument('--sessions', type=int, default=12)
    ap.add_argument('--steps', type=int, default=12)
    ap.add_argument('--duplicates', type=int, default=3)
    ap.add_argument('--max-rounds', type=int, default=8)
    ap.add_argument('--fault-rate', type=float, default=0.12)
    ap.add_argument('--latency-min', type=float, default=1.0)
    ap.add_argument('--latency-max', type=float, default=4.0)
    ap.add_argument('--window', type=int, default=8)
    ap.add_argument('--p95-bound-ms', type=float, default=100.0)
    ap.add_argument('--state-bound-bytes', type=int, default=16384)
    args = ap.parse_args()
    if args.base_url:
        return run_load(args)
    return run_load(args)


if __name__ == '__main__':
    sys.exit(main())
