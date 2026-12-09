import json
import math
import select
import subprocess
import unittest
from pathlib import Path

SERVICE = Path(__file__).resolve().parents[1] / 'native/service'


def run_service(args, records=''):
    result = subprocess.run([str(SERVICE), *args], input=records, capture_output=True, text=True)
    if result.returncode:
        raise AssertionError(f'service exited {result.returncode}: {result.stderr}')
    return [json.loads(line) for line in result.stdout.splitlines()]


def model_values():
    state = 20261209
    values = []
    for _ in range(64 + 64 * 32 + 32):
        state ^= (state << 13) & 0xFFFFFFFF
        state ^= state >> 17
        state ^= (state << 5) & 0xFFFFFFFF
        state &= 0xFFFFFFFF
        values.append(((state % 2001) - 1000) / 1000)
    return values[64:64 + 64 * 32], values[-32:]


class ServiceTests(unittest.TestCase):
    def test_open_stream_responds_before_eof(self):
        process = subprocess.Popen([str(SERVICE), '--mode', 'stdin', '--batch', '4'],
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            process.stdin.write(json.dumps({'id': 'first', 'vector': [0.0] * 64}) + '\n')
            process.stdin.flush()
            ready, _, _ = select.select([process.stdout], [], [], 5)
            self.assertTrue(ready, 'first response should arrive while stdin remains open')
            first = json.loads(process.stdout.readline())
            self.assertEqual(first['id'], 'first')
            self.assertEqual(first['type'], 'result')
            process.stdin.write(json.dumps({'id': 'second', 'vector': [1.0] * 64}) + '\n')
            process.stdin.close()
            remaining = [json.loads(line) for line in process.stdout]
            self.assertEqual(process.wait(timeout=5), 0, process.stderr.read())
            self.assertEqual({r['id'] for r in remaining if r['type'] == 'result'}, {'second'})
            self.assertEqual(remaining[-1]['completed'], 2)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            process.stdout.close()
            process.stderr.close()
            process.stdin.close()

    def test_stream_preserves_identity_and_numerics(self):
        requests = [
            {'id': 'zero', 'vector': [0.0] * 64},
            {'id': 'one', 'vector': [1.0] * 64},
            {'id': 'zero', 'vector': [0.0] * 64},
            {'id': 'bad-size', 'vector': [1.0] * 63},
        ]
        rows = run_service(['--mode', 'stdin', '--batch', '4'], ''.join(json.dumps(r) + '\n' for r in requests))
        results = {r['id']: r for r in rows if r['type'] == 'result'}
        rejects = [r for r in rows if r['type'] == 'reject']
        report = next(r for r in rows if r['type'] == 'report')
        self.assertEqual(set(results), {'zero', 'one'})
        self.assertEqual({r['id'] for r in rejects}, {'zero', 'bad-size'})
        self.assertEqual(report['accepted'], 2)
        self.assertEqual(report['completed'], 2)
        self.assertEqual(report['rejected'], 2)
        weights, bias = model_values()
        for n in range(32):
            self.assertAlmostEqual(results['zero']['output'][n], max(0, bias[n]), delta=1e-5)
            expected = max(0, sum(weights[k * 32 + n] for k in range(64)) + bias[n])
            self.assertAlmostEqual(results['one']['output'][n], expected, delta=1e-4 * (1 + abs(expected)))
        self.assertGreater(report['ownedMetalPeakBytes'], 0)
        self.assertGreaterEqual(report['sampledDevicePeakBytes'], report['ownedMetalPeakBytes'])

    def test_open_arrival_replay_drains_and_reports(self):
        for trace, count in [('burst', 128), ('sparse', 20)]:
            rows = run_service(['--mode', 'replay', '--trace', trace, '--batch', '16', '--summary-only', '--verify'])
            self.assertEqual(len(rows), 1)
            report = rows[0]
            self.assertEqual(report['trace'], trace)
            self.assertEqual(report['accepted'], count)
            self.assertEqual(report['completed'], count)
            self.assertEqual(report['rejected'], 0)
            self.assertEqual(report['failed'], 0)
            self.assertGreater(report['p95LatencyMs'], 0)
            self.assertLess(report['maxScaledError'], 1e-4)
            self.assertTrue(report['verified'])
            self.assertGreater(report['ownedMetalPeakBytes'], 0)
            self.assertEqual(len(report['latencySamplesMs']), count)
            self.assertEqual(sum(report['batchSizes']), count)
            self.assertGreater(report['throughputPerSecond'], 0)

    def test_steady_service_does_not_time_reference_checker(self):
        report = run_service(['--mode', 'replay', '--trace', 'sparse', '--batch', '16', '--summary-only'])[0]
        self.assertFalse(report['verified'])
        self.assertIsNone(report['maxScaledError'])
        self.assertEqual(report['completed'], 20)

    def test_replay_input_digest_is_independent_of_batch_size(self):
        one = run_service(['--mode', 'replay', '--trace', 'burst', '--batch', '1', '--summary-only'])[0]
        sixteen = run_service(['--mode', 'replay', '--trace', 'burst', '--batch', '16', '--summary-only'])[0]
        self.assertEqual(one['modelSha256'], sixteen['modelSha256'])
        self.assertEqual(one['inputSha256'], sixteen['inputSha256'])
        self.assertEqual(len(one['inputSha256']), 64)


if __name__ == '__main__':
    unittest.main()
