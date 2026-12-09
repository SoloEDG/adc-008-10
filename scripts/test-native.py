import json, subprocess, unittest, statistics, runpy
from unittest.mock import patch
from types import SimpleNamespace
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
class NativeTests(unittest.TestCase):
 def run_bench(self,*args):
  return subprocess.run([str(ROOT/'native/bench'),*args],capture_output=True,text=True)
 def test_real_paths_and_tail_reference(self):
  for backend in ['cpu','metal']:
   p=self.run_bench('--backend',backend,'--shape','7,13,11','--repeats','3')
   self.assertEqual(p.returncode,0,p.stderr)
   d=json.loads(p.stdout); self.assertEqual(d['backend'],backend)
   for r in d['results']:
    self.assertTrue(r['valid']); self.assertGreater(r['checksum'],0)
    self.assertEqual(len(r['unfused']['samplesMs']),3)
    self.assertEqual(r['unfused']['passes'],3); self.assertEqual(r['fused']['passes'],1)
    self.assertEqual(r['unfused']['bufferBytes']-r['fused']['bufferBytes'],2*7*11*4)
 def test_even_median_and_tiny_kernel(self):
  for backend in ['cpu','metal']:
   p=self.run_bench('--backend',backend,'--shape','1,1,1','--repeats','2')
   self.assertEqual(p.returncode,0,p.stderr)
   for mode in ['unfused','fused']:
    row=json.loads(p.stdout)['results'][0][mode]
    self.assertTrue(all(t>0 for t in row['samplesMs']))
    self.assertAlmostEqual(row['medianMs'],statistics.median(row['samplesMs']),delta=1e-10)
 def test_gpu_numerical_failure_is_not_blocked(self):
  replies=[SimpleNamespace(returncode=0,stdout='{}',stderr=''),SimpleNamespace(returncode=2,stdout='{"results":[{"valid":false}]}',stderr='')]
  with patch('subprocess.run',side_effect=replies):
   with self.assertRaisesRegex(RuntimeError,'numerical validation failed'):
    runpy.run_path(str(ROOT/'scripts/benchmark.py'))
 def test_fixed_seed_and_invalid_shape(self):
  args=['--backend','cpu','--shape','3,5,7','--repeats','2']
  a=json.loads(self.run_bench(*args).stdout); b=json.loads(self.run_bench(*args).stdout)
  self.assertEqual(a['results'][0]['checksum'],b['results'][0]['checksum'])
  for shape in ['0,2,3','-1,2,3','2,3','2,3,4junk','99999999,2,3']:
   self.assertNotEqual(self.run_bench('--shape',shape).returncode,0)
if __name__=='__main__': unittest.main()
