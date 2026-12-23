import csv
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
import unittest
from importlib.util import find_spec
from plan import check, make, pairs, load, mask_batch
from paired import evaluate, read

class Test(unittest.TestCase):
    def test_registry(self):
        p=check(make())
        self.assertEqual(len(p),17)
        self.assertEqual(len(pairs()),16)
        self.assertEqual([(r['without'],r['with'],r['factor']) for r in load('contrasts.csv')],pairs())
        for r in load('models.csv'):
            v=p[r['experiment']]
            self.assertEqual(r['zero_fast'].split(),v['zero_fast'])
            self.assertEqual(int(r['active']),v['active'])
            self.assertEqual(r['allocation'],v['allocation'])
        self.assertEqual(set(p['DROP_NEAR']['zero_fast'])|set(p['DROP_FAR']['zero_fast']),set(p['DROP_RING']['zero_fast']))
        self.assertEqual(p['DROP_U']['zero_fast'],p['AREA_NO_U']['zero_fast'])
        self.assertEqual(p['LOCAL_X']['active'],77)
        self.assertEqual(len([v for v in p.values() if v['phase']=='A']),6)

    @unittest.skipUnless(find_spec('torch'),'Run in training environment with PyTorch')
    def test_torch(self):
        import torch
        for p in make().values():
            n=len(p['channels']['fast'])
            x=torch.ones(2,3,n,5,5)
            y=mask_batch(x,2,p)
            self.assertTrue(torch.all(x==1))
            self.assertEqual(y.sum().item(),30*5*(n-len(p['zero_fast'])))
            self.assertTrue(torch.all(y[:,:,p['zero_fast_indices']]==0))
            with self.assertRaises(ValueError):
                mask_batch(x,1,p)
    def test_pairs(self):
        with tempfile.TemporaryDirectory() as root:
            files={}
            for k in make():
                files[k]=Path(root)/(k+'.csv')
                with files[k].open('w',newline='') as f:
                    wr=csv.writer(f)
                    wr.writerow(['target_interval_start','nll_sum','weight_sum'])
                    for j in range(544):
                        w=1+j%3
                        wr.writerow([datetime(2023,4,3,12)+timedelta(hours=12*j),w*(2 if k=='DROP_U' else 1),w])
            result=evaluate(files)
            self.assertEqual(len(result),17)
            self.assertEqual(len(evaluate(files,phase='A')),10)
            u=next(r for r in result if r['without']=='DROP_U')
            self.assertEqual([u[k] for k in ('gain','low95','high95')],[1,1,1])
            self.assertEqual(result[-1]['gain'],0)
            bad=files['CORE']
            bad.write_text(bad.read_text().replace('2023-04-03','2023-04-04'))
            with self.assertRaises(ValueError):
                read(bad)

if __name__=='__main__':
    unittest.main(verbosity=2)
