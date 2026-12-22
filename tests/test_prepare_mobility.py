"""Exercise the optional importer against synthetic exports and the project grid."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.prepare_mobility import NAMES, prepare, grid_mapper, load_releases, half_days


class MobilityTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.raw = self.root / "exports"
        self.raw.mkdir()
        self.out = self.root / "output"
        self.log = self.root / "releases.csv"
        self.row = dict(placekey="test-A",longitude=-118.25,latitude=34.05,
                        top_category="Grocery Stores",date_range_start="2018-12-31T00:00:00-08:00",
                        visits_by_each_hour=json.dumps([1]*168))

    def run_import(self):
        return prepare(self.raw,self.out,self.log)

    def test_empty(self):
        self.assertIsNone(self.run_import())
        self.assertFalse(self.out.exists())

    def test_intake(self):
        a = self.row
        b = dict(a,placekey="test-B",top_category="Restaurants and Other Eating Places",
                 visits_by_each_hour=json.dumps(list(range(168))))
        pd.DataFrame([a,b,dict(a,placekey="away",longitude=-119.9)]).to_csv(self.raw/"1.csv.gz",index=False)
        pd.DataFrame([a]).rename(columns=str.upper).to_csv(self.raw/"2.csv",index=False)
        c = dict(a,placekey="test-C",date_range_start="2023-12-25",top_category="Unknown test",
                 visits_by_each_hour=[0]*168)
        pd.DataFrame([c]).to_parquet(self.raw/"3.parquet",index=False)
        self.log.write_text("week_start,available_at\n2018-12-31,2019-01-10 06:00:00\n")
        dest = self.run_import()
        first = pd.read_parquet(dest/"2018-12-31.parquet")
        self.assertEqual(len(first),12)
        self.assertEqual(first.frame_start.min(),pd.Timestamp("2019-01-01"))
        self.assertEqual(first.grid_id.unique().tolist(),[6252])
        self.assertTrue(first.m_sale.eq(12).all())
        self.assertEqual(first.m_food.iloc[0],sum(range(24,36)))
        self.assertEqual(first[list(NAMES)].sum().sum(),144+sum(range(24,168)))
        np.testing.assert_allclose(first.m_entropy,np.log(2))
        self.assertTrue(first.m_poi_count.eq(2).all())
        self.assertTrue(first.available_at.eq(pd.Timestamp("2019-01-10 06:00")).all())
        last = pd.read_parquet(dest/"2023-12-25.parquet")
        self.assertTrue(last.available_at.isna().all())
        self.assertEqual(last.frame_start.max(),pd.Timestamp("2023-12-31 12:00"))
        self.assertTrue(last.m_unmapped_count.eq(1).all())
        self.assertEqual(last[list(NAMES)].sum().sum(),0)
        cov = pd.read_csv(dest/"coverage.csv")
        self.assertEqual(len(cov),261)
        self.assertEqual(cov.grid_count.eq(0).sum(),259)
        stats = json.loads((dest/"manifest.json").read_text())["counts"]
        self.assertEqual(stats["duplicate_rows"],1)
        self.assertEqual(stats["outside_city"],1)

    def test_conflict(self):
        pd.DataFrame([self.row,dict(self.row,visits_by_each_hour=json.dumps([2]*168))]).to_csv(
            self.raw/"bad.csv",index=False)
        with self.assertRaisesRegex(ValueError,"Conflicting duplicate"):
            self.run_import()
        self.assertFalse(list(self.out.glob("run_*")))

    def test_bad_lengths_or_totals(self):
        for x in ([0]*167,[0]*169,[1]*167+[-1],[np.nan]*168):
            with self.assertRaises(ValueError):
                half_days(x)

    def test_release_boundary(self):
        self.log.write_text("week_start,available_at\n2019-01-07,2019-01-08 00:00\n")
        with self.assertRaises(ValueError):
            load_releases(self.log)

    def test_single_point(self):
        grid = grid_mapper()
        self.assertEqual(grid(np.array([-118.25]),np.array([34.05])).tolist(),[6252])


if __name__=="__main__":
    unittest.main()
