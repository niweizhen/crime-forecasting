"""第二阶段单项消融单元测试（计划/屏蔽/三情景/视图清单/身份守恒）。"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
import ablation_core as ac  # noqa: E402
import ablation_audit as aa  # noqa: E402


class AblationPlanMaskTests(unittest.TestCase):
    def test_plan_contracts_and_phase_lists(self):
        self.assertEqual(len(ac.SPECS), 17)
        self.assertEqual(len(ac.PAIRS), 16)
        self.assertEqual(len(ac.new_experiments("A")), 6)
        self.assertEqual(len(ac.new_experiments("all")), 14)
        self.assertEqual(ac.new_experiments("A"), ["TPLUS", "SPLUS", "DROP_U", "AREA_NO_U", "DROP_J", "DROP_RING"])
        self.assertEqual(len(ac.phase_experiments("A")), 9)
        self.assertEqual(len(ac.phase_experiments("all")), 17)
        for name, sp in ac.SPECS.items():
            fast = sp["channels"]["fast"]
            self.assertEqual([fast[i] for i in sp["zero_fast_indices"]], sp["zero_fast"])
            self.assertFalse(any(c.startswith(("M_", "m_")) for cols in sp["channels"].values() for c in cols))
            if sp["phase"] in ("A", "B"):
                self.assertEqual(sp.get("mobility", "none"), "none")
        # X 与 Q 永不屏蔽
        xq = {"c_x12", "p_x12", "a_x12", "r_x12"} | {c for c in ac.SPECS["CORE"]["channels"]["fast"] if c.endswith("_ok")}
        for name, sp in ac.SPECS.items():
            self.assertEqual(set(sp["zero_fast"]) & xq, set(), name)
        self.assertTrue(set(ac.SPECS["DROP_NEAR"]["zero_fast"]) | set(ac.SPECS["DROP_FAR"]["zero_fast"]) == set(ac.SPECS["DROP_RING"]["zero_fast"]))
        self.assertEqual(ac.SPECS["LOCAL_X"]["active"], 77)
        self.assertEqual(ac.SPECS["LOCAL_D"]["active"], 105)

    def test_area_no_u_uses_core_width_area_not_ctrl(self):
        sp = ac.SPECS["AREA_NO_U"]
        self.assertEqual(sp["allocation"], "area")
        self.assertEqual(sp["base"], "CORE")
        self.assertEqual(len(sp["channels"]["fast"]), 72)
        self.assertEqual(sp["zero_fast"], ["p_sd_d7", "p_sd_err", "r_sd_d7", "r_sd_err"])
        self.assertEqual(sp["active"], 129)
        m = ac._stage_manifest("AREA_NO_U")
        self.assertEqual(m["allocation"], "area")
        self.assertEqual(m["branches"]["fast"]["cache_path"], "model_cache/area/fast.npy")
        self.assertEqual(m["branches"]["fast"]["count"], 72)
        self.assertEqual(m["zero_fast"], sp["zero_fast"])
        ctrl = ac._stage_manifest("DROP_U")
        self.assertEqual(ctrl["branches"]["fast"]["cache_path"], "model_cache/mean3/fast.npy")
        self.assertNotEqual(ctrl["view_signature"], m["view_signature"])

    def test_tplus_splus_native_widths(self):
        tp = ac._stage_manifest("TPLUS")
        sp = ac._stage_manifest("SPLUS")
        self.assertEqual(tp["branches"]["fast"]["count"], 72)
        self.assertEqual(tp["branches"]["temporal"]["count"], 24)
        self.assertEqual(tp["branches"]["socioeconomic"]["count"], 26)
        self.assertEqual(sp["branches"]["temporal"]["count"], 14)
        self.assertEqual(sp["branches"]["socioeconomic"]["count"], 30)
        self.assertEqual(ac.SPECS["TPLUS"]["zero_fast"], [])
        self.assertEqual(ac.SPECS["SPLUS"]["zero_fast"], [])
        self.assertNotEqual(tp["view_signature"], sp["view_signature"])

    def test_mask_batch_layout_and_non_inplace(self):
        for name in ("DROP_U", "DROP_RING", "DROP_D7", "LOCAL_X", "AREA_NO_U", "TPLUS"):
            sp = ac.SPECS[name]
            n = len(sp["channels"]["fast"])
            x = torch.ones((2, 3, 4, 5, n))  # B,T,H,W,C（生产 fast 布局）
            x0 = x.clone()
            y = ac.plan_mod.mask_batch(x, 4, sp)
            self.assertTrue(torch.equal(x, x0), "mask_batch 不得原地修改")
            ids = sp["zero_fast_indices"]
            if ids:
                self.assertIsNot(y, x)
                self.assertTrue(torch.all(y[..., ids] == 0))
                keep = [i for i in range(n) if i not in ids]
                self.assertTrue(torch.equal(y[..., keep], x[..., keep]))
                self.assertEqual(float(y.sum().item()), float(x.sum().item()) - len(ids) * x[..., 0].numel())
            else:
                self.assertTrue(torch.equal(y, x))
            with self.assertRaises(ValueError):
                ac.plan_mod.mask_batch(x, 2, sp)  # 错轴（H=4/95 不等于通道宽）

    def test_apply_fast_mask_preserves_other_fields(self):
        sp = ac.SPECS["DROP_HALF"]
        n = len(sp["channels"]["fast"])
        torch.manual_seed(0)
        fast = torch.randn((2, 3, 4, 5, n))
        batch = {"fast": fast, "temporal": torch.ones((2, 3, 2)), "target_count": torch.ones((2, 3)), "weight": torch.ones((2, 3))}
        masked, changed = ac.apply_fast_mask(batch, sp)
        self.assertTrue(changed)
        self.assertTrue(torch.all(masked["fast"][..., sp["zero_fast_indices"]] == 0))
        self.assertTrue(torch.equal(batch["fast"], fast))
        for k in ("temporal", "target_count", "weight"):
            self.assertIs(masked[k], batch[k])
        # 禁用列注入扰动经屏蔽后输出逐值一致
        pert = fast.clone()
        pert[..., sp["zero_fast_indices"]] += 7.5
        p2 = dict(batch); p2["fast"] = pert
        m2, _ = ac.apply_fast_mask(p2, sp)
        self.assertTrue(torch.equal(masked["fast"], m2["fast"]))


class SyntheticAndStrataTests(unittest.TestCase):
    def test_three_scenario_residual_and_u(self):
        r = aa.synthetic_u_check()
        self.assertTrue(r["passed"])
        self.assertEqual(r["residuals"], [2.0, 2.8, 1.6])
        self.assertAlmostEqual(r["mean3_residual_mean"], 2.1333333333333333, places=6)
        self.assertAlmostEqual(r["u_ddof0"], 0.49888765, places=5)
        # ddof=0 与 ddof=1 不同（验证使用总体标准差）
        arr = np.array([2.0, 2.8, 1.6])
        self.assertNotAlmostEqual(float(arr.std(ddof=0)), float(arr.std(ddof=1)), places=3)

    def test_rd_strata_counts(self):
        rw = pd.read_parquet(ac.sc.PROCESSED_STUDY / "rd_weights.parquet")
        gr = pd.read_parquet(ac.sc.PROCESSED_STUDY / "grid_reference.parquet")
        cnt = rw.groupby("grid_id")["reporting_district"].nunique()
        n = np.array([int(cnt.get(int(g), 0)) for g in gr["grid_id"]])
        self.assertEqual(len(n), 6121)
        self.assertEqual(int((n == 0).sum()), 653)
        self.assertEqual(int((n == 1).sum()), 1885)
        self.assertEqual(int((n >= 2).sum()), 6121 - 653 - 1885)

    def test_mask_contract_and_no_study_mutation(self):
        # 阶段视图仅写在 data/processed/ablation_v1，首轮清单只读且签名稳定
        m_core = json.loads((ac.sc.VIEWS / "CORE" / "dataset_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(m_core["view_signature"], ac.FIRST_VIEW_SIGS["CORE"]["view_signature"])
        sp = ac.SPECS["DROP_U"]
        self.assertEqual(sp["zero_fast_indices"], [28, 29, 58, 59])
        man = ac._stage_manifest("DROP_U")
        self.assertEqual(man["mask_contract"]["channel_axis"], 4)
        self.assertTrue(man["mask_contract"]["non_inplace"])
        self.assertEqual(man["mask_contract"]["zero_fast_indices"], [28, 29, 58, 59])


if __name__ == "__main__":
    unittest.main(verbosity=2)
