"""Production-logic tests for study_v1 (no network, no long training)."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import study_core as sc  # noqa: E402
import common_utils as cu  # noqa: E402

PROCESSED = sc.PROCESSED_STUDY
AUDIT = sc.OUT / "audit"


class CoreDataLogicTests(unittest.TestCase):
    def test_parse_event_time_missing_and_2400(self):
        dates = pd.Series(["01/02/2020"] * 6)
        times = pd.Series(["1430", "2400", "", "25:00", "0045", "845"])
        out, info = sc.parse_event_time(dates, times)
        self.assertEqual(out.iloc[0], pd.Timestamp("2020-01-02 14:30:00"))
        self.assertEqual(out.iloc[1], pd.Timestamp("2020-01-03 00:00:00"))
        self.assertTrue(pd.isna(out.iloc[2]), "missing time must not be imputed to midnight")
        self.assertTrue(pd.isna(out.iloc[3]))
        self.assertEqual(out.iloc[4], pd.Timestamp("2020-01-02 00:45:00"), "leading-zero times must be preserved")
        self.assertEqual(out.iloc[5], pd.Timestamp("2020-01-02 08:45:00"))
        self.assertEqual(info["missing_time"], 1)
        self.assertEqual(info["midnight_2400"], 1)
        self.assertEqual(info["invalid_time"], 1)

    def test_dedup_within_cross_batch_and_conflict(self):
        keys = ["k1", "k1", "", "k1", "k2", "k3"]
        sig = np.array([10, 10, 5, 99, 7, 8], dtype=np.int64)
        seen: dict[str, int] = {}
        keep1, info1 = sc.dedup_keys_batch(pd.Series(keys[:3]), sig[:3], seen)
        self.assertEqual(keep1.tolist(), [True, False, True], "within duplicate dropped, empty key kept")
        self.assertEqual(info1["duplicate_within_batch"], 1)
        self.assertEqual(info1["missing_key"], 1)
        keep2, info2 = sc.dedup_keys_batch(pd.Series(keys[3:]), sig[3:], seen)
        self.assertEqual(keep2.tolist(), [False, True, True], "cross-batch duplicate dropped")
        self.assertEqual(info2["duplicate_cross_batch"], 1)
        # same key k2 with different signature in a new batch -> conflict, keep first occurrence
        keep3, info3 = sc.dedup_keys_batch(pd.Series(["k2"]), np.array([123], dtype=np.int64), seen)
        self.assertEqual(keep3.tolist(), [False])
        self.assertEqual(info3["duplicate_conflict"], 1)

    def test_half_day_boundaries_and_frames(self):
        frames = sc.frame_starts()
        self.assertEqual(len(frames), 3652)
        self.assertEqual(frames[0], pd.Timestamp("2019-01-01 00:00:00"))
        self.assertEqual(frames[1], pd.Timestamp("2019-01-01 12:00:00"))
        self.assertEqual(frames[-1], pd.Timestamp("2023-12-31 12:00:00"))
        fi = sc.frame_index()
        self.assertEqual(fi.loc[1, "frame_start"], pd.Timestamp("2019-01-01 12:00:00"))
        self.assertEqual(fi.loc[1, "half_day"], 1)
        self.assertEqual(sc.half_day_start(pd.Series([pd.Timestamp("2020-05-05 18:00:00")])).iloc[0], pd.Timestamp("2020-05-05 12:00:00"))

    @unittest.skipUnless((PROCESSED / "grid_reference.parquet").exists(), "grid artifacts not built")
    def test_point_mapper_center_backfill_and_flags(self):
        from pyproj import Transformer
        grid_meta = json.loads((PROCESSED / "grid_meta.json").read_text(encoding="utf-8"))
        ref = pd.read_parquet(PROCESSED / "grid_reference.parquet")
        city, _ = sc.load_city_metric()
        lookup = np.full((int(grid_meta["height"]), int(grid_meta["width"])), -1, dtype=np.int64)
        lookup[ref["row"].to_numpy(), ref["col"].to_numpy()] = ref["grid_id"].to_numpy()
        assign, _, _ = sc.build_point_mapper(grid_meta, lookup, city)
        inv = Transformer.from_crs(sc.EPSG_METRIC, 4326, always_xy=True)
        sample = ref.iloc[:: max(1, len(ref) // 50)]
        x = float(grid_meta["x0"]) + (sample["col"].to_numpy() + 0.5) * float(grid_meta["cell_size_m"])
        y = float(grid_meta["y1"]) - (sample["row"].to_numpy() + 0.5) * float(grid_meta["cell_size_m"])
        lon, lat = inv.transform(x, y)
        gid, flags = assign(lon, lat)
        for g, row, col in zip(gid, sample["row"], sample["col"]):
            if g >= 0:
                rr, cc = np.where(lookup == g)
                self.assertEqual((int(rr[0]), int(cc[0])), (int(row), int(col)), "center point must map to itself")
        gid2, flags2 = assign(np.array([np.nan, 0.0, -118.25]), np.array([np.nan, 0.0, 34.05]))
        self.assertTrue(flags2["missing_coord"][0] and flags2["zero_coord"][1])
        self.assertGreaterEqual(int(gid2[2]), 0, "valid LA point must map inside city")

    def test_decompose_series_formula_and_invariance(self):
        x = np.arange(57, dtype=np.float64)[:, None]
        d = sc.decompose_series(x)
        self.assertAlmostEqual(float(d["b28"][-1, 0]), 27.5, places=9)
        self.assertAlmostEqual(float(d["d7"][-1, 0]), 21.0, places=9)
        self.assertAlmostEqual(float(d["s24"][-1, 0]), 111.0, places=9)
        self.assertAlmostEqual(float(d["m3"][-1, 0]), 53.5, places=9)
        self.assertAlmostEqual(float(d["half"][-1, 0]), -5.5, places=9)
        self.assertAlmostEqual(float(d["week"][-1, 0]), (21.0 - 38.0 + 5.5) / 3.0, places=9)
        self.assertTrue(np.isnan(d["b28"][55, 0]) and not np.isnan(d["b28"][56, 0]))
        self.assertFalse(np.isnan(d["x12"][0, 0]))
        rng = np.random.default_rng(7)
        series = rng.poisson(1.5, size=(120, 4)).astype(np.float64)
        a = sc.decompose_series(series)
        b_series = series.copy()
        b_series[90:] += 5
        b = sc.decompose_series(b_series)
        for k in ("x12", "s24", "m3", "b28", "d7", "half", "week", "err"):
            av, bv = a[k][:90], b[k][:90]
            fin = np.isfinite(av) & np.isfinite(bv)
            self.assertLess(float(np.max(np.abs(av[fin] - bv[fin]))), 1e-12, "future values leaked into past")

    def test_ring_adjacency_and_statistics(self):
        rows = np.array([0, 0, 1, 1, 2], dtype=np.int64)
        cols = np.array([0, 1, 0, 1, 2], dtype=np.int64)
        adj = sc.build_ring_adjacency(rows, cols, 3, 3)
        for r in (1, 2):
            m = adj[r].tocoo()
            self.assertTrue((m.row != m.col).all(), "no self loops")
            keys = list(zip(m.row.tolist(), m.col.tolist()))
            self.assertEqual(len(keys), len(set(keys)), "no duplicate ring neighbors")
        vals = np.ones((3, 5), dtype=np.float32)
        ok = np.ones((3, 5), dtype=bool)
        mean_v, good = sc.ring_stat(vals, ok, adj[1], 2)
        # corner (0,0) has only 2 neighbors in this tiny grid -> threshold met at radius 1
        self.assertTrue(good[0, 0])
        self.assertAlmostEqual(float(mean_v[0, 0]), 1.0)
        vals2 = np.array([[1.0, 2.0, 3.0, 4.0, 5.0]] * 3, dtype=np.float32)
        mean_v2, good2 = sc.ring_stat(vals2, ok, adj[1], 2)
        self.assertAlmostEqual(float(mean_v2[0, 0]), 3.0, places=6)

    def test_fit_transform_contracts(self):
        vals = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float64)
        mask = np.array([[True], [True], [True], [False]])
        out, st = sc.fit_transform(vals, mask, "minmax_train")
        self.assertAlmostEqual(float(out[0, 0]), 0.0)
        self.assertAlmostEqual(float(out[2, 0]), 1.0)
        self.assertAlmostEqual(float(out[3, 0]), 1.5)  # non-masked location transformed with train params; caller applies mask
        out2, st2 = sc.fit_transform(vals, mask, "log1p_minmax_train")
        self.assertAlmostEqual(float(out2[2, 0]), 1.0, places=6)
        out3, st3 = sc.fit_transform(vals - 1.5, mask, "asinh_signed")
        self.assertTrue(st3["scale"] > 0)
        self.assertLessEqual(float(out3.min()), 0.0)
        self.assertGreaterEqual(float(out3.max()), 0.0)
        const, stc = sc.fit_transform(np.ones((3, 2)), np.ones((3, 2), bool), "minmax_train")
        self.assertTrue(stc["constant"])
        self.assertEqual(stc["constant_policy"], "identity_passthrough")
        self.assertTrue(np.allclose(const, 1.0))

    def test_acs_cleaning_and_ratios(self):
        row = {c: 10 for c in sc.ACS_API_VARIABLES}
        row.update({"NAME": "x", "state": "06", "county": "037", "tract": "123456", "block group": "2"})
        raw = pd.DataFrame([row, dict(row, tract="654321")])
        ratio_feat = next(iter(sc.ACS_RATIO_SPECS))
        num_col, den_col, scale = sc.ACS_RATIO_SPECS[ratio_feat]
        raw.loc[0, num_col] = -999999999
        raw.loc[1, den_col] = 20
        sem, audit = sc.build_acs_semantic(raw)
        self.assertTrue(pd.isna(sem.loc[0, ratio_feat]), "negative ACS code must be removed, not used")
        self.assertAlmostEqual(float(sem.loc[1, ratio_feat]), 10 / 20 * scale, places=9)
        self.assertEqual(sem.loc[0, "GEOID"], "060371234562")
        self.assertGreater(audit["invalid_before_clean"], 0)
        self.assertEqual(len(sc.S26_CHANNELS), 26)

    def test_hurdle_loss_global_weighting_and_crosscheck(self):
        torch.manual_seed(1)
        B, H, W = 2, 4, 5
        logits = torch.randn(B, H, W, 3) * 2
        target = torch.randint(0, 6, (B, H, W)).float()
        mask = torch.rand(H, W) > 0.2
        weight = torch.rand(H, W) * 2
        num, den = cu.hurdle_nb_parts(logits, target, mask, weight)
        per_cell = cu.hurdle_nb_per_cell_nll(logits, target)
        w = (mask.float()[None] * weight.float()[None]).expand(B, H, W)
        self.assertAlmostEqual(float(den.item()), float(w.sum().item()), places=5)
        self.assertAlmostEqual(float(num.item()), float((per_cell * w).sum().item()), places=4)
        st = cu.hurdle_nb_statistics(logits)
        nll_np = cu.hurdle_nll_cells(st["occurrence_probability"].numpy(), st["expected_count"].numpy(),
                                    target.numpy(), st["mean"].numpy(), st["dispersion"].numpy())
        w_np = np.broadcast_to((mask * weight).numpy().astype(np.float64), nll_np.shape)
        np_mean = float((nll_np * w_np).sum() / w_np.sum())
        self.assertAlmostEqual(float(num.item()) / float(den.item()), np_mean, places=4)
        self.assertTrue(torch.isfinite(logits).all())


@unittest.skipUnless((AUDIT / "views.json").exists(), "dataset artifacts not built")
class BuiltArtifactContractTests(unittest.TestCase):
    def test_split_counts_and_anchors(self):
        split = json.loads((AUDIT / "split.json").read_text(encoding="utf-8"))
        self.assertEqual(split["split_counts"], {"train": 2394, "validation": 457, "test": 544})
        self.assertEqual(split["first_prediction_starts"]["train"], "2019-02-12 00:00:00")
        self.assertEqual(split["first_prediction_starts"]["test"], "2023-04-03 12:00:00")
        df = pd.read_parquet(PROCESSED / "native" / "split_index.parquet")
        self.assertEqual(df.groupby("split")["candidate_start_index"].count().to_dict(),
                         {"train": 2394, "validation": 457, "test": 544})
        for left, right in (("train", "validation"), ("validation", "test")):
            l = pd.to_datetime(df.loc[df["split"].eq(left), "target_interval_end"]).max()
            r = pd.to_datetime(df.loc[df["split"].eq(right), "raw_history_start"]).min()
            margin = (r - l).total_seconds() / 3600 / 12
            self.assertGreaterEqual(margin, 1, "validation/test raw history must start after previous target ends")
            self.assertEqual(margin, 1)
            self.assertEqual(sc.PURGE_FRAMES, 86)

    def test_view_contracts_and_no_mobility(self):
        views = json.loads((AUDIT / "views.json").read_text(encoding="utf-8"))["views"]
        self.assertEqual(views["CTRL"]["branch_counts"], {"fast": 16, "temporal": 14, "socioeconomic": 26, "static": 21})
        self.assertEqual(views["CORE"]["branch_counts"], {"fast": 72, "temporal": 14, "socioeconomic": 26, "static": 21})
        self.assertEqual(views["CORE_TS"]["branch_counts"], {"fast": 72, "temporal": 24, "socioeconomic": 30, "static": 21})
        for exp in ("CTRL", "CORE", "CORE_TS"):
            planned = sc.get_experiment_plan(exp)["channels"]
            manifest = json.loads((PROCESSED / "views" / exp / "dataset_manifest.json").read_text(encoding="utf-8"))
            for b in ("fast", "temporal", "socioeconomic", "static"):
                got = manifest["branches"][b]["columns"]
                self.assertEqual(got, planned[b], f"{exp}.{b} must follow channels.csv order")
                self.assertFalse(any(c.startswith("M_") or c.startswith("m_") for c in got))
            self.assertEqual(manifest["allocation"], sc.get_experiment_plan(exp)["allocation"])
        plan = sc.get_experiment_plan("CORE")
        sc.require_mobility_ready(plan)  # CORE must pass without any M data
        plan_m = dict(plan, experiment="AM0", mobility="advan_weekly",
                      channels={**plan["channels"], "fast": plan["channels"]["fast"] + ["m_const"]})
        with self.assertRaisesRegex(RuntimeError, "M|mobility|Advan|缺"):
            sc.require_mobility_ready(plan_m)

    def test_scaled_cache_masks_and_shapes(self):
        meta = json.loads((PROCESSED / "model_cache" / "common" / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["shapes"]["fast"], [3652, 152, 95, 72])
        scalers = json.loads((AUDIT / "scalers.json").read_text(encoding="utf-8"))
        self.assertEqual(scalers["fit_frames"], [56, 2477])
        fast = np.load(PROCESSED / "model_cache" / "area" / "fast.npy", mmap_mode="r")
        self.assertEqual(fast.shape, (3652, 152, 95, 72))
        raw_area = np.load(PROCESSED / "features" / "area" / "fast_features.npy", mmap_mode="r")
        # check a few frames: non-Q masked channel invalid cells must be zero in scaled cache
        ch_names = meta["channels"]["fast"]
        q_cols = {c: ch_names.index(c) for c in ch_names if c.endswith("_ok")}
        q_mask = np.asarray(raw_area[q_cols["c_ok"], 200]) > 0.5
        rows = np.load(PROCESSED / "model_cache" / "common" / "cell_rows.npy")
        cols = np.load(PROCESSED / "model_cache" / "common" / "cell_cols.npy")
        scaled_c_x12 = np.asarray(fast[200, rows, cols, ch_names.index("c_x12")])
        self.assertTrue(np.all(scaled_c_x12[~q_mask] == 0), "invalid Q cells must be zero after scaling")
        self.assertTrue(np.isfinite(np.asarray(fast[200])).all())

    def test_geometry_weight_conservation_and_features_audit(self):
        geom = json.loads((AUDIT / "geometry.json").read_text(encoding="utf-8"))
        self.assertEqual(geom["pieces"]["max_rd_weight_sum_error"] <= 1e-6, True)
        self.assertEqual(geom["center_backfill"]["row_col_formula_backfill_rate"], 1.0)
        feat = json.loads((AUDIT / "features.json").read_text(encoding="utf-8"))
        self.assertTrue(feat["passed"])
        self.assertTrue(feat["formula_reference"]["passed"])
        self.assertTrue(feat["future_perturbation_invariance"]["passed"])
        self.assertEqual(feat["rings"]["self_loops"], 0)
        self.assertEqual(feat["rings"]["duplicate_pairs"], 0)

    @unittest.skipUnless((sc.OUT / "smoke" / "smoke_report.json").exists(), "smoke report not yet produced")
    def test_smoke_report_contract(self):
        rep = json.loads((sc.OUT / "smoke" / "smoke_report.json").read_text(encoding="utf-8"))
        self.assertFalse(rep["test_predictions_generated"])
        self.assertFalse(rep["formal_directories_written"])
        for exp in ("CTRL", "CORE", "CORE_TS"):
            self.assertTrue(rep["experiments"][exp]["finite_logits"])
            self.assertTrue(rep["experiments"][exp]["gradients_all_finite"])
            self.assertGreater(rep["experiments"][exp]["parameters_changed_after_updates"]["changed_parameter_tensors"], 0)
        self.assertTrue(rep["core_ts_resume_trial"]["continuity_checks"]["passed"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
