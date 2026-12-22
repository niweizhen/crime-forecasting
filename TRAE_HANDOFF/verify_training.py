"""Check first-batch files and metadata. Run from a terminal after 09.
Checks consistency only. Weight reload and independent predictions belong in the training code.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from datetime import datetime, timedelta
from pathlib import Path

from preflight import FIRST, ROOT, read_plan, require, sha

OUT = ROOT/"outputs"/"study_v1"


def read(p):
    with p.open(encoding="utf-8-sig") as f:
        return json.load(f)


def number(x):
    return isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x)


def nonempty(p):
    require(p.is_file() and p.stat().st_size>0, "missing or empty: "+str(p))


def check(out):
    plan = read_plan()
    index = read(out/"first_batch.json")
    require(index["status"]=="complete" and index["mode"]=="formal", "batch not complete")
    require(set(index["runs"])==set(FIRST), "wrong first batch")
    expected = {"train":2394,"validation":457,"test":544}
    require(index["split_counts"]==expected, "unexpected non-M split sizes")
    for f in ("environment.json","geometry.json","events_by_year.csv","conservation.csv",
              "features.json","context.json","split.json","scalers.json","views.json"):
        nonempty(out/"audit"/f)
    nonempty(out/"smoke"/"smoke_report.json")
    for k in ("data_signature","split_signature","target_signature"):
        require(isinstance(index[k],str) and len(index[k])>=12, "missing "+k)
    for k in ("freeze.json","reports/comparison.csv","reports/summary.md","reports/last24.json","reports/weekly.json"):
        nonempty(out/k)
    lock = read(out/"freeze.json")
    require(set(lock["runs"])==set(FIRST), "incomplete freeze")
    require(lock["split_signature"]==index["split_signature"],"freeze split mismatch")
    with (out/"reports/comparison.csv").open(encoding="utf-8-sig",newline="") as f:
        rows = list(csv.DictReader(f))
    require({r["experiment"] for r in rows}>=set(FIRST)|{"last24","weekly"},"comparison lacks rows")
    for name in ("last24","weekly"):
        baseline = read(out/"reports"/(name+".json"))
        require(baseline["split_signature"]==index["split_signature"] and baseline["test_sequences"]==544, name)
        require(number(baseline["brier"]) and 0<=baseline["brier"]<=1, name+" brier")
    for name in FIRST:
        rel = Path(index["runs"][name])
        p = (out/rel).resolve()
        require(not rel.is_absolute() and p.is_relative_to(out.resolve()),"bad run path")
        for f in ("config.json","training_log.csv","best_model.pt","last.pt","validation_metrics.json",
                  "test_metrics.json","reload_check.json","model_report.json","loss_by_origin.csv"):
            nonempty(p/f)
        conf = read(p/"config.json")
        require(conf["experiment"]==name and conf["seed"]==2025 and conf["mode"]=="formal",name+" config")
        require(conf["channels"]==plan[name]["channels"],name+" channel order")
        require(conf["allocation"]==plan[name]["allocation"],name+" allocation")
        for k in ("data_signature","split_signature","target_signature"):
            require(conf[k]==index[k],name+" "+k)
        with (p/"training_log.csv").open(encoding="utf-8-sig",newline="") as f:
            epochs = list(csv.DictReader(f))
        require(len(epochs)>=1 and all(math.isfinite(float(r["validation_nll"])) for r in epochs),name+" epochs")
        require([int(r["epoch"]) for r in epochs]==list(range(1,len(epochs)+1)),name+" discontinuous epoch log")
        rep = read(p/"model_report.json")
        require(rep["status"]=="complete" and rep["split_counts"]==expected,name+" incomplete")
        require(rep["stop_reason"] in ("early_stopping","max_epochs"),name+" invalid stop")
        require(1<=rep["best_epoch"]<=len(epochs)<=20,name+" best epoch")
        require(len(epochs)==20 or (rep["stop_reason"]=="early_stopping" and len(epochs)-rep["best_epoch"]>=8),name+" short run")
        reload = read(p/"reload_check.json")
        require(reload["passed"] is True and number(reload["max_abs_diff"]) and 0<=reload["max_abs_diff"]<=1e-5,name+" reload")
        frozen = lock["runs"][name]
        require(conf["run_signature"]==frozen["run_signature"] and len(conf["run_signature"])>=12,name+" configuration changed")
        require(number(frozen["threshold"]),name+" invalid frozen threshold")
        require(sha(p/"best_model.pt")==frozen["best_sha256"],name+" changed weights")
        for split in ("validation","test"):
            scores = read(p/(split+"_metrics.json"))
            require(scores["n_sequences"]==expected[split],name+" missing "+split)
            for k in ("area_weighted_nll","brier","pr_auc","f1","count_mae","decision_threshold"):
                require(number(scores[k]) and scores[k]>=0,name+" invalid "+k)
            require(all(scores[k]<=1 for k in ("pr_auc","f1","brier","decision_threshold")),name+" out of range")
            require(abs(scores["decision_threshold"]-frozen["threshold"])<1e-8,name+" threshold changed")
        with (p/"loss_by_origin.csv").open(encoding="utf-8-sig",newline="") as f:
            pts=list(csv.DictReader(f))
        require(len(pts)==len({r["target_interval_start"] for r in pts})==544,name+" wrong test origins")
        actual = [datetime.fromisoformat(r["target_interval_start"]) for r in pts]
        dates = [datetime(2023,4,3,12) + timedelta(hours=12*i) for i in range(544)]
        require(actual==dates,name+" test dates shifted, missing or unsorted")
        require(all(math.isfinite(float(r["nll_sum"])) and math.isfinite(float(r["weight_sum"])) and float(r["weight_sum"])>0 for r in pts),name+" origin losses")
        nll=sum(float(r["nll_sum"]) for r in pts)/sum(float(r["weight_sum"]) for r in pts)
        require(math.isclose(nll,scores["area_weighted_nll"],rel_tol=1e-5,abs_tol=1e-7),name+" NLL mismatch")
        print(name,"OK",len(epochs),"epochs, test weighted NLL",nll)
    print("FIRST BATCH FILE CHECK PASSED. See study report for data and reload audits.")


if __name__=="__main__":
    try:
        check(OUT)
    except (OSError,ValueError,KeyError,TypeError) as exc:
        print("NOT VERIFIED:",exc)
        sys.exit(2)
