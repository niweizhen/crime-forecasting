"""第二阶段单项消融独立入口：audit/smoke/fit/freeze/evaluate/report/verify。

用法（项目根目录）：
  python tools/run_ablation.py audit --phase all
  python tools/run_ablation.py smoke --phase all
  python tools/run_ablation.py fit --phase all --seed 2025 --resume
  python tools/run_ablation.py freeze --phase all --seed 2025
  python tools/run_ablation.py evaluate --phase all --seed 2025
  python tools/run_ablation.py report --phase all --seed 2025
  python tools/run_ablation.py verify --phase all --seed 2025
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    ap = argparse.ArgumentParser(description="Study v1 stage-2 single-factor ablation runner")
    ap.add_argument("command", choices=["audit", "smoke", "fit", "freeze", "evaluate", "report", "verify"])
    ap.add_argument("--phase", choices=["A", "all"], default="all")
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--resume", action="store_true", help="fit: 从同签名最后完整检查点继续")
    args = ap.parse_args()

    if args.command in ("audit", "smoke"):
        import ablation_audit as aa
        if args.command == "audit":
            out = aa.cmd_audit(args.phase, args.seed)
        else:
            out = aa.cmd_smoke(args.phase, args.seed)
        print(json.dumps({"command": args.command, "phase": args.phase, "passed": out.get("passed")}, ensure_ascii=False))
        return 0
    import ablation_train as at
    if args.command == "fit":
        out = at.cmd_fit(args.phase, args.seed, args.resume)
        print(json.dumps({"command": "fit", "phase": args.phase, "results": out["results"]}, ensure_ascii=False))
        return 0
    if args.command == "freeze":
        out = at.cmd_freeze(args.phase, args.seed)
        print(json.dumps({"command": "freeze", "phase": args.phase, "entries": len(out["runs"])}, ensure_ascii=False))
        return 0
    if args.command == "evaluate":
        out = at.cmd_evaluate(args.phase, args.seed)
        print(json.dumps({"command": "evaluate", "phase": args.phase, "results": out["results"]}, ensure_ascii=False))
        return 0
    if args.command == "report":
        out = at.cmd_report(args.phase, args.seed)
        print(json.dumps({"command": "report", "phase": args.phase, **out}, ensure_ascii=False))
        return 0
    if args.command == "verify":
        out = at.cmd_verify(args.phase, args.seed)
        print(json.dumps({"command": "verify", "phase": args.phase, "passed": out["passed"],
                          "summary": out["summary"], "failures": out["failures"]}, ensure_ascii=False))
        return 0 if out["passed"] else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
