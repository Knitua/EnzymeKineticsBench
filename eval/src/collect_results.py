"""Aggregate all completed EnzymeBench_v1 Wave-1 kcat test_full_eval.json files into a clean summary table & JSON."""
from pathlib import Path
import json, os
import pandas as pd

ROOT = Path(os.environ.get("EB_ROOT", Path(__file__).resolve().parents[1]))
RUNS = ROOT / "runs"

rows = []
for split in ("m1_random", "m2_enz100", "m3_seq40"):
    sdir = RUNS / split
    if not sdir.is_dir():
        continue
    for mdir in sorted(sdir.iterdir()):
        if not mdir.is_dir():
            continue
        evals = sorted(mdir.glob("*/test_full_eval.json"), key=lambda p: p.stat().st_mtime)
        if not evals:
            continue
        ev = json.loads(evals[-1].read_text())
        t2 = ev.get("tier2_all", {})
        t3 = ev.get("tier3_primary", {})
        row = {
            "split": split,
            "model": mdir.name,
            "run_dir": str(evals[-1].parent),
            "T2_n": t2.get("n"),
            "T2_R2": t2.get("R2"),
            "T2_PCC": t2.get("PCC"),
            "T2_Spearman": t2.get("Spearman"),
            "T2_RMSE": t2.get("RMSE"),
            "T2_MAE": t2.get("MAE"),
            "T2_within10x": t2.get("within10x"),
            "T3_R2": t3.get("R2"),
            "T3_RMSE": t3.get("RMSE"),
            "T3_PCC": t3.get("PCC"),
        }
        if "m2_multibin" in ev:
            for k, v in ev["m2_multibin"].items():
                row[f"M2_{k}_R2"] = v.get("R2")
                row[f"M2_{k}_RMSE"] = v.get("RMSE")
        if "m3_mutant_ranking" in ev:
            mr = ev["m3_mutant_ranking"]
            row["M3_mut_rho"] = mr.get("mean_spearman_rho")
            row["M3_mut_ndcg3"] = mr.get("mean_ndcg_at_3")
            row["M3_mut_sign"] = mr.get("delta_sign_acc")
            row["M3_mut_pcc"] = mr.get("delta_pcc")
        rows.append(row)

df = pd.DataFrame(rows)
out_csv = ROOT / "runs" / "wave1_kcat_summary.csv"
out_json = ROOT / "runs" / "wave1_kcat_summary.json"
if len(df):
    df.to_csv(out_csv, index=False)
    out_json.write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    cols = [c for c in ["split", "model", "T2_R2", "T2_PCC", "T2_RMSE", "T2_within10x", "T3_R2", "M3_mut_rho", "M3_mut_ndcg3"] if c in df.columns]
    print(df[cols].to_string(index=False))
else:
    print("No completed test_full_eval.json files yet.")
