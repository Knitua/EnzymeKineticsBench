"""Automatic multi-slice & mutant-ranking evaluation suite for EnzymeBench_v1 Wave-1 kcat."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from shared import DATA_DIR, dump, require
from score import metrics

def ndcg_at_k(y_true: np.ndarray, y_pred: np.ndarray, k: int = 3) -> float:
    """Tie-aware expected-gain NDCG@k (100% invariant to input row order)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    n = len(y_true)
    if n == 0 or k <= 0:
        return 1.0
    k = min(k, n)
    rel = y_true - np.min(y_true)
    if np.max(rel) <= 0:
        return 1.0
    gains = 2.0 ** rel - 1.0
    discounts = np.log2(np.arange(2, k + 2, dtype=np.float64))

    # Expected DCG over all permutations within equal-prediction tie blocks
    uniq_preds = np.unique(y_pred)[::-1]  # strictly descending unique scores
    dcg = 0.0
    pos = 0
    for val in uniq_preds:
        if pos >= k:
            break
        block = gains[y_pred == val]
        m = len(block)
        take = min(m, k - pos)
        mean_gain = float(np.mean(block))
        dcg += mean_gain * float(np.sum(1.0 / discounts[pos : pos + take]))
        pos += m

    ideal_gains = np.sort(gains)[::-1][:k]
    idcg = float(np.sum(ideal_gains / discounts))
    return float(dcg / idcg) if idcg > 0 else 1.0

def evaluate_predictions(d, split_part: str, pred, out: Path) -> dict:
    y = np.array([r[2] for r in d.samples[split_part]], dtype=np.float64)
    p = np.array([float(x) for x in pred], dtype=np.float64)
    require(len(y) == len(p) and np.isfinite(p).all(), f"invalid predictions for {split_part}")
    ids = d.ids[split_part]
    metas = d.meta_rows[split_part]

    # Write per-sample CSV
    pred_df = pd.DataFrame({
        "label_id": ids,
        "target_log10": y,
        "prediction_log10": p,
        "in_tier3_primary": [m["in_tier3_primary"] for m in metas],
        "in_tier4_gold_cand": [m["in_tier4_gold_cand"] for m in metas],
        "status": "ok",
    })
    pred_df.to_csv(out / f"{split_part}.csv", index=False)

    summary = {
        "split": d.split_name,
        "part": split_part,
        "tier2_all": metrics(y, p),
    }

    # Tier 3 & Tier 4 clean-test slices
    t3_mask = pred_df["in_tier3_primary"].values
    if t3_mask.sum() > 0:
        summary["tier3_primary"] = metrics(y[t3_mask], p[t3_mask])
    t4_mask = pred_df["in_tier4_gold_cand"].values
    if t4_mask.sum() > 0:
        summary["tier4_gold_cand"] = metrics(y[t4_mask], p[t4_mask])

    pred_map = dict(zip(ids, p.tolist()))

    # M2 multi-bin similarity decay curve (zero extra training!)
    if split_part == "test" and d.split_name == "m2_enz100":
        mb_path = DATA_DIR / "eval_meta" / "m2_multibin_slices.csv"
        if mb_path.exists():
            mb = pd.read_csv(mb_path)
            mb["pred"] = mb["label_id"].map(pred_map)
            valid = mb.dropna(subset=["pred"])
            bins = {}
            for col in ("bin_lt99", "bin_lt80", "bin_lt60", "bin_lt40", "bin_lt30"):
                sub = valid[valid[col].astype(str).str.lower() == "true"]
                if len(sub) > 0:
                    bins[col] = metrics(sub["log10_kcat_max"].values, sub["pred"].values)
            summary["m2_multibin"] = bins

    # M3 zero-shot kcat mutant ranking (172 series / 1,452 both-linked WT+Mutant pairs)
    if split_part == "test" and d.split_name == "m3_seq40":
        mr_path = DATA_DIR / "eval_meta" / "m3_kcat_mutant_ranking_pairs.csv"
        if mr_path.exists():
            mr = pd.read_csv(mr_path)
            mr["pred_wt"] = mr["wt_test_label_id"].map(pred_map)
            mr["pred_mut"] = mr["mut_test_label_id"].map(pred_map)
            linked = mr.dropna(subset=["pred_wt", "pred_mut"]).copy()
            linked["pred_delta"] = linked["pred_mut"] - linked["pred_wt"]
            linked["true_delta"] = linked["delta_log10_val"].astype(float)

            rhos, ndcgs = [], []
            for _, grp in linked.groupby("series_id"):
                if len(grp) < 3:
                    continue
                yt = grp["true_delta"].values
                yp = grp["pred_delta"].values
                if np.ptp(yt) > 0 and np.ptp(yp) > 0:
                    r = spearmanr(yt, yp)[0]
                    if np.isfinite(r):
                        rhos.append(float(r))
                elif np.ptp(yt) > 0 and np.ptp(yp) == 0:
                    rhos.append(0.0)
                ndcgs.append(ndcg_at_k(yt, yp, k=min(3, len(grp))))

            nz = linked[linked["true_delta"].abs() > 1e-6]
            sign_acc = float(np.mean(np.sign(nz["pred_delta"].values) == np.sign(nz["true_delta"].values))) if len(nz) > 0 else None
            dpcc = float(pearsonr(linked["true_delta"].values, linked["pred_delta"].values)[0]) if len(linked) >= 2 and np.ptp(linked["pred_delta"].values) > 0 else 0.0
            summary["m3_mutant_ranking"] = {
                "n_linked_pairs": int(len(linked)),
                "n_series_evaluated": int(len(rhos)),
                "mean_spearman_rho": float(np.mean(rhos)) if rhos else None,
                "median_spearman_rho": float(np.median(rhos)) if rhos else None,
                "mean_ndcg_at_3": float(np.mean(ndcgs)) if ndcgs else None,
                "delta_sign_acc": sign_acc,
                "delta_pcc": dpcc,
                "delta_rmse": float(np.sqrt(np.mean((linked["pred_delta"].values - linked["true_delta"].values) ** 2))) if len(linked) > 0 else None,
            }

    dump(out / f"{split_part}.json", summary["tier2_all"])
    dump(out / f"{split_part}_full_eval.json", summary)
    print(f"EVAL {d.split_name}/{split_part} Tier2:", summary["tier2_all"], flush=True)
    if "tier3_primary" in summary:
        print(f"EVAL {d.split_name}/{split_part} Tier3:", summary["tier3_primary"], flush=True)
    if "m2_multibin" in summary:
        print(f"EVAL {d.split_name}/{split_part} M2 bins:", {k: round(v["R2"], 4) for k, v in summary["m2_multibin"].items() if v["R2"] is not None}, flush=True)
    if "m3_mutant_ranking" in summary:
        print(f"EVAL {d.split_name}/{split_part} M3 mutant:", summary["m3_mutant_ranking"], flush=True)
    return summary
