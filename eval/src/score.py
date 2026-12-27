"""Common log10 regression metrics shared across EnzymeBench_v1."""
import math
import numpy as np
from scipy.stats import pearsonr, spearmanr

def metrics(y_true, y_pred) -> dict:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if len(yt) == 0 or len(yt) != len(yp):
        raise ValueError("Empty or unequal arrays")
    if not (np.isfinite(yt).all() and np.isfinite(yp).all()):
        raise ValueError("Non-finite values in metrics")
    err = yp - yt
    ss_res = float(np.sum(err * err))
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    r2 = (1.0 - ss_res / ss_tot) if ss_tot > 0 else None
    pcc = float(pearsonr(yt, yp)[0]) if len(yt) >= 2 and np.ptp(yt) > 0 and np.ptp(yp) > 0 else None
    sp = float(spearmanr(yt, yp)[0]) if len(yt) >= 2 and np.ptp(yt) > 0 and np.ptp(yp) > 0 else None
    return {
        "n": int(len(yt)),
        "R2": r2,
        "PCC": pcc,
        "Spearman": sp,
        "RMSE": float(math.sqrt(np.mean(err * err))),
        "MAE": float(np.mean(np.abs(err))),
        "within10x": float(np.mean(np.abs(err) <= 1.0)),
    }
