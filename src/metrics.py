import numpy as np
from scipy import stats

def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))

def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

def compute_mase(y_true: np.ndarray, y_pred: np.ndarray, y_train: np.ndarray) -> float:
    """MASE scaled by in-sample 1-step naive random walk MAE (Hyndman & Koehler, 2006)."""
    y_train = np.asarray(y_train, dtype=float)
    naive_scale = np.mean(np.abs(np.diff(y_train)))
    if naive_scale <= 0:
        raise ValueError("In-sample naive scale must be strictly positive.")
    return compute_mae(y_true, y_pred) / float(naive_scale)

def diebold_mariano_test(
    y_true: np.ndarray,
    y_pred_model: np.ndarray,
    y_pred_bench: np.ndarray,
    h: int = 1,
    loss: str = "SE",
) -> tuple[float, float]:
    """
    Two-sided Diebold-Mariano test with Harvey-Leybourne-Newbold (1997) adjustment
    and Bartlett-weighted Newey-West HAC variance up to lag h-1.

    Convention: d_t = L(e_model) - L(e_bench).
    Negative DM_stat => candidate model achieves lower loss than benchmark.
    """
    y_true = np.asarray(y_true, dtype=float)
    e_model = y_true - np.asarray(y_pred_model, dtype=float)
    e_bench = y_true - np.asarray(y_pred_bench, dtype=float)

    if loss.upper() == "SE":
        d = (e_model ** 2) - (e_bench ** 2)
    elif loss.upper() == "AE":
        d = np.abs(e_model) - np.abs(e_bench)
    else:
        raise ValueError("loss must be 'SE' or 'AE'")

    T = len(d)
    d_mean = np.mean(d)
    d_centered = d - d_mean

    gamma_0 = np.dot(d_centered, d_centered) / T
    var_d = gamma_0

    for k in range(1, h):
        weight = 1.0 - (k / h)
        gamma_k = np.dot(d_centered[k:], d_centered[:-k]) / T
        var_d += 2.0 * weight * gamma_k

    var_d_mean = max(var_d / T, 1e-16)
    dm_stat = d_mean / np.sqrt(var_d_mean)

    # Harvey-Leybourne-Newbold (1997) finite-sample correction
    hln_factor = np.sqrt((T + 1 - 2 * h + (h * (h - 1)) / T) / T)
    dm_hln = float(dm_stat * hln_factor)
    p_value = float(2.0 * stats.t.sf(np.abs(dm_hln), df=T - 1))
    return dm_hln, p_value

if __name__ == "__main__":
    rng = np.random.default_rng(42)
    y_tr = np.cumsum(rng.normal(0, 0.2, 500)) + 85.0
    y_te = np.cumsum(rng.normal(0, 0.2, 200)) + y_tr[-1]
    pred_good = y_te + rng.normal(0, 0.15, 200)
    pred_bad = y_te + rng.normal(0, 0.35, 200)

    dm, pval = diebold_mariano_test(y_te, pred_good, pred_bad, h=5)
    print(f"Sanity check -> MASE: {compute_mase(y_te, pred_good, y_tr):.4f}, DM: {dm:.3f}, p-val: {pval:.4e}")
