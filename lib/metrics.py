from __future__ import annotations

import numpy as np


def _to_numpy(x) -> np.ndarray:
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def rmse(pred, target) -> float:
    p, t = _to_numpy(pred), _to_numpy(target)
    return float(np.sqrt(np.mean((p - t) ** 2)))


def mae(pred, target) -> float:
    p, t = _to_numpy(pred), _to_numpy(target)
    return float(np.mean(np.abs(p - t)))


def bias(pred, target) -> float:
    p, t = _to_numpy(pred), _to_numpy(target)
    return float(np.mean(p - t))


def per_timestep_rmse(pred, target) -> np.ndarray:
    p, t = _to_numpy(pred), _to_numpy(target)
    return np.sqrt(np.mean((p - t) ** 2, axis=(-2, -1)))


def spatial_correlation(pred, target) -> np.ndarray:
    """Pearson-кореляція між полями pred і target для кожного timestep, shape (T,)."""
    p, t = _to_numpy(pred), _to_numpy(target)
    T = p.shape[0]
    correlations = np.zeros(T)
    for i in range(T):
        a = p[i].ravel()
        b = t[i].ravel()
        a_c = a - a.mean()
        b_c = b - b.mean()
        denom = np.sqrt((a_c ** 2).sum() * (b_c ** 2).sum())
        correlations[i] = (a_c * b_c).sum() / denom if denom > 0 else 0.0
    return correlations


def mean_spatial_correlation(pred, target) -> float:
    return float(np.mean(spatial_correlation(pred, target)))


def categorical_scores(pred, target, threshold) -> dict[str, float]:
    """
    Скіли для бінарної задачі: перевищення порогу.

    Параметри
    ---------
    pred, target : масиви тих самих форм.
    threshold : скаляр або масив, broadcastable до форми target.

    Повертає dict з:
        hits, misses, false_alarms, correct_negatives,
        POD (probability of detection),
        FAR (false alarm ratio),
        CSI (critical success index),
        ETS (equitable threat score),
        bias_score (frequency bias).
    """
    p = _to_numpy(pred) > threshold
    t = _to_numpy(target) > threshold

    hits = int(np.sum(p & t))
    misses = int(np.sum(~p & t))
    false_alarms = int(np.sum(p & ~t))
    correct_neg = int(np.sum(~p & ~t))

    def safe_div(a, b):
        return a / b if b > 0 else 0.0

    pod = safe_div(hits, hits + misses)
    far = safe_div(false_alarms, hits + false_alarms)
    csi = safe_div(hits, hits + misses + false_alarms)

    # Equitable threat score
    total = hits + misses + false_alarms + correct_neg
    hits_random = safe_div((hits + misses) * (hits + false_alarms), total)
    ets = safe_div(hits - hits_random, hits + misses + false_alarms - hits_random)


    bias_score = safe_div(hits + false_alarms, hits + misses)
    return {
        "hits": hits,
        "misses": misses,
        "false_alarms": false_alarms,
        "correct_negatives": correct_neg,
        "POD": pod,
        "FAR": far,
        "CSI": csi,
        "ETS": ets,
        "bias_score": bias_score,
    }


def laplacian_2d(u: np.ndarray) -> np.ndarray:
    """
    5-точковий лапласіан з Neumann BC (reflective padding).
    Очікує (H, W) або (T, H, W). Повертає те саме форма.
    """
    if u.ndim == 2:
        u_pad = np.pad(u, 1, mode="edge")
        return (
            u_pad[:-2, 1:-1] + u_pad[2:, 1:-1]
            + u_pad[1:-1, :-2] + u_pad[1:-1, 2:]
            - 4 * u_pad[1:-1, 1:-1]
        )
    elif u.ndim == 3:
        u_pad = np.pad(u, ((0, 0), (1, 1), (1, 1)), mode="edge")
        return (
            u_pad[:, :-2, 1:-1] + u_pad[:, 2:, 1:-1]
            + u_pad[:, 1:-1, :-2] + u_pad[:, 1:-1, 2:]
            - 4 * u_pad[:, 1:-1, 1:-1]
        )
    else:
        raise ValueError(f"Очікую 2D або 3D масив, отримав {u.ndim}D")


def pde_residual(pred_seq, alpha: float, dt: float = 1.0) -> np.ndarray:
    """
    Залишок рівняння теплопровідності: r = (u[t+1] - u[t])/dt - α·∇²u[t].
    Якщо модель строго слідує PDE, залишок близький до нуля.

    Параметри
    ---------
    pred_seq : масив (T, H, W) — послідовність прогнозів.
    alpha : коефіцієнт дифузії (вже включає 1/Δx²).
    dt : крок за часом.

    Повертає масив (T-1, H, W).
    """
    p = _to_numpy(pred_seq)
    du_dt = (p[1:] - p[:-1]) / dt
    lap = laplacian_2d(p[:-1])
    return du_dt - alpha * lap


def mean_pde_residual(pred_seq, alpha: float, dt: float = 1.0) -> float:
    return float(np.mean(np.abs(pde_residual(pred_seq, alpha, dt))))


def denormalize(anom_norm, train_std: float, climatology_for_times: np.ndarray) -> np.ndarray:
    """Нормалізована аномалія → температура в °C: anom_norm * std + clim."""
    a = _to_numpy(anom_norm)
    return a * train_std + climatology_for_times


def summary(
    pred,
    target,
    label: str = "model",
    threshold_celsius=None,
    pred_celsius=None,
    target_celsius=None,
) -> dict[str, float | str]:
    """Зведений звіт метрик по одній моделі."""
    out = {
        "model": label,
        "RMSE": rmse(pred, target),
        "MAE": mae(pred, target),
        "bias": bias(pred, target),
        "spatial_corr": mean_spatial_correlation(pred, target),
    }
    if threshold_celsius is not None and pred_celsius is not None and target_celsius is not None:
        cat = categorical_scores(pred_celsius, target_celsius, threshold_celsius)
        out.update({
            "POD": cat["POD"],
            "FAR": cat["FAR"],
            "CSI": cat["CSI"],
            "ETS": cat["ETS"],
        })
    return out
