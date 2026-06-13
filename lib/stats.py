from __future__ import annotations

import numpy as np
from scipy import stats


def _hac_long_run_var(d: np.ndarray, n_lags: int) -> float:
    """Довгострокова дисперсія Ньюї–Веста з трикутними (Бартлеттовими) вагами."""
    T = d.size
    d = d - d.mean()
    gamma0 = float(np.mean(d * d))
    lrv = gamma0
    for k in range(1, n_lags + 1):
        w = 1.0 - k / (n_lags + 1)                       # вага Бартлетта
        gamma_k = float(np.mean(d[k:] * d[:-k]))
        lrv += 2.0 * w * gamma_k
    return lrv


def diebold_mariano(
    loss_a: np.ndarray,
    loss_b: np.ndarray,
    h: int = 1,
    power: float = 2.0,
    hln: bool = True,
) -> dict[str, float]:
    """
    Тест Діболда–Маріано для двох рядів ПОМИЛОК (не втрат) однакової довжини.

    Параметри
    ---------
    loss_a, loss_b : (T,) поденні помилки моделей A і B (наприклад, RMSE дня
        або середня помилка дня). Втрати рахуються як |·|**power.
    h : горизонт прогнозу (днів уперед). Для h-крокового прогнозу
        використовується h−1 лагів у HAC-оцінці.
    power : степінь функції втрат (2 → квадратична, 1 → абсолютна).
    hln : застосувати скінченно-вибіркову поправку Harvey–Leybourne–Newbold
        і p-значення за розподілом Стьюдента.

    Повертає dict: DM (статистика), p_value (двобічне), mean_diff (d̄),
        better (яка модель точніша за середнім), T.

    Інтерпретація: mean_diff < 0 → модель A у середньому точніша (менші втрати).
        p_value < 0.05 → різниця статистично значуща.
    """
    a = np.asarray(loss_a, float).ravel()
    b = np.asarray(loss_b, float).ravel()
    if a.shape != b.shape:
        raise ValueError("Ряди мають бути однакової довжини")
    T = a.size

    d = np.abs(a) ** power - np.abs(b) ** power          # диференціал втрат
    d_bar = float(d.mean())

    lrv = _hac_long_run_var(d, n_lags=h - 1)
    var_d_bar = lrv / T
    if var_d_bar <= 0:
        return {"DM": np.nan, "p_value": np.nan, "mean_diff": d_bar,
                "better": "tie", "T": T}

    dm = d_bar / np.sqrt(var_d_bar)

    if hln:
        # Поправка HLN: масштабування + розподіл Стьюдента з T−1 ст. вільності
        corr = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
        dm_stat = dm * corr
        p_value = 2.0 * stats.t.sf(abs(dm_stat), df=T - 1)
    else:
        dm_stat = dm
        p_value = 2.0 * stats.norm.sf(abs(dm_stat))

    return {
        "DM": float(dm_stat),
        "p_value": float(p_value),
        "mean_diff": d_bar,
        "better": "A" if d_bar < 0 else ("B" if d_bar > 0 else "tie"),
        "T": T,
    }


def pairwise_dm_matrix(
    per_day_errors: dict[str, np.ndarray],
    h: int = 1,
    power: float = 2.0,
) -> tuple[list[str], np.ndarray]:
    """
    Матриця p-значень DM-тесту для всіх пар моделей.

    per_day_errors : {назва_моделі: (T,) поденні помилки на тесті}.
    Повертає (список_назв, матрицю p-значень), де P[i,j] — p-значення тесту
    «модель i точніша за модель j». Діагональ — NaN.
    """
    names = list(per_day_errors)
    n = len(names)
    P = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            P[i, j] = diebold_mariano(
                per_day_errors[names[i]], per_day_errors[names[j]], h=h, power=power
            )["p_value"]
    return names, P
