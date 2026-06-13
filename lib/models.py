from __future__ import annotations

import numpy as np

from lib.metrics import laplacian_2d, _to_numpy


def predict_persistence(x):
    p = _to_numpy(x)
    return p[:-1].copy()


def predict_climatology_anomaly(x):
    p = _to_numpy(x)
    return np.zeros_like(p[:-1])


def fd_heat_step(u: np.ndarray, nu: float) -> np.ndarray:
    """
    Один крок явної схеми для ∂u/∂t = α·∇²u.

    Тут ν = α·Δt/Δx² — безрозмірний параметр (числа Куранта-Фрідріхса-Леві).
    Умова стійкості 2D explicit scheme: ν ≤ 1/4.

    Параметри
    ---------
    u : (H, W) або (T, H, W).
    nu : коефіцієнт дифузії × dt/dx² (≤ 0.25 для стійкості).

    Повертає масив тієї самої форми.
    """
    return u + nu * laplacian_2d(u)


def predict_fd_heat(x, nu: float, n_substeps: int = 1):
    """
    Прогноз ∂T/∂t = α·∇²T на +1 день.

    Робить `n_substeps` явних мікрокроків з ν = α·Δt_sub/Δx².
    Загальна "доза дифузії" = nu * n_substeps.
    """
    p = _to_numpy(x)
    u = p[:-1].copy()
    for _ in range(n_substeps):
        u = fd_heat_step(u, nu)
    return u


def calibrate_fd_heat(
    x_train,
    nu_grid: np.ndarray | None = None,
    n_substeps: int = 1,
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Знайти оптимальний ν grid-search'ем по MSE на train.

    Параметри
    ---------
    x_train : (T, H, W) — тренувальна послідовність.
    nu_grid : масив значень ν для перебору. За замовч. 50 точок на [0, 0.24].
    n_substeps : як в predict_fd_heat.

    Повертає
    --------
    (nu_best, nu_grid, mse_values).
    """
    if nu_grid is None:
        nu_grid = np.linspace(0.0, 0.24, 49)  # межа стійкості 2D явної схеми — 0.25

    p = _to_numpy(x_train)
    target = p[1:]

    mses = np.zeros_like(nu_grid)
    for i, nu in enumerate(nu_grid):
        pred = predict_fd_heat(p, nu=nu, n_substeps=n_substeps)
        mses[i] = float(np.mean((pred - target) ** 2))

    nu_best = float(nu_grid[np.argmin(mses)])
    return nu_best, nu_grid, mses
