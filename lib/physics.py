from __future__ import annotations

from typing import Literal

import numpy as np

BC = Literal["neumann", "periodic"]


def _pad(u: np.ndarray, bc: BC) -> np.ndarray:
    pad_width = [(0, 0)] * (u.ndim - 2) + [(1, 1), (1, 1)]
    if bc == "neumann":
        return np.pad(u, pad_width, mode="edge")
    elif bc == "periodic":
        return np.pad(u, pad_width, mode="wrap")
    raise ValueError(f"Невідома гранична умова: {bc}")


def laplacian(u: np.ndarray, dx: float = 1.0, bc: BC = "neumann") -> np.ndarray:
    """
    5-точковий дискретний лапласіан ∇²T = (T_{i+1}+T_{i-1}+T_{j+1}+T_{j-1}-4T)/dx².
    При dx=1, bc='neumann' тотожний metrics.laplacian_2d. Порядок апроксимації O(dx²).
    """
    up = _pad(u, bc)
    lap = (
        up[..., :-2, 1:-1] + up[..., 2:, 1:-1]
        + up[..., 1:-1, :-2] + up[..., 1:-1, 2:]
        - 4.0 * up[..., 1:-1, 1:-1]
    )
    return lap / (dx * dx)


def advection_upwind(
    T: np.ndarray, u: np.ndarray, v: np.ndarray, dx: float = 1.0, bc: BC = "neumann"
) -> np.ndarray:
    """
    Апроксимація адвективного члена  u·∇T = u·∂T/∂x + v·∂T/∂y  схемою upwind.

    Для u > 0 беремо різницю назад (T_j − T_{j-1}), для u < 0 — вперед (T_{j+1} − T_j),
    і аналогічно для v по осі широти. Це робить схему стійкою (на відміну від
    центральних різниць) ціною числової дифузії; порядок апроксимації O(dx).

    Параметри
    ---------
    T : (..., H, W) поле.
    u : зональний вітер (уздовж lon, вісь -1), broadcastable до T.
    v : меридіональний вітер (уздовж lat, вісь -2), broadcastable до T.
    dx : крок сітки.
    bc : гранична умова.

    Повертає масив форми T — наближення u·∇T.
    """
    Tp = _pad(T, bc)
    center = Tp[..., 1:-1, 1:-1]

    back_x = (center - Tp[..., 1:-1, :-2]) / dx
    fwd_x = (Tp[..., 1:-1, 2:] - center) / dx
    adv_x = np.maximum(u, 0.0) * back_x + np.minimum(u, 0.0) * fwd_x

    back_y = (center - Tp[..., :-2, 1:-1]) / dx
    fwd_y = (Tp[..., 2:, 1:-1] - center) / dx
    adv_y = np.maximum(v, 0.0) * back_y + np.minimum(v, 0.0) * fwd_y

    return adv_x + adv_y


def advdiff_tendency(
    T: np.ndarray,
    alpha: float,
    u: np.ndarray | None = None,
    v: np.ndarray | None = None,
    q: np.ndarray | None = None,
    dx: float = 1.0,
    bc: BC = "neumann",
    c_adv: float = 1.0,
    c_q: float = 1.0,
) -> np.ndarray:
    """
    Права частина ∂T/∂t = −c_adv·(u·∇T) + α·∇²T + c_q·Q.
    c_adv, c_q — масштабні коефіцієнти (за замовч. 1), що можуть калібруватись.
    """
    rhs = alpha * laplacian(T, dx, bc)
    if u is not None and v is not None:
        rhs = rhs - c_adv * advection_upwind(T, u, v, dx, bc)
    if q is not None:
        rhs = rhs + c_q * q
    return rhs


def advdiff_step(
    T: np.ndarray,
    alpha: float,
    u=None, v=None, q=None,
    dt: float = 1.0, dx: float = 1.0, bc: BC = "neumann",
    c_adv: float = 1.0, c_q: float = 1.0,
) -> np.ndarray:
    """Один крок явної схеми Ейлера: T^{n+1} = T^n + dt·tendency(T^n)."""
    return T + dt * advdiff_tendency(T, alpha, u, v, q, dx, bc, c_adv, c_q)


def cfl_substeps(
    alpha: float,
    u_max: float = 0.0,
    v_max: float = 0.0,
    dt: float = 1.0,
    dx: float = 1.0,
    safety: float = 0.9,
) -> int:
    """
    Мінімальна кількість підкроків, щоб явна схема була стійкою за один день.

    Обмеження:
        дифузія (фон Нейман, 2D):  α·dt_sub/dx² ≤ 1/4;
        адвекція (CFL, upwind):    (|u|+|v|)·dt_sub/dx ≤ 1.
    dt_sub = dt / n. Беремо n, що задовольняє обидві умови із запасом `safety`.
    """
    n_diff = alpha * dt / (0.25 * dx * dx)
    n_adv = (u_max + v_max) * dt / dx
    n = max(1.0, n_diff, n_adv) / safety
    return int(np.ceil(n))


def predict_advdiff(
    T_seq: np.ndarray,
    alpha: float,
    u_seq=None, v_seq=None, q_seq=None,
    n_substeps: int | None = None,
    dt: float = 1.0, dx: float = 1.0, bc: BC = "neumann",
    c_adv: float = 1.0, c_q: float = 1.0,
) -> np.ndarray:
    """
    Прогноз на +1 день для кожного кадру: з T_seq[:-1] інтегруємо рівняння на dt уперед.

    Вітер/джерело беруться у момент t (заморожені на час доби). Якщо n_substeps=None,
    кількість підкроків добирається автоматично за CFL.

    Параметри
    ---------
    T_seq : (N+1, H, W) послідовність полів.
    alpha, c_adv, c_q : коефіцієнти (з calibrate_advdiff).
    u_seq, v_seq, q_seq : (N+1, H, W) поля вітру/джерела (або None).

    Повертає (N, H, W) — прогнози T̂(t+1).
    """
    T = T_seq[:-1].astype(float).copy()
    u = None if u_seq is None else u_seq[:-1]
    v = None if v_seq is None else v_seq[:-1]
    q = None if q_seq is None else q_seq[:-1]

    if n_substeps is None:
        u_max = 0.0 if u is None else float(np.abs(u).max())
        v_max = 0.0 if v is None else float(np.abs(v).max())
        n_substeps = cfl_substeps(alpha, u_max, v_max, dt, dx)

    sub_dt = dt / n_substeps
    for _ in range(n_substeps):
        T = advdiff_step(T, alpha, u, v, q, sub_dt, dx, bc, c_adv, c_q)
    return T


def calibrate_advdiff(
    T_seq: np.ndarray,
    u_seq=None, v_seq=None, q_seq=None,
    dx: float = 1.0, bc: BC = "neumann",
    season_starts=None,
    fit_intercept: bool = False,
) -> dict[str, float | np.ndarray]:
    """
    Калібрування коефіцієнтів моделі за один прохід методом найменших квадратів.

    Ключове спостереження: однокрокова похідна за часом
        ΔT_t := T_{t+1} − T_t  ≈  α·∇²T_t − c_adv·(u·∇T_t) + c_q·Q_t
    лінійна за коефіцієнтами (α, c_adv, c_q). Тому калібрування — це звичайна
    лінійна регресія із замкненою формою (а не grid-search, як у models.calibrate_fd_heat).

    season_starts : індекси старту сезонів (як у nn_models.SeasonalPairDataset).
        Якщо задано, у регресію беруться лише валідні пари (t, t+1) у межах
        одного сезону — щоб не утворювати фіктивні пари через розрив 30.09 → 01.05.

    Повертає dict з підібраними коефіцієнтами та діагностикою (R², MSE).
    Якщо u/v=None — підбирається лише α (відтворює FD heat baseline).
    """
    T = T_seq.astype(float)
    if season_starts is None:
        idx = np.arange(T.shape[0] - 1)
    else:
        idx = np.array([i for s, e in zip(season_starts[:-1], season_starts[1:])
                        for i in range(s, e - 1)])

    target = (T[idx + 1] - T[idx]).reshape(-1)

    cols, names = [], []
    cols.append(laplacian(T[idx], dx, bc).reshape(-1, 1)); names.append("alpha")
    if u_seq is not None and v_seq is not None:
        adv = advection_upwind(T[idx], u_seq[idx], v_seq[idx], dx, bc)
        cols.append(-adv.reshape(-1, 1)); names.append("c_adv")
    if q_seq is not None:
        cols.append(q_seq[idx].reshape(-1, 1)); names.append("c_q")
    if fit_intercept:
        cols.append(np.ones((target.size, 1))); names.append("intercept")

    A = np.concatenate(cols, axis=1)
    coef, *_ = np.linalg.lstsq(A, target, rcond=None)

    pred = A @ coef
    ss_res = float(np.sum((target - pred) ** 2))
    ss_tot = float(np.sum((target - target.mean()) ** 2))
    out: dict[str, float | np.ndarray] = {n: float(c) for n, c in zip(names, coef)}
    out["mse"] = ss_res / target.size
    out["r2"] = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return out


def laplacian_torch(u):
    """5-точковий лапласіан з Neumann (replicate) BC. Вхід (B, C, H, W). dx=1."""
    import torch.nn.functional as F
    up = F.pad(u, (1, 1, 1, 1), mode="replicate")
    return (
        up[..., :-2, 1:-1] + up[..., 2:, 1:-1]
        + up[..., 1:-1, :-2] + up[..., 1:-1, 2:]
        - 4.0 * up[..., 1:-1, 1:-1]
    )


def advection_upwind_torch(T, u, v):
    """Upwind-адвекція u·∇T (Neumann/replicate BC, dx=1). Вхід (B, C, H, W)."""
    import torch
    import torch.nn.functional as F
    Tp = F.pad(T, (1, 1, 1, 1), mode="replicate")
    center = Tp[..., 1:-1, 1:-1]
    back_x = center - Tp[..., 1:-1, :-2]
    fwd_x = Tp[..., 1:-1, 2:] - center
    adv_x = torch.clamp(u, min=0.0) * back_x + torch.clamp(u, max=0.0) * fwd_x
    back_y = center - Tp[..., :-2, 1:-1]
    fwd_y = Tp[..., 2:, 1:-1] - center
    adv_y = torch.clamp(v, min=0.0) * back_y + torch.clamp(v, max=0.0) * fwd_y
    return adv_x + adv_y


def advdiff_residual_torch(delta, T_t, alpha, u=None, v=None, q=None,
                           dt: float = 1.0, c_adv: float = 1.0, c_q: float = 1.0):
    """
    Залишок розширеного PDE для PINN-лосу:
        r = δ − dt·(−c_adv·u·∇T_t + α·∇²T_t + c_q·Q_t),     δ = CNN(T_t) = T_pred − T_t.
    Якщо u=v=q=None — зводиться до δ − dt·α·∇²T_t.
    """
    rhs = alpha * laplacian_torch(T_t)
    if u is not None and v is not None:
        rhs = rhs - c_adv * advection_upwind_torch(T_t, u, v)
    if q is not None:
        rhs = rhs + c_q * q
    return delta - dt * rhs


def exact_advdiff(
    X: np.ndarray, Y: np.ndarray, t: float,
    alpha: float, u0: float, v0: float,
    k: float, l: float, amp: float = 1.0,
) -> np.ndarray:
    """
    Точний розв'язок ∂T/∂t + u0 T_x + v0 T_y = α(T_xx+T_yy) на періодичній області:

        T(x,y,t) = amp · exp(−α(k²+l²)t) · cos( k(x−u0 t) + l(y−v0 t) ).

    Це біжуча хвиля (адвекція зі швидкістю (u0,v0)), що згасає за рахунок дифузії.
    Використовується як еталон для перевірки порядку апроксимації схеми.
    """
    phase = k * (X - u0 * t) + l * (Y - v0 * t)
    return amp * np.exp(-alpha * (k * k + l * l) * t) * np.cos(phase)


def convergence_study(
    mode: str = "diffusion",
    refine: str = "space",
    n_levels: int = 5,
    alpha: float = 0.1, u0: float = 1.0, v0: float = 0.5,
    m: int = 1, n: int = 1, t_final: float = 0.05,
) -> dict[str, np.ndarray]:
    """
    Перевірити емпіричний порядок збіжності схеми на точному розв'язку (періодична BC).

    mode   : 'diffusion' (u0=v0=0), 'advection' (alpha=0) або 'advdiff'.
    refine : 'space' — подрібнюємо dx за фіксованого малого dt;
             'time'  — подрібнюємо dt за фіксованої дрібної сітки.
    Повертає dict з h (крок), err (L2-помилка на t_final), order (емпіричний порядок).
    """
    if mode == "diffusion":
        a, U, V = alpha, 0.0, 0.0
    elif mode == "advection":
        a, U, V = 0.0, u0, v0
    elif mode == "advdiff":
        a, U, V = alpha, u0, v0
    else:
        raise ValueError(mode)

    L = 2.0 * np.pi
    hs, errs = [], []

    for lvl in range(n_levels):
        if refine == "space":
            N = 16 * 2 ** lvl
            dx = L / N
            dt = 2.0e-4
            coords = (np.arange(N) + 0.5) * dx
            X, Y = np.meshgrid(coords, coords, indexing="xy")
            k = 2.0 * np.pi * m / L
            l = 2.0 * np.pi * n / L
            T = exact_advdiff(X, Y, 0.0, a, U, V, k, l)
            uf, vf = np.full_like(T, U), np.full_like(T, V)
            n_steps = int(round(t_final / dt))
            for _ in range(n_steps):
                T = advdiff_step(T, a, uf, vf, None, dt=dt, dx=dx, bc="periodic")
            T_ref = exact_advdiff(X, Y, n_steps * dt, a, U, V, k, l)
            hs.append(dx)
        else:
            N = 96
            dx = L / N
            coords = (np.arange(N) + 0.5) * dx
            X, Y = np.meshgrid(coords, coords, indexing="xy")
            k = 2.0 * np.pi * m / L
            l = 2.0 * np.pi * n / L
            T0 = exact_advdiff(X, Y, 0.0, a, U, V, k, l)
            uf, vf = np.full_like(T0, U), np.full_like(T0, V)

            def integrate(dt):
                T = T0.copy()
                for _ in range(int(round(t_final / dt))):
                    T = advdiff_step(T, a, uf, vf, None, dt=dt, dx=dx, bc="periodic")
                return T

            dt = (t_final / 10) / 2 ** lvl
            T = integrate(dt)
            T_ref = integrate(dt / 32)
            hs.append(dt)

        err = float(np.sqrt(np.mean((T - T_ref) ** 2)))
        errs.append(err)

    hs = np.array(hs); errs = np.array(errs)
    order = np.full_like(errs, np.nan)
    order[1:] = np.log(errs[:-1] / errs[1:]) / np.log(hs[:-1] / hs[1:])
    return {"h": hs, "err": errs, "order": order}
