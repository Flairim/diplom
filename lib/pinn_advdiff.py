from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from lib.physics import advdiff_residual_torch
from lib.nn_models import PINNHistory


class SeasonalPairDatasetUVQ(Dataset):
    """
    Пари (T_t, T_{t+1}) разом із полями вітру/джерела на момент t.

    Параметри
    ---------
    T : (N, H, W) нормалізовані аномалії температури.
    season_starts : індекси старту сезонів (як у nn_models.SeasonalPairDataset).
    U, V, Q : (N, H, W) або None — поля на ту саму сітку (нормалізовані так само,
        як для калібрування). None → відповідний член вимикається.

    Елемент: (x, y, u, v, q), кожен (1, H, W); відсутні поля → нульові тензори.
    """

    def __init__(self, T, season_starts: Sequence[int], U=None, V=None, Q=None):
        self.T = torch.as_tensor(np.asarray(T), dtype=torch.float32)
        self.U = None if U is None else torch.as_tensor(np.asarray(U), dtype=torch.float32)
        self.V = None if V is None else torch.as_tensor(np.asarray(V), dtype=torch.float32)
        self.Q = None if Q is None else torch.as_tensor(np.asarray(Q), dtype=torch.float32)
        self.indices: list[int] = [
            i for s, e in zip(season_starts[:-1], season_starts[1:]) for i in range(s, e - 1)
        ]
        self.use_uv = U is not None and V is not None
        self.use_q = Q is not None

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        i = self.indices[idx]
        x = self.T[i].unsqueeze(0)
        y = self.T[i + 1].unsqueeze(0)
        z = torch.zeros_like(x)
        u = self.U[i].unsqueeze(0) if self.use_uv else z
        v = self.V[i].unsqueeze(0) if self.use_uv else z
        q = self.Q[i].unsqueeze(0) if self.use_q else z
        return x, y, u, v, q


def _losses(model, x, y, u, v, q, alpha, c_adv, c_q, dt,
            use_uv: bool, use_q: bool):
    pred = model(x)
    data_loss = F.mse_loss(pred, y)
    delta = pred - x
    uu = u if use_uv else None
    vv = v if use_uv else None
    qq = q if use_q else None
    r = advdiff_residual_torch(delta, x, alpha, uu, vv, qq, dt=dt, c_adv=c_adv, c_q=c_q)
    pde_loss = (r ** 2).mean()
    return data_loss, pde_loss


def fit_pinn_advdiff(
    model,
    train_loader,
    val_loader,
    *,
    alpha: float,
    lambda_pde: float,
    c_adv: float = 1.0,
    c_q: float = 1.0,
    dt: float = 1.0,
    use_uv: bool = True,
    use_q: bool = True,
    epochs: int = 50,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 10,
    device="cpu",
    verbose: bool = True,
) -> PINNHistory:
    """
    Навчання PINN із розширеним PDE-регуляризатором. Інтерфейс і early stopping
    за DATA-лосом — як у nn_models.fit_pinn (щоб порівняння було чесним).

    alpha, c_adv, c_q : коефіцієнти з physics.calibrate_advdiff.
    use_uv, use_q : вмикають адвективний член / джерело у фізичному лосі.
    """
    device = torch.device(device)
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    hist = PINNHistory()
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        td = tp = tt = 0.0; n = 0
        for x, y, u, v, q in train_loader:
            x, y = x.to(device), y.to(device)
            u, v, q = u.to(device), v.to(device), q.to(device)
            opt.zero_grad()
            dl, pl = _losses(model, x, y, u, v, q, alpha, c_adv, c_q, dt, use_uv, use_q)
            loss = dl + lambda_pde * pl
            loss.backward(); opt.step()
            bs = x.size(0); td += dl.item()*bs; tp += pl.item()*bs; tt += loss.item()*bs; n += bs
        tr_d, tr_p, tr_t = td/n, tp/n, tt/n

        model.eval()
        vd = vp = 0.0; vn = 0
        with torch.no_grad():
            for x, y, u, v, q in val_loader:
                x, y = x.to(device), y.to(device)
                u, v, q = u.to(device), v.to(device), q.to(device)
                dl, pl = _losses(model, x, y, u, v, q, alpha, c_adv, c_q, dt, use_uv, use_q)
                bs = x.size(0); vd += dl.item()*bs; vp += pl.item()*bs; vn += bs
        v_d, v_p = vd/vn, vp/vn

        hist.train_data.append(tr_d); hist.train_pde.append(tr_p); hist.train_total.append(tr_t)
        hist.val_data.append(v_d); hist.val_pde.append(v_p)

        improved = v_d < hist.best_val_data - 1e-6
        if improved:
            hist.best_val_data = v_d; hist.best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        if verbose:
            print(f"epoch {epoch:3d}  data {tr_d:.4f}  pde {tr_p:.4f}  "
                  f"| val data {v_d:.4f}  pde {v_p:.4f}{'  <- best' if improved else ''}")
        if no_improve >= patience:
            if verbose:
                print(f"Early stopping at epoch {epoch}.")
            break

    model.load_state_dict(best_state)
    return hist
