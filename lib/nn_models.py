from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset


class ConvLSTMCell(nn.Module):
    """ConvLSTM-клітинка (Shi et al., 2015). Без peephole connections."""

    def __init__(self, input_channels: int, hidden_channels: int, kernel_size: int = 3):
        super().__init__()
        self.input_channels = input_channels
        self.hidden_channels = hidden_channels
        self.padding = kernel_size // 2

        self.conv = nn.Conv2d(
            in_channels=input_channels + hidden_channels,
            out_channels=4 * hidden_channels,
            kernel_size=kernel_size,
            padding=self.padding,
        )

    def forward(self, x: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor]):
        h, c = state
        combined = torch.cat([x, h], dim=1)
        gates = self.conv(combined)
        i, f, g, o = torch.chunk(gates, 4, dim=1)
        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        g = torch.tanh(g)
        o = torch.sigmoid(o)
        c_new = f * c + i * g
        h_new = o * torch.tanh(c_new)
        return h_new, c_new

    def init_state(self, batch: int, H: int, W: int, device, dtype=torch.float32):
        z = torch.zeros(batch, self.hidden_channels, H, W, device=device, dtype=dtype)
        return z, z.clone()


class ConvLSTM(nn.Module):
    """
    Багатошаровий ConvLSTM + 1×1 згортка-голова для прогнозу 1 каналу.

    Вхід:  (B, T, C, H, W)
    Вихід: (B, 1, H, W) — прогноз на наступний день.
    """

    def __init__(
        self,
        input_channels: int = 1,
        hidden_channels: int = 32,
        num_layers: int = 1,
        kernel_size: int = 3,
    ):
        super().__init__()
        self.num_layers = num_layers

        cells = []
        in_ch = input_channels
        for _ in range(num_layers):
            cells.append(ConvLSTMCell(in_ch, hidden_channels, kernel_size))
            in_ch = hidden_channels
        self.cells = nn.ModuleList(cells)
        self.head = nn.Conv2d(hidden_channels, input_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = x.shape
        device = x.device

        states = [cell.init_state(B, H, W, device, x.dtype) for cell in self.cells]

        for t in range(T):
            inp = x[:, t]
            for i, cell in enumerate(self.cells):
                states[i] = cell(inp, states[i])
                inp = states[i][0]

        return self.head(states[-1][0])

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class SeasonalWindowDataset(Dataset):
    """
    Sliding-window dataset без перетину сезонних меж.

    season_starts : індекси початку кожного сезону + T як sentinel.
    Елемент: x (window, 1, H, W), y (1, H, W).
    """

    def __init__(self, tensor: torch.Tensor, season_starts: Sequence[int], window: int = 7):
        self.tensor = tensor
        self.window = window
        self.indices: list[int] = []
        for s_start, s_end in zip(season_starts[:-1], season_starts[1:]):
            last_start = s_end - window - 1
            for i in range(s_start, last_start + 1):
                self.indices.append(i)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        i = self.indices[idx]
        x = self.tensor[i : i + self.window].unsqueeze(1).float()
        y = self.tensor[i + self.window].unsqueeze(0).float()
        return x, y


@dataclass
class TrainHistory:
    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    best_val: float = float("inf")
    best_epoch: int = -1


def train_one_epoch(
    model: nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total = 0.0
    n = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad()
        pred = model(x)
        loss = F.mse_loss(pred, y)
        loss.backward()
        optimizer.step()
        total += loss.item() * x.size(0)
        n += x.size(0)
    return total / n


@torch.no_grad()
def evaluate(model: nn.Module, loader, device: torch.device) -> float:
    model.eval()
    total = 0.0
    n = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        pred = model(x)
        loss = F.mse_loss(pred, y, reduction="sum")
        total += loss.item()
        n += x.numel() / x.shape[0]
        n_samples = x.size(0)
    return total / (len(loader.dataset) * y.shape[-1] * y.shape[-2])


def fit(
    model: nn.Module,
    train_loader,
    val_loader,
    *,
    epochs: int = 100,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 15,
    device: torch.device | str = "cpu",
    verbose: bool = True,
) -> TrainHistory:
    """
    Універсальний цикл навчання з early stopping за val loss.

    Зберігає найкращі ваги у `model` (in-place: відновлює стан з best_val).
    """
    device = torch.device(device)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    history = TrainHistory()
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    no_improve = 0

    for epoch in range(1, epochs + 1):
        tr = train_one_epoch(model, train_loader, optimizer, device)
        vl = evaluate(model, val_loader, device)
        history.train_loss.append(tr)
        history.val_loss.append(vl)

        improved = vl < history.best_val - 1e-6
        if improved:
            history.best_val = vl
            history.best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if verbose:
            tag = " ← best" if improved else ""
            print(f"epoch {epoch:3d}  train MSE {tr:.4f}  val MSE {vl:.4f}{tag}")

        if no_improve >= patience:
            if verbose:
                print(f"Early stopping at epoch {epoch} "
                      f"(no improvement for {patience} epochs).")
            break

    model.load_state_dict(best_state)
    return history


def laplacian_torch(u: torch.Tensor) -> torch.Tensor:
    """5-точковий лапласіан з Neumann (replicate) BC. Вхід (B, C, H, W)."""
    u_pad = F.pad(u, (1, 1, 1, 1), mode="replicate")
    return (
        u_pad[..., :-2, 1:-1] + u_pad[..., 2:, 1:-1]
        + u_pad[..., 1:-1, :-2] + u_pad[..., 1:-1, 2:]
        - 4 * u_pad[..., 1:-1, 1:-1]
    )


class ResidualCNN(nn.Module):
    """
    Згорткова мережа з residual-прогнозом: T_{t+1} = T_t + CNN(T_t).

    Така форма природна для PINN: «дельта», яку прогнозує мережа,
    напряму порівнюється з PDE-членом α·∇²T у лосі.

    Тренована з лоссом MSE — це data-driven CNN baseline.
    Тренована з лоссом MSE + λ·PDE residual — це Physics-Informed модель.
    """

    def __init__(
        self,
        input_channels: int = 1,
        hidden_channels: int = 32,
        depth: int = 3,
        kernel_size: int = 3,
    ):
        super().__init__()
        layers = []
        in_ch = input_channels
        for _ in range(depth):
            layers.append(nn.Conv2d(in_ch, hidden_channels, kernel_size,
                                    padding=kernel_size // 2))
            layers.append(nn.SiLU())
            in_ch = hidden_channels
        layers.append(nn.Conv2d(hidden_channels, input_channels, kernel_size=1))
        nn.init.zeros_(layers[-1].weight)
        nn.init.zeros_(layers[-1].bias)
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)

    def predict_delta(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class SeasonalPairDataset(Dataset):
    """
    Dataset з парами (T_t, T_{t+1}) у межах одного сезону.

    Параметри
    ---------
    tensor : (T, H, W) — нормалізовані аномалії.
    season_starts : індекси старту сезонів, включно з T (як і в SeasonalWindowDataset).

    Кожен елемент:
        x : (1, H, W) — поточний кадр.
        y : (1, H, W) — наступний кадр.
    """

    def __init__(self, tensor: torch.Tensor, season_starts: Sequence[int]):
        self.tensor = tensor
        self.indices: list[int] = []
        for s_start, s_end in zip(season_starts[:-1], season_starts[1:]):
            for i in range(s_start, s_end - 1):
                self.indices.append(i)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        i = self.indices[idx]
        x = self.tensor[i].unsqueeze(0).float()
        y = self.tensor[i + 1].unsqueeze(0).float()
        return x, y


@dataclass
class PINNHistory:
    train_data: list[float] = field(default_factory=list)
    train_pde:  list[float] = field(default_factory=list)
    train_total: list[float] = field(default_factory=list)
    val_data:   list[float] = field(default_factory=list)
    val_pde:    list[float] = field(default_factory=list)
    best_val_data: float = float("inf")
    best_epoch: int = -1


def _pinn_losses(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    alpha: float,
    dt: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    pred = model(x)
    data_loss = F.mse_loss(pred, y)
    delta = pred - x
    lap = laplacian_torch(x)
    pde_residual = delta - alpha * dt * lap
    pde_loss = (pde_residual ** 2).mean()
    return data_loss, pde_loss


def fit_pinn(
    model: nn.Module,
    train_loader,
    val_loader,
    *,
    alpha: float,
    lambda_pde: float,
    epochs: int = 50,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 10,
    device: torch.device | str = "cpu",
    verbose: bool = True,
) -> PINNHistory:
    """
    Тренування з L = L_data + λ·L_PDE.
    Early stopping за data loss (не за total, щоб порівняння між моделями було чесним).
    """
    device = torch.device(device)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    history = PINNHistory()
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        tot_data = 0.0; tot_pde = 0.0; tot_total = 0.0; n = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad()
            data_l, pde_l = _pinn_losses(model, x, y, alpha)
            total = data_l + lambda_pde * pde_l
            total.backward()
            optimizer.step()
            bsz = x.size(0)
            tot_data  += data_l.item() * bsz
            tot_pde   += pde_l.item() * bsz
            tot_total += total.item() * bsz
            n += bsz
        tr_data  = tot_data  / n
        tr_pde   = tot_pde   / n
        tr_total = tot_total / n

        model.eval()
        v_data_sum = 0.0; v_pde_sum = 0.0; v_n = 0
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                data_l, pde_l = _pinn_losses(model, x, y, alpha)
                bsz = x.size(0)
                v_data_sum += data_l.item() * bsz
                v_pde_sum  += pde_l.item() * bsz
                v_n += bsz
        v_data = v_data_sum / v_n
        v_pde  = v_pde_sum  / v_n

        history.train_data.append(tr_data)
        history.train_pde.append(tr_pde)
        history.train_total.append(tr_total)
        history.val_data.append(v_data)
        history.val_pde.append(v_pde)

        improved = v_data < history.best_val_data - 1e-6
        if improved:
            history.best_val_data = v_data
            history.best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if verbose:
            tag = " ← best" if improved else ""
            print(f"epoch {epoch:3d}  "
                  f"train data {tr_data:.4f}  pde {tr_pde:.4f}  total {tr_total:.4f}  "
                  f"|  val data {v_data:.4f}  pde {v_pde:.4f}{tag}")

        if no_improve >= patience:
            if verbose:
                print(f"Early stopping at epoch {epoch}.")
            break

    model.load_state_dict(best_state)
    return history


@torch.no_grad()
def predict_cnn(
    model: nn.Module,
    tensor: torch.Tensor,
    season_starts: Sequence[int],
    device: torch.device | str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Інференс для ResidualCNN / PINN: однокроковий прогноз для кожної пари.

    Повертає (preds, target_indices), де target_indices[k] — індекс цільового
    кадру у вхідному тензорі (тобто `tensor[target_indices[k]]` — ground truth).
    """
    device = torch.device(device)
    model = model.to(device).eval()

    indices = []
    for s_start, s_end in zip(season_starts[:-1], season_starts[1:]):
        for i in range(s_start, s_end - 1):
            indices.append(i)

    preds = []
    targets = []
    for i in indices:
        x = tensor[i].unsqueeze(0).unsqueeze(0).float().to(device)
        out = model(x).squeeze(0).squeeze(0).cpu().numpy()
        preds.append(out)
        targets.append(i + 1)

    return np.stack(preds), np.array(targets)


class MultiFramePINN(nn.Module):
    """
    Residual PINN з multi-frame input: T_{t+1} = T_t + CNN([T_{t-w+1}, ..., T_t]).

    Frames стекуються як канали. PDE-регуляризатор застосовується до останнього кадру.
    """

    def __init__(
        self,
        window: int = 7,
        hidden_channels: int = 64,
        depth: int = 4,
        kernel_size: int = 3,
    ):
        super().__init__()
        self.window = window
        layers = []
        in_ch = window
        for _ in range(depth):
            layers.append(nn.Conv2d(in_ch, hidden_channels, kernel_size,
                                     padding=kernel_size // 2))
            layers.append(nn.SiLU())
            in_ch = hidden_channels
        layers.append(nn.Conv2d(hidden_channels, 1, kernel_size=1))
        nn.init.zeros_(layers[-1].weight)
        nn.init.zeros_(layers[-1].bias)
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_flat = x.squeeze(2)
        delta = self.net(x_flat)
        last_frame = x[:, -1]
        return last_frame + delta

    def predict_delta(self, x: torch.Tensor) -> torch.Tensor:
        x_flat = x.squeeze(2)
        return self.net(x_flat)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def _pinn_losses_window(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    alpha: float,
    dt: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    pred = model(x)
    last_frame = x[:, -1]
    delta = pred - last_frame
    data_loss = F.mse_loss(pred, y)
    lap = laplacian_torch(last_frame)
    pde_residual = delta - alpha * dt * lap
    pde_loss = (pde_residual ** 2).mean()
    return data_loss, pde_loss


def fit_pinn_window(
    model: nn.Module,
    train_loader,
    val_loader,
    *,
    alpha: float,
    lambda_pde: float,
    epochs: int = 50,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 10,
    device: torch.device | str = "cpu",
    verbose: bool = True,
) -> PINNHistory:
    """
    Як fit_pinn, але для multi-frame моделей (приймають вікно кадрів).
    Працює з SeasonalWindowDataset (5D вхід).
    """
    device = torch.device(device)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    history = PINNHistory()
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        tot_data = tot_pde = tot_total = 0.0
        n = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad()
            data_l, pde_l = _pinn_losses_window(model, x, y, alpha)
            total = data_l + lambda_pde * pde_l
            total.backward()
            optimizer.step()
            bsz = x.size(0)
            tot_data  += data_l.item() * bsz
            tot_pde   += pde_l.item() * bsz
            tot_total += total.item() * bsz
            n += bsz
        tr_data, tr_pde, tr_total = tot_data / n, tot_pde / n, tot_total / n

        model.eval()
        v_data_sum = v_pde_sum = 0.0
        v_n = 0
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                data_l, pde_l = _pinn_losses_window(model, x, y, alpha)
                bsz = x.size(0)
                v_data_sum += data_l.item() * bsz
                v_pde_sum  += pde_l.item() * bsz
                v_n += bsz
        v_data, v_pde = v_data_sum / v_n, v_pde_sum / v_n

        history.train_data.append(tr_data)
        history.train_pde.append(tr_pde)
        history.train_total.append(tr_total)
        history.val_data.append(v_data)
        history.val_pde.append(v_pde)

        improved = v_data < history.best_val_data - 1e-6
        if improved:
            history.best_val_data = v_data
            history.best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if verbose:
            tag = " ← best" if improved else ""
            print(f"epoch {epoch:3d}  "
                  f"train data {tr_data:.4f}  pde {tr_pde:.4f}  total {tr_total:.4f}  "
                  f"|  val data {v_data:.4f}  pde {v_pde:.4f}{tag}")

        if no_improve >= patience:
            if verbose:
                print(f"Early stopping at epoch {epoch}.")
            break

    model.load_state_dict(best_state)
    return history


@torch.no_grad()
def predict_window_model(
    model: nn.Module,
    tensor: torch.Tensor,
    season_starts: Sequence[int],
    window: int = 7,
    device: torch.device | str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Інференс для multi-frame моделі. Сумісне з SeasonalWindowDataset."""
    device = torch.device(device)
    model = model.to(device).eval()

    indices = []
    for s_start, s_end in zip(season_starts[:-1], season_starts[1:]):
        last_start = s_end - window - 1
        for i in range(s_start, last_start + 1):
            indices.append(i)

    preds, targets = [], []
    for i in indices:
        x = tensor[i:i + window].unsqueeze(0).unsqueeze(2).float().to(device)
        out = model(x).squeeze(0).squeeze(0).cpu().numpy()
        preds.append(out)
        targets.append(i + window)

    return np.stack(preds), np.array(targets)


@torch.no_grad()
def predict_convlstm(
    model: nn.Module,
    tensor: torch.Tensor,
    season_starts: Sequence[int],
    window: int = 7,
    device: torch.device | str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Прогноз ConvLSTM; повертає (preds (N,H,W), target_indices (N,))."""
    device = torch.device(device)
    model = model.to(device).eval()

    indices = []
    for s_start, s_end in zip(season_starts[:-1], season_starts[1:]):
        last_start = s_end - window - 1
        for i in range(s_start, last_start + 1):
            indices.append(i)

    preds = []
    targets = []
    for i in indices:
        x = tensor[i : i + window].unsqueeze(0).unsqueeze(2).float().to(device)
        out = model(x).squeeze(0).squeeze(0).cpu().numpy()
        preds.append(out)
        targets.append(i + window)

    return np.stack(preds), np.array(targets)
