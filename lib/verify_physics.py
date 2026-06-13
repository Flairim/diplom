"""Перевірка коректності модуля physics.py."""
import numpy as np
import physics as ph

print("=" * 70)
print("1. ПОРЯДОК АПРОКСИМАЦІЇ (точний розв'язок, періодична BC)")
print("=" * 70)

cases = [
    ("Дифузія, простір  (очікуємо O(dx²) ≈ 2)", "diffusion", "space"),
    ("Адвекція, простір (upwind, очікуємо O(dx) ≈ 1)", "advection", "space"),
    ("Адв-диф, простір  (upwind домінує, ≈ 1)", "advdiff", "space"),
    ("Адв-диф, час      (Ейлер, очікуємо O(dt) ≈ 1)", "advdiff", "time"),
]
for title, mode, refine in cases:
    r = ph.convergence_study(mode=mode, refine=refine, n_levels=5)
    print(f"\n{title}")
    print(f"  {'h':>10} {'L2-помилка':>14} {'порядок':>10}")
    for h, e, o in zip(r["h"], r["err"], r["order"]):
        os = "—" if np.isnan(o) else f"{o:6.3f}"
        print(f"  {h:10.5f} {e:14.3e} {os:>10}")
    print(f"  → середній порядок (останні 3): {np.nanmean(r['order'][-3:]):.3f}")

print("\n" + "=" * 70)
print("2. ВІДПОВІДНІСТЬ torch == numpy (dx=1, Neumann)")
print("=" * 70)
import torch
rng = np.random.default_rng(0)
T = rng.standard_normal((4, 10, 20))
U = rng.standard_normal((4, 10, 20)) * 0.5
V = rng.standard_normal((4, 10, 20)) * 0.5
Q = rng.standard_normal((4, 10, 20)) * 0.1
alpha = 0.24

# numpy tendency
tend_np = ph.advdiff_tendency(T, alpha, U, V, Q, dx=1.0, bc="neumann")

# torch: residual r = delta - dt*rhs, при delta=0 маємо r = -rhs ⇒ rhs = -r
Tt = torch.tensor(T).unsqueeze(1)      # (B,1,H,W)
Ut = torch.tensor(U).unsqueeze(1)
Vt = torch.tensor(V).unsqueeze(1)
Qt = torch.tensor(Q).unsqueeze(1)
res = ph.advdiff_residual_torch(torch.zeros_like(Tt), Tt, alpha, Ut, Vt, Qt, dt=1.0)
tend_torch = (-res).squeeze(1).numpy()

print(f"  max|tend_np − tend_torch| = {np.abs(tend_np - tend_torch).max():.2e}")
assert np.allclose(tend_np, tend_torch, atol=1e-10), "torch != numpy"
print("  ✓ оператори збігаються")

print("\n" + "=" * 70)
print("3. ЗВОРОТНА СУМІСНІСТЬ: advdiff(u=v=q=None) == models.fd_heat_step")
print("=" * 70)
import models as md
step_phys = ph.advdiff_step(T, nu := 0.2, None, None, None, dt=1.0, dx=1.0, bc="neumann")
step_old = md.fd_heat_step(T, nu)
print(f"  max|advdiff − fd_heat_step| = {np.abs(step_phys - step_old).max():.2e}")
assert np.allclose(step_phys, step_old, atol=1e-12)
print("  ✓ чиста теплопровідність відтворюється точно")

print("\n" + "=" * 70)
print("4. КАЛІБРУВАННЯ OLS відновлює відомі коефіцієнти")
print("=" * 70)
a_true, cadv_true, cq_true = 0.18, 1.0, 0.7
M = 300                                   # незалежних пар (T_t, T_{t+1})
Xin = rng.standard_normal((M, 10, 20))
Uin = rng.standard_normal((M, 10, 20)) * 0.3
Vin = rng.standard_normal((M, 10, 20)) * 0.3
Qin = rng.standard_normal((M, 10, 20)) * 0.2
Yout = ph.advdiff_step(Xin, a_true, Uin, Vin, Qin, dt=1.0, bc="neumann",
                       c_adv=cadv_true, c_q=cq_true)

# Чергуємо вхід/вихід у послідовність; кожна пара — окремий «сезон» довжиною 2,
# тож season_starts=[0,2,4,...,2M] бере лише валідні пари (t→t+1).
T_seq = np.empty((2 * M, 10, 20)); T_seq[0::2] = Xin; T_seq[1::2] = Yout
U_seq = np.empty((2 * M, 10, 20)); U_seq[0::2] = Uin; U_seq[1::2] = Uin
V_seq = np.empty((2 * M, 10, 20)); V_seq[0::2] = Vin; V_seq[1::2] = Vin
Q_seq = np.empty((2 * M, 10, 20)); Q_seq[0::2] = Qin; Q_seq[1::2] = Qin
starts = list(range(0, 2 * M + 1, 2))

fit = ph.calibrate_advdiff(T_seq, U_seq, V_seq, Q_seq, bc="neumann", season_starts=starts)
print(f"  true:  alpha={a_true}, c_adv={cadv_true}, c_q={cq_true}")
print(f"  fit :  alpha={fit['alpha']:.4f}, c_adv={fit['c_adv']:.4f}, "
      f"c_q={fit['c_q']:.4f}   (R²={fit['r2']:.4f}, MSE={fit['mse']:.2e})")
ok = (abs(fit['alpha']-a_true)<1e-3 and abs(fit['c_adv']-cadv_true)<1e-3
      and abs(fit['c_q']-cq_true)<1e-3)
print("  ✓ коефіцієнти відновлено" if ok else "  ✗ розбіжність")

print("\n" + "=" * 70)
print("5. CFL-підкроки для типового вітру на сітці 1°")
print("=" * 70)
# 10 м/с на 1° (~111 км) ≈ 7.8 клітин/добу
for umax in [0.0, 4.0, 8.0]:
    n = ph.cfl_substeps(alpha=0.24, u_max=umax, v_max=umax)
    print(f"  |u|=|v|={umax:.0f} клітин/добу → {n} підкроків")
print("\nУсі перевірки виконано.")
