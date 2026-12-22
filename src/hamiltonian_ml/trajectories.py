"""Phase 2 : données sous forme de TRAJECTOIRES observées, sans vitesses.

Situation réaliste : on mesure l'état (q, p) à intervalles réguliers h_obs,
avec du bruit de mesure. On ne connaît pas les dérivées.

Format des données d'entraînement : des « fenêtres » de K + 1 états consécutifs,
    windows["q"], windows["p"] de forme (N_fenêtres, K + 1, d).
"""

import jax
import jax.numpy as jnp

from .integrators import integrate, stormer_verlet_step


def observe_trajectories(H, q0, p0, h_obs, n_obs, n_fine=10, noise=0.0, key=None):
    """Simule finement puis « observe » un état tous les h_obs, avec bruit gaussien.

    q0, p0 : (n_traj, d). La simulation interne utilise Störmer-Verlet au pas
    h_obs / n_fine (une référence très précise), puis on garde un état sur n_fine.
    Renvoie (qs_obs, ps_obs, qs_true, ps_true), chacun de forme (n_traj, n_obs + 1, d).
    """
    h_fine = h_obs / n_fine
    sim = jax.vmap(lambda q, p: integrate(stormer_verlet_step, H, q, p, h_fine, n_obs * n_fine))
    qs, ps = sim(q0, p0)
    qs, ps = qs[:, ::n_fine], ps[:, ::n_fine]
    if noise > 0:
        k1, k2 = jax.random.split(key)
        return (qs + noise * jax.random.normal(k1, qs.shape),
                ps + noise * jax.random.normal(k2, ps.shape), qs, ps)
    return qs, ps, qs, ps


def make_windows(qs, ps, K, stride=1):
    """Découpe des trajectoires (n_traj, T, d) en fenêtres (N, K + 1, d)."""
    n_traj, T, d = qs.shape
    starts = jnp.arange(0, T - K, stride)
    idx = starts[:, None] + jnp.arange(K + 1)[None, :]          # (n_fen, K + 1)
    wq = qs[:, idx].reshape(-1, K + 1, d)
    wp = ps[:, idx].reshape(-1, K + 1, d)
    return {"q": wq, "p": wp}


def shuffle_batches(windows, key, batch_size):
    """Itère sur des mini-lots mélangés de fenêtres (une époque)."""
    n = windows["q"].shape[0]
    perm = jax.random.permutation(key, n)
    for start in range(0, n - batch_size + 1, batch_size):
        idx = perm[start:start + batch_size]
        yield {k: v[idx] for k, v in windows.items()}


# ---------------------------------------------------------------------------
# Hénon-Heiles : états initiaux sur une couche d'énergie donnée
# ---------------------------------------------------------------------------
def henon_heiles_initial_states(key, n, energy):
    """États initiaux d'énergie exacte `energy`, avec x = 0 et pₓ ≥ 0.

    On tire (y, p_y) au hasard dans la région accessible, puis pₓ est fixé par
    H = energy. C'est le choix standard pour tracer des sections de Poincaré (x = 0).
    Énergies classiques : 1/12 (surtout régulier), 1/8 (mixte), 1/6 (surtout chaotique).
    """
    def V(y):  # potentiel sur la ligne x = 0
        return 0.5 * y**2 - y**3 / 3.0

    keys = jax.random.split(key, 4)
    # tirage par rejet : on surtire puis on garde les points admissibles
    m = 20 * n
    y = jax.random.uniform(keys[0], (m,), minval=-0.6, maxval=0.9)
    py = jax.random.uniform(keys[1], (m,), minval=-0.6, maxval=0.6)
    rest = energy - V(y) - 0.5 * py**2
    ok = rest > 1e-4
    idx = jnp.nonzero(ok, size=n, fill_value=0)[0]
    y, py, rest = y[idx], py[idx], rest[idx]
    px = jnp.sqrt(2.0 * rest)
    q0 = jnp.stack([jnp.zeros(n), y], axis=-1)
    p0 = jnp.stack([px, py], axis=-1)
    return q0, p0
