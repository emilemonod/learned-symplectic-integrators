"""Phase 2 : outils pour les systèmes chaotiques (Hénon-Heiles)."""

import jax
import jax.numpy as jnp
import numpy as np


def poincare_section(qs, ps):
    """Section de Poincaré de Hénon-Heiles : passages par x = 0 avec pₓ > 0.

    qs, ps : (T, 2) une trajectoire, ou (n_traj, T, 2) plusieurs.
    Renvoie (y, p_y) aux instants de passage, par interpolation linéaire entre
    les deux pas qui encadrent le passage. Calcul en NumPy (post-traitement).
    """
    qs, ps = np.asarray(qs), np.asarray(ps)
    if qs.ndim == 2:
        qs, ps = qs[None], ps[None]
    ys, pys = [], []
    for q, p in zip(qs, ps):
        x = q[:, 0]
        cross = (x[:-1] < 0) & (x[1:] >= 0) & (p[:-1, 0] > 0)
        i = np.nonzero(cross)[0]
        lam = -x[i] / (x[i + 1] - x[i])                    # interpolation linéaire
        ys.append(q[i, 1] + lam * (q[i + 1, 1] - q[i, 1]))
        pys.append(p[i, 1] + lam * (p[i + 1, 1] - p[i, 1]))
    return np.concatenate(ys), np.concatenate(pys)


def separation(qs_a, ps_a, qs_b, ps_b):
    """Distance dans l'espace des phases entre deux trajectoires, à chaque instant."""
    return jnp.sqrt(jnp.sum((qs_a - qs_b) ** 2, axis=-1) + jnp.sum((ps_a - ps_b) ** 2, axis=-1))
