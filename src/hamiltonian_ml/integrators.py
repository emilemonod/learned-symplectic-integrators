"""Intégrateurs pour Y' = J ∇H(Y), avec Y = (q, p).

Convention commune à tous les schémas :
    step(H, q, p, h) -> (q_next, p_next)
où H(q, p) est un scalaire et h le pas de temps.

Les dérivées partielles s'obtiennent par différentiation automatique :
    dH_dq = jax.grad(H, argnums=0)   # ∂H/∂q
    dH_dp = jax.grad(H, argnums=1)   # ∂H/∂p
Les équations de Hamilton s'écrivent alors q' = ∂H/∂p, p' = -∂H/∂q.

Schémas disponibles :
  - explicit_euler_step     ordre 1, non symplectique (l'énergie dérive)
  - rk4_step                ordre 4, non symplectique (dérive lente de l'énergie)
  - symplectic_euler_step   ordre 1, symplectique
  - stormer_verlet_step     ordre 2, symplectique et réversible
et la boucle en temps `integrate` (jax.lax.scan).
"""

from functools import partial

import jax
import jax.numpy as jnp


# ---------------------------------------------------------------------------
# Euler explicite (non symplectique, l'énergie dérive)
# ---------------------------------------------------------------------------
def explicit_euler_step(H, q, p, h):
    """q' = q + h ∂H/∂p(q, p),  p' = p - h ∂H/∂q(q, p)."""
    dH_dq = jax.grad(H, argnums=0)
    dH_dp = jax.grad(H, argnums=1)
    q_next = q + h * dH_dp(q, p)
    p_next = p - h * dH_dq(q, p)
    return q_next, p_next


# ---------------------------------------------------------------------------
# Runge-Kutta 4 (ordre 4, très précis à court terme,
#             mais non symplectique : dérive lente de l'énergie)
# ---------------------------------------------------------------------------
def rk4_step(H, q, p, h):
    """Runge-Kutta classique d'ordre 4 appliqué aux équations de Hamilton."""
    dH_dq = jax.grad(H, argnums=0)
    dH_dp = jax.grad(H, argnums=1)

    def f(q, p):
        return dH_dp(q, p), -dH_dq(q, p)

    k1q, k1p = f(q, p)
    k2q, k2p = f(q + 0.5 * h * k1q, p + 0.5 * h * k1p)
    k3q, k3p = f(q + 0.5 * h * k2q, p + 0.5 * h * k2p)
    k4q, k4p = f(q + h * k3q, p + h * k3p)
    q_next = q + h / 6.0 * (k1q + 2 * k2q + 2 * k3q + k4q)
    p_next = p + h / 6.0 * (k1p + 2 * k2p + 2 * k3p + k4p)
    return q_next, p_next


# ---------------------------------------------------------------------------
# Euler symplectique (variante « p d'abord »)
# ---------------------------------------------------------------------------
def symplectic_euler_step(H, q, p, h):
    """Euler symplectique, explicite pour H séparable :

        p_{n+1} = p_n - h ∂H/∂q(q_n, p_n)
        q_{n+1} = q_n + h ∂H/∂p(q_n, p_{n+1})

    Ordre 1, symplectique : erreur d'énergie bornée sur temps long.
    """
    dH_dq = jax.grad(H, argnums=0)
    dH_dp = jax.grad(H, argnums=1)
    p_next = p - h * dH_dq(q, p)
    q_next = q + h * dH_dp(q, p_next)
    return q_next, p_next


# ---------------------------------------------------------------------------
# Störmer-Verlet (leapfrog), ordre 2, symplectique, réversible
# ---------------------------------------------------------------------------
def stormer_verlet_step(H, q, p, h):
    """Störmer-Verlet, explicite pour H séparable :

        p_{n+1/2} = p_n       - (h/2) ∂H/∂q(q_n,     p_{n+1/2})
        q_{n+1}   = q_n       +  h    ∂H/∂p(q_n,     p_{n+1/2})
        p_{n+1}   = p_{n+1/2} - (h/2) ∂H/∂q(q_{n+1}, p_{n+1/2})

    (Pour H séparable, ∂H/∂q ne dépend pas de p : la première ligne est explicite.)
    Ordre 2, symplectique et symétrique (réversible en temps).
    """
    dH_dq = jax.grad(H, argnums=0)
    dH_dp = jax.grad(H, argnums=1)
    p_half = p - 0.5 * h * dH_dq(q, p)
    q_next = q + h * dH_dp(q, p_half)
    p_next = p_half - 0.5 * h * dH_dq(q_next, p_half)
    return q_next, p_next


# ---------------------------------------------------------------------------
# Boucle en temps avec jax.lax.scan
# ---------------------------------------------------------------------------
@partial(jax.jit, static_argnames=("step", "H", "n_steps"))
def integrate(step, H, q0, p0, h, n_steps):
    """Applique `step` n_steps fois et renvoie toute la trajectoire.

    Renvoie (qs, ps) de forme (n_steps + 1, d), état initial inclus.

    `jax.lax.scan` remplace la boucle Python : la boucle est compilée une
    seule fois au lieu d'être « déroulée » n_steps fois par le traceur.
    `step` et `H` sont des fonctions Python, donc marquées statiques pour jit.
    """

    def body(carry, _):
        q, p = carry
        q_next, p_next = step(H, q, p, h)
        return (q_next, p_next), (q_next, p_next)

    _, (qs, ps) = jax.lax.scan(body, (q0, p0), xs=None, length=n_steps)
    qs = jnp.concatenate([q0[None], qs], axis=0)
    ps = jnp.concatenate([p0[None], ps], axis=0)
    return qs, ps


def energy_along(H, qs, ps):
    """Énergie H(q_n, p_n) en chaque point d'une trajectoire (vectorisé avec vmap)."""
    return jax.vmap(H)(qs, ps)
