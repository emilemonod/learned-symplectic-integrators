"""Systèmes hamiltoniens de référence.

Convention : un hamiltonien est une fonction H(q, p) -> scalaire,
où q et p sont des tableaux JAX de même forme (d,).
Tous les systèmes ici sont séparables : H(q, p) = T(p) + V(q).
"""

import jax.numpy as jnp


def harmonic_oscillator(q, p, omega=1.0):
    """Oscillateur harmonique : H = p²/2 + ω² q²/2. Solution exacte connue."""
    return 0.5 * jnp.sum(p**2) + 0.5 * omega**2 * jnp.sum(q**2)


def pendulum(q, p):
    """Pendule simple (m = l = g = 1) : H = p²/2 - cos q."""
    return 0.5 * jnp.sum(p**2) - jnp.sum(jnp.cos(q))


def kepler(q, p):
    """Problème de Kepler plan (μ = 1) : H = |p|²/2 - 1/|q|, avec q, p de forme (2,)."""
    return 0.5 * jnp.sum(p**2) - 1.0 / jnp.linalg.norm(q)


def henon_heiles(q, p):
    """Hénon-Heiles : H = |p|²/2 + (x² + y²)/2 + x²y - y³/3. Chaotique pour E > ~1/8."""
    x, y = q[0], q[1]
    return 0.5 * jnp.sum(p**2) + 0.5 * (x**2 + y**2) + x**2 * y - y**3 / 3.0


def harmonic_oscillator_exact(q0, p0, t, omega=1.0):
    """Solution exacte de l'oscillateur harmonique, pour mesurer l'erreur des schémas."""
    c, s = jnp.cos(omega * t), jnp.sin(omega * t)
    q = c * q0 + s * p0 / omega
    p = -omega * s * q0 + c * p0
    return q, p

def angular_momentum(q, p):
    """Moment cinétique L = q × p (composante z), pour un système plan."""
    return q[0] * p[1] - q[1] * p[0]