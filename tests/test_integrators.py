"""Tests des intégrateurs. Lancez :  pytest -v

Chaque test vérifie une propriété mathématique, pas seulement « ça tourne » :
ordre de convergence, conservation d'énergie à long terme, réversibilité.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import hamiltonian_ml  # noqa: F401  (active float64)
from hamiltonian_ml.integrators import (
    energy_along,
    explicit_euler_step,
    integrate,
    rk4_step,
    stormer_verlet_step,
    symplectic_euler_step,
)
from hamiltonian_ml.systems import harmonic_oscillator, harmonic_oscillator_exact, pendulum

Q0 = jnp.array([1.0])
P0 = jnp.array([0.0])


def final_error(step, h, T=1.0):
    """Erreur au temps T sur l'oscillateur harmonique (solution exacte connue)."""
    n = int(round(T / h))
    qs, ps = integrate(step, harmonic_oscillator, Q0, P0, h, n)
    q_ex, p_ex = harmonic_oscillator_exact(Q0, P0, n * h)
    return float(jnp.sqrt(jnp.sum((qs[-1] - q_ex) ** 2 + (ps[-1] - p_ex) ** 2)))


def observed_order(step):
    """Pente log-log de l'erreur quand on divise h par 2."""
    hs = [0.1, 0.05, 0.025, 0.0125]
    errs = [final_error(step, h) for h in hs]
    slopes = np.diff(np.log(errs)) / np.diff(np.log(hs))
    return float(np.mean(slopes))


@pytest.mark.parametrize(
    "step, order",
    [
        (explicit_euler_step, 1),
        (rk4_step, 4),
        (symplectic_euler_step, 1),
        (stormer_verlet_step, 2),
    ],
)
def test_order_of_convergence(step, order):
    assert abs(observed_order(step) - order) < 0.2


@pytest.mark.parametrize("step", [symplectic_euler_step, stormer_verlet_step])
def test_energy_bounded_long_time(step):
    """Schéma symplectique : erreur d'énergie bornée, même sur ~16 000 périodes."""
    h, n = 0.1, 1_000_000
    qs, ps = integrate(step, pendulum, jnp.array([2.0]), jnp.array([0.0]), h, n)
    E = energy_along(pendulum, qs, ps)
    drift = jnp.abs(E - E[0])
    early = float(jnp.max(drift[: n // 10]))
    late = float(jnp.max(drift[-n // 10 :]))
    assert late < 2.0 * early + 1e-12, "l'erreur d'énergie croît : le schéma dérive"
    assert late < 0.1


def test_explicit_euler_drifts():
    """Contre-exemple : Euler explicite fait croître l'énergie."""
    qs, ps = integrate(explicit_euler_step, pendulum, jnp.array([2.0]), jnp.array([0.0]), 0.1, 10_000)
    E = energy_along(pendulum, qs, ps)
    assert float(E[-1] - E[0]) > 0.5


def test_verlet_time_reversible():
    """Störmer-Verlet est symétrique : avancer de h puis reculer de h ramène au départ."""
    q, p = jnp.array([0.7]), jnp.array([0.3])
    q1, p1 = stormer_verlet_step(pendulum, q, p, 0.1)
    q2, p2 = stormer_verlet_step(pendulum, q1, p1, -0.1)
    assert jnp.allclose(q2, q, atol=1e-13) and jnp.allclose(p2, p, atol=1e-13)


@pytest.mark.parametrize("step", [symplectic_euler_step, stormer_verlet_step])
def test_symplectic_jacobian(step):
    """Test direct de la symplecticité : M^T J M = J, avec M la jacobienne du pas."""

    def flat_step(y):
        q, p = y[:1], y[1:]
        qn, pn = step(pendulum, q, p, 0.3)
        return jnp.concatenate([qn, pn])

    M = jax.jacfwd(flat_step)(jnp.array([0.9, -0.4]))
    J = jnp.array([[0.0, 1.0], [-1.0, 0.0]])
    assert jnp.allclose(M.T @ J @ M, J, atol=1e-12)


def test_works_with_vmap():
    """Les schémas doivent se vectoriser sur un lot de conditions initiales."""
    q0 = jnp.linspace(-1.0, 1.0, 64)[:, None]
    p0 = jnp.zeros_like(q0)
    batched = jax.vmap(lambda q, p: stormer_verlet_step(pendulum, q, p, 0.1))
    qn, pn = batched(q0, p0)
    assert qn.shape == (64, 1) and pn.shape == (64, 1)
