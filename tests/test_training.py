"""Tests de la phase 2. Lancez :  pytest -v tests/test_training.py"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import hamiltonian_ml  # noqa: F401  (float64)
from hamiltonian_ml.chaos import poincare_section
from hamiltonian_ml.models import HNN, make_optimizer, init_opt_state
from hamiltonian_ml.systems import henon_heiles, pendulum
from hamiltonian_ml.trajectories import henon_heiles_initial_states, make_windows, observe_trajectories
from hamiltonian_ml.training import (
    central_differences, generic_train_step, make_trajectory_loss, rollout, trajectory_loss,
)
from hamiltonian_ml.vector_fields import field_from_hamiltonian


class TrueModel(eqx.Module):
    """« Modèle » qui renvoie le vrai champ du pendule : sert de référence dans les tests."""

    def vector_field(self, q, p):
        return field_from_hamiltonian(pendulum)(q, p)


Q0 = jnp.array([[1.0], [-0.5], [2.0]])
P0 = jnp.array([[0.0], [0.8], [-0.3]])


# --- Différences finies -----------------------------------------------------
def test_central_differences_shapes():
    qs = jnp.zeros((3, 10, 2))
    out = central_differences(qs, qs, 0.1)
    assert set(out) == {"q", "p", "dq", "dp"}
    assert all(v.shape == (3 * 8, 2) for v in out.values())


def test_central_differences_exact_on_quadratic():
    """Les différences centrées sont exactes pour un polynôme de degré 2 : d(t²)/dt = 2t."""
    h = 0.1
    t = jnp.arange(12) * h
    qs = (t**2)[None, :, None]
    ps = (3.0 * t)[None, :, None]
    out = central_differences(qs, ps, h)
    assert jnp.allclose(out["q"][:, 0], t[1:-1] ** 2)
    assert jnp.allclose(out["dq"][:, 0], 2 * t[1:-1])
    assert jnp.allclose(out["dp"][:, 0], 3.0)


# --- Rollout -----------------------------------------------------------------
def test_rollout_shape_and_start():
    qs, ps = rollout(TrueModel(), Q0[0], P0[0], 0.1, 7)
    assert qs.shape == (8, 1) and ps.shape == (8, 1)
    assert jnp.allclose(qs[0], Q0[0]) and jnp.allclose(ps[0], P0[0])


def test_rollout_matches_reference():
    """Avec le vrai champ, le rollout doit suivre la trajectoire de référence."""
    h_obs, n = 0.2, 15
    # référence très fine (Verlet au pas 0.002) pour que son erreur soit négligeable
    _, _, q_ref, p_ref = observe_trajectories(pendulum, Q0, P0, h_obs, n, n_fine=100)
    for i in range(Q0.shape[0]):
        qs, ps = rollout(TrueModel(), Q0[i], P0[i], h_obs, n, n_sub=4)
        assert jnp.max(jnp.abs(qs - q_ref[i])) < 1e-4
        assert jnp.max(jnp.abs(ps - p_ref[i])) < 1e-4


def test_rollout_is_differentiable():
    model = HNN(dim=1, key=jax.random.PRNGKey(0), width=16)

    def final_q(m):
        qs, _ = rollout(m, Q0[0], P0[0], 0.1, 5)
        return qs[-1, 0]

    grads = eqx.filter_grad(final_q)(model)
    leaves = jax.tree_util.tree_leaves(eqx.filter(grads, eqx.is_array))
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in leaves)
    assert sum(float(jnp.sum(jnp.abs(x))) for x in leaves) > 0


# --- Perte sur trajectoire ---------------------------------------------------
def _clean_windows(K=4, h_obs=0.2):
    qs, ps, _, _ = observe_trajectories(pendulum, Q0, P0, h_obs, 12, n_fine=100)
    return make_windows(qs, ps, K)


def test_trajectory_loss_zero_for_true_model():
    w = _clean_windows()
    assert float(trajectory_loss(TrueModel(), w, 0.2, n_sub=4)) < 1e-8


def test_trajectory_loss_value():
    """Cibles décalées de 0.3 en q (instants 1…K seulement) : loss = 0.3² = 0.09."""
    w = _clean_windows()
    shifted = {"q": w["q"].at[:, 1:].add(0.3), "p": w["p"]}
    assert jnp.isclose(trajectory_loss(TrueModel(), shifted, 0.2, n_sub=4), 0.09, atol=1e-4)


def test_trajectory_training_reduces_loss():
    w = _clean_windows(K=3)
    loss = make_trajectory_loss(0.2, 2)
    model = HNN(dim=1, key=jax.random.PRNGKey(1), width=16)
    opt = make_optimizer(3e-3)
    state = init_opt_state(opt, model)
    before = float(loss(model, w))
    for _ in range(60):
        model, state, _ = generic_train_step(model, state, w, opt, loss)
    assert float(loss(model, w)) < 0.3 * before


# --- Utilitaires -------------------------------------------------------------
def test_henon_heiles_initial_energy():
    q0, p0 = henon_heiles_initial_states(jax.random.PRNGKey(0), 20, 1 / 8)
    E = jax.vmap(henon_heiles)(q0, p0)
    assert jnp.allclose(E, 1 / 8)
    assert jnp.allclose(q0[:, 0], 0.0) and bool(jnp.all(p0[:, 0] > 0))


def test_poincare_points_on_section():
    """Sur la section x = 0, l'énergie impose p_x² = 2(E − V(0, y)) − p_y² ≥ 0."""
    q0, p0 = henon_heiles_initial_states(jax.random.PRNGKey(1), 3, 1 / 12)
    _, _, qs, ps = observe_trajectories(henon_heiles, q0, p0, 0.05, 2000)
    y, py = poincare_section(qs, ps)
    assert len(y) > 20
    px2 = 2 * (1 / 12 - (0.5 * y**2 - y**3 / 3)) - py**2
    assert np.all(px2 > -1e-3)
