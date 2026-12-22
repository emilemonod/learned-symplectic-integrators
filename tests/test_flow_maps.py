"""Tests de la phase 3. Lancez :  pytest -v tests/test_flow_maps.py"""

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

import hamiltonian_ml  # noqa: F401  (float64)
from hamiltonian_ml.flow_maps import (
    GeneratingFunctionMap, NaiveMap, iterate_map, make_flow_dataset, one_step_loss, reference_flow,
)
from hamiltonian_ml.integrators import symplectic_euler_step
from hamiltonian_ml.systems import henon_heiles, pendulum

J2 = jnp.array([[0.0, 1.0], [-1.0, 0.0]])
J4 = jnp.block([[jnp.zeros((2, 2)), jnp.eye(2)], [-jnp.eye(2), jnp.zeros((2, 2))]])


def zero_correction(model):
    """Met à zéro la dernière couche du réseau : g_θ ≡ 0, donc G = H."""
    last = model.mlp.layers[-1]
    model = eqx.tree_at(lambda m: m.mlp.layers[-1].weight, model, jnp.zeros_like(last.weight))
    return eqx.tree_at(lambda m: m.mlp.layers[-1].bias, model, jnp.zeros_like(last.bias))


def jacobian(model, y, d):
    def flat(y):
        Q, P = model(y[:d], y[d:])
        return jnp.concatenate([Q, P])
    return jax.jacfwd(flat)(y)


# --- Application génératrice -------------------------------------------------
def test_G_equal_H_gives_symplectic_euler():
    """Avec G = H (correction nulle), l'application est exactement Euler symplectique."""
    model = zero_correction(GeneratingFunctionMap(1, 0.3, jax.random.PRNGKey(0), prior=pendulum))
    q, p = jnp.array([0.9]), jnp.array([-0.4])
    Q, P = model(q, p)
    Q_ref, P_ref = symplectic_euler_step(pendulum, q, p, 0.3)
    assert jnp.allclose(Q, Q_ref, atol=1e-12) and jnp.allclose(P, P_ref, atol=1e-12)


def test_newton_solves_implicit_equation():
    """P doit vérifier P = p − h ∂G/∂q(q, P), même pour un G quelconque (non séparable)."""
    model = GeneratingFunctionMap(2, 0.5, jax.random.PRNGKey(3), prior=None, width=32)
    q, p = jnp.array([0.3, -0.2]), jnp.array([0.1, 0.4])
    _, P = model(q, p)
    residual = P - p + model.h * jax.grad(model.G, argnums=0)(q, P)
    assert float(jnp.max(jnp.abs(residual))) < 1e-10


@pytest.mark.parametrize("prior", [None, henon_heiles])
def test_map_is_symplectic_for_random_weights(prior):
    """Symplecticité par construction : Mᵀ J M = J, poids aléatoires, dimension 2."""
    model = GeneratingFunctionMap(2, 0.5, jax.random.PRNGKey(7), prior=prior, width=32)
    M = jacobian(model, jnp.array([0.2, -0.1, 0.3, 0.25]), 2)
    assert jnp.allclose(M.T @ J4 @ M, J4, atol=1e-10)


def test_naive_map_is_not_symplectic():
    """Contre-exemple : l'application naïve n'a aucune raison d'être symplectique."""
    model = NaiveMap(1, jax.random.PRNGKey(0))
    M = jacobian(model, jnp.array([0.5, 0.2]), 1)
    assert not jnp.allclose(M.T @ J2 @ M, J2, atol=1e-6)


# --- Perte et entraînement ---------------------------------------------------
def test_one_step_loss_value():
    model = NaiveMap(1, jax.random.PRNGKey(0))
    q = jnp.linspace(-1, 1, 8)[:, None]
    p = jnp.zeros_like(q)
    Q, P = jax.vmap(model)(q, p)
    batch = {"q": q, "p": p, "Q": Q + 1.0, "P": P - 2.0}
    assert jnp.isclose(one_step_loss(model, batch), 5.0)


def test_one_step_loss_trains():
    from hamiltonian_ml.models import init_opt_state, make_optimizer
    from hamiltonian_ml.training import generic_train_step
    data = make_flow_dataset(pendulum, jax.random.PRNGKey(0), 200, 0.5, (-2, 2), (-1, 1), n_fine=50)
    model = GeneratingFunctionMap(1, 0.5, jax.random.PRNGKey(1), prior=pendulum, width=16)
    opt = make_optimizer(3e-3)
    state = init_opt_state(opt, model)
    before = float(one_step_loss(model, data))
    for _ in range(100):
        model, state, _ = generic_train_step(model, state, data, opt, one_step_loss)
    assert float(one_step_loss(model, data)) < 0.2 * before


# --- Utilitaires -------------------------------------------------------------
def test_reference_flow_accurate():
    """Pour l'oscillateur harmonique, le flot de référence colle à la solution exacte."""
    from hamiltonian_ml.systems import harmonic_oscillator, harmonic_oscillator_exact
    Q, P = reference_flow(harmonic_oscillator, jnp.array([1.0]), jnp.array([0.0]), 1.0)
    Qe, Pe = harmonic_oscillator_exact(jnp.array([1.0]), jnp.array([0.0]), 1.0)
    assert jnp.allclose(Q, Qe, atol=1e-5) and jnp.allclose(P, Pe, atol=1e-5)


def test_iterate_map_shape():
    model = NaiveMap(1, jax.random.PRNGKey(0))
    qs, ps = iterate_map(model, jnp.array([0.1]), jnp.array([0.2]), 7)
    assert qs.shape == (8, 1) and ps.shape == (8, 1)
