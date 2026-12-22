"""Tests de la phase 1. Lancez :  pytest -v tests/test_models.py"""

import jax
import jax.numpy as jnp
import pytest

import hamiltonian_ml  # noqa: F401  (float64)
from hamiltonian_ml.data import make_derivative_dataset
from hamiltonian_ml.integrators import integrate
from hamiltonian_ml.models import (
    HNN, NaiveField, evaluate, init_opt_state, loss_fn, make_optimizer, train_step,
)
from hamiltonian_ml.systems import pendulum
from hamiltonian_ml.vector_fields import field_from_hamiltonian, implicit_midpoint_step

KEY = jax.random.PRNGKey(0)


# --- Champ du HNN --------------------------------------------------------------
def test_hnn_field_is_hamiltonian():
    """Le champ doit être exactement (∂H_θ/∂p, -∂H_θ/∂q)."""
    model = HNN(dim=2, key=KEY, width=32)
    q, p = jnp.array([0.3, -0.1]), jnp.array([0.5, 0.2])
    dq, dp = model.vector_field(q, p)
    assert jnp.allclose(dq, jax.grad(model.hamiltonian, argnums=1)(q, p))
    assert jnp.allclose(dp, -jax.grad(model.hamiltonian, argnums=0)(q, p))


def test_hnn_conserves_its_own_energy():
    """Propriété structurelle : dH_θ/dt = ∇H_θ · champ = 0, pour des poids QUELCONQUES."""
    model = HNN(dim=2, key=jax.random.PRNGKey(7), width=32)
    q, p = jnp.array([0.8, 0.4]), jnp.array([-0.3, 1.1])
    dq, dp = model.vector_field(q, p)
    dHdq = jax.grad(model.hamiltonian, argnums=0)(q, p)
    dHdp = jax.grad(model.hamiltonian, argnums=1)(q, p)
    assert abs(float(dHdq @ dq + dHdp @ dp)) < 1e-12


def test_hnn_field_divergence_free():
    """Un champ hamiltonien préserve le volume : sa divergence est nulle (Liouville)."""
    model = HNN(dim=2, key=jax.random.PRNGKey(3), width=32)

    def f(y):
        dq, dp = model.vector_field(y[:2], y[2:])
        return jnp.concatenate([dq, dp])

    Jac = jax.jacfwd(f)(jnp.array([0.2, -0.4, 0.7, 0.1]))
    assert abs(float(jnp.trace(Jac))) < 1e-12


# --- Loss ----------------------------------------------------------------------
def test_loss_zero_on_own_predictions():
    model = NaiveField(dim=1, key=KEY, width=16)
    q = jnp.linspace(-1, 1, 10)[:, None]
    p = jnp.zeros_like(q)
    dq, dp = jax.vmap(model.vector_field)(q, p)
    batch = {"q": q, "p": p, "dq": dq, "dp": dp}
    assert float(loss_fn(model, batch)) < 1e-20


def test_loss_value():
    """Cibles décalées de 1 en dq et de 2 en dp : loss = 1² + 2² = 5."""
    model = NaiveField(dim=1, key=KEY, width=16)
    q = jnp.linspace(-1, 1, 10)[:, None]
    p = jnp.ones_like(q)
    dq, dp = jax.vmap(model.vector_field)(q, p)
    batch = {"q": q, "p": p, "dq": dq + 1.0, "dp": dp - 2.0}
    assert jnp.isclose(loss_fn(model, batch), 5.0)


# --- Entraînement --------------------------------------------------------------
@pytest.mark.parametrize("Model", [NaiveField, HNN])
def test_training_reduces_loss(Model):
    data = make_derivative_dataset(pendulum, jax.random.PRNGKey(1), n_traj=10, n_steps=20)
    model = Model(dim=1, key=KEY, width=32)
    opt = make_optimizer(3e-3)
    state = init_opt_state(opt, model)
    before = float(evaluate(model, data))
    for _ in range(300):
        model, state, loss = train_step(model, state, data, opt)
    after = float(evaluate(model, data))
    assert after < 0.1 * before


# --- Point milieu implicite ------------------------------------------
def nonseparable(q, p):
    """Particule dans un champ magnétique simple : H = (p - A(q))²/2 + q²/2, A(q) = 0.5 sin q."""
    return 0.5 * jnp.sum((p - 0.5 * jnp.sin(q)) ** 2) + 0.5 * jnp.sum(q**2)


def _midpoint_or_skip(field, q, p, h):
    try:
        return implicit_midpoint_step(field, q, p, h)
    except NotImplementedError:
        pytest.skip("point milieu implicite non implémenté")


def test_midpoint_symplectic_nonseparable():
    field = field_from_hamiltonian(nonseparable)
    _midpoint_or_skip(field, jnp.array([0.1]), jnp.array([0.2]), 0.1)

    def flat(y):
        qn, pn = implicit_midpoint_step(field, y[:1], y[1:], 0.2)
        return jnp.concatenate([qn, pn])

    M = jax.jacfwd(flat)(jnp.array([0.9, -0.4]))
    J = jnp.array([[0.0, 1.0], [-1.0, 0.0]])
    assert jnp.allclose(M.T @ J @ M, J, atol=1e-10)


def test_midpoint_energy_bounded_nonseparable():
    field = field_from_hamiltonian(nonseparable)
    _midpoint_or_skip(field, jnp.array([0.1]), jnp.array([0.2]), 0.1)
    qs, ps = integrate(implicit_midpoint_step, field, jnp.array([1.0]), jnp.array([0.0]), 0.1, 50_000)
    E = jax.vmap(nonseparable)(qs, ps)
    drift = jnp.abs(E - E[0])
    assert float(jnp.max(drift[-5000:])) < 2.0 * float(jnp.max(drift[:5000])) + 1e-12


def test_rotation_invariant_hnn_conserves_angular_momentum():
    """dL/dt = ∇L · champ = 0, pour des poids QUELCONQUES (théorème de Noether)."""
    from hamiltonian_ml.models import RotationInvariantHNN
    from hamiltonian_ml.systems import angular_momentum
    model = RotationInvariantHNN(key=jax.random.PRNGKey(11), width=32)
    q, p = jnp.array([0.8, -0.3]), jnp.array([0.2, 1.1])
    dq, dp = model.vector_field(q, p)
    dLdq = jax.grad(angular_momentum, argnums=0)(q, p)
    dLdp = jax.grad(angular_momentum, argnums=1)(q, p)
    assert abs(float(dLdq @ dq + dLdp @ dp)) < 1e-12