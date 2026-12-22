"""Apprentissage à partir de trajectoires observées, sans vitesses.

Deux approches (notebook 2) :

  A. Différences finies : on ESTIME les vitesses à partir des états observés,
     puis on réutilise la perte de models.loss_fn.
  B. Loss sur trajectoire : on INTÈGRE le modèle sur K pas d'observation, à
     travers un schéma différentiable, et on compare aux états observés.
     Le gradient traverse tout l'intégrateur (lax.scan).
"""

from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp

from .vector_fields import rk4_field_step


# ---------------------------------------------------------------------------
# Approche A : vitesses estimées par différences finies centrées
# ---------------------------------------------------------------------------
def central_differences(qs, ps, h):
    """Estime les vitesses à partir de trajectoires (n_traj, T, d) observées tous les h.

    dq_n ≈ (q_{n+1} − q_{n−1}) / (2h), aux instants intérieurs n = 1 … T − 2.
    Renvoie {"q", "p", "dq", "dp"} aplatis en (N, d), au format de models.loss_fn.
    """
    d = qs.shape[-1]
    dq = (qs[:, 2:] - qs[:, :-2]) / (2 * h)
    dp = (ps[:, 2:] - ps[:, :-2]) / (2 * h)
    return {"q": qs[:, 1:-1].reshape(-1, d), "p": ps[:, 1:-1].reshape(-1, d),
            "dq": dq.reshape(-1, d), "dp": dp.reshape(-1, d)}


# ---------------------------------------------------------------------------
# Approche B : intégration différentiable du modèle
# ---------------------------------------------------------------------------
def rollout(model, q0, p0, h_obs, n_steps, n_sub=2):
    """Intègre model.vector_field depuis (q0, p0) avec RK4, n_sub sous-pas par intervalle h_obs.

    Renvoie (qs, ps) de forme (n_steps + 1, d) aux instants d'observation, état initial inclus.
    Entièrement différentiable par rapport aux paramètres du modèle.
    """
    field = lambda q, p: model.vector_field(q, p)
    h = h_obs / n_sub

    def one_obs_interval(carry, _):
        q, p = jax.lax.fori_loop(
            0, n_sub, lambda i, y: rk4_field_step(field, y[0], y[1], h), carry
        )
        return (q, p), (q, p)

    _, (qs, ps) = jax.lax.scan(one_obs_interval, (q0, p0), xs=None, length=n_steps)
    return jnp.concatenate([q0[None], qs]), jnp.concatenate([p0[None], ps])


# ---------------------------------------------------------------------------
# Approche B : perte sur trajectoire
# ---------------------------------------------------------------------------
def trajectory_loss(model, batch, h_obs, n_sub=2):
    """Erreur quadratique entre trajectoires prédites et observées.

    batch["q"], batch["p"] : (B, K + 1, d), fenêtres observées.
    Pour chaque fenêtre : partir de l'état observé d'indice 0, faire un rollout
    de K pas, comparer aux états observés d'indices 1 … K.

        loss = moyenne sur (fenêtres, instants 1…K) de |q_pred − q_obs|² + |p_pred − p_obs|²
    """
    K = batch["q"].shape[1] - 1
    run = jax.vmap(lambda q0, p0: rollout(model, q0, p0, h_obs, K, n_sub))
    qs, ps = run(batch["q"][:, 0], batch["p"][:, 0])
    err = (jnp.sum((qs[:, 1:] - batch["q"][:, 1:]) ** 2, axis=-1)
           + jnp.sum((ps[:, 1:] - batch["p"][:, 1:]) ** 2, axis=-1))
    return jnp.mean(err)


# ---------------------------------------------------------------------------
# Pas d'entraînement générique : la perte est un argument
# ---------------------------------------------------------------------------
@eqx.filter_jit
def generic_train_step(model, opt_state, batch, optimizer, loss):
    """Comme models.train_step, mais pour n'importe quelle loss(model, batch).

    `loss` doit être une fonction Python fixe (par exemple créée avec functools.partial),
    car filter_jit la traite comme statique.
    """
    value, grads = eqx.filter_value_and_grad(loss)(model, batch)
    updates, opt_state = optimizer.update(grads, opt_state, eqx.filter(model, eqx.is_array))
    model = eqx.apply_updates(model, updates)
    return model, opt_state, value


def make_trajectory_loss(h_obs, n_sub=2):
    """Fixe h_obs et n_sub : renvoie une fonction loss(model, batch)."""
    return partial(trajectory_loss, h_obs=h_obs, n_sub=n_sub)


# ---------------------------------------------------------------------------
# Évaluation
# ---------------------------------------------------------------------------
def field_error(model, true_field, q, p):
    """Erreur relative entre le champ appris et le vrai champ, sur des états (N, d).

    Cette métrique ne dépend ni du bruit des données, ni de la façon dont le
    modèle a été entraîné.
    """
    dq_m, dp_m = jax.vmap(model.vector_field)(q, p)
    dq_t, dp_t = jax.vmap(true_field)(q, p)
    num = jnp.sum((dq_m - dq_t) ** 2) + jnp.sum((dp_m - dp_t) ** 2)
    den = jnp.sum(dq_t**2) + jnp.sum(dp_t**2)
    return jnp.sqrt(num / den)
