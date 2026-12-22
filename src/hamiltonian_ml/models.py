"""Modèles appris du champ de vecteurs : réseau naïf et Hamiltonian Neural Network.

Les deux modèles exposent la même méthode :
    model.vector_field(q, p) -> (dq/dt, dp/dt)       pour UN état (q, p de forme (d,))
ce qui permet de les entraîner et de les intégrer avec exactement le même code.

Bibliothèques : Equinox (réseaux = simples dataclasses JAX) et Optax (optimiseurs).

Contenu :
  - NaiveField            réseau qui prédit directement (q', p')
  - HNN                   Hamiltonian Neural Network : champ J ∇H_θ
  - RotationInvariantHNN  HNN dont H_θ ne dépend que d'invariants de rotation
  - loss_fn, train_step   apprentissage supervisé du champ
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import optax


# ---------------------------------------------------------------------------
# Modèle de référence : réseau « naïf » qui prédit directement (q', p')
# ---------------------------------------------------------------------------
class NaiveField(eqx.Module):
    """Perceptron R^{2d} -> R^{2d} qui prédit directement le champ. Aucune structure imposée."""
    mlp: eqx.nn.MLP
    dim: int = eqx.field(static=True)

    def __init__(self, dim, key, width=128, depth=2):
        self.dim = dim
        self.mlp = eqx.nn.MLP(in_size=2 * dim, out_size=2 * dim, width_size=width,
                              depth=depth, activation=jnp.tanh, key=key)

    def vector_field(self, q, p):
        out = self.mlp(jnp.concatenate([q, p]))
        return out[: self.dim], out[self.dim:]


# ---------------------------------------------------------------------------
# Hamiltonian Neural Network : le réseau apprend un SCALAIRE H_θ(q, p)
# ---------------------------------------------------------------------------
class HNN(eqx.Module):
    """Hamiltonian Neural Network (Greydanus et al., 2019).

    Le réseau produit un scalaire H_θ(q, p) ; le champ est (∂H_θ/∂p, -∂H_θ/∂q).
    Il conserve H_θ et le volume de l'espace des phases, quels que soient les poids.
    """
    mlp: eqx.nn.MLP
    dim: int = eqx.field(static=True)

    def __init__(self, dim, key, width=128, depth=2):
        self.dim = dim
        # tanh et non ReLU : on va DÉRIVER le réseau, il doit être lisse (voir notebook)
        self.mlp = eqx.nn.MLP(in_size=2 * dim, out_size="scalar", width_size=width,
                              depth=depth, activation=jnp.tanh, key=key)

    def hamiltonian(self, q, p):
        """H_θ(q, p) : un scalaire."""
        return self.mlp(jnp.concatenate([q, p]))

    def vector_field(self, q, p):
        """Champ hamiltonien de H_θ : (∂H_θ/∂p, -∂H_θ/∂q)."""
        dH_dq = jax.grad(self.hamiltonian, argnums=0)(q, p)
        dH_dp = jax.grad(self.hamiltonian, argnums=1)(q, p)
        return dH_dp, -dH_dq


# ---------------------------------------------------------------------------
# Entraînement
# ---------------------------------------------------------------------------
def loss_fn(model, batch):
    """Erreur quadratique moyenne entre champ prédit et vitesses observées.

    batch = {"q", "p", "dq", "dp"}, chaque tableau de forme (B, d).
    """
    dq_pred, dp_pred = jax.vmap(model.vector_field)(batch["q"], batch["p"])
    err = (jnp.sum((dq_pred - batch["dq"]) ** 2, axis=-1)
           + jnp.sum((dp_pred - batch["dp"]) ** 2, axis=-1))
    return jnp.mean(err)


def make_optimizer(learning_rate=1e-3):
    """Adam ; learning_rate peut être un nombre ou un échéancier Optax."""
    return optax.adam(learning_rate)


def init_opt_state(optimizer, model):
    """L'état de l'optimiseur ne concerne que les tableaux du modèle (les poids)."""
    return optimizer.init(eqx.filter(model, eqx.is_array))


@eqx.filter_jit
def train_step(model, opt_state, batch, optimizer):
    """Un pas d'optimisation sur loss_fn. Renvoie (model, opt_state, loss)."""
    loss, grads = eqx.filter_value_and_grad(loss_fn)(model, batch)
    updates, opt_state = optimizer.update(grads, opt_state, eqx.filter(model, eqx.is_array))
    model = eqx.apply_updates(model, updates)
    return model, opt_state, loss


def evaluate(model, data):
    """Loss sur tout un jeu de données (sans mise à jour)."""
    return eqx.filter_jit(loss_fn)(model, data)


class RotationInvariantHNN(eqx.Module):
    """HNN pour un système plan invariant par rotation (comme Kepler).

    H_θ ne dépend que de |q|², |p|² et q·p : il est invariant par rotation
    simultanée de q et p. Par Noether, le moment cinétique L = q × p est alors
    conservé par construction, comme H_θ.
    """
    mlp: eqx.nn.MLP

    def __init__(self, key, width=128, depth=2):
        self.mlp = eqx.nn.MLP(in_size=3, out_size="scalar", width_size=width,
                              depth=depth, activation=jnp.tanh, key=key)

    def hamiltonian(self, q, p):
        invariants = jnp.array([jnp.sum(q**2), jnp.sum(p**2), jnp.dot(q, p)])
        return self.mlp(invariants)

    def vector_field(self, q, p):
        dH_dq = jax.grad(self.hamiltonian, argnums=0)(q, p)
        dH_dp = jax.grad(self.hamiltonian, argnums=1)(q, p)
        return dH_dp, -dH_dq