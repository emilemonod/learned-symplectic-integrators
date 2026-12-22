"""Apprentissage direct de l'application « un grand pas » Φ_h : (q, p) ↦ (Q, P).

Deux modèles :
  - NaiveMap : (Q, P) = (q, p) + réseau(q, p). Précis à court terme, mais non symplectique.
  - GeneratingFunctionMap : l'application est engendrée par une fonction génératrice
    de type 2,  S(q, P) = q·P + h·G_θ(q, P), ce qui la rend symplectique PAR CONSTRUCTION :

        p = ∂S/∂q = P + h ∂G/∂q(q, P)      →   P = p − h ∂G/∂q(q, P)    (implicite en P)
        Q = ∂S/∂P = q + h ∂G/∂P(q, P)      →   explicite une fois P connu

    Avec G = H, on retrouve exactement Euler symplectique. On apprend donc
    G_θ = H + h·g_θ : le réseau g_θ apprend la CORRECTION qui transforme Euler
    symplectique au pas h en (une approximation du) flot exact au pas h.
"""

import equinox as eqx
import jax
import jax.numpy as jnp

from .integrators import integrate, stormer_verlet_step


# ---------------------------------------------------------------------------
# Données : paires (état, état un grand pas plus tard)
# ---------------------------------------------------------------------------
def reference_flow(H, q, p, h, n_fine=200):
    """Flot « exact » au pas h : Störmer-Verlet avec n_fine sous-pas (très précis)."""
    qs, ps = integrate(stormer_verlet_step, H, q, p, h / n_fine, n_fine)
    return qs[-1], ps[-1]


def make_flow_dataset(H, key, n, h, q_range, p_range, dim=1, n_fine=200):
    """n états tirés uniformément, et leur image par le flot de référence au pas h.

    Renvoie {"q", "p", "Q", "P"}, chacun de forme (n, dim).
    On tire des états isolés, pas des trajectoires : l'application doit être
    correcte partout dans la zone, pas seulement le long de quelques orbites.
    """
    kq, kp = jax.random.split(key)
    q = jax.random.uniform(kq, (n, dim), minval=q_range[0], maxval=q_range[1])
    p = jax.random.uniform(kp, (n, dim), minval=p_range[0], maxval=p_range[1])
    Q, P = jax.vmap(lambda a, b: reference_flow(H, a, b, h, n_fine))(q, p)
    return {"q": q, "p": p, "Q": Q, "P": P}


# ---------------------------------------------------------------------------
# Modèle de référence : application non structurée
# ---------------------------------------------------------------------------
class NaiveMap(eqx.Module):
    """(Q, P) = (q, p) + MLP(q, p). Aucune garantie de symplecticité."""
    mlp: eqx.nn.MLP
    dim: int = eqx.field(static=True)

    def __init__(self, dim, key, width=64, depth=2):
        self.dim = dim
        self.mlp = eqx.nn.MLP(2 * dim, 2 * dim, width, depth, activation=jnp.tanh, key=key)

    def __call__(self, q, p):
        out = self.mlp(jnp.concatenate([q, p]))
        return q + out[: self.dim], p + out[self.dim:]


# ---------------------------------------------------------------------------
# Le modèle de la phase 3 : application engendrée par une fonction génératrice
# ---------------------------------------------------------------------------
class GeneratingFunctionMap(eqx.Module):
    mlp: eqx.nn.MLP
    h: float = eqx.field(static=True)
    prior: object = eqx.field(static=True)
    n_newton: int = eqx.field(static=True)

    def __init__(self, dim, h, key, prior=None, width=64, depth=2, n_newton=5):
        """prior : un hamiltonien H(q, p) connu, ou None.
           Avec prior,  G_θ(q, P) = H(q, P) + h · g_θ(q, P)   (on apprend la correction)
           Sans prior,  G_θ(q, P) = g_θ(q, P)                  (on apprend tout)
        """
        self.h = h
        self.prior = prior
        self.n_newton = n_newton
        self.mlp = eqx.nn.MLP(2 * dim, "scalar", width, depth, activation=jnp.tanh, key=key)

    def correction(self, q, P):
        """g_θ(q, P) : la partie apprise."""
        return self.mlp(jnp.concatenate([q, P]))

    def G(self, q, P):
        if self.prior is None:
            return self.correction(q, P)
        return self.prior(q, P) + self.h * self.correction(q, P)

    def __call__(self, q, p):
        """Un grand pas (q, p) ↦ (Q, P).

        L'équation implicite en P est résolue par la méthode de Newton (n_newton
        itérations, convergence quadratique), condition nécessaire pour que
        l'application soit exactement symplectique.
        """
        dG_dq = jax.grad(self.G, argnums=0)
        dG_dP = jax.grad(self.G, argnums=1)

        # Équation implicite en P :  F(P) = P − p + h ∂G/∂q(q, P) = 0
        def F(P):
            return P - p + self.h * dG_dq(q, P)

        # Une itération de Newton :  P ← P − J⁻¹ F(P),  avec J = I + h ∂²G/∂q∂P
        def newton_iteration(_, P):
            J = jax.jacfwd(F)(P)
            return P - jnp.linalg.solve(J, F(P))

        P = jax.lax.fori_loop(0, self.n_newton, newton_iteration, p)   # départ : P = p
        Q = q + self.h * dG_dP(q, P)                                     # explicite
        return Q, P


# ---------------------------------------------------------------------------
# Entraînement et utilisation
# ---------------------------------------------------------------------------
def one_step_loss(model, batch):
    """Erreur quadratique moyenne sur un pas. batch = {"q", "p", "Q", "P"} de forme (B, d)."""
    Q_pred, P_pred = jax.vmap(model)(batch["q"], batch["p"])
    err = (jnp.sum((Q_pred - batch["Q"]) ** 2, axis=-1)
           + jnp.sum((P_pred - batch["P"]) ** 2, axis=-1))
    return jnp.mean(err)


def iterate_map(model, q0, p0, n_steps):
    """Applique n_steps fois l'application apprise. Renvoie (qs, ps), état initial inclus."""
    def body(carry, _):
        q, p = model(*carry)
        return (q, p), (q, p)

    _, (qs, ps) = jax.lax.scan(body, (q0, p0), xs=None, length=n_steps)
    return jnp.concatenate([q0[None], qs]), jnp.concatenate([p0[None], ps])
