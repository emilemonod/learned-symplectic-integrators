"""Intégrateurs qui travaillent sur un CHAMP DE VECTEURS plutôt que sur H.

Convention : un champ est une fonction field(q, p) -> (dq/dt, dp/dt).

Pourquoi ce module ? Un modèle appris ne fournit pas toujours un hamiltonien :
le réseau « naïf » prédit directement (q', p'). Et même quand on a un H_θ appris,
il n'est en général PAS séparable, donc Störmer-Verlet explicite ne s'applique plus.

Les fonctions ont la même signature que les `step` de integrators.py, avec un champ
à la place de H : elles se branchent donc directement dans `integrate`.
"""

import jax
import jax.numpy as jnp


def field_from_hamiltonian(H):
    """Champ hamiltonien exact (∂H/∂p, -∂H/∂q) d'un H connu."""
    dH_dq = jax.grad(H, argnums=0)
    dH_dp = jax.grad(H, argnums=1)
    return lambda q, p: (dH_dp(q, p), -dH_dq(q, p))


def rk4_field_step(field, q, p, h):
    """RK4 sur un champ quelconque. Précis (ordre 4) mais non symplectique."""
    k1q, k1p = field(q, p)
    k2q, k2p = field(q + 0.5 * h * k1q, p + 0.5 * h * k1p)
    k3q, k3p = field(q + 0.5 * h * k2q, p + 0.5 * h * k2p)
    k4q, k4p = field(q + h * k3q, p + h * k3p)
    q_next = q + h / 6.0 * (k1q + 2 * k2q + 2 * k3q + k4q)
    p_next = p + h / 6.0 * (k1p + 2 * k2p + 2 * k3p + k4p)
    return q_next, p_next


# ---------------------------------------------------------------------------
# Point milieu implicite, symplectique pour tout hamiltonien
# ---------------------------------------------------------------------------
def implicit_midpoint_step(field, q, p, h, n_iter=20):
    """Point milieu implicite :

        Y_{n+1} = Y_n + h · f( (Y_n + Y_{n+1}) / 2 )

    où f est le champ. C'est un schéma d'ordre 2, symétrique, et symplectique
    pour n'importe quel H, séparable ou non. Le prix : l'équation est implicite.

    Résolution par itération de point fixe (n_iter itérations, départ Y_{n+1} = Y_n),
    qui converge si h · Lip(f) < 2 environ. Pour de grands pas ou un champ raide,
    préférer une méthode de Newton (voir flow_maps.GeneratingFunctionMap).
    """
    def fixed_point_iteration(_, y_next):
        q_next, p_next = y_next
        # champ évalué au point milieu entre l'état actuel et l'estimation de l'état suivant
        dq, dp = field(0.5 * (q + q_next), 0.5 * (p + p_next))
        # nouvelle estimation : Y_{n+1} = Y_n + h f(milieu)
        return q + h * dq, p + h * dp

    return jax.lax.fori_loop(0, n_iter, fixed_point_iteration, (q, p))

    
