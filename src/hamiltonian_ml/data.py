"""Génération de données d'entraînement à partir d'un hamiltonien connu.

Phase 1 : on suppose qu'on observe des états Y = (q, p) ET leurs dérivées Y'.
(En phase 2, on n'aura que des trajectoires, sans dérivées.)
"""

import jax
import jax.numpy as jnp

from .integrators import integrate, stormer_verlet_step
from .vector_fields import field_from_hamiltonian
from .systems import kepler

def sample_trajectories(H, key, n_traj, n_steps, h, q_range, p_range, dim=1):
    """Intègre n_traj trajectoires depuis des états initiaux tirés uniformément.

    Renvoie qs, ps de forme (n_traj, n_steps + 1, dim).
    """
    kq, kp = jax.random.split(key)
    q0 = jax.random.uniform(kq, (n_traj, dim), minval=q_range[0], maxval=q_range[1])
    p0 = jax.random.uniform(kp, (n_traj, dim), minval=p_range[0], maxval=p_range[1])
    sim = jax.vmap(lambda q, p: integrate(stormer_verlet_step, H, q, p, h, n_steps))
    return sim(q0, p0)


def make_derivative_dataset(H, key, n_traj=50, n_steps=60, h=0.05,
                            q_range=(-2.5, 2.5), p_range=(-1.5, 1.5), dim=1, noise=0.0):
    """Jeu de données {(q, p) -> (q', p')} pour l'apprentissage supervisé du champ.

    Les états viennent de vraies trajectoires (donc des zones réalistes de l'espace
    des phases). Les cibles sont les dérivées exactes, plus un bruit gaussien optionnel.

    Renvoie un dict de tableaux aplatis : q, p, dq, dp, chacun de forme (N, dim).
    """
    k_traj, k_noise = jax.random.split(key)
    qs, ps = sample_trajectories(H, k_traj, n_traj, n_steps, h, q_range, p_range, dim)
    q = qs.reshape(-1, dim)
    p = ps.reshape(-1, dim)
    field = field_from_hamiltonian(H)
    dq, dp = jax.vmap(field)(q, p)
    if noise > 0:
        k1, k2 = jax.random.split(k_noise)
        dq = dq + noise * jax.random.normal(k1, dq.shape)
        dp = dp + noise * jax.random.normal(k2, dp.shape)
    return {"q": q, "p": p, "dq": dq, "dp": dp}


def split_dataset(data, key, test_fraction=0.2):
    """Mélange puis sépare en (train, test)."""
    n = data["q"].shape[0]
    perm = jax.random.permutation(key, n)
    n_test = int(n * test_fraction)
    test_idx, train_idx = perm[:n_test], perm[n_test:]
    take = lambda idx: {k: v[idx] for k, v in data.items()}
    return take(train_idx), take(test_idx)


def minibatches(data, key, batch_size):
    """Itère sur des mini-lots mélangés (une époque)."""
    n = data["q"].shape[0]
    perm = jax.random.permutation(key, n)
    for start in range(0, n - batch_size + 1, batch_size):
        idx = perm[start:start + batch_size]
        yield {k: v[idx] for k, v in data.items()}

def sample_kepler_initial_states(key, n, a_range=(0.8, 1.2), e_range=(0.0, 0.5)):
    """États initiaux au périhélie d'orbites elliptiques (μ = 1), orientation aléatoire."""
    ka, ke, kphi = jax.random.split(key, 3)
    a = jax.random.uniform(ka, (n,), minval=a_range[0], maxval=a_range[1])
    e = jax.random.uniform(ke, (n,), minval=e_range[0], maxval=e_range[1])
    phi = jax.random.uniform(kphi, (n,), minval=0.0, maxval=2 * jnp.pi)
    r_p = a * (1 - e)                       # distance au périhélie
    v_p = jnp.sqrt((1 + e) / r_p)           # vitesse au périhélie (équation de vis-viva)
    c, s = jnp.cos(phi), jnp.sin(phi)
    q0 = jnp.stack([r_p * c, r_p * s], axis=-1)      # position sur l'axe d'angle φ
    p0 = jnp.stack([-v_p * s, v_p * c], axis=-1)     # vitesse perpendiculaire (sens direct)
    return q0, p0


def make_kepler_dataset(key, n_orbits=40, n_steps=800, h=0.01, every=4, noise=0.0):
    """Jeu de données {(q, p) -> (q', p')} sur des orbites de Kepler.

    h = 0.01 car le périhélie est rapide ; on ne garde qu'un état sur `every`
    pour éviter des exemples quasi identiques.
    """
    k_init, k_noise = jax.random.split(key)
    q0, p0 = sample_kepler_initial_states(k_init, n_orbits)
    sim = jax.vmap(lambda q, p: integrate(stormer_verlet_step, kepler, q, p, h, n_steps))
    qs, ps = sim(q0, p0)
    q = qs[:, ::every].reshape(-1, 2)
    p = ps[:, ::every].reshape(-1, 2)
    dq, dp = jax.vmap(field_from_hamiltonian(kepler))(q, p)
    if noise > 0:
        k1, k2 = jax.random.split(k_noise)
        dq = dq + noise * jax.random.normal(k1, dq.shape)
        dp = dp + noise * jax.random.normal(k2, dp.shape)
    return {"q": q, "p": p, "dq": dq, "dp": dp}
    
