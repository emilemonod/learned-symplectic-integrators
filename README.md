# Apprentissage de dynamiques hamiltoniennes et intégrateurs symplectiques appris

[![tests](https://github.com/emilemonod/learned-symplectic-integrators/actions/workflows/tests.yml/badge.svg)](https://github.com/emilemonod/learned-symplectic-integrators/actions/workflows/tests.yml)

*Learning Hamiltonian dynamics and large-step symplectic integrators with structure-preserving neural networks, in JAX. Notebooks and documentation are in French.*

Ce projet étudie comment apprendre la dynamique de systèmes hamiltoniens $\dot y = J\nabla H(y)$ avec des réseaux de neurones **qui respectent la structure géométrique du problème** : conservation de l'énergie, symplecticité, symétries. Il compare systématiquement des modèles structurés à des réseaux non contraints de même taille, et juge les modèles sur leur comportement à long terme plutôt que sur leur seule erreur d'entraînement.

## Résultats principaux

**1. Hamiltonian Neural Networks.** À erreur d'entraînement faible dans les deux cas, un réseau qui prédit directement le champ de vecteurs dérive en énergie, alors qu'un HNN, qui apprend un hamiltonien $H_\theta$ et en déduit le champ $J\nabla H_\theta$, la conserve sur 250 périodes du pendule.

![Pendule : énergie vraie le long des trajectoires apprises](docs/figures/hnn_pendule_temps_long.png)

**2. Symétries.** Sur le problème de Kepler, un HNN standard conserve l'énergie mais pas le moment cinétique, et son orbite se déforme. Construire $H_\theta$ à partir des seuls invariants de rotation ($|q|^2$, $|p|^2$, $q\cdot p$) garantit la conservation du moment cinétique par le théorème de Noether, à la précision machine.

![Kepler : orbites des trois modèles, énergie et moment cinétique](docs/figures/kepler_orbites.png)

**3. Données réalistes et chaos.** À partir de trajectoires bruitées et sans vitesses, la structure hamiltonienne agit comme une régularisation : le réseau naïf diverge, le HNN reste stable. Sur le système chaotique de Hénon-Heiles, le HNN reproduit la structure de l'espace des phases (sections de Poincaré), dans la limite imposée par l'horizon de Lyapunov.

![Hénon-Heiles : sections de Poincaré, vrai système et HNN](docs/figures/henon_heiles_poincare.png)

**4. Intégrateur symplectique appris à grand pas.** Une application $(q, p) \mapsto (Q, P)$ engendrée par une fonction génératrice apprise $S(q, P) = q\cdot P + h\,(H + h\,g_\theta)$ est symplectique par construction. Au pas $h = 1$, elle garde une énergie bornée sur 1000 pas et égale, à court terme, la précision de Störmer-Verlet avec environ 8 pas plus petits ; une application non structurée dérive.

![Intégrateur appris : énergie et erreur de trajectoire](docs/figures/integrateur_appris_energie.png)

La correction apprise $g_\theta$ retrouve le premier terme de l'analyse d'erreur rétrograde, $\tfrac12 H_q H_p$ (corrélation 0,91).

![Correction apprise et prédiction théorique](docs/figures/correction_vs_theorie.png)

## Contenu

| Notebook | Sujet |
|---|---|
| [`00_prise_en_main_jax`](notebooks/00_prise_en_main_jax.ipynb) | JAX (`grad`, `jit`, `vmap`, `scan`) et intégrateurs symplectiques |
| [`01_hnn`](notebooks/01_hnn.ipynb) | Hamiltonian Neural Networks sur le pendule |
| [`01b_kepler`](notebooks/01b_kepler.ipynb) | Problème de Kepler, invariance par rotation et théorème de Noether |
| [`02_trajectoires_bruit_chaos`](notebooks/02_trajectoires_bruit_chaos.ipynb) | Apprentissage sans vitesses, bruit, perte sur trajectoire, Hénon-Heiles |
| [`03_integrateur_appris`](notebooks/03_integrateur_appris.ipynb) | Intégrateur symplectique appris par fonction génératrice |

Une annexe théorique ([PDF](docs/annexe_fonctions_generatrices.pdf), [source LaTeX](docs/annexe_fonctions_generatrices.tex)) rassemble le cadre mathématique : formes différentielles, applications symplectiques, fonctions génératrices, équation de Hamilton-Jacobi, analyse d'erreur rétrograde et hamiltonien modifié.

## Organisation du code

```
src/hamiltonian_ml/
    systems.py        hamiltoniens de référence (oscillateur, pendule, Kepler, Hénon-Heiles)
    integrators.py    Euler explicite, RK4, Euler symplectique, Störmer-Verlet, boucle en temps
    vector_fields.py  intégrateurs sur champs de vecteurs, point milieu implicite
    models.py         réseau naïf, HNN, HNN invariant par rotation, entraînement
    data.py           jeux de données (pendule, Kepler)
    trajectories.py   observations bruitées, fenêtres, états initiaux de Hénon-Heiles
    training.py       différences finies, intégration différentiable, perte sur trajectoire
    chaos.py          sections de Poincaré, écart entre trajectoires
    flow_maps.py      application à grand pas engendrée par une fonction génératrice
tests/                propriétés vérifiées : ordre de convergence, conservation, réversibilité,
                      symplecticité (MᵀJM = J), lois de conservation par construction
```

Les tests vérifient des propriétés mathématiques plutôt que des valeurs numériques, par exemple que le champ d'un HNN à poids aléatoires conserve $H_\theta$ et a une divergence nulle, ou que l'application génératrice vérifie $M^\top J M = J$.

## Installation

Python 3.11 ou plus récent.

```bash
git clone https://github.com/emilemonod/learned-symplectic-integrators.git
cd REPO
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -e ".[dev,ml]"
pytest
```

Les calculs tournent sur CPU ; chaque notebook s'exécute en quelques minutes au plus. Les calculs sont faits en double précision.

## Références

- S. Greydanus, M. Dzamba, J. Yosinski, *Hamiltonian Neural Networks*, NeurIPS 2019.
- E. Hairer, C. Lubich, G. Wanner, *Geometric Numerical Integration*, Springer, 2006.
- P. Jin et al., *SympNets: intrinsic structure-preserving symplectic networks for identifying Hamiltonian systems*, Neural Networks, 2020.
- *Learning the action for long-time-step simulations of molecular dynamics*, [arXiv:2508.01068](https://arxiv.org/abs/2508.01068), 2025.

## Licence

MIT, voir [LICENSE](LICENSE).
