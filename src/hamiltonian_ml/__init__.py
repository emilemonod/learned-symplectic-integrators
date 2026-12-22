"""Apprentissage de hamiltoniens et d'intégrateurs symplectiques avec JAX."""

import jax

# Les études de conservation d'énergie demandent la double précision :
# en float32 (le défaut de JAX), l'erreur d'arrondi (~1e-7) masque vite
# les effets qu'on veut mesurer.
jax.config.update("jax_enable_x64", True)
