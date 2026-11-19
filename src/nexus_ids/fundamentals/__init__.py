"""From-scratch (NumPy) neural-network fundamentals (PBL items 3-6).

Nothing in this sub-package uses autograd: every gradient is derived by hand so that it can be
checked numerically (see :mod:`nexus_ids.fundamentals.gradcheck`) and explained in the viva.
"""

from nexus_ids.fundamentals.activations import ACTIVATIONS, Activation
from nexus_ids.fundamentals.mlp_numpy import NumpyMLP
from nexus_ids.fundamentals.neurons import McCullochPittsNeuron, SigmoidNeuron
from nexus_ids.fundamentals.optimizers import OPTIMIZERS

__all__ = ["ACTIVATIONS", "Activation", "NumpyMLP", "McCullochPittsNeuron", "SigmoidNeuron", "OPTIMIZERS"]
