# ID-DBO: Identifiability-aware Differentiable Bio-Optical inversion

"""
ID-DBO: Identifiability-aware Differentiable Bio-Optical CDOM retrieval
for inland waters.

Core contributions:
  C1: PyTorch differentiable Gordon bio-optical forward model
  C2: Identifiability-aware training regularization (Jacobian condition number); optional per E2 ablation
  C3: OWT-conditioned hierarchical SIOP parameters
  C4: Three-tier falsifiable validation protocol (Protocol-R/T/S)
"""

__version__ = "0.1.0"
