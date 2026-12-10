"""rka_surrogate: neural-operator surrogate of the RKA (RCS) solver.

The network predicts the RWG surface-current coefficients of a PEC body for a set of plane-wave excitations;
the RCS follows from the far-field integral of docs/CONVENTIONS.md (no learned parameters, differentiable).
"""
__version__ = "0.1.0"
