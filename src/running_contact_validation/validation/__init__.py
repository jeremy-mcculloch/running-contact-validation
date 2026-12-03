"""Validation-only data pathway (spec Section 1).

Measured ground reaction forces, ground moments, centre of pressure and
force-derived events live here and are used only to evaluate predictions.
Prediction-side packages (``biomechanics``, ``contact``, ``dynamics``, ``fe``,
``solvers``) must not import this package; a unit test enforces this.
"""
