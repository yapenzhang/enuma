"""The fitting layer: parameter registry, MAP optimiser, and the high-level fit entry
points.

``sites`` is the registry of fittable quantities and their Normal priors;
``optimizer`` finds the MAP by Levenberg-Marquardt; ``fit`` sets up a fit
(:class:`FitProblem`, whose misfit to the data the optimiser minimises with the
priors) and holds every fit entry point: :func:`fit_spectrum`,
:func:`fit_timeseries` and :func:`fit_nights`. ``stellar`` is the learned stellar
template, whose star step :func:`fit_nights` alternates with the telluric fit; it solves
with the block-tridiagonal algebra of ``banded``. ``lines`` chooses the corrections of
single lines of the line list that a spectrum measures, and reports them.
"""
