"""LabelFlip with Dillon's dense and routed (four-expert, top-1) digit classifiers.

Importing the package registers the two models, RoutedTrainingEngine and
RoutingStatsCallback with dEngine.
"""
from . import models, engine, routing  # noqa: F401  (registration side effects)
