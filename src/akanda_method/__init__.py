"""The Akanda method: physics-inspired link prediction.

Reference implementation of

    A. Wahid-Ul-Ashraf, M. Budka, K. Musial,
    "How to predict social relationships -- Physics-inspired approach to
    link prediction", Physica A 523 (2019) 1110-1129.
    DOI: 10.1016/j.physa.2019.04.246

The link-prediction score maps Newton's law of gravitation (Eq. 1-2 of the
paper) onto a graph: vertex centrality plays the role of mass and the inverse
of a node-pair similarity plays the role of distance,

    Score(vi, vj) = G * P(vi) * P(vj) / D(vi, vj)**2.

See ``docs/METHOD.md`` in the repository for the transcribed equations.
"""

from .centrality import centrality_scores
from .similarity import similarity_scores
from .model import akanda_score, rank_links
from .evaluation import (
    EvaluationResult,
    evaluate,
    holdout_split,
    temporal_split,
)
from .matrix import evaluate_matrix

__version__ = "0.2.0"

__all__ = [
    "akanda_score",
    "rank_links",
    "centrality_scores",
    "similarity_scores",
    "temporal_split",
    "holdout_split",
    "evaluate",
    "evaluate_matrix",
    "EvaluationResult",
    "__version__",
]
