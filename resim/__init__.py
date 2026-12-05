"""resim - a small, self-contained black-oil reservoir simulator with
ensemble history matching and probabilistic (P90/P50/P10) forecasting.

Written from scratch; depends only on numpy, scipy, pandas, matplotlib and PyYAML.
"""
__version__ = "1.0.0"

from .config import load_config, with_parameters  # noqa: F401
from .model import build_model  # noqa: F401
