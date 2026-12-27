"""Quality auditor and cleaner for DPO/RLHF synthetic preference datasets."""
from .core import (
    CleanedDatasetReport,
    CleanerError,
    CleanerPolicy,
    PairIssue,
    PreferencePair,
    clean_preference_dataset,
)

__version__ = "0.1.0"
__all__ = [
    "CleanedDatasetReport",
    "CleanerError",
    "CleanerPolicy",
    "PairIssue",
    "PreferencePair",
    "clean_preference_dataset",
]
