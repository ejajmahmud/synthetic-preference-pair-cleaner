"""Core DPO/RLHF dataset checks: length-ratio bias, template refusals, margins, and leakage."""
import hashlib
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


REFUSAL_PATTERNS: Tuple[str, ...] = (
    "as an ai language model",
    "as a large language model",
    "i cannot assist with",
    "i'm sorry, but i cannot",
    "i am sorry, but i cannot",
    "i cannot fulfill this request",
    "against my safety guidelines",
)

WORD_RE = re.compile(r"[a-z0-9_]+")
WS_RE = re.compile(r"\s+")


class CleanerError(ValueError):
    """Raised when preference pairs or cleaner policy thresholds are invalid."""


@dataclass(frozen=True)
class PreferencePair:
    """Single DPO/RLHF preference tuple with optional scalar rewards and split tag."""

    pair_id: str
    prompt: str
    chosen: str
    rejected: str
    chosen_reward: Optional[float] = None
    rejected_reward: Optional[float] = None
    split: str = "train"


@dataclass(frozen=True)
class CleanerPolicy:
    """Thresholds controlling quarantine rules and duplicate/leakage detection."""

    max_length_ratio: float = 3.0
    min_chars: int = 8
    min_reward_margin: float = 0.05
    near_dup_jaccard: float = 0.82
    drop_template_refusals: bool = True
    eval_split_name: str = "eval"

    def __post_init__(self) -> None:
        if self.max_length_ratio <= 1.0:
            raise CleanerError("max_length_ratio must be > 1.0.")
        if self.min_chars < 1:
            raise CleanerError("min_chars must be >= 1.")
        if not (0.0 < self.near_dup_jaccard <= 1.0):
            raise CleanerError("near_dup_jaccard must be in (0.0, 1.0].")


@dataclass(frozen=True)
class PairIssue:
    pair_id: str
    codes: Tuple[str, ...]
    length_ratio: float
    reward_margin: Optional[float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pair_id": self.pair_id,
            "codes": list(self.codes),
            "length_ratio": round(self.length_ratio, 3),
            "reward_margin": round(self.reward_margin, 4) if self.reward_margin is not None else None,
        }


@dataclass(frozen=True)
class CleanedDatasetReport:
    total_pairs: int
    clean_count: int
    quarantined_count: int
    mean_chosen_to_rejected_ratio: float
    chosen_longer_fraction: float
    chosen_refusal_count: int
    rejected_refusal_count: int
    issue_counts: Dict[str, int]
    clean_pairs: Tuple[PreferencePair, ...]
    quarantined: Tuple[PairIssue, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_pairs": self.total_pairs,
            "clean_count": self.clean_count,
            "quarantined_count": self.quarantined_count,
            "mean_chosen_to_rejected_ratio": round(self.mean_chosen_to_rejected_ratio, 4),
            "chosen_longer_fraction": round(self.chosen_longer_fraction, 4),
            "chosen_refusal_count": self.chosen_refusal_count,
            "rejected_refusal_count": self.rejected_refusal_count,
            "issue_counts": self.issue_counts,
            "clean_pair_ids": [p.pair_id for p in self.clean_pairs],
            "quarantined": [q.to_dict() for q in self.quarantined],
        }


def _norm_text(s: str) -> str:
    return WS_RE.sub(" ", s.strip().lower())


def _shingles(s: str, k: int = 3) -> Set[Tuple[str, ...]]:
    words = WORD_RE.findall(s.lower())
    if len(words) < k:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + k]) for i in range(len(words) - k + 1)}


def _jaccard(a: Set[Tuple[str, ...]], b: Set[Tuple[str, ...]]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _has_template_refusal(text: str) -> bool:
    low = _norm_text(text)
    return any(pat in low for pat in REFUSAL_PATTERNS)


def clean_preference_dataset(
    pairs: Iterable[PreferencePair],
    policy: Optional[CleanerPolicy] = None,
) -> CleanedDatasetReport:
    """Audit and filter DPO/RLHF preference pairs for bias, leakage, refusals, and margins."""
    pol = policy or CleanerPolicy()
    items = list(pairs)
    if not items:
        raise CleanerError("Preference pair dataset cannot be empty.")

    seen_exact: Set[str] = set()
    eval_prompt_shingles: List[Set[Tuple[str, ...]]] = []
    train_prompt_shingles: List[Set[Tuple[str, ...]]] = []
    seen_pair_shingles: List[Set[Tuple[str, ...]]] = []

    # Pre-collect eval prompt shingles to catch train->eval leakage regardless of order
    for p in items:
        if p.split == pol.eval_split_name and p.prompt.strip():
            eval_prompt_shingles.append(_shingles(p.prompt))

    clean_pairs: List[PreferencePair] = []
    quarantined: List[PairIssue] = []
    issue_counter: Counter = Counter()
    ratios: List[float] = []
    chosen_longer = 0
    chosen_refusals = 0
    rejected_refusals = 0

    for p in items:
        if not p.pair_id:
            raise CleanerError("Each PreferencePair must have a non-empty pair_id.")

        codes: List[str] = []
        p_norm = _norm_text(p.prompt)
        c_norm = _norm_text(p.chosen)
        r_norm = _norm_text(p.rejected)

        if not p_norm or len(c_norm) < pol.min_chars or len(r_norm) < pol.min_chars:
            codes.append("empty_or_too_short")
        if c_norm and c_norm == r_norm:
            codes.append("identical_chosen_rejected")

        c_len = max(1, len(c_norm))
        r_len = max(1, len(r_norm))
        ratio = c_len / r_len
        ratios.append(ratio)
        if c_len > r_len:
            chosen_longer += 1
        if ratio > pol.max_length_ratio or ratio < (1.0 / pol.max_length_ratio):
            codes.append("length_ratio_bias")

        margin: Optional[float] = None
        if p.chosen_reward is not None and p.rejected_reward is not None:
            margin = float(p.chosen_reward) - float(p.rejected_reward)
            if margin < 0.0:
                codes.append("inverted_reward_margin")
            elif margin < pol.min_reward_margin:
                codes.append("low_reward_margin")

        c_refusal = _has_template_refusal(p.chosen)
        r_refusal = _has_template_refusal(p.rejected)
        if c_refusal:
            chosen_refusals += 1
        if r_refusal:
            rejected_refusals += 1
        if pol.drop_template_refusals and (c_refusal != r_refusal):
            codes.append("template_refusal_skew")

        exact_sig = hashlib.sha256(f"{p_norm}\x00{c_norm}\x00{r_norm}".encode("utf-8")).hexdigest()
        if exact_sig in seen_exact:
            codes.append("exact_duplicate")
        else:
            seen_exact.add(exact_sig)

        p_sh = _shingles(p.prompt)
        if p.split != pol.eval_split_name and p_sh:
            if any(_jaccard(p_sh, e_sh) >= pol.near_dup_jaccard for e_sh in eval_prompt_shingles):
                codes.append("train_eval_prompt_leakage")
            train_prompt_shingles.append(p_sh)
        elif p.split == pol.eval_split_name and p_sh:
            if any(_jaccard(p_sh, t_sh) >= pol.near_dup_jaccard for t_sh in train_prompt_shingles):
                codes.append("train_eval_prompt_leakage")

        full_sh = _shingles(f"{p_norm} {c_norm} {r_norm}")
        if "exact_duplicate" not in codes and full_sh:
            if any(_jaccard(full_sh, prev_sh) >= pol.near_dup_jaccard for prev_sh in seen_pair_shingles):
                codes.append("near_duplicate")
            else:
                seen_pair_shingles.append(full_sh)

        if codes:
            for code in codes:
                issue_counter[code] += 1
            quarantined.append(
                PairIssue(
                    pair_id=p.pair_id,
                    codes=tuple(codes),
                    length_ratio=ratio,
                    reward_margin=margin,
                )
            )
        else:
            clean_pairs.append(p)

    n = len(items)
    return CleanedDatasetReport(
        total_pairs=n,
        clean_count=len(clean_pairs),
        quarantined_count=len(quarantined),
        mean_chosen_to_rejected_ratio=sum(ratios) / n,
        chosen_longer_fraction=chosen_longer / n,
        chosen_refusal_count=chosen_refusals,
        rejected_refusal_count=rejected_refusals,
        issue_counts=dict(issue_counter),
        clean_pairs=tuple(clean_pairs),
        quarantined=tuple(quarantined),
    )
