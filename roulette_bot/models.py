"""Domain models and European Roulette rules."""

from dataclasses import dataclass, field
from typing import List, Optional

RED_NUMBERS = frozenset({
    1, 3, 5, 7, 9, 12, 14, 16, 18,
    19, 21, 23, 25, 27, 30, 32, 34, 36,
})

EUROPEAN_WHEEL_ORDER = (
    0, 32, 15, 19, 4, 21, 2, 25, 17, 34, 6, 27, 13, 36, 11, 30, 8, 23, 10,
    5, 24, 16, 33, 1, 20, 14, 31, 9, 22, 18, 29, 7, 28, 12, 35, 3, 26,
)


def get_color(number: int) -> str:
    """Return European roulette color ('green', 'red', or 'black')."""
    if number == 0:
        return "green"
    return "red" if number in RED_NUMBERS else "black"


def get_parity(number: int) -> str:
    """Return parity ('zero', 'even', or 'odd')."""
    if number == 0:
        return "zero"
    return "even" if number % 2 == 0 else "odd"


def get_dozen(number: int) -> int:
    """Return dozen index (0 for zero, 1..3 for 1-12, 13-24, 25-36)."""
    if number == 0:
        return 0
    if number <= 12:
        return 1
    if number <= 24:
        return 2
    return 3


@dataclass(frozen=True)
class UserBet:
    """Represents a single user bet placed during the betting phase."""

    user_id: str
    number: int
    timestamp_ms: int


@dataclass(frozen=True)
class PRNGMatch:
    """Represents a detected time-seeded PRNG match."""

    algorithm: str
    anchor_name: str
    anchor_ts_ms: int
    offset_ms: int
    predicted_number: int


@dataclass(frozen=True)
class PredictionItem:
    """Single predicted number with confidence percentage."""

    number: int
    confidence_pct: float


@dataclass
class PredictionResult:
    """Top-3 prediction output from the Online ML model."""

    top_predictions: List[PredictionItem]
    model_loss: Optional[float] = None


@dataclass
class CycleRecord:
    """Complete audit record for a single 35-second roulette cycle."""

    session_id: str
    cycle_number: int
    bet_start_ts_ms: int
    spin_start_ts_ms: int
    result_ts_ms: int
    user_bets: List[UserBet] = field(default_factory=list)
    predicted_numbers: List[PredictionItem] = field(default_factory=list)
    actual_number: int = 0
    is_hit: bool = False
    prng_match: Optional[PRNGMatch] = None
    model_loss: Optional[float] = None
