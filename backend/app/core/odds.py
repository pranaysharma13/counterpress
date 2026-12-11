"""Odds conversions, implied probabilities and bookmaker margin (vig).

Everything in this module works with *decimal odds* internally.
Decimal odds = total amount returned per 1 unit staked (stake included),
so decimal 2.50 on a $10 bet returns $25 ($15 profit + $10 stake).

The odds format is always given explicitly. We never guess it, because
"150" could mean American +150 (decimal 2.50) or decimal 150.0.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Literal

OddsFormat = Literal["decimal", "american", "fractional"]


class OddsError(ValueError):
    """Raised when odds are malformed or impossible (e.g. decimal <= 1)."""


# ---------------------------------------------------------------------------
# Conversions to decimal
# ---------------------------------------------------------------------------

def american_to_decimal(american: float) -> float:
    """+150 -> 2.5, -110 -> 1.909..., +100 / -100 -> 2.0.

    American odds strictly between -100 and +100 don't exist.
    """
    if -100 < american < 100:
        raise OddsError("American odds must be <= -100 or >= +100.")
    if american > 0:
        return 1 + american / 100
    return 1 + 100 / abs(american)


def fractional_to_decimal(numerator: int, denominator: int) -> float:
    """9/1 -> 10.0, 10/11 -> 1.909..., 1/2 -> 1.5."""
    if numerator <= 0 or denominator <= 0:
        raise OddsError("Fractional odds need a positive numerator and denominator.")
    return 1 + numerator / denominator


def parse_odds(value: str, fmt: OddsFormat) -> float:
    """Turn user input like "+900", "-110", "1.91" or "9/1" into decimal odds."""
    text = value.strip()
    if not text:
        raise OddsError("Odds are empty.")

    try:
        if fmt == "decimal":
            decimal = float(text)
        elif fmt == "american":
            decimal = american_to_decimal(float(text))
        elif fmt == "fractional":
            parts = text.split("/")
            if len(parts) != 2:
                raise OddsError('Fractional odds look like "9/1" or "10/11".')
            decimal = fractional_to_decimal(int(parts[0]), int(parts[1]))
        else:
            raise OddsError(f"Unknown odds format: {fmt!r}")
    except OddsError:
        raise
    except ValueError as exc:  # float() or int() couldn't read the text
        raise OddsError(f"Could not read {value!r} as {fmt} odds.") from exc

    validate_decimal(decimal)
    return decimal


def validate_decimal(decimal: float) -> None:
    # Decimal odds of 1.0 would mean you only get your stake back.
    # Bookmakers never offer that, and the hedge math divides by (odds - 1).
    if not decimal > 1:  # also catches NaN
        raise OddsError("Decimal odds must be greater than 1.0.")
    if decimal > 100_000:
        raise OddsError("Odds are unrealistically large.")


# ---------------------------------------------------------------------------
# Conversions from decimal (for display)
# ---------------------------------------------------------------------------

def decimal_to_american(decimal: float) -> float:
    """2.5 -> +150, 1.909 -> about -110. Returns a signed number."""
    validate_decimal(decimal)
    if decimal >= 2:
        return (decimal - 1) * 100
    return -100 / (decimal - 1)


def decimal_to_fractional(decimal: float, max_denominator: int = 100) -> str:
    """1.909 -> "10/11". Approximate: picks the closest simple fraction."""
    validate_decimal(decimal)
    frac = Fraction(decimal - 1).limit_denominator(max_denominator)
    return f"{frac.numerator}/{frac.denominator}"


def format_american(american: float) -> str:
    rounded = round(american)
    return f"+{rounded}" if rounded > 0 else str(rounded)


# ---------------------------------------------------------------------------
# Probabilities and margin
# ---------------------------------------------------------------------------

def implied_probability(decimal: float) -> float:
    """The probability the price implies, *including* the bookmaker's margin."""
    validate_decimal(decimal)
    return 1 / decimal


def overround(decimals: list[float]) -> float:
    """How far a market's implied probabilities add up above 100%.

    Example: -110 / -110 -> 0.5238 + 0.5238 - 1 = 0.0476 (4.76%).
    Only meaningful when the list covers *every* outcome of the market
    (e.g. home / draw / away for a 1X2 market).
    """
    if len(decimals) < 2:
        raise OddsError("A market needs at least two outcomes.")
    return sum(implied_probability(d) for d in decimals) - 1


def fair_probabilities(decimals: list[float]) -> list[float]:
    """Remove the margin using the multiplicative (proportional) method.

    Each implied probability is divided by the total, so they sum to 1.
    This is the simplest de-vig method. It spreads the margin evenly,
    while real bookmakers tend to put more margin on longshots. Better
    methods (power, Shin) can come later.
    """
    if len(decimals) < 2:
        raise OddsError("A market needs at least two outcomes.")
    raw = [implied_probability(d) for d in decimals]
    total = sum(raw)
    return [p / total for p in raw]
