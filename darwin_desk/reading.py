"""Turn headlines into data: which words they use, and whether they are actually new."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from .world import World

SKIP = set("a an the to of on in at for and or as by with from its it is be this that over after what about".split())


def stem(word: str) -> str:
    """Rough word root, so raises, raised and raising count as one word."""
    for ending in ("ing", "ed", "es", "s", "e"):
        if word.endswith(ending) and len(word) - len(ending) >= 3:
            return word[: -len(ending)]
    return word


def words(text: str, company: str = "") -> list[str]:
    """Lowercase words with the company's own name removed. A rule should not learn names."""
    text = re.sub(re.escape(company), " ", text, flags=re.I) if company else text
    return [w for w in re.findall(r"[a-z]+", text.lower()) if w not in SKIP and len(w) > 1]


@dataclass
class Tape:
    """Every headline as a row."""

    day: np.ndarray
    company: np.ndarray
    fresh: np.ndarray  # False if it repeats something from the past week
    stems: list[frozenset[str]]
    spelling: dict[str, str]  # the most common real word for each root, for showing people


def read(world: World, window: int = 5, same: float = 0.75) -> Tape:
    """Read every headline in order.

    A headline is a repeat if most of the shorter one's words appear in the other. Comparing with
    the shorter one catches copies that only add something like "sources say".
    """
    stems, fresh, spelled = [], [], defaultdict(Counter)
    recent: dict[int, list[tuple[int, frozenset[str]]]] = defaultdict(list)
    for day, company, text in world.headlines:
        raw = words(text, world.companies[company])
        for w in raw:
            spelled[stem(w)][w] += 1
        roots = frozenset(stem(w) for w in raw)
        recent[company] = [(d, s) for d, s in recent[company] if day - d <= window]
        repeat = any(len(roots & s) >= same * max(1, min(len(roots), len(s))) for _, s in recent[company])
        recent[company].append((day, roots))
        stems.append(roots)
        fresh.append(not repeat)
    return Tape(
        np.array([h[0] for h in world.headlines]),
        np.array([h[1] for h in world.headlines]),
        np.array(fresh),
        stems,
        {s: c.most_common(1)[0][0] for s, c in spelled.items()},
    )


def forward_returns(returns: np.ndarray, holds: tuple[int, ...]) -> dict[int, np.ndarray]:
    """For each day and company, the total move over the next `hold` days. NaN if it runs off the end."""
    total = np.vstack([np.zeros(returns.shape[1]), returns.cumsum(axis=0)])
    out = {}
    for hold in holds:
        ahead = np.full_like(returns, np.nan)
        last = len(returns) - hold
        ahead[:last] = total[1 + hold :][:last] - total[1 : last + 1]
        out[hold] = ahead
    return out
