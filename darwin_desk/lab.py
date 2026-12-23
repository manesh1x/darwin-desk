"""Where rules are bred, tested and thrown out."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace

import numpy as np

from .reading import Tape, forward_returns
from .rules import HOLDS, Rule, cross, mutate, random_rule

COST = 0.001  # a tenth of a percent to get in and out


class Lab:
    """Headlines and outcomes from one stretch of time, indexed for fast testing.

    An outcome that would only be known after `end` is left out, so nothing leaks backward.
    """

    def __init__(self, tape: Tape, ahead: dict[int, np.ndarray], begin: int, end: int, vocabulary: list[str] | None = None):
        rows = np.flatnonzero((tape.day >= begin) & (tape.day < end))
        rows = rows[np.lexsort((tape.day[rows], tape.company[rows]))]  # by company, then by day
        self.day, self.company, self.fresh = tape.day[rows], tape.company[rows], tape.fresh[rows]
        if vocabulary is None:
            seen = Counter(s for r in rows for s in tape.stems[r])
            vocabulary = sorted(s for s, n in seen.items() if n >= 15)
        self.vocabulary = vocabulary
        place = {s: i for i, s in enumerate(vocabulary)}
        self.has = np.zeros((len(vocabulary) + 1, len(rows)), dtype=bool)
        for k, r in enumerate(rows):
            for s in tape.stems[r]:
                if s in place:
                    self.has[place[s], k] = True
        self.place = place
        self.outcome = {}
        for hold in HOLDS:
            out = ahead[hold][self.day, self.company].copy()
            out[self.day + hold >= end] = np.nan
            self.outcome[hold] = out

    def _any(self, group) -> np.ndarray:
        return self.has[[self.place.get(s, -1) for s in group]].any(axis=0)

    def trades(self, rule: Rule) -> np.ndarray:
        """Rows where the rule would have traded.

        A second headline about the same company inside the holding period is not a new trade.
        Counting it would treat one price move as several independent wins.
        """
        fires = self.fresh.copy() if rule.fresh_only else np.ones(len(self.day), dtype=bool)
        for g in rule.groups:
            fires &= self._any(g)
        if rule.banned:
            fires &= ~self._any(rule.banned)
        rows = np.flatnonzero(fires & ~np.isnan(self.outcome[rule.hold]))
        if len(rows) < 2:
            return rows
        apart = np.diff(self.day[rows]) > rule.hold
        moved_on = np.diff(self.company[rows]) != 0
        return rows[np.r_[True, apart | moved_on]]

    def profits(self, rule: Rule) -> np.ndarray:
        return rule.side * self.outcome[rule.hold][self.trades(rule)] - COST


def score(profits: np.ndarray, size: int) -> float:
    """How surprising the average profit is, minus a charge for complicated rules."""
    if len(profits) < 20:
        return -10.0
    return float(profits.mean() / (profits.std(ddof=1) + 1e-9) * np.sqrt(len(profits))) - 0.15 * size


def evolve(lab: Lab, rng: np.random.Generator, population: int = 60, generations: int = 20, islands: int = 4, keep: int = 8) -> list[Rule]:
    """Breed rules on the training period and return the best few that differ from each other.

    One big population soon fills up with cousins of its first good rule. So separate islands
    evolve alone, half of them looking only for buys and half only for shorts.
    """
    cache: dict[Rule, float] = {}

    def fitness(rule: Rule) -> float:
        if rule not in cache:
            cache[rule] = score(lab.profits(rule), rule.size) if rule.groups else -10.0
        return cache[rule]

    def ranked(crowd) -> list[Rule]:
        return sorted(set(crowd), key=lambda r: (-fitness(r), str(r.to_dict())))

    survivors: list[Rule] = []
    for island in range(islands):
        side = 1 if island % 2 == 0 else -1

        def newcomers(count: int, side: int = side) -> list[Rule]:
            return [replace(random_rule(rng, lab.vocabulary), side=side) for _ in range(count)]

        crowd = newcomers(population * 4)
        for _ in range(generations):
            parents = ranked(crowd)[: population // 3]
            children = []
            while len(children) < population:
                a, b = (parents[int(len(parents) * rng.random() ** 2)] for _ in range(2))
                child = cross(a, b, rng) if rng.random() < 0.3 else a
                children.append(replace(mutate(child, rng, lab.vocabulary), side=side))
            crowd = parents + children + newcomers(population // 6)
        survivors += ranked(crowd)[:population]

    best: list[tuple[Rule, set]] = []
    for rule in ranked(survivors):
        if fitness(rule) <= 1 or len(best) == keep:
            break
        rows = set(lab.trades(rule).tolist())
        if all(len(rows & other) < 0.5 * len(rows | other) for _, other in best):
            best.append((rule, rows))
    return [rule for rule, _ in best]


@dataclass(frozen=True)
class Verdict:
    rule: Rule
    trades: int
    average: float
    spread: float
    chance: float  # how often luck alone does this well, corrected for the number of rules tried
    passed: bool


def gate(lab: Lab, rules: list[Rule], rng: np.random.Generator, alpha: float = 0.02, shuffles: int = 4000) -> list[Verdict]:
    """The exam. Rules face a period they have never seen, against thousands of random impostors.

    An impostor trades the same number of random headlines from the same period. Testing many
    rules gives luck many tries, so the pass mark is divided between them (Bonferroni).
    """
    verdicts = []
    for rule in rules:
        profits = lab.profits(rule)
        if len(profits) < 15:
            verdicts.append(Verdict(rule, len(profits), 0.0, 1.0, 1.0, False))
            continue
        pool = lab.outcome[rule.hold]
        pool = rule.side * pool[~np.isnan(pool)] - COST
        luck = rng.choice(pool, size=(shuffles, len(profits))).mean(axis=1)
        chance = min(1.0, (1 + (luck >= profits.mean()).sum()) / (1 + shuffles) * len(rules))
        good = chance <= alpha and profits.mean() > 0
        verdicts.append(Verdict(rule, len(profits), float(profits.mean()), float(profits.std(ddof=1)), chance, bool(good)))
    return verdicts


def make_lab(tape: Tape, returns: np.ndarray, begin: int, end: int, vocabulary=None) -> Lab:
    return Lab(tape, forward_returns(returns, HOLDS), begin, end, vocabulary)
