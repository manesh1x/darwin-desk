"""The small language the desk writes its rules in.

A rule reads: buy (or sell short) for so many days when a headline has a word from every group,
and none of the banned words. Groups let it learn synonyms, such as raises, lifts or boosts.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

HOLDS = (1, 3, 5, 10)


@dataclass(frozen=True)
class Rule:
    groups: tuple[frozenset[str], ...]
    side: int  # 1 buys, -1 sells short
    hold: int
    banned: frozenset[str] = frozenset()
    fresh_only: bool = False

    @property
    def size(self) -> int:
        return sum(len(g) for g in self.groups) + len(self.banned)

    def matches(self, stems: frozenset[str], fresh: bool = True) -> bool:
        return (fresh or not self.fresh_only) and not (stems & self.banned) and all(stems & g for g in self.groups)

    def english(self, spelling: dict[str, str]) -> str:
        def either(group):
            shown = sorted(spelling.get(s, s) for s in group)
            return " or ".join(f'"{w}"' for w in shown)

        text = f"{'Buy' if self.side > 0 else 'Short'} for {self.hold} day{'s' * (self.hold > 1)} when a"
        text += " new" * self.fresh_only + " headline says " + ", and ".join(either(g) for g in self.groups)
        return text + (f", but not {either(self.banned)}" if self.banned else "")

    def to_dict(self) -> dict:
        return {
            "groups": [sorted(g) for g in self.groups],
            "side": self.side,
            "hold": self.hold,
            "banned": sorted(self.banned),
            "fresh_only": self.fresh_only,
        }

    @classmethod
    def from_dict(cls, d: dict) -> Rule:
        return cls(tuple(frozenset(g) for g in d["groups"]), d["side"], d["hold"], frozenset(d["banned"]), d["fresh_only"])


def tidy(rule: Rule) -> Rule:
    """Drop empty and repeated groups and put the rest in a fixed order, so equal rules compare equal."""
    groups = tuple(sorted({g for g in rule.groups if g}, key=sorted))
    return replace(rule, groups=groups, banned=rule.banned - frozenset().union(*groups))


def random_rule(rng: np.random.Generator, vocabulary: list[str]) -> Rule:
    groups = tuple(frozenset([str(rng.choice(vocabulary))]) for _ in range(rng.integers(1, 3)))
    return tidy(Rule(groups, int(rng.choice([-1, 1])), int(rng.choice(HOLDS)), fresh_only=bool(rng.random() < 0.5)))


def mutate(rule: Rule, rng: np.random.Generator, vocabulary: list[str]) -> Rule:
    """Make one small random change."""
    groups = [set(g) for g in rule.groups]
    word = str(rng.choice(vocabulary))
    at = int(rng.integers(len(groups)))
    match int(rng.integers(8)):
        case 0 | 1:  # learn a synonym
            groups[at].add(word)
        case 2:  # get pickier
            if len(groups) < 3:
                groups.append({word})
        case 3:  # forget a word
            groups[at].discard(str(rng.choice(sorted(groups[at]))))
        case 4:  # swap a word
            groups[at].discard(str(rng.choice(sorted(groups[at]))))
            groups[at].add(word)
        case 5:
            return replace(rule, hold=int(rng.choice(HOLDS)))
        case 6:
            return replace(rule, side=-rule.side) if rng.random() < 0.3 else replace(rule, fresh_only=not rule.fresh_only)
        case 7:
            banned = rule.banned - {word} if rule.banned and rng.random() < 0.5 else rule.banned | {word}
            return tidy(replace(rule, banned=frozenset(sorted(banned)[:2])))
    changed = tidy(replace(rule, groups=tuple(frozenset(g) for g in groups)))
    return changed if changed.groups else rule


def cross(a: Rule, b: Rule, rng: np.random.Generator) -> Rule:
    """Mix two rules: one word group from each, and the timing from either."""
    pick = (a.groups[int(rng.integers(len(a.groups)))], b.groups[int(rng.integers(len(b.groups)))])
    return tidy(Rule(pick, a.side, a.hold if rng.random() < 0.5 else b.hold, a.banned, bool(rng.choice([a.fresh_only, b.fresh_only]))))
