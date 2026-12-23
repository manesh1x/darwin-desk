"""The loop: every quarter breed new rules, examine them, hire the good ones, and watch for decay."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .lab import COST, Lab, Verdict, evolve, gate
from .reading import forward_returns, read
from .rules import HOLDS, Rule
from .world import KINDS, YEAR, World

TRAIN, EXAM, QUARTER = 504, 126, 63
SLOTS = 20  # each trade gets one slot, a twentieth of capital
ALARM = 5.0  # how much evidence of decay it takes to fire a rule


@dataclass
class Employee:
    """A rule that passed the exam and now trades."""

    rule: Rule
    hired: int
    expected: float
    spread: float
    fired: int | None = None
    doubt: float = 0.0  # running evidence that the edge has gone
    profits: list[float] = field(default_factory=list)

    def report(self, profit: float) -> bool:
        """Record a finished trade. Returns True when it is time to let the rule go.

        Page's CUSUM test: each trade adds evidence for "the edge is gone" or for "still as good
        as hired". Doubt cannot go below zero, so an old winning streak never excuses a new slump.
        """
        self.profits.append(profit)
        gone, fine = profit + COST, profit - self.expected
        self.doubt = max(0.0, self.doubt + (fine**2 - gone**2) / (2 * self.spread**2))
        return self.doubt > ALARM


@dataclass
class Career:
    """Everything that happened."""

    returns: np.ndarray
    staff: list[Employee]
    journal: list[tuple[int, str, str]]  # (day, what, details)
    tested: int
    start: int


def run(world: World, seed: int = 0, use_gate: bool = True) -> Career:
    rng = np.random.default_rng(seed)
    tape = read(world)
    ahead = forward_returns(world.returns, HOLDS)
    days = len(world.returns)
    by_day: dict[int, list[int]] = {}
    for row, day in enumerate(tape.day):
        by_day.setdefault(int(day), []).append(row)

    daily = np.zeros(days)
    staff: list[Employee] = []
    journal: list[tuple[int, str, str]] = []
    open_trades: list[tuple[int, Employee, int, int]] = []  # (last day, who, company, opened)
    start, tested = TRAIN + EXAM, 0

    for day in range(start, days):
        # Yesterday's positions earn today's moves.
        for _, who, company, _ in open_trades:
            daily[day] += who.rule.side * world.returns[day, company] / SLOTS
        closing = [t for t in open_trades if t[0] == day]
        open_trades = [t for t in open_trades if t[0] > day]
        for _, who, company, opened in closing:
            profit = who.rule.side * float(ahead[who.rule.hold][opened, company]) - COST
            if who.report(profit) and who.fired is None:
                who.fired = day
                journal.append((day, "fired", who.rule.english(tape.spelling)))

        # Once a quarter, look for new rules using only what is known tonight.
        if (day - start) % QUARTER == 0:
            train = Lab(tape, ahead, day - TRAIN - EXAM, day - EXAM)
            exam = Lab(tape, ahead, day - EXAM, day, train.vocabulary)
            finalists = evolve(train, rng)
            tested += len(finalists)
            verdicts = gate(exam, finalists, rng)
            for v in verdicts:
                if (v.passed or not use_gate) and v.trades and not already_covered(v, staff, exam):
                    # Rules that pass an exam were partly lucky, so expect half of what they scored.
                    staff.append(Employee(v.rule, day, max(v.average / 2, 0.001), max(v.spread, 0.005)))
                    journal.append((day, "hired", v.rule.english(tape.spelling)))
            failed = sum(not v.passed for v in verdicts)
            if failed and use_gate:
                journal.append((day, "rejected", f"{failed} of {len(verdicts)} candidates failed the exam"))

        # Act on tonight's headlines. A company gets at most one open trade per rule.
        busy = {(id(who), company) for _, who, company, _ in open_trades}
        for who in staff:
            if who.fired is not None or day + who.rule.hold >= days:
                continue
            for row in by_day.get(day, []):
                company = int(tape.company[row])
                if (
                    len(open_trades) < 2 * SLOTS
                    and (id(who), company) not in busy
                    and who.rule.matches(tape.stems[row], bool(tape.fresh[row]))
                ):
                    busy.add((id(who), company))
                    open_trades.append((day + who.rule.hold, who, company, day))
                    daily[day] -= COST / SLOTS
    return Career(daily, staff, journal, tested, start)


def already_covered(verdict: Verdict, staff: list[Employee], lab: Lab) -> bool:
    """Is someone on staff already making most of these trades?"""
    rows = set(lab.trades(verdict.rule).tolist())
    for who in staff:
        if who.fired is None and who.rule.side == verdict.rule.side:
            theirs = set(lab.trades(who.rule).tolist())
            if len(rows & theirs) > 0.5 * min(len(rows), max(1, len(theirs))):
                return True
    return False


def grade(world: World, who: Employee) -> float:
    """Share of a rule's headlines that truly moved prices its way when it was hired.

    Uses the simulator's answer key, which the desk itself never sees.
    """
    tape = read(world)
    right = total = 0
    year = who.hired / YEAR
    for name, stems, fresh, day in zip(world.kinds, tape.stems, tape.fresh, tape.day, strict=True):
        if who.hired - TRAIN <= day < who.hired + TRAIN and who.rule.matches(stems, bool(fresh)):
            kind = KINDS[name]
            total += 1
            right += kind.drift * who.rule.side > 0 and kind.years[0] <= year < kind.years[1]
    return right / total if total else 0.0
