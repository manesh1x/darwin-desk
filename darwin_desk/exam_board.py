"""Grade the desk itself on many made-up markets, with and without real signal in the news."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .desk import grade, run
from .world import simulate


def one(job: tuple[int, bool, bool]) -> dict:
    seed, signal, use_gate = job
    world = simulate(seed=seed, signal=signal)
    career = run(world, seed=seed, use_gate=use_gate)
    good = sum(grade(world, who) >= 0.5 for who in career.staff) if signal else 0
    return {
        "signal": signal,
        "gate": use_gate,
        "hired": len(career.staff),
        "good": good,
        "total": float(np.prod(1 + career.returns[career.start :]) - 1),
        "quarters": (len(career.returns) - career.start) // 63 + 1,
    }


def grade_desk(seeds: int = 10) -> list[dict]:
    """One row for each setup, averaged over markets."""
    setups = [(True, True), (True, False), (False, True), (False, False)]
    jobs = [(seed, signal, gate) for signal, gate in setups for seed in range(100, 100 + seeds)]
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(one, jobs))
    table = []
    for signal, gate in setups:
        rows = [r for r in results if (r["signal"], r["gate"]) == (signal, gate)]
        table.append({
            "signal": signal,
            "gate": gate,
            "hired": float(np.mean([r["hired"] for r in rows])),
            "good": float(np.mean([r["good"] for r in rows])),
            "total": float(np.mean([r["total"] for r in rows])),
            "markets": len(rows),
        })  # fmt: skip
    return table
