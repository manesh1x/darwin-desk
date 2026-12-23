"""Build the page that shows what the desk did."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .desk import Career, grade
from .reading import SKIP, read
from .world import World, day_to_date

EXAMPLES = [
    "Acme lifts outlook after record quarter",
    "Acme cuts guidance as costs climb",
    "Acme wins contract to rebuild bridge",
    "Acme sued over patents",
    "Acme opens new office",
]


def book(world: World, career: Career) -> list[dict]:
    """The rules themselves, in a form that can be saved and loaded again."""
    spelling = read(world).spelling
    return [
        {**who.rule.to_dict(), "text": who.rule.english(spelling), "hired": who.hired, "fired": who.fired, "trades": len(who.profits)}
        for who in career.staff
    ]


def summarize(world: World, career: Career, grades: list[dict]) -> dict:
    def when(day):
        return f"{day_to_date(world, day):%b %Y}"

    staff = []
    for who, entry in zip(career.staff, book(world, career), strict=True):
        average = np.mean(who.profits) if who.profits else 0.0
        truth = grade(world, who)
        life = f"Hired {when(who.hired)}, " + (f"fired {when(who.fired)}" if who.fired else "still working")
        verdict = "A real pattern" if truth >= 0.8 else "Partly real" if truth >= 0.3 else "Not a real pattern"
        detail = f"{life}. {len(who.profits)} trades, {average:+.1%} each. {verdict}, by the answer key."
        staff.append({**entry, "life": life, "detail": detail})
    growth = np.cumprod(1 + career.returns)
    weekly = np.r_[np.arange(0, len(growth) - 1, 5), len(growth) - 1]
    label = {True: "News moves prices", False: "News means nothing"}
    markets = grades[0]["markets"] if grades else 0
    end = len(career.returns) - 1
    return {
        "skip": sorted(SKIP),
        "examples": EXAMPLES,
        "staff": staff,
        "staffnote": (
            f"It put {career.tested} finalists through the exam over {(end - career.start) / 252:.0f} years and hired {len(staff)}. "
            "Bars show how long each one worked. Blue rules buy, orange rules sell short."
        ),
        "start": 0,
        "end": end,
        "years": [[str(world.start.year + k), k * 252 / end] for k in range(2, end // 252, 2)],
        "dates": [str(day_to_date(world, int(d))) for d in weekly],
        "growth": np.round(growth[weekly], 4).tolist(),
        "gradenote": (
            f"Averages over {markets} fresh markets of each kind. When the news means nothing, the exam turns away nearly every rule, "
            "and skipping it loses money. It has a price: where the news is real, a desk with no exam hires faster and earns more."
        ),
        "grades": [
            [
                label[g["signal"]],
                "Yes" if g["gate"] else "Skipped",
                f"{g['hired']:.1f}",
                f"{g['good']:.1f}" if g["signal"] else "0",
                f"{g['total']:+.0%}".replace("-0%", "0%").replace("-", "\u2212"),
            ]
            for g in grades
        ],
        "journal": [[when(day), what.capitalize(), text] for day, what, text in reversed(career.journal)],
    }


def write(summary: dict, path: Path) -> None:
    template = (Path(__file__).parent / "report.html").read_text(encoding="utf-8")
    data = json.dumps(summary, separators=(",", ":")).replace("<", "\\u003c")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(template.replace("/*DATA*/null", data), encoding="utf-8")
