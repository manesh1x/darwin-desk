"""An invented stock market where we know the right answers.

Real markets never tell you whether a rule worked or got lucky. Here some kinds of news
truly move prices for days, some only look like they should, one stops working halfway and
one starts. That makes it possible to grade the desk.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

YEAR = 252


@dataclass(frozen=True)
class Kind:
    """A kind of news. `drift` is the total move over `days` after the headline is out."""

    jump: float = 0.0  # move on the day itself, too late to trade
    drift: float = 0.0
    days: int = 1
    years: tuple[float, float] = (0, 99)  # when the drift is real
    headlines: tuple[str, ...] = ()


KINDS = {
    "raised outlook": Kind(0.015, 0.018, 5, headlines=(
        "{c} raises full-year outlook", "{c} lifts annual forecast on strong demand", "{c} boosts profit guidance",
        "Strong orders lead {c} to raise forecast", "{c} raises guidance for second time this year", "{c} lifts outlook as costs ease")),
    "cut outlook": Kind(-0.015, -0.018, 5, headlines=(
        "{c} cuts full-year outlook", "{c} lowers annual forecast as demand softens", "{c} trims profit guidance",
        "Weak orders force {c} to cut forecast", "{c} cuts guidance, cites higher costs", "{c} lowers outlook for the year")),
    "buyback": Kind(0.005, 0.018, 10, (0, 5), headlines=(
        "{c} announces share buyback", "{c} board approves new buyback plan", "{c} to repurchase shares",
        "{c} expands stock repurchase program", "{c} doubles buyback")),
    "contract win": Kind(0.005, 0.018, 5, (5, 99), headlines=(
        "{c} wins government contract", "{c} awarded multi-year contract", "{c} lands major supply contract",
        "{c} secures contract with city agency", "{c} wins largest contract to date")),
    "upgrade": Kind(0.02, headlines=(
        "Analyst upgrades {c} to buy", "{c} upgraded on valuation", "Brokerage upgrades {c}, raises price target",
        "{c} stock upgraded to outperform")),
    "lawsuit": Kind(-0.02, headlines=(
        "{c} sued by former supplier", "{c} faces lawsuit over patents", "Lawsuit filed against {c}", "{c} hit with class action suit")),
    "new product": Kind(headlines=(
        "{c} unveils new product line", "{c} launches updated service", "{c} shows off new design at trade event",
        "{c} rolls out new app", "{c} launches product in Europe")),
    "new executive": Kind(headlines=(
        "{c} names new finance chief", "{c} appoints board member", "{c} operations chief to retire", "{c} hires new head of sales")),
    "chatter": Kind(headlines=(
        "{c} to present at investor conference", "What to know about {c} this week", "{c} shares in focus",
        "{c} to report results next month", "Three things to watch at {c}", "{c} opens new office")),
}  # fmt: skip

COMPANIES = """Norvane Altrius Bexley Corvana Dunmore Elarix Fenwick Galtree Harrowgate Islandia Juniveer Kestrand
Lumenar Marlock Nimbrel Orsova Pellworth Quillon Rostrand Solvane Tarnbrook Umbrion Vexalon Wrenfield Xandrel Yarrowby
Zentrix Ashcombe Brightmoor Calloway Drexmoor Eastvale Farrowin Glenhurst Hollisted Ironvale Jasperton Kingsmere
Lakemont Mossbridge""".split()


@dataclass
class World:
    companies: list[str]
    returns: np.ndarray  # days x companies, with the market's move taken out
    headlines: list[tuple[int, int, str]]  # (day, company number, text), in time order
    kinds: list[str]  # the true kind of each headline, used only for grading
    start: date = date(2014, 1, 2)


def simulate(years: int = 10, seed: int = 0, signal: bool = True) -> World:
    """Make up a market. With `signal=False` the news is the same but no longer means anything."""
    rng = np.random.default_rng(seed)
    days, n = years * YEAR, len(COMPANIES)
    returns = rng.standard_t(5, size=(days, n)) * 0.016 * np.sqrt(3 / 5)
    names = list(KINDS)
    chance = np.array([1.0, 1.0, 1.0, 1.0, 1.1, 0.9, 1.4, 1.0, 1.8])
    rows = []
    for day in range(days):
        for c in np.flatnonzero(rng.random(n) < 0.10):
            name = str(rng.choice(names, p=chance / chance.sum()))
            kind = KINDS[name]
            text = str(rng.choice(kind.headlines)).format(c=COMPANIES[c])
            rows.append((day, int(c), text, name))
            for later in range(1, 3):  # other outlets repeat it, and by then it is old news
                if rng.random() < 0.25 and day + later < days:
                    rows.append((day + later, int(c), text + str(rng.choice(["", " - report", ", sources say"])), name))
            if signal:
                returns[day, c] += kind.jump
                if kind.years[0] <= day / YEAR < kind.years[1]:
                    returns[day + 1 : day + 1 + kind.days, c] += kind.drift / kind.days
    rows.sort(key=lambda r: (r[0], r[1]))
    returns -= returns.mean(axis=1, keepdims=True)
    return World(COMPANIES, returns, [r[:3] for r in rows], [r[3] for r in rows])


def from_files(news_path, prices_path) -> World:
    """Load your own data. News: date, ticker, headline. Prices: date, ticker, close.

    News on a day with no prices counts toward the next trading day.
    """
    closes: dict[str, dict[str, float]] = defaultdict(dict)
    with open(prices_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            closes[r["date"]][r["ticker"]] = float(r["close"])
    dates = sorted(closes)
    if len(dates) < 2:
        raise ValueError("The price file needs at least two dates")
    tickers = sorted(set.intersection(*(set(closes[d]) for d in dates)))
    if not tickers:
        raise ValueError("No ticker has a price on every date")
    level = np.array([[closes[d][t] for t in tickers] for d in dates])
    returns = np.vstack([np.zeros(len(tickers)), level[1:] / level[:-1] - 1])
    returns -= returns.mean(axis=1, keepdims=True)
    rows = []
    with open(news_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            day = int(np.searchsorted(dates, r["date"][:10]))
            if day < len(dates) and r["ticker"] in tickers:
                rows.append((day, tickers.index(r["ticker"]), r["headline"]))
    rows.sort(key=lambda r: (r[0], r[1]))
    return World(tickers, returns, rows, ["unknown"] * len(rows), date.fromisoformat(dates[0]))


def day_to_date(world: World, day: int) -> date:
    return world.start + timedelta(days=round(day * 365.25 / YEAR))
