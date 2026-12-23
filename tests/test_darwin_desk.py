import csv
import json
from datetime import date, timedelta

import numpy as np
import pytest

from darwin_desk.__main__ import main
from darwin_desk.desk import TRAIN, Employee, grade, run
from darwin_desk.lab import COST, evolve, gate, make_lab
from darwin_desk.reading import forward_returns, read, stem, words
from darwin_desk.report import book, summarize, write
from darwin_desk.rules import Rule, cross, mutate, random_rule
from darwin_desk.world import World, from_files, simulate


@pytest.fixture(scope="module")
def world():
    return simulate(years=5, seed=11)


@pytest.fixture(scope="module")
def tape(world):
    return read(world)


@pytest.fixture(scope="module")
def career(world):
    return run(world, seed=11)


def rule(*groups, side=1, hold=5, banned=(), fresh=False):
    return Rule(tuple(frozenset(g) for g in groups), side, hold, frozenset(banned), fresh)


# --- Reading ------------------------------------------------------------------


def test_word_forms_share_a_root():
    assert stem("raises") == stem("raised") == stem("raising")
    assert stem("cuts") == "cut"


def test_company_names_are_not_learned():
    assert words("Norvane raises full-year outlook", "Norvane") == ["raises", "full", "year", "outlook"]


def test_repeats_are_not_fresh_but_new_stories_are():
    news = [(0, 0, "Acme cuts outlook"), (1, 0, "Acme cuts outlook, sources say"), (1, 1, "Beta cuts outlook"), (9, 0, "Acme cuts outlook")]
    tape = read(World(["Acme", "Beta"], np.zeros((12, 2)), news, ["?"] * 4))
    assert tape.fresh.tolist() == [True, False, True, True]


def test_forward_returns_start_tomorrow():
    r = np.arange(6, dtype=float)[:, None]
    ahead = forward_returns(r, (1, 2))
    assert ahead[1][:3, 0].tolist() == [1, 2, 3]
    assert ahead[2][:3, 0].tolist() == [3, 5, 7]
    assert np.isnan(ahead[2][-2:]).all()


# --- Rules --------------------------------------------------------------------


def test_a_rule_needs_every_group_and_no_banned_word():
    r = rule({"lift", "rais"}, {"outlook"}, banned={"ease"})
    assert r.matches(frozenset({"lift", "outlook"}))
    assert not r.matches(frozenset({"lift"}))
    assert not r.matches(frozenset({"lift", "outlook", "ease"}))


def test_fresh_only_rules_skip_old_news():
    assert not rule({"cut"}, fresh=True).matches(frozenset({"cut"}), fresh=False)


def test_rules_survive_a_round_trip_through_json():
    r = rule({"lift", "rais"}, {"outlook"}, side=-1, hold=10, banned={"ease"}, fresh=True)
    assert Rule.from_dict(json.loads(json.dumps(r.to_dict()))) == r


def test_breeding_always_makes_valid_rules():
    rng, vocabulary = np.random.default_rng(0), [f"w{i}" for i in range(30)]
    pool = [random_rule(rng, vocabulary) for _ in range(50)]
    for _ in range(3000):
        a, b = pool[rng.integers(50)], pool[rng.integers(50)]
        child = mutate(cross(a, b, rng) if rng.random() < 0.5 else a, rng, vocabulary)
        assert child.groups and all(child.groups)
        assert not child.banned & frozenset().union(*child.groups)
        pool[rng.integers(50)] = child


# --- The lab ------------------------------------------------------------------


def test_lab_and_live_matching_agree(world, tape):
    """The fast version used for testing and the plain one used for trading must pick the same headlines."""
    lab = make_lab(tape, world.returns, 0, TRAIN)
    rng = np.random.default_rng(3)
    order = np.lexsort((tape.day[tape.day < TRAIN], tape.company[tape.day < TRAIN]))
    for _ in range(100):
        r = mutate(random_rule(rng, lab.vocabulary), rng, lab.vocabulary)
        live = np.array([r.matches(tape.stems[i], bool(tape.fresh[i])) for i in order])
        traded = lab.trades(r)
        assert live[traded].all()
        assert (len(traded) == 0) == (not (live & ~np.isnan(lab.outcome[r.hold])).any())


def test_one_price_move_is_not_counted_twice(world, tape):
    lab = make_lab(tape, world.returns, 0, TRAIN)
    rows = lab.trades(rule({"cut", "lower", "trim"}, hold=10))
    for company in set(lab.company[rows]):
        assert (np.diff(lab.day[rows][lab.company[rows] == company]) > 10).all()


def test_the_lab_cannot_see_past_its_end(world, tape):
    changed = world.returns.copy()
    changed[TRAIN:] = 9.0
    a, b = make_lab(tape, world.returns, 0, TRAIN), make_lab(tape, changed, 0, TRAIN)
    for hold in a.outcome:
        np.testing.assert_array_equal(a.outcome[hold], b.outcome[hold])


def test_evolution_finds_the_planted_words(world, tape):
    best = evolve(make_lab(tape, world.returns, 0, TRAIN), np.random.default_rng(0))
    learned = {word for r in best for group in r.groups for word in group}
    assert learned & {"cut", "lower", "trim", "soften", "weak"}  # shorts
    assert learned & {"rais", "lift", "boost", "strong", "buyback", "repurchas"}  # buys


def test_the_exam_passes_a_real_rule_and_fails_an_empty_one(world, tape):
    exam = make_lab(tape, world.returns, TRAIN, TRAIN + 250)
    real, empty = gate(
        exam, [rule({"cut", "lower", "trim"}, side=-1), rule({"office", "watch", "focu", "conference"})], np.random.default_rng(0)
    )
    assert real.passed
    assert not empty.passed


# --- The desk -----------------------------------------------------------------


def test_the_desk_never_uses_tomorrow(world, career):
    """Scramble everything after some day. Every decision and profit before it must be identical."""
    day = 1000
    rng = np.random.default_rng(5)
    returns = world.returns.copy()
    returns[day + 1 :] = rng.normal(0, 0.05, returns[day + 1 :].shape)
    news = [h if h[0] <= day else (h[0], h[1], "nothing to see") for h in world.headlines]
    other = run(World(world.companies, returns, news, world.kinds), seed=11)
    np.testing.assert_array_equal(other.returns[: day + 1], career.returns[: day + 1])
    assert [j for j in other.journal if j[0] <= day] == [j for j in career.journal if j[0] <= day]


def test_it_finds_real_patterns(world, career):
    assert career.staff
    assert np.mean([grade(world, who) >= 0.5 for who in career.staff]) >= 0.5


def test_the_exam_keeps_the_desk_quiet_when_news_means_nothing():
    noise = simulate(years=5, seed=12, signal=False)
    assert len(run(noise, seed=12).staff) <= 2
    assert len(run(noise, seed=12, use_gate=False).staff) > 5


def test_a_rule_is_fired_when_its_edge_dies_and_kept_while_it_lives():
    rng = np.random.default_rng(1)
    good = [Employee(rule({"x"}), 0, 0.01, 0.03) for _ in range(200)]
    kept = sum(not any(who.report(float(rng.normal(0.02, 0.03))) for _ in range(100)) for who in good)
    dead = [Employee(rule({"x"}), 0, 0.01, 0.03) for _ in range(200)]
    caught = sum(any(who.report(float(rng.normal(-COST, 0.03))) for _ in range(400)) for who in dead)
    assert kept > 190
    assert caught > 180


# --- Files and pages ----------------------------------------------------------


def test_your_own_files_can_be_used(tmp_path):
    days = [str(date(2024, 1, 1) + timedelta(days=d)) for d in (0, 1, 2, 5)]  # a weekend gap
    with open(tmp_path / "prices.csv", "w", newline="") as f:
        csv.writer(f).writerows([["date", "ticker", "close"], *[[d, t, 10 + i] for i, d in enumerate(days) for t in ("AA", "BB")]])
    with open(tmp_path / "news.csv", "w", newline="") as f:
        rows = [
            [days[1], "AA", "AA cuts outlook"],
            ["2024-01-04", "BB", "BB wins"],
            ["2024-02-01", "AA", "too late"],
            [days[0], "ZZ", "unknown"],
        ]
        csv.writer(f).writerows([["date", "ticker", "headline"], *rows])
    w = from_files(tmp_path / "news.csv", tmp_path / "prices.csv")
    assert w.headlines == [(1, 0, "AA cuts outlook"), (3, 1, "BB wins")]
    assert w.returns.shape == (4, 2)


def test_page_and_saved_rules(world, career, tmp_path, capsys):
    write(summarize(world, career, []), tmp_path / "page.html")
    assert "/*DATA*/null" not in (tmp_path / "page.html").read_text()
    saved = [{**rule({"cut"}, side=-1).to_dict(), "text": "short on cuts", "fired": None}]
    (tmp_path / "book.json").write_text(json.dumps(saved))
    main(["ask", "Acme cuts forecast", "--book", str(tmp_path / "book.json")])
    main(["ask", "Acme opens office", "--book", str(tmp_path / "book.json")])
    assert capsys.readouterr().out.splitlines() == ["short on cuts", "No trade"]
    assert len(book(world, career)) == len(career.staff)
