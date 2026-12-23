![darwin-desk](docs/header.png)

[![tests](https://github.com/manesh1x/darwin-desk/actions/workflows/test.yml/badge.svg)](https://github.com/manesh1x/darwin-desk/actions/workflows/test.yml)

A paper-trading desk that reads news and writes its own trading rules. It invents rules, makes them pass an exam on news they have never seen, puts the good ones to work, and fires them when they stop working. Nobody tells it which words matter.

**[Try it: type a headline and see what it would do](https://manesh1x.github.io/darwin-desk/)**

Here is a rule it wrote. It worked out by itself that these three words mean the same thing:

> Short for 5 days when a headline says "cuts" or "lowers" or "trims", but not "action" or "full"

## Does it find real patterns, or fool itself?

A real market never tells you whether a rule was right or lucky. So this one is graded in invented markets, where the answers are known. Averages over 10 markets of each kind:

| News | Exam | Rules hired | Hired and right | Result |
|---|---|---|---|---|
| Moves prices | Yes | 5.4 | 5.3 | +264% |
| Moves prices | Skipped | 16.8 | 12.2 | +1,281% |
| Means nothing | Yes | 0.3 | 0 | 0% |
| Means nothing | Skipped | 43.6 | 0 | −31% |

With meaningless news, a desk with no exam hires 44 useless rules and loses a third of its money. With the exam it mostly does nothing, which is correct. **The exam has a price.** Where the news is real, skipping it earns far more, because rules start sooner.

The gains are large because the invented news is easy to trade. They say nothing about real markets.

## How it works

```mermaid
flowchart LR
    A[Headlines] --> B[Read<br/>word roots, repeats]
    B --> C[Breed rules<br/>on two years of news]
    C --> D{Exam<br/>next six months}
    D -- fails --> X[Thrown out]
    D -- passes --> E[Hired<br/>paper trades]
    E --> F{Still working?}
    F -- yes --> E
    F -- no --> Y[Fired]
```

- **Breeding.** Four separate populations of rules mutate and mix. Half look for things to buy, half for things to short. With one shared population, the first good idea took over and the rest were never found.
- **The exam.** Each rule competes with 4,000 impostors that trade random headlines from the same months. The pass mark gets harder as more rules are tried, since more tries mean more luck.
- **Firing.** Every trade adds evidence that a rule is as good as when it was hired, or that its edge is gone (Page's CUSUM test). Over the ten graded markets it fired 7 of 54 rules. One of those was a mistake.

## Run it

```bash
pip install -e ".[dev]"
python -m darwin_desk run                        # one market, saves book.json
python -m darwin_desk ask "Acme trims forecast"  # what would the rules do?
python -m darwin_desk grade                      # the table above, a few minutes
pytest
```

To use your own data, pass `--news news.csv` (date, ticker, headline) and `--prices prices.csv` (date, ticker, close).

## Bugs the grading caught

- Repeated headlines counted as separate evidence, so useless rules passed. A second headline inside a rule's holding period no longer counts as a new trade.
- Rules were expected to match their exam score, which is always a little lucky, so good ones were fired early. They are now held to half of it.

A test scrambles everything after a certain day and checks that every decision before it stays the same, so nothing can use the future.

## Limits

It reads words, not meaning, so "denies it will cut forecast" fools it. Trades fill at the close with a flat cost. It has not been run on real news.

For learning, not investment advice. Built with Claude as a coding assistant.
