# Counterpress

**Counterpress** is a web app for analysing a set of soccer bets as one portfolio. You enter your bets (singles, parlays, Asian handicaps, custom yes/no props) and it shows your total profit or loss in every distinct way the remaining matches can still turn out. Then a linear-programming optimizer works out how much to stake on the hedge bets on offer to protect your worst case. I built it as a learning and portfolio project to practise probability and optimization on a real problem, with a typed API, a React frontend and property-based tests. **It is not betting advice.**

<!-- TODO: add screenshots of the Bet Slip, Exposure and Hedge pages. -->

## Features

- **Bet Slip**: add matches and bets in American, decimal or fractional odds.
  - Markets: match result, over/under goals, both teams to score, correct score, handicaps (including Asian quarter lines such as −0.25), and custom yes/no events.
  - Entering a final score settles every bet on that match. Custom events are settled by hand, and one answer applies to every bet on the same event.
- **Exposure**: for all open bets, the total P/L in every distinct scenario, worst first.
  - Shows worst and best case, open stake and the number of scenarios.
  - Each row expands to show each bet's profit and the example scores behind it.
- **Hedge optimizer**: list the bets you could place now ("candidates") with their current odds, and pick a goal:
  - **Protect me**: make the worst case as good as possible within a budget.
  - **Guarantee at least $F**: the cheapest hedge that guarantees $F whatever happens. If that's impossible, it tells you the best worst case you can reach.

  You get a recommended stake per candidate, before/after numbers for every scenario, and a button that records a hedge on the Bet Slip.
- **Calculator**: odds converter, bookmaker margin (vig) with fair probabilities, and a closed-form hedge calculator for one bet against its opposite (full, partial, or "guarantee at least").

## How it works

### Settlement: one rule for everything

Every leg of a bet settles to one of five results, and each result has a **return multiplier**:

| Result      | Multiplier         | Example                                   |
|-------------|--------------------|-------------------------------------------|
| `win`       | odds               | Arsenal to win at 2.50, Arsenal win       |
| `lose`      | 0                  |                                           |
| `push`      | 1 (stake back)     | Over 2.0 goals, exactly 2 goals           |
| `half_win`  | (odds + 1) / 2     | Arsenal +0.25, draw                       |
| `half_lose` | 0.5                | Arsenal −0.25, draw                       |

**Payout = stake × the product of every leg's multiplier.** A single is a one-leg parlay. A quarter line such as −0.25 is half the stake on 0 and half on −0.5, which is where the half results come from. The rule lives in one place (`backend/app/core/settlement.py`) and everything else reuses it.

### Exposure: grouping scores into scenarios

For each match that hasn't finished, Counterpress tries every score from 0-0 to 10-10 and settles every open leg on that match. Scores that settle every leg the same way are the same scenario as far as your money is concerned, so they're grouped. "Arsenal to win" on its own gives just two scenarios (Arsenal win / they don't). Adding "Over 2.5" splits those further.

A **global scenario** is one match scenario for every match combined with a yes/no for every unsettled custom event. Each open bet is settled in each global scenario and the profits are added up. Money is handled in whole cents: each bet's profit is rounded first and then summed, so every row adds up exactly. The number of scenarios is counted before anything is built, and anything over 10,000 is refused with a clear message. Scores above 10 goals per team are ignored.

### Hedge optimizer: two linear programs

Let scenario $k$ have **base** P/L $b_k$ (your open bets' total). Let $r_{jk}$ be the profit per \$1 staked on candidate $j$ in scenario $k$, which is the candidate leg's settlement multiplier minus 1 (a win at 3.0 is $+2$, a loss is $-1$, a push is $0$). Staking $s_j$ on each candidate gives

$$\text{after}_k = b_k + \sum_j s_j \, r_{jk}.$$

**Protect me** (maximize the worst case, budget $B$ required):

$$
\max_{s,\,t} \; t \quad \text{s.t.} \quad b_k + \sum_j s_j r_{jk} \ge t \;\; \forall k, \qquad \sum_j s_j \le B, \qquad s_j \ge 0.
$$

A second pass then finds the cheapest stakes that still reach that worst case (to within $10^{-6}$), so a candidate that doesn't help gets exactly \$0. The budget is required because candidates priced as an arbitrage would otherwise make the problem unbounded.

**Guarantee at least $F$** (cheapest hedge):

$$
\min_{s} \; \sum_j s_j \quad \text{s.t.} \quad b_k + \sum_j s_j r_{jk} \ge F \;\; \forall k, \qquad s_j \ge 0.
$$

If no stakes can guarantee $F$, Counterpress solves *Protect me* with no budget limit. That is bounded here, because an arbitrage would have made every $F$ reachable. It reports the best worst case you can actually get, and the stake it takes.

Both are solved with SciPy's `linprog` (HiGHS). Candidates are included in the scenario grouping first, because a hedge on "Draw" has to tell apart scores that your existing bets treat the same. Stakes are rounded to cents and **every scenario is recomputed from the rounded stakes**, so the numbers shown are exactly what those stakes would pay.

> Hedging at bookmaker odds usually costs money on average (that's the bookmaker's margin). The optimizer buys certainty, not profit.

## Tech stack

- **Backend:** Python, FastAPI, Pydantic, SQLAlchemy 2.0 with SQLite, NumPy and SciPy
- **Frontend:** React 19, TypeScript, Vite, React Router
- **Testing:** pytest and Hypothesis (backend); TypeScript type-checking (`tsc`) and ESLint (frontend)

## Project structure

```
backend/
  app/
    core/          pure logic, no web or database code
      settlement.py   the settlement rule (multipliers, payouts)
      odds.py         odds formats, implied probability, margin
      hedge.py        closed-form two-outcome hedge calculator
      portfolio.py    exposure: scenarios and P/L of open bets
      optimizer.py    hedge optimizer (linear programs)
    api/           thin FastAPI routes (bet slip, exposure, optimizer, calculator)
    models.py      SQLAlchemy tables: matches, bets, legs (money in cents)
  tests/           pytest + Hypothesis
frontend/
  src/
    pages/         Bet Slip, Exposure, Hedge, Calculator
    components/    forms, bet cards, scenario tables
```

## Running it locally

You need Python 3.10+ (tested on 3.13 and 3.14) and a current Node.js LTS.

**Backend** (http://localhost:8000):

```bash
cd backend
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

The interactive API docs are at **http://localhost:8000/docs**. Data is stored in `backend/counterpress.db`. Set `COUNTERPRESS_DB_URL` to use a different database.

**Frontend** (http://localhost:5173):

```bash
cd frontend
npm install
npm run dev
```

Vite proxies `/api` to the backend, so the browser only ever talks to `localhost:5173`.

## Tests

```bash
cd backend && pytest                       # about 200 tests, including property-based tests
cd frontend && npx tsc -b && npm run lint  # type-check and lint
```

The testing approach is to **check clever code against a brute-force version of itself**:

- **Exposure grouping:** a Hypothesis test generates random bets (all markets, quarter lines, parlays, finished matches, custom events with differently spelled descriptions). It compares the grouped scenarios against a brute force that loops over every raw score with no grouping. Worst case, best case and the set of totals must match.
- **Optimizer:** the LP is cross-checked against the closed-form hedge calculator. For one bet against its exact opposite, "Protect me" must equal the full hedge and "Guarantee at least" must equal `hedge_for_floor`, to the cent. A property test also checks that the LP's worst case is never beaten by a grid search over stakes in \$0.50 steps.
- **No silent changes:** a golden-file test pins the exposure output to what it was before the optimizer refactor, byte for byte.

## Roadmap

- **Market check:** fetch live odds from the OddsPapi API (from the backend only) to compare your prices and suggest hedge candidates.
- **Goal model:** a Poisson model of goals per team, plus a simulator, to put probabilities and expected value on each scenario.
- **Outcome predictor:** a machine-learning model for match outcomes, compared with the Poisson baseline.
- **Hedge timing:** reinforcement learning to explore *when* to hedge during a match, not just how much.

## Disclaimer

Counterpress is for learning and analysis only. It is **not financial or betting advice**, it doesn't place bets, and nothing here makes betting profitable. Gambling laws and age limits apply where you live (in Arizona, for example, you must be 21 or older to bet on sports).

If gambling stops being fun, help is available:

- **Arizona:** call **1-800-NEXT-STEP** or text **NEXTSTEP** to **53342** ([problemgambling.az.gov](https://problemgambling.az.gov))
- **National:** call **1-800-522-4700**, the National Problem Gambling Helpline ([ncpgambling.org](https://www.ncpgambling.org))

## License

[MIT](LICENSE)
