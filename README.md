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
  - With probabilities (pre-match or in-play): the chance of each scenario, expected P/L, the chance of finishing up, the chance of losing more than an amount you pick, and a chart of how likely each total is.
- **Hedge optimizer**: list the bets you could place now ("candidates") with their current odds, and pick a goal:
  - **Protect me**: make the worst case as good as possible within a budget.
  - **Guarantee at least $F**: the cheapest hedge that guarantees $F whatever happens. If that's impossible, it tells you the best worst case you can reach.

  You get a recommended stake per candidate, before/after numbers for every scenario, what the hedge costs on average (with probabilities), and a button that records a hedge on the Bet Slip.
- **Probabilities**: where each match's score probabilities come from is always shown, and you can change it.
  - *Market*: worked back from Pinnacle's odds, if you've fetched them on the Markets tab. Otherwise *Model*: a regression on past goals and shots, once you've matched your team names to the league's. Next to each match, the page says which model was used, when it was trained and up to which results.
  - Custom events use your own estimate, 50% until you change it.
  - If any match has no source, the page names it and hides every probability number.
- **In-play**: once a match has kicked off, enter the current score and minute on the Exposure or Hedge page.
  - Final scores below the current one are left out everywhere: worst and best case, the scenario table and the hedge optimizer.
  - The probabilities become the chances from here: the goals still to come, given the time left and who is ahead.
  - An entry gets old quickly, so the page warns after 3 minutes and hides the probabilities after 10 (after 5 for an entry from the 75th minute on; 15 and 20 at half-time). It updates itself when that happens.
- **Markets** (optional, needs a free OddsPapi key): today's pre-match prices for a match you've bet on.
  - Link your match to an OddsPapi fixture, pick the bookmakers you can bet at, then fetch odds on click.
  - Per market (match result, over/under, Asian handicap, both teams to score): the best price among *your* bookmakers, Pinnacle's price, the fair price (Pinnacle with its margin removed) and the edge (price × fair probability − 1).
  - Your open legs on the match get the same edge at the odds you took. Each price shows when it last moved, and prices that haven't moved in over 24 hours are flagged.
  - "Use as hedge candidate" opens the Hedge optimizer pre-filled at that price.
- **Model Lab**: how good the goals model has been on past seasons, from a backtest you run yourself.
  - Its log loss and Brier score next to a naive guess and the bookmakers' closing odds, on the same matches, with 95% intervals.
  - A calibration chart, a check of the in-play numbers at half-time, and the grid of settings that was tried.
  - The machine-learning model's test: does looking at shots predict better than past scores alone?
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

### Probabilities: from goals to dollars

Every source ends in the same thing: a table with the probability of every score from 0-0 to 10-10. It is built from the goals each side is expected to score, $\lambda$ (home) and $\mu$ (away), as two Poisson distributions. The **Dixon-Coles** correction $\rho$ then adjusts 0-0, 1-0, 0-1 and 1-1, which plain Poisson gets slightly wrong. $\rho$ is limited so that no cell can go negative, and the small probability of scores above 10 is shared out over the table.

- **Model:** the [regression with shots](#machine-learning-do-shots-say-more-than-goals), which works out $\lambda$ and $\mu$ from past goals, shots, shots on target and corners. Until you've trained it, or for a league without shots in its files, the goals model below is used on its own, and the page says so next to the match.
- **Goals model** (one per league). It is the fallback, the main input of the regression, and the source of $\rho$ for all three:

  $$\log \lambda = c + \text{home} + \text{attack}_{h} - \text{defence}_{a}, \qquad \log \mu = c + \text{attack}_{a} - \text{defence}_{h}$$

  It is fitted by weighted maximum likelihood. Older matches count less (a match loses half its weight in about a year), and a small penalty pulls teams with few matches towards average. Teams with fewer than 20 weighted matches, such as newly promoted ones, are flagged.
- **Market-implied:** Pinnacle's 1X2 and over/under 2.5 prices with the margin removed, solved for the $\lambda$ and $\mu$ that reproduce them. If 2.5 isn't complete, the nearest complete half-goal line is used; with no line at all, 1X2 only. The page shows which line was used, how old the prices are, and warns when the fit is poor.

A scenario's probability is the sum of its scores' probabilities in each match, multiplied across matches and custom events. **That treats them as independent**, which is a simplification, above all for an event in one of the same matches ("Smith to score" is likelier when their team scores three). Expected P/L is each scenario's P/L times its probability, added up.

The market comes first when it's available, because it is still clearly more accurate than the model ([results](#machine-learning-results)).

All of these describe a match *before* kick-off, so a match that has started needs a live score (below). The kick-off time comes from the linked OddsPapi fixture. Without one, a match dated before today (your computer's date) counts as started, and a match dated today is allowed with a warning.

### In-play: the goals still to come

For a match under way, the pre-match $\lambda$ and $\mu$ are scaled by $s$, the share of a match's goals that usually comes after this point, and the current score is added:

$$\text{final home goals} = \text{now} + \text{Poisson}(\lambda s), \qquad \text{final away goals} = \text{now} + \text{Poisson}(\mu s)$$

Goals are spread evenly within each half, with the first half counted as 45 + 3 minutes and the second as 45 plus the added time you expect. The second half gets more goals than the first: the first half's share is measured per league from the half-time scores when the model is fitted, with 45% as the fallback. That's also why you enter the half as well as the minute: 45+2 and the 47th minute are different moments. $\rho$ is 0 here, because it corrects whole matches counted from 0-0.

For example, with $\lambda = 1.6$, $\mu = 1.2$ and a share of 45%, a team leading 1-0 at home after 60 minutes has $s = 0.385$ and wins 77.3% of the time before the adjustment below, and 74.6% with it.

**Adjusting for who is ahead.** Teams that trail score a little more than their normal rate after half-time, and level and leading teams a little less. So each team's remaining goals, $\lambda s$ or $\mu s$, are multiplied by a number for its lead now: behind by 2+, behind by 1, level, ahead by 1 or ahead by 2+. The five numbers are actual divided by expected second-half goals, measured on the tuning seasons, and are listed in `app/core/in_play.py`. In the first half the effect is phased in along a straight line, from none at kick-off to all of it at the end of the half. It was measured and tested at half-time only, so every other minute is an assumption. It's switched on (`ADJUST_FOR_LEAD = True`) because it passed the backtest's exam (see [Results](#results)), and the pages say so next to the in-play numbers. Pre-match numbers never use it.

**Limits**
- It knows the score and the clock, nothing else. After a red card, set the match to Off.
- Even with the adjustment, leading teams may still be somewhat overrated.
- The regression with shots was tested before kick-off only. Together with the in-play adjustment it hasn't been tested: the exam approved the adjustment with the goals model and with Pinnacle's odds.
- It covers 90 minutes plus added time, not extra time.
- The minute doesn't tick on by itself, because a goal may have gone in since you entered it.
- Only odds fetched before kick-off are used, and none are fetched after it. If the kick-off is moved to a later time, a live score you entered is ignored.
- The optimizer refuses a hedge that's already decided at the current score, because it would look like free money. Type the odds on offer now, not the pre-match ones.

### Backtest: scoring the model honestly

The backtest walks forward through past seasons. For each match date it fits the model on matches strictly before that date, predicts that date's matches, and moves on. The first-half share and the simple baselines follow the same rule. A team with no earlier matches is predicted as league average rather than skipped.

**Two scores**, both better when lower: log loss, $-\ln$ of the probability given to what happened, and the Brier score, the squared error summed over all outcomes. Giving 50% / 30% / 20% and seeing the first outcome scores 0.6931 and 0.38.

**Compared with** a naive guess (how often each result happened in the league so far) and closing odds with the margin removed. Closing odds know the line-ups and late news, so losing to them is expected. The *share of the gap closed* says how far the model gets from the naive guess (0%) to the market (100%).

**How it's kept honest**
- **Every season has one job.** 2017/18 and 2018/19 are only learned from. 2019/20 to 2021/22 choose the settings (`tune`). 2022/23 to 2024/25 are the exam. Newer seasons are reported apart. `tune` and `second-half` never open a file after 2021/22.
- **The exam is locked.** Its settings are written down before anything is scored. Running it again with different ones is refused unless you add `--different-settings`, and the page then says so. Every run is listed with its git commit, because the lock can't see code changes. Deleting the results file removes the lock too.
- **The decision rule was fixed in advance.** Switch to the tuned settings only if, on the exam seasons, (a) the whole 95% interval of the match-result log loss difference (tuned minus original) is below 0, and (b) over/under 2.5 isn't clearly worse, meaning its whole interval isn't above 0. Otherwise keep the original settings. The rule is part of the locked settings, so changing it after an exam run is refused too. Newer seasons show the same two comparisons but don't decide anything. `tune` still chooses on match results alone.
- **So was the rule for the in-play adjustment.** The exam makes every half-time forecast twice on the same matches, without and with the adjustment, whether or not the app has it switched on. The settings are decided first. Then two forecasts vote: the goals model the app will use from then on (tuned if the settings conclusion is "switch", otherwise original) and Pinnacle's closing odds. Turn the adjustment on only if, for both, (a) the average chance given to teams leading at half-time gets closer to the share that won, and (b) the log loss isn't clearly worse. The multipliers, the phase-in and this rule are locked too. Whether the app has it switched on isn't, because the exam doesn't depend on it.
- **The original settings are the backtest's own copy.** They are what the app used when the backtest was built, and what the tuned settings have to beat. They don't follow the app, so adopting the tuned settings later changes no exam number, and the exam can still be rerun to add newer matches.
- **Everyone is scored on the same matches.** Matches with missing or implausible odds are left out for every forecast, and counted by reason. Comparing settings needs no odds, so it uses every match.
- **Intervals redraw whole weeks**, not single matches, because matches in the same week aren't independent.
- **Pinnacle's closing odds are used up to 2024/25 only.** Football-Data.co.uk reports that Pinnacle's odds in their files have been out of date since July 2025. Newer seasons are compared with the market average.

**Do leading teams score less after half-time?** Without its adjustment, the in-play code gives both teams their normal scoring rate whatever the score. `second-half` measures whether that holds. It groups each team by its own half-time state (behind by 2+, behind by 1, level, ahead by 1, ahead by 2+) and divides the goals scored after half-time by the goals expected without the adjustment. It does this twice on the same matches, starting from the goals model and from Pinnacle's closing odds, so an error in the team ratings can be told apart from an error in the in-play step. "Level" isn't a clean control: if leaders slow down, the measured first-half share rises and every prediction drops, which pushes "level" above 1. So each group is also compared with level, where that cancels out, and an "all teams" row checks the share itself. Two more tables show what became of the half-time leads (win, draw or defeat, against the chances given) and how 0-0 differs from 1-1 or higher among level matches. If trailing teams push only until they equalise, most of the leaders' missing wins become draws; if they push for the whole half, most become defeats. It always measures the unadjusted code. The adjustment's multipliers are the ratios it found with Pinnacle's odds.

**Limits**
- The backtest refits before every match date. The app is only as current as your last import and refit, so real use will be a little worse.
- The app's prior SD and 20-match limit were informed by a trial fit on all the files, including the exam seasons. No predictions were scored then, but the exam isn't perfectly untouched.
- The tuning seasons include matches played in empty stadiums.
- It measures probabilities. It doesn't simulate betting profits.

### Results

The exam was run once, on 2022/23 to 2024/25 in five leagues. These are overall scores. Brackets are 95% intervals.

**The goals model beats a naive guess, but not the closing odds.**

| Log loss (lower is better) | Match result | Over/under 2.5 |
|---|---|---|
| Naive guess | 1.0726 | 0.6888 |
| **Goals model** (original settings) | 0.9865 | 0.6763 |
| Pinnacle, closing | 0.9628 | 0.6667 |
| Market average, closing | 0.9634 | 0.6665 |
| Share of the gap to Pinnacle closed by the goals model | 78% (75% to 82%) | 56% (39% to 71%) |
| Matches | 5,330 | 5,277 |

On both markets, the 95% interval of the model's difference from the guess, and from the odds, leaves out zero. Over/under uses 53 fewer matches because Pinnacle's odds were missing or unreadable.

**The original settings stay.** The tuned settings were better on match results but worse on over/under, so they failed part (b) of the rule. Both differences are tiny, but each whole interval is on one side of zero, which is what the rule looks at. On 5,330 matches, as tuned minus original (below zero favours the tuned settings):

| | Difference in log loss | |
|---|---|---|
| Match result | −0.0012 (−0.0021 to −0.0002) | better |
| Over/under 2.5 | +0.0007 (+0.0001 to +0.0013) | worse |

**The in-play adjustment is switched on.** It passed for both forecasts that voted. Half-time forecasts of the full-time result, on 5,329 matches:

| Pre-match goals from | Log loss without | Log loss with | Difference | Leaders' chance without | Leaders' chance with | Still too high by, in points |
|---|---|---|---|---|---|---|
| Goals model | 0.8205 | 0.8172 | −0.0032 (−0.0051 to −0.0014) | 77.4% | 74.4% | +1.5 (−0.1 to +3.1) |
| Pinnacle, closing | 0.8091 | 0.8049 | −0.0042 (−0.0061 to −0.0023) | 78.0% | 75.2% | +2.3 (+0.7 to +3.9) |

"Leaders" are the teams ahead at half-time in 3,197 of those matches. They won 72.9% of them (71.4% to 74.5%).

**What these results don't show**
- **Leading teams may still be somewhat overrated**, even with the adjustment. With Pinnacle's odds the remaining error is clearly above zero. With the goals model its interval just includes zero.
- **Only half-time was tested.** At any other minute the adjustment is an assumption.
- **These seasons are now used up.** Changing the model because of these numbers and scoring it on the same seasons again would be tuning on the exam. A fair test of the next change needs matches that haven't been looked at yet.
- **The exam isn't perfectly untouched.** The original prior SD and the 20-match limit were informed by a trial fit on all the files, including the exam seasons. No predictions were scored then.

### Machine learning: do shots say more than goals?

Goals are rare, so luck blurs any rating based on them. Teams have many more shots, so shots may show sooner how strong a team is. `python -m scripts.ml` asks whether shots, shots on target and corners predict goals better than past scores alone. It passed its test on real matches (see [the results](#machine-learning-results)), so it is what the app uses as its "Model".

**Shot ratings.** Each number is divided by its league's average for that season so far, home and away teams separately, so 1.2 means "20% more than usual" however a file counts shots. Then every team gets an attack and a defence rating per statistic, fitted like the goals model but without the Dixon-Coles correction. The belief about teams is the goals model's too (average, give or take about a third). How strongly ratings are pulled towards average also depends on how noisy a statistic is, which is measured: fit once, see how far the matches scatter around the fit, divide every match's weight by that, and fit again.

**The models.** There is one row per team per match, and the target is that team's goals. The inputs are the goals model's expected goals, the three expected statistics, home or away, and how much history both teams have. No odds are used.

| Model | What it's for |
|---|---|
| Poisson regression | a weighted sum of the inputs |
| The same without the three statistics | shows whether any gain comes from the shots |
| Gradient boosting (many small decision trees) | can find bends and combinations that a sum can't |

Their expected goals go through the same score table as the goals model's, with the same $\rho$.

**How it's kept honest**
- **Nothing knows the future.** Every input is worked out from earlier matches only, also in the rows used for training. The models are retrained at the start of each month, on matches before that month. The first season only feeds the ratings.
- **`choose` builds, `test` judges.** `choose` tries 38 settings on 2019/20 to 2024/25 and never opens a later file. It picks by match-result plus over/under 2.5 log loss, and takes boosting only if it is clearly better than the regression. Its scores are flattering, because the same matches pick the model and score it.
- **The rule was fixed in advance.** On 2025/26 and later, switch from the goals model only if (a) the whole 95% interval of the match-result log loss difference is below 0, and (b) over/under 2.5 isn't clearly worse, meaning its whole interval isn't above 0.
- **The test is locked.** It saves its settings, scikit-learn's version included, before it scores anything, and refuses to run again with different ones unless you add `--different-settings`, which stays on record. It also saves its last match, and a rerun never goes past it. Otherwise every rerun would be another look at a growing test. A run that crashes costs nothing: the next one scores the same matches.

**In the app.** The app calls the same functions as the test. A test trains and refits the app on made-up files as they were before several match days, and requires the same expected goals and score tables as the test's to 9 decimals. Two things are stored in the local database, and never committed:
- **Weights** say how much each input counts. `python -m scripts.train_ml` learns them once a month, on matches before the first of the month.
- **Ratings** say how strong each team is now. Every refit works them out again, for the day of the refit or for the day after the league's newest result, whichever is later. So results from today count at once, just as the test uses Sunday's results for a Monday match.

If anything fails, nothing that was stored changes.

#### Machine learning results

**The regression with shots passed its test, so the conclusion is: switch.** The test was run once, on every match in the files from 2025/26 to December 2026, in five leagues. These are overall scores. Brackets are 95% intervals.

| Log loss (lower is better) | Match result | Over/under 2.5 |
|---|---|---|
| Goals model | 0.9898 | 0.6793 |
| Regression without shots | 0.9905 | 0.6784 |
| **Regression with shots** | 0.9849 | 0.6765 |
| Market average, closing | 0.9730 | 0.6659 |
| Matches | 2,495 | 2,496 |

| Difference in log loss (below zero favours shots) | Match result | Over/under 2.5 |
|---|---|---|
| **With shots − goals model** (this one decides) | −0.0050 (−0.0087 to −0.0012) | −0.0028 (−0.0065 to +0.0008) |
| With shots − without shots | −0.0057 (−0.0087 to −0.0025) | −0.0019 (−0.0054 to +0.0015) |
| With shots − market average | +0.0119 (+0.0078 to +0.0160) | +0.0106 (+0.0053 to +0.0158) |

The first two differences use all 2,496 matches. The log losses, and the difference from the market, leave out one match-result price with an implausible margin.

- **Match results are clearly better, over/under 2.5 isn't clearly different.** That meets both parts of the rule.
- **Shots are where the gain comes from.** On match results, the same regression without shots is clearly worse than the one with them. On over/under 2.5 the difference isn't clear.
- **The model is still clearly behind the market** on both.
- **How it was chosen:** the best of 38 settings on 10,707 matches. Boosting was clearly worse than the regression: +0.0029 (+0.0013 to +0.0044) on both log losses added up. These scores are flattering, because the same matches picked the models.

**What these results don't show**
- **Only forecasts from before kick-off were tested.** Used in play, together with the adjustment for who is ahead, the model hasn't been tested.
- **The test seasons weren't fully untouched**, as explained under Limits below.
- **These matches are now used up.** A fair test of the next change needs later ones.

**Limits**
- About one and a half seasons are few matches, so how big the gain is stays uncertain. That's what the wide intervals say.
- The test seasons weren't fully untouched. The backtest had already scored the goals model on them, and their average numbers of shots had been looked at. No model that uses shots had been scored on them.
- The test rates teams again before every match day and trains again every month. The app is only as current as your last import, refit and training, so real use will be a little worse. Missing a round of results costs far more than a refit that is a few days old. If a match is more than 14 days after the day the ratings are for, the page says so.
- A newly promoted team can't be picked until its first match is in the files. The test did predict those first matches, counting the team as average.
- Dividing by a season's average fixes the level, not the meaning. If a season didn't count blocked shots, its ratings still measure something slightly different.

## Tech stack

- **Backend:** Python, FastAPI, Pydantic, SQLAlchemy 2.0 with SQLite, NumPy, SciPy and scikit-learn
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
      markets.py      parses OddsPapi odds: best price, fair price, edge
      goals_model.py  Dixon-Coles fit and score tables
      implied_goals.py  expected goals from Pinnacle's prices
      in_play.py      score tables from the current score and minute
      probabilities.py  scenario probabilities, expected P/L, distribution
      team_names.py   suggests which league team a name means
      scoring.py      log loss, Brier, calibration, bootstrap intervals
      backtest.py     walk-forward predictions of past matches
      backtest_report.py  compares the forecasts and returns totals
      second_half.py  goals after half-time by half-time state (a measurement)
      match_stats.py  gaps and odd values in the files' match statistics
      shot_ratings.py  team ratings from shots, shots on target and corners
      shots_model.py  the model the app uses: its inputs, one day's ratings, its prediction
      ml_model.py     machine-learning models of goals, retrained month by month
      ml_report.py    chooses between them, and the rule for switching
    data/          the OddsPapi client (the only code that talks to it) and its caching,
                   the Football-Data file readers, fitted models, live scores, each match's source,
                   the results files of the backtest and the machine-learning model, and their locks
    api/           thin FastAPI routes (bet slip, exposure, optimizer, markets, probabilities, model lab, calculator)
    models.py      SQLAlchemy tables: matches, bets, legs (money in cents), OddsPapi cache,
                   fitted models, probability settings, live scores
  scripts/         import_football_data.py, train_ml.py, fit_models.py, backtest.py,
                   check_match_stats.py, ml.py,
                   and capture_oddspapi.py (a one-off sample capture; its output is git-ignored)
  tests/           pytest + Hypothesis
frontend/
  src/
    pages/         Bet Slip, Exposure, Hedge, Markets, Model Lab, Calculator
    components/    forms, bet cards, scenario tables, price tables, probability panel, charts
```

## Running it locally

You need Python 3.12 or newer (scikit-learn 1.10 requires it; tested on 3.14) and a current Node.js LTS.

**Backend** (http://localhost:8000):

```bash
cd backend
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

The interactive API docs are at **http://localhost:8000/docs**. Data is stored in `backend/counterpress.db`, wherever you start the server from. Set `COUNTERPRESS_DB_URL` to use a different database.

**Frontend** (http://localhost:5173):

```bash
cd frontend
npm install
npm run dev
```

Vite proxies `/api` to the backend, so the browser only ever talks to `localhost:5173`.

### Live prices (optional)

The Markets tab uses [OddsPapi](https://oddspapi.io). Everything else works without it; until a key is set, the Markets tab shows how to set one up.

1. Get an API key from OddsPapi.
2. Create `backend/.env` containing one line (the file is git-ignored; never commit it):

   ```
   ODDSPAPI_API_KEY=your-key-here
   ```

3. Start the backend with the env file:

   ```bash
   cd backend
   uvicorn app.main:app --reload --port 8000 --env-file .env
   ```

The key stays on the server: only the backend calls OddsPapi, the browser never sees the key, and it is stripped from every error message and log line.

**Quota.** Your plan has a monthly request limit (the free plan had 250 a month at the time of writing). The Markets tab always shows how many are left. To make requests last:

- Checking the quota is free, and it is checked before every request that counts.
- Counterpress refuses a request that would leave fewer than 10, so you keep a reserve.
- Odds are only fetched when you click **Fetch odds** (1 request). Clicking again within 5 minutes, with the same bookmakers, reuses the last fetch for free.
- Fixture lists are kept for 12 hours and market definitions for 30 days.

**Data terms.** OddsPapi's terms don't allow redistributing their data. Prices are stored only in your local, git-ignored database, and no OddsPapi data is committed to this repository: the tests use hand-written data with made-up prices.

### Match data for score probabilities

The models learn from historical results and match statistics from [Football-Data.co.uk](https://www.football-data.co.uk): the Premier League, La Liga, Serie A, Bundesliga and Ligue 1, last 10 seasons. Their terms make the data available to private individuals for league match prediction, not for commercial use. So you download the files yourself, by hand, and they are never committed (`backend/data/football_data/` is git-ignored). Counterpress has no downloader for their site.

1. On each country's page ([England](https://www.football-data.co.uk/englandm.php), [Spain](https://www.football-data.co.uk/spainm.php), [Italy](https://www.football-data.co.uk/italym.php), [Germany](https://www.football-data.co.uk/germanym.php), [France](https://www.football-data.co.uk/francem.php)), click the top-division link under each season you want, and save the files in the repo root (the folder containing `backend/` and `frontend/`). Your browser names repeats `E0 (1).csv`, `E0 (2).csv` and so on; that's fine. `.csv` files in the repo root are git-ignored.
2. Import them (no network requests; the season is read from the match dates, not the file name):

   ```bash
   cd backend
   python scripts/import_football_data.py --dry-run   # see what it would import
   python scripts/import_football_data.py             # import, leaving the originals in place
   python scripts/import_football_data.py --move      # or: import, then delete each imported original
   ```

   It looks only at the top level of the repo root, not subfolders; use `--source DIR` for another folder. `--move` deletes only files imported in that run, never skipped ones. It copies each file to `backend/data/football_data/<season>/<league>.csv`, explains every file it skips, and lists which of the 50 league/season files are still missing. Import again whenever you download a newer copy of the current season.

3. Train the model, **once a month**. It takes a few minutes on a recent laptop, using most of its cores, and refits at the end:

   ```bash
   python -m scripts.train_ml
   ```

   It needs every season from 2017/18 on in all five leagues, like the test did. Only the newest season may still be missing for a league that hasn't started. The Exposure and Hedge pages remind you when training is due, but only if there are new matches from before this month to learn from. They count those at the last refit.

4. Refit after **every import** in between (or use the **Refit** button on the Exposure and Hedge pages). It takes a few seconds:

   ```bash
   python -m scripts.fit_models
   ```

   This rates the teams with the newest results and leaves the weights alone. It works without step 3 too, and then the app uses the goals model. If one league's file can't be used, for example because a result is dated in the future, the message names it and all leagues keep what they had.

For this, only dates, teams, goals, shots, shots on target and corners are read. The odds are read only by the backtest and by `scripts.ml`. Football-Data has no Champions League files, so Champions League matches use prices from the Markets tab only.

### Backtest (optional)

Needs the files above for 2017/18 to 2024/25, all five leagues; newer seasons are added if you have them. From `backend/`, in this order:

```bash
python -m scripts.backtest check   # counts gaps in the files; no predictions or scores
python -m scripts.backtest tune    # tries 25 settings on 2019/20 to 2021/22
python -m scripts.backtest exam    # scores the app's and the tuned settings on 2022/23 to 2024/25
```

At any time, on the tuning seasons only:

```bash
python -m scripts.backtest second-half   # goals and results after half-time by half-time score; prints, saves nothing
```

To see how complete the match statistics in the files are (shots, corners, cards), at any time:

```bash
python -m scripts.check_match_stats   # counts gaps and odd values, compares seasons; prints, saves nothing
```

It never looks at goals from 2025/26 on, because those seasons were kept for the machine-learning test.

`tune` and `exam` use most of your processor's cores and should take a few minutes at most. The results appear on the Model Lab tab. They hold totals only (no matches, odds or team ratings) and stay in `backend/data/backtest_results.json`, which is git-ignored. After importing newer results you can run `exam` again with the same settings to extend the newer seasons. The backtest never changes the app's own settings.

### Machine-learning test (optional)

This is how the model was chosen and tested. Using it in the app doesn't need these commands, and they change nothing in the app. They need the same files as the backtest, and `test` also those from 2025/26 on. From `backend/`:

```bash
python -m scripts.ml choose   # tries 38 settings on 2019/20 to 2024/25 and saves the best model's settings
python -m scripts.ml test     # scores that model ONCE on 2025/26 and later
```

`choose` should take 4 to 7 minutes on a recent laptop and `test` 1 to 2, using most of its cores. They print their results and save totals in `backend/data/ml_results.json`, which is git-ignored. The Model Lab tab shows them. Deleting that file removes the test's lock too. If `test` says that another version of scikit-learn is installed, install the one it names: a different version could train slightly different models.

## Tests

```bash
cd backend && pytest                       # about 750 tests, including property-based tests
cd frontend && npx tsc -b && npm run lint  # type-check and lint
```

The testing approach is to **check clever code against a brute-force version of itself**:

- **Exposure grouping:** a Hypothesis test generates random bets (all markets, quarter lines, parlays, finished matches, custom events with differently spelled descriptions). It compares the grouped scenarios against a brute force that loops over every raw score with no grouping. Worst case, best case and the set of totals must match.
- **Optimizer:** the LP is cross-checked against the closed-form hedge calculator. For one bet against its exact opposite, "Protect me" must equal the full hedge and "Guarantee at least" must equal `hedge_for_floor`, to the cent. A property test also checks that the LP's worst case is never beaten by a grid search over stakes in \$0.50 steps.
- **Probabilities:** the goals model is fitted on simulated seasons with known strengths and must recover them, and its gradient is checked against finite differences. The market solver must recover the expected goals that generated its input. Scenario probabilities must sum to 1, and expected P/L must match a brute-force sum over raw scores, before kick-off and from a live score. No real results are used in any test.
- **Backtest:** rewriting every result from a given day on must not change any prediction up to and including that day. On simulated leagues, the true probabilities must beat the model and the model must beat the naive guess. Bootstrap intervals are compared with redrawing the weeks one by one. In a simulated league where leading teams score 0.8 times as much after half-time, the measurement must find about 0.8, and about 1 where the score has no effect.
- **Machine learning:** in simulated leagues where shots reveal how strong a team is, the regression with shots must clearly beat the one without, and where shots are only a habit it must not. Rewriting every goal and statistic from a given day on must not change any forecast up to and including that day, and multiplying a season's shots by a constant must change nothing at all. The rule and the lock are tested in every combination, and a test that crashes must be able to finish on the same matches. The app's forecasts must equal the test's to 9 decimals, including for a promoted team, a match without statistics in the history, the first days of a season and the first day of a month. A refit or training that fails halfway must leave every stored number as it was.
- **No network in tests:** the OddsPapi client takes the function that performs HTTP requests as a parameter, so tests pass in a fake. That also lets them check that a fake API key never appears in any response or log line, even when an error message contains the full URL.
- **No silent changes:** a golden-file test pins the exposure output to what it was before the optimizer refactor (the newer `probability` block is left out of the comparison).

## Roadmap

- **Hedge timing:** reinforcement learning to explore *when* to hedge during a match, not just how much.

## Disclaimer

Counterpress is for learning and analysis only. It is **not financial or betting advice**, it doesn't place bets, and nothing here makes betting profitable. Gambling laws and age limits apply where you live (in Arizona, for example, you must be 21 or older to bet on sports).

If gambling stops being fun, help is available:

- **Arizona:** call **1-800-NEXT-STEP** or text **NEXTSTEP** to **53342** ([problemgambling.az.gov](https://problemgambling.az.gov))
- **National:** call **1-800-522-4700**, the National Problem Gambling Helpline ([ncpgambling.org](https://www.ncpgambling.org))

## License

[MIT](LICENSE)
