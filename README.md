# Test-time compute: when many tries beat a bigger model

Extra computing can make a language model better in two ways. One is to train a bigger model and let it answer each question once. The other is to keep the model small and let it try each question many times. This code uses a small made-up model of the problem to work out which plan wins, and when.

The code does five things:

1. **Counts** how many tries a problem needs, and how a whole set of problems behaves.
2. **Tests** two ways of choosing one answer from many: voting and scoring.
3. **Compares** the tries a small model needs with the tries it can afford.
4. **Finds** the crossover, where the better choice changes.
5. **Draws** a map of model size against tokens, to show the best way to spend a budget.

Blog post: [When Thinking Longer Beats Training Bigger: The Economics of Test-Time Compute](https://neelesh-gupta.github.io/neeleshgupta.github.io/blog/2026/test-time-compute-economics/)

## Words used here

| Word | Meaning |
|---|---|
| Try | One attempt by a model at answering a question. |
| `p` | The chance that one try is right. |
| `k` | The number of tries. |
| `lambda` | `-ln(1 - p)`, which is about `p` when `p` is small. A hard problem has a small `lambda`. |
| `N` | Model size. The small model has `N = 1`. |
| `M` | How many times bigger the big model is. It is 10 here. |
| `gamma` | How fast skill grows with model size. It is an assumption, so several values are tried. |
| FLOP | One floating-point calculation, the unit of computing. |
| `R` | Traffic: FLOPs to serve every query once, divided by FLOPs to train (small model). |
| Token | A small piece of text that a model reads or writes. |
| Power law | A curve that is a straight line when both axes are stretched (log scale). |
| Gumbel noise | Random noise with a longer upper tail than a bell curve. |

## How it works

![Flowchart: one budget goes to a big model with one try, or to a small model with many tries](results/one_compute_budget_two_ways.png)

*An illustration. The orange path spends the budget on a bigger model that gets one try per question. The blue path spends it on a smaller model that gets many tries and then picks one answer.*

![Hand-drawn path through three questions](results/three_questions_thinking_longer.png)

*An illustration. Each yellow box is one question. The small model reaches the green box only if it can afford the tries it needs and something can pick out the right answer. Otherwise training a bigger model is the better plan.*

## What each part of the code does

All of the code is in `test_time_compute_economics.py`, in 7 parts. The notebook `test_time_compute_economics.ipynb` holds the same code with its results. Part 1 installs the packages and sets the random seed.

### Part 2: tries on single problems

Simulates an easy, a medium and a hard problem 20,000 times each, and compares the results with the formula `1 - (1 - p)^k`.

![Three curves rising toward 1 as the number of tries grows](results/success_vs_tries_easy_medium_hard.png)

*Simulated data. Green is easy, blue is medium and orange is hard. Across: the number of tries, on a stretched axis. Up: the chance that at least one try is right. The dots (simulation) sit on the lines (formula). The hard problem needs far more tries.*

**Result:** after 10 tries, the simulation and formula give 0.973 and 0.972 for the easy problem, 0.403 and 0.401 for the medium one, and 0.051 and 0.049 for the hard one. The biggest gap anywhere is 0.006.

### Part 3: a whole benchmark

Mixes 200,000 problems of different difficulty (a Gamma distribution) and measures how many are solved as the number of tries grows.

![Grey dots fall off curves while a blue dot slides slowly down](results/failure_curves_average.gif)

*An illustration, using the formulas from this part. Each grey curve is one problem. As the yellow marker moves right, the grey dots drop off the bottom because those problems are almost surely solved. The thick blue curve is the whole mix. It slides down slowly because some very hard problems remain.*

![Failure rate against tries, with both axes stretched](results/benchmark_failure_power_law.png)

*Calculated from the formulas. Grey curves are single problems and the blue line is the whole benchmark. Across: the number of tries. Up: the failure rate. On the right, blue lies on the dashed orange line, which is a power law.*

| Tries | Simulated | Formula |
|---|---|---|
| 1 | 0.070 | 0.070 |
| 10 | 0.356 | 0.356 |
| 100 | 0.705 | 0.704 |
| 1,000 | 0.880 | 0.880 |

**Result:** the slope of the tail is -0.399, against -0.4 in theory.

### Part 4: majority voting

Takes the most common answer. In one case the right answer is the most common one (35%, against 25% for the top wrong answer). In the other case the two are swapped. The other 40% of tries scatter over eight different mistakes.

![Two voting races side by side](results/majority_vote_race.gif)

*Simulated, one random run. Each line is how far ahead the right answer is as votes come in. On the left its lead drifts up. On the right the lead drifts down. The dotted slanted line is the average drift. Another run would wiggle differently.*

![Accuracy of voting against the number of votes, for two cases](results/majority_voting_accuracy_vs_votes.png)

*Simulated data. Across: the number of votes, on a stretched axis. Up: the chance that the vote picks the right answer. Blue has the right answer as the most common one, so more votes push accuracy up. Orange swaps the two, so accuracy rises a little and then falls.*

| Votes | Right answer most common | Wrong answer most common |
|---|---|---|
| 1 | 0.351 | 0.249 |
| 11 | 0.627 | 0.312 |
| 51 | 0.822 | 0.176 |
| 201 | 0.966 | 0.032 |

**Result:** at 201 votes the formula's limit on losing to the top rival is 0.184. The measured error, counting any wrong answer, is 0.034.

### Part 5: picking the top score

Gives every try a noisy score and keeps the highest. 20% of tries are right, and right answers score 1 higher on average. Three kinds of noise are compared.

![Three curves: one rising, one flat, one rising then falling](results/top_score_accuracy_three_noise_types.png)

*Simulated data. Across: the number of scored answers, on a stretched axis. Up: the chance that the top-scored answer is right. Green (equal bell-curve noise) keeps improving. Blue (equal Gumbel noise) goes flat. Orange (wrong answers 1.2 times noisier) peaks and then falls.*

| Score noise | k=10 | k=100 | k=10,000 | k=1,000,000 |
|---|---|---|---|---|
| Equal, bell-curve | 0.496 | 0.735 | 0.927 | 0.973 |
| Equal, Gumbel | 0.373 | 0.402 | 0.406 | 0.406 |
| Wrong answers 1.2 times noisier | 0.412 | 0.473 | 0.405 | 0.256 |

**Result:** the formula's ceiling for Gumbel noise is 0.405, and the simulation levels off at 0.406.

### Part 6: affordable against needed tries

Works out the tries a small model can afford for the price of a 10 times bigger model, `M + (M^2 - 1)/R`, and the tries it needs, `M^gamma`. The first formula assumes the training data grows with the model. If the data stays fixed, it is `M + (M - 1)/R`.

![Blue affordable-tries curves and orange needed-tries lines against traffic](results/affordable_vs_needed_tries.png)

*Calculated from the formulas. Across: traffic R. Up: tries per query. Solid blue assumes the training data grows with the model; dashed blue keeps it fixed. Orange shows the tries needed for three values of gamma. The small model wins where blue is above orange. The black dots mark where solid blue crosses.*

| Traffic R | Affordable tries | Wins if gamma is below (data grows) | Wins if gamma is below (data fixed) |
|---|---|---|---|
| 0.1 | 1,000.0 | 3.00 | 2.00 |
| 1 | 109.0 | 2.04 | 1.28 |
| 10 | 19.9 | 1.30 | 1.04 |
| 1,000,000 | 10.0 | 1.00 | 1.00 |

**Result:** with gamma 0.8 the small model needs 6.3 tries and always affords more than 10, so it wins at every R. With gamma 1.5 it wins while R is below 4.58. With gamma 2.0 it wins while R is below 1.10.

### Part 7: the crossover map

Adds problems that the small model can never solve (20% at `N = 1`, shrinking as the model grows) and draws size against tokens, at 1,000 tokens per try. It uses gamma 1.5.

![A blue same-cost line sinks past an orange same-accuracy line as traffic grows](results/small_vs_big_model_cost_line.gif)

*An illustration, using the formulas from this part. The orange line joins every choice with the same accuracy as the big model. The blue line joins every choice with the same cost. As traffic R grows, the small model's dot sinks below the orange line. From then on the big model wins.*

![Two maps of model size against tokens, for R = 1 and R = 10](results/model_size_vs_tokens_crossover_map.png)

*Calculated from the formulas. Each grey line joins choices with the same accuracy, which is written on it. The blue line is the same cost, the blue dot is the small model and the orange square is the big one. On the left (R = 1) the dot is above the thick orange line, so the small model wins. On the right (R = 10) it is below, so the big one wins. The green star is the most accurate choice on the same budget.*

| Traffic | Small model, many tries | Big model, one try | Best mix |
|---|---|---|---|
| R = 1 | 0.571 (109.0 tries) | 0.514 | 0.702 (size 5.8, 13.2 tries) |
| R = 10 | 0.379 (19.9 tries) | 0.514 | 0.540 (size 7.1, 2.1 tries) |

**Result:** the crossover is at R = 1.95 with the unsolvable problems and at R = 4.58 without them.

## Limits

- This is a toy model. The numbers are made up and say nothing about any real system. No real language model is run.
- Difficulty, gamma and the unsolvable share are assumptions. Changing them moves the crossover.
- The tries are independent. A long chain of thought learns from its own mistakes, which is a different mechanism.
- The checker in parts 6 and 7 is perfect. Parts 4 and 5 show how much a worse one can cost.
- Equal FLOPs are not equal time or money.

## Files

| Path | What it holds |
|---|---|
| `test_time_compute_economics.py` | All of the code, in 7 parts |
| `test_time_compute_economics.ipynb` | The same code with its results |
| `results/test_time_compute_economics_outputs.txt` | The printed results of every part |
| `results/` | The plots, animations and diagrams |
| `animations/` | The code for the three animations and the sources of the two diagrams |
| `requirements.txt` | The package versions |

## Run it

Python 3.11. All of the code takes about 25 seconds on a laptop CPU once everything is set up. The first run in a fresh setup took about a minute and a half.

```
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --output executed.ipynb test_time_compute_economics.ipynb
```

`test_time_compute_economics.py` is split into cells with `# %%` and opens as an interactive notebook in VS Code. Its first cell uses `%pip`, so plain `python` cannot run it.

To make an animation again (this also needs LaTeX):

```
manim render -qm --format gif animations/animate_failure_curves_average.py CurvesAverage
manim render -qm --format gif animations/animate_majority_vote_race.py VoteRace
manim render -qm --format gif animations/animate_small_vs_big_model_cost_line.py CostLineTilts
```
