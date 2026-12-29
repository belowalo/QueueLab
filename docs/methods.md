# Four tests of displayed depth

[QueueLab overview](../README.md) · [Study 5 replay investigation](data-quality.md)

These are research designs. The release implements paired evaluation on fictional sessions and a separate book reconstruction exercise. The four comparisons below require separately authorized observations and frozen models.

## One forecast, one price

Every 30 seconds from 10:00 through 14:59:30 Warsaw time, consider the bid and ask separately. Record the best price and displayed size on that side strictly before the decision. At the next 30-second boundary, measure size at the **original price**, again excluding messages tied at the boundary. The event occurs when twice the ending size is at most the starting size.

For example, a bid starts with 80 units. It falls to 20 and recovers to 41. The answer is no. An endpoint of 40 qualifies, even if a better bid appeared. A verified disappearance counts as zero. An invalid book leaves the answer unknown. This measures displayed liquidity. It cannot identify executions or cancellation motives.

## Paired comparisons

For probability p and outcome y, Brier loss is (p − y)². Subtract the right model's loss from the left model's loss **on the same instrument, session, time and side**. Average within each date first, then weight usable dates equally.

Study | Question | Left minus right | Positive values mean
---|---|---|---
1 | Does order composition add predictive information? | Count-enhanced book minus order-aware book | Order detail reduces loss
2 | Does the book improve on a constant forecast? | Training prevalence minus count-enhanced book | Book inputs reduce loss
3 | What does a stale feed cost? | Count model delayed 100 ms minus clean count model | Delay increases loss
4 | Can masked training help with few labels? | Scratch minus pretrained at 5% labels | Pretraining reduces loss

**1. Information loss.** Both logistic models see side, reflected top-five prices and sizes, imbalance, spread, counts and 30-second change at matching prices. The expanded view adds size concentration, largest share and observed-age summaries including unknown ages. Select one shared regularization strength from 0.01, 0.1 and 1 using joint mean tuning Brier. Choose the smallest within 1e−8 of the minimum. A null result applies to this representation and estimator.

**2. Liquidity fragility.** Compute the constant as the equal-date training event rate. Give it and the count model separate intercept calibration. Report raw prevalence too, since an intercept can move a constant to the calibration rate. Inspect reliability and error across coverage levels.

**3. Feed timing.** Freeze the count model. Shift both the decision and trailing flow inputs, keeping the clean outcome fixed. Compare 0, 10, 100, 500 and 1,000 ms delays. For batches of 10, 100, 500 and 1,000 ms, anchor at local midnight with zero and half-width offsets. Use only batches closed strictly before observation. Report paired coverage and common-grid sensitivity. Never fill a missing delayed view with clean data.

**4. Label efficiency.** Use the same causal encoder, eligible prefixes, paired seeds 17, 41 and 83, and nested training subsets retaining both sides. Compare 256 supervised updates with 128 masked reconstruction updates followed by 128 supervised updates. Mask three consecutive positions in twelve past tokens. Compare raw probabilities. The 25% and 100% subsets and equal-supervised-step checkpoint are descriptive.

## Chronology and uncertainty

Exclude development sessions. Use ordered venue slots 1–48 for training, 50–69 for tuning, 71–90 for calibration and 92–151 for evaluation. Purge the three intervening slots. Fit preprocessing and representation learning on training data only. Freeze model selection before fitting calibration offsets. Lock forecasts before joining outcomes.

Use scheduled hours with phase uncertainty disclosed. Check the warmup, endpoint, resets, book consistency and gaps over 180 seconds. Keep unavailable dates in place. Require 1,080 of 1,200 paired keys per date and at least 44, 18, 18 and 54 qualifying dates respectively. Report missingness for each comparison.

Resample paired daily differences in circular five-slot blocks across all 60 evaluation positions. Draw 12 blocks per replicate, retain missing positions, average finite entries and redraw empty replicates. Use 20,000 draws with seed 91703. Report two-sided percentile intervals of 95% for Study 1 and 98.75% for each secondary comparison, retaining the original four-way secondary allocation even when transfer is unavailable.

For Study 1, require the entire interval above +0.002 for practical improvement or below −0.002 for deterioration. An interval entirely inside [−0.002, +0.002] supports practical equivalence. Otherwise the result is inconclusive. Flag half-width above 0.002. Ten-slot blocks and leave-one-date checks describe sensitivity only. Regime changes and longer dependence can undermine interval coverage.

## Run the paired evaluator

From the repository root with Python 3 and the standard library

    python -B paired.py
    python -B -m unittest test_paired

[paired.py](../paired.py) creates 60 fictional sessions with 16 scheduled keys each and three absent candidate sessions. Its floor of 15 is specific to this tiny example. The mean printed first is the baseline loss minus candidate loss. The bounds illustrate the calculation and carry no market evidence.

Call daily(roster, labels, left, right, minimum=1080) with a chronological list of unique dates and three dictionaries keyed by (date, integer time, side). Include every scheduled key in labels. Use None for unknown outcomes. Omit unavailable forecasts or supply None. Check uniqueness before building dictionaries because repeated keys overwrite earlier entries. The function returns paired counts and daily differences in roster order. Dates below the floor retain counts and get None. Apply the phase-level coverage gate yourself before interpreting intervals.

Call interval(slots, block=5, draws=20000, seed=91703, alpha=0.05) on the full list of differences. The block length must divide the roster length. The function returns mean, lower endpoint, upper endpoint and empty redraw count. Use alpha=0.0125 for the secondary allocation. Python's random.Random supplies the draws. Other random generators can produce different intervals with the same seed. The [tests](../test_paired.py) cover reordered forecasts, unequal session sizes, missing slots, invalid inputs and fixed-seed answers.
