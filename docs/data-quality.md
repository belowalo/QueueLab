# Study 5 · Can the sources support a transfer test?

[QueueLab overview](../README.md) · [Four forecast designs](methods.md)

A transfer experiment would compare one source against four on the same untouched target. Before fitting, check whether the four sources share enough dates. A different calendar in each arm would confound the source comparison with changes in market conditions.

## Reproduce the coverage check

Run from the repository root with Python and the standard library.

    python -B study5.py
    python -B -m unittest test_study5

[study5.py](../study5.py) generates fictional order messages for Ash, Birch, Cedar and Elm. The [tests](../test_study5.py) exercise the coverage rules. No external files or target observations are required.

1. Replay each session from an empty ledger. At the end of a step, compare the displayed quantity and order count reconstructed from live orders with the reported level totals.
2. Inspect the second bid. An earlier bid is still live at that price, so adding six units should yield two orders and their combined quantity. The conflicting message reports six units and one order. Both sides lose eligibility until reconciliation.
3. Count eligible keys over 600 steps and two sides. A date needs at least 1,080 keys per source. Intersect the four date sets before comparing their size with the 44-date floor.

A conflict lasting 60 steps leaves exactly 1,080 keys. One more step leaves 1,078. In the scripted conflict case each source individually qualifies on at least 46 dates, yet the five affected slots are distinct. Only 43 dates survive jointly. A missing date keeps its original position. No replacement date enters the comparison.

## What this demonstrates

The exercise isolates the consequence of incompatible totals. A mismatch alone cannot distinguish an incomplete feed, an unexpected message convention or a replay bug. The fictional ledger has one level per side and assumes all other checks pass. It cannot establish real session continuity, validate a venue decoder or measure transfer accuracy.

For a future transfer comparison, intersect dates separately within training, selection and calibration. Give each source equal mass and each usable date equal weight within source. Fit transformations using source observations only. Compare paired target forecasts with the target excluded from all fitting. Even a successful coverage check leaves open whether source diversity helps beyond extra sample size.

## Background

The distinction between individual orders and reported level totals draws on the publisher documentation for [WSELOB-2017, version 1](https://doi.org/10.17632/3g4mhdp899.1), Adam Marszałek (2023), Mendeley Data. The example uses original fictional messages and a simplified ledger. The [deposit terms](https://creativecommons.org/licenses/by/4.0/) apply to that source. No market records or publisher code are bundled here.
