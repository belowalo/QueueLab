# QueueLab

**Can a 100 ms delay change a forecast when the outcome stays fixed?** QueueLab replays a fictional limit order book twice. One observer sees a late change in order size. The other receives the same feed 100 milliseconds late. Both must forecast the probability of losing half or more of the displayed depth at the original bid.

[Try the five-study demo](https://belowalo.github.io/QueueLab-demo/) · [Download the offline dashboard](https://github.com/belowalo/QueueLab/releases/download/v1.0.0/QueueLab-v1.0.0.zip) · [Methods](docs/methods.md) · [Data quality](docs/data-quality.md) · [Release notes](CHANGELOG.md)

![QueueLab fictional replay at minute 303. The clean and delayed forecasts differ while the original bid retains more than half its size.](assets/preview.png)

## Try the replay in one minute

Download and extract the offline dashboard or the repository, then open **index.html** in a browser. Keep the files together. The dashboard works offline without a server or Python. GitHub's file preview displays the source.

1. Focus the slider and use the arrow keys to move from minute **300** to **303**.
2. Compare the two probabilities. The delayed observer misses a size change at 29.950 seconds.
3. Check the original bid just before second 60, even if a better bid has appeared. The event occurs when half or less of the original displayed quantity remains.

The scorecard averages squared probability errors across 100 evaluation minutes. Lower Brier is better. On this generated tape, calibration increases error slightly. A correction estimated on just 60 minutes can overshoot. The generator deliberately places updates near the cutoff, so these numbers describe the exercise alone.

## Reproduce the example

Use CPython 3.13 from the extracted repository root. Everything runs with the standard library.

~~~sh
python -B lab.py --check
python -B paired.py
python -B study5.py
python -B -m unittest -v
~~~

| Entry point | What to inspect |
| --- | --- |
| [lab.py](lab.py) | Seed 42 generates 400 independent minutes. Fit on 240, calibrate on 60, score on 100. Run without the check flag to rebuild [sample.js](sample.js). |
| [paired.py](paired.py) | In a separate fictional session series, compare squared errors on the same observations and examine uncertainty with a circular block bootstrap. |
| [study5.py](study5.py) | Investigate how gaps in source coverage can prevent a transfer comparison before testing begins. |
| [Five-study viewer](demo/Warsaw-five-fictional/index.html) | Explore the research questions with separate fictional teaching examples. |
| [replay.py](replay.py) | Earlier standalone exercise with its own 300/100 split. The dashboard uses lab.py. |

## Research code

The [source modules](src/queuelab/) cover ingestion, order-book reconstruction and replay. The [research scripts](research/) and [research tests](tests/) are separate from the self-contained examples above. Some require additional dependencies or inputs outside this repository. The automated checks cover the offline edition.

## Research boundaries

The broader research design concerns displayed liquidity on the Warsaw Stock Exchange. The private study, market observations, fitted artifacts and empirical findings stay outside this release. The runnable examples use invented events. They omit trading phases, feed gaps, queue priority and execution mechanics. Displayed depth loss alone cannot establish a fill or trading profit.

Background reference · Adam Marszałek (2023), [WSELOB-2017, Mendeley Data V1](https://doi.org/10.17632/3g4mhdp899.1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The attribution applies to the referenced dataset.
