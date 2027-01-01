# QueueLab

How much does a **100 ms feed delay** change a liquidity forecast? QueueLab replays the same synthetic order book for two observers. Both predict whether at least half the displayed shares at the starting bid will disappear within 30 seconds. Only the information available at the cutoff changes.

[Try the five-study demo](https://belowalo.github.io/QueueLab-demo/) · [Download the offline dashboard](https://github.com/belowalo/QueueLab/releases/download/v1.1.0/QueueLab-v1.1.0.zip) · [Methods](docs/methods.md) · [Data quality](docs/data-quality.md) · [Release notes](CHANGELOG.md)

## What changed in the replay?

At minute 303, the delayed observer misses an update just before the cutoff. The estimated chance of depth loss rises from **23.4% to 48.2%**. More than half the shares remain at the original bid.

| Forecast | Brier score over 100 synthetic minutes |
| --- | ---: |
| Training event rate | 0.2441 |
| Learned forecast | 0.2263 |
| Calibrated forecast | 0.2284 |
| Same calibrated forecast, 100 ms late | 0.2475 |

Lower scores mean smaller probability errors. On this generated example, calibration slightly increased error and the delay erased the advantage over a constant forecast. The generator deliberately places updates near the cutoff. [Inspect the underlying forecasts](sample.js).

![QueueLab fictional replay at minute 303. The clean and delayed forecasts differ while the original bid retains more than half its size.](assets/preview.png)

## Try the replay in one minute

Download and extract the offline dashboard or the repository, then open **index.html** in a browser. Keep the files together. The dashboard works offline without a server or Python. GitHub's file preview displays the source.

1. Focus the slider and use the arrow keys to move from minute **300** to **303**.
2. Compare the two probabilities. The delayed observer misses a size change at 29.950 seconds.
3. Check the original bid just before second 60, even if a better bid has appeared. The event occurs when half or less of the original displayed quantity remains.

## Reproduce the example

Use CPython 3.13 from the extracted repository root. The commands below use only the standard library.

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

## Synthetic transfer bench · v1.1.0

Open [the interactive comparison](transfer/index.html) offline. Switch between aligned, diverse and adverse sources. Start with **Single minus matched** to hold training size fixed. Then compare matched with full to see what additional rows change. The fifth target is invented and generated after every fit. This separate simulation supplies no missing observations to the coverage exercise.

The bundled [world scores](transfer/worlds.csv) and [chart data](transfer/results.js) need no installation. The standard-library tests independently recompute the nine paired means and intervals. Optional regeneration uses CPython 3.13 with NumPy 2.3.2, SciPy 1.16.1 and scikit-learn 1.7.1. In an isolated environment with those packages available, run from the repository root:

~~~sh
python -B transfer/generate.py --check
python -B transfer/generate.py
python -B -m unittest -v
~~~

The first command reruns all 100 worlds and checks the saved numbers before any overwrite. The second replaces both fictional files. Refresh the viewer afterward. Numerical libraries and platform differences can affect the final digits. To prepare dependencies offline from an existing compatible wheel collection, run `python -m pip install --no-index --find-links wheels -r transfer/requirements.txt` with that collection in a wheels folder.

Interpret the nine intervals descriptively. Scenarios share random draws within each seed, and there is no multiplicity adjustment. Tiny effects can be sensitive to solver tolerance. The full pool changes sample composition along with size, so the matched versus full contrast cannot isolate a benefit from more rows alone.

## Research code

The [source modules](src/queuelab/) cover ingestion, order-book reconstruction and replay. The [research scripts](research/) and [research tests](tests/) are separate from the self-contained examples above. Some require additional dependencies or inputs outside this repository. The automated checks cover the offline edition.

## Research boundaries

The broader research design concerns displayed liquidity on the Warsaw Stock Exchange. The private study, market observations, fitted artifacts and empirical findings stay outside this release. The runnable examples use invented events. They omit trading phases, feed gaps, queue priority and execution mechanics. Displayed depth loss alone cannot establish a fill or trading profit.

Background reference · Adam Marszałek (2023), [WSELOB-2017, Mendeley Data V1](https://doi.org/10.17632/3g4mhdp899.1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The attribution applies to the referenced dataset.
