# QueueLab

QueueLab investigates order-book liquidity and execution sensitivity to queue assumptions.

## Contents

`src/queuelab/` contains Python modules for ingestion, order-book reconstruction, replay, pilot work, and Warsaw book and target construction.

`demo/Warsaw-five-fictional/` contains five synthetic browser studies. Open `index.html` with local JavaScript enabled. `walkthrough.html` is readable without JavaScript.

`tests/` contains test scripts and fixtures.

## Scope

The demo uses invented orders, probabilities, and outcomes; it does not estimate model performance. Real market data and experimental results are not included.

Some tests reference research components not included in this repository. The test suite has not been verified here.
