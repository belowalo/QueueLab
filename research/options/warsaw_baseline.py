"""Six-session exploratory comparison. See coordination/decisions/baseline.md.

Adam Marszałek (2023), WSELOB-2017 v1, https://doi.org/10.17632/3g4mhdp899.1
CC BY 4.0 https://creativecommons.org/licenses/by/4.0/
Derived features are reflected by side, fitted with logistic regression and scored by date.
"""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
from queuelab.warsaw_targets import DAYS, KEY, VIEWS


def orient(frame):
    """Convert the book into one view per side, with price measured in spread units of 0.0001 PLN."""
    ask = frame.side.eq('ask')
    sign = np.where(ask, -1, 1)
    columns = {'is_ask': ask.astype(int)}
    best = frame.bid_1_price.where(~ask, frame.ask_1_price)
    for name in VIEWS['order_aware']:
        value = frame[name]
        if name.startswith(('bid_', 'ask_')):
            other = ('ask_' if name.startswith('bid_') else 'bid_') + name[4:]
            value = value.where(~ask, frame[other])
            if name.endswith('_price'):
                value = (value - best) * sign
        elif name.startswith('imbalance'):
            value = value * sign
        columns[name] = value
    return pd.DataFrame(columns, index=frame.index)


def aligned(features, labels):
    keys = list(KEY)
    data = features.merge(labels[keys + ['depth_loss']], on=keys, how='outer',
                          validate='one_to_one', indicator=True)
    if not data['_merge'].eq('both').all():
        raise ValueError('Unpaired keys')
    return data.sort_values(keys).dropna(subset=['depth_loss']).reset_index(drop=True)


def report(y, probabilities):
    bands = []
    for left in range(10):
        selected = np.minimum((probabilities * 10).astype(int), 9) == left
        if selected.any():
            bands.append(dict(lower=left/10, n=int(selected.sum()),
                              predicted=float(probabilities[selected].mean()),
                              observed=float(y[selected].mean())))
    return dict(brier=float(brier_score_loss(y, probabilities)),
                ap=float(average_precision_score(y, probabilities)), bands=bands)


def score(panel, output):
    manifest = json.loads((panel/'manifest.json').read_text(encoding='utf8'))
    for name in ('features.csv', 'labels.csv'):
        digest = hashlib.sha256((panel/name).read_bytes()).hexdigest()
        if digest != manifest['file_sha256'][name]:
            raise ValueError(f'Changed export: {name}')
    features = pd.read_csv(panel/'features.csv', dtype={'day':str})
    labels = pd.read_csv(panel/'labels.csv', dtype={'day':str})
    if sorted(features.day.unique()) != list(DAYS) or len(features) != 7200:
        raise ValueError('Expected only the six pilot dates and 7200 keys')
    data = aligned(features, labels)
    pd.testing.assert_frame_equal(data, aligned(features, labels.sample(frac=1, random_state=41)))
    inputs = orient(data)
    target = data.depth_loss.to_numpy(dtype=int)
    views = {name: ['is_ask', *cols] if cols else [] for name,cols in VIEWS.items()}
    records = []
    folds = {}
    for day in DAYS[3:]:
        train = data.day.lt(day).to_numpy()
        test = data.day.eq(day).to_numpy()
        truth = target[test]
        predictions = data.loc[test, list(KEY)].copy()
        metrics = {}
        for name, columns in views.items():
            if columns:
                fit = make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True),
                                    StandardScaler(), LogisticRegression(max_iter=2000, C=1))
                fit.fit(inputs.loc[train, columns], target[train])
                probs = fit.predict_proba(inputs.loc[test, columns])[:, 1]
            else:
                probs = np.full(len(truth), target[train].mean())
            predictions[name] = probs
            metrics[name] = report(truth, probs)
        records.append(predictions)
        folds[day] = dict(training=int(train.sum()), n=len(truth), positives=int(truth.sum()),
                          prevalence=float(truth.mean()), metrics=metrics)
        print(day, len(truth), int(truth.sum()), {k:round(v['brier'],6) for k,v in metrics.items()})
    contrasts = {}
    for name in ('aggregate', 'aggregate_with_count'):
        contrasts[name] = float(np.mean([fold['metrics'][name]['brier'] -
                                         fold['metrics']['order_aware']['brier'] for fold in folds.values()]))
    print('Brier gain by adding order features',contrasts)
    result = dict(source=manifest['source'], inputs=manifest['file_sha256'], views=views,
                  excluded=len(features)-len(data), dates=folds, mean_gain=contrasts)
    output.mkdir(parents=True, exist_ok=True)
    pd.concat(records).to_csv(output/'predictions.csv', index=False)
    (output/'metrics.json').write_text(json.dumps(result, indent=2, allow_nan=False),encoding='utf8')


if __name__ == '__main__':
    score(ROOT/'private/runs/07C/panel', ROOT/'private/runs/07-baseline')

