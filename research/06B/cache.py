"""Acquire first-of-month public Coinbase minute samples in original feed order."""

from datetime import datetime, timedelta
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
import time

import requests

DAYS = ('2024-01-01', '2024-02-01', '2024-03-01')
RUN = Path(__file__).resolve().parents[2] / 'private' / 'runs' / '06B'
URL = 'https://api.tardis.dev/v1/data-feeds/coinbase'
CHANNELS = ('full_snapshot', 'open', 'match', 'done', 'change', 'received')


def atomic_json(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        stream.write((json.dumps(data, indent=2, default=str) + '\n').encode())
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def fetch_minute(session, day, minute):
    filters = json.dumps([dict(channel=c, symbols=['BTC-USD']) for c in CHANNELS])
    for attempt in range(3):
        try:
            with session.get(
                URL, params=dict(filters=filters, offset=minute, **{'from': day+'T00:00:00.000Z'}),
                headers={'Accept-Encoding': 'gzip'}, timeout=(10, 45)
            ) as response:
                response.raise_for_status()
                return response.content
        except requests.HTTPError as error:
            if error.response.status_code not in (429, 500, 502, 503, 504) or attempt == 2:
                raise
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError):
            if attempt == 2:
                raise
        time.sleep(2 ** (attempt + 1))


def cache_day(session, day):
    target = RUN / f'{day}.jsonl.gz'
    manifest = RUN / f'{day}.manifest.json'
    if target.exists() and manifest.exists():
        recorded = json.loads(manifest.read_bytes())
        if sha256(target.read_bytes()).hexdigest() != recorded['gzip_sha256']:
            raise ValueError(f'Existing cache digest mismatch for {day}')
        return recorded
    metadata = []
    raw_digest = sha256()
    fd, temporary = tempfile.mkstemp(dir=RUN, suffix='.part')
    temp = Path(temporary)
    try:
        with os.fdopen(fd, 'wb') as raw, gzip.GzipFile(
            filename='', mode='wb', fileobj=raw, mtime=0, compresslevel=5
        ) as out:
            for offset in range(3):
                body = fetch_minute(session, day, offset)
                start = datetime.fromisoformat(day+'T00:00:00+00:00') + timedelta(minutes=offset)
                stop = start + timedelta(minutes=1)
                row = dict(offset=offset, events=0, disconnects=0,
                           outside_receipt_minute=0, receipt_regressions=0,
                           slice_sha256=sha256(body).hexdigest())
                previous = None
                for line in body.splitlines():
                    if not line.strip():
                        row['disconnects'] += 1
                        continue
                    receipt, payload = line.split(b' ', 1)
                    event = json.loads(payload)
                    if not isinstance(event, dict) or event['type'] not in CHANNELS:
                        raise ValueError(f'Unexpected response object for {day}, offset {offset}')
                    timestamp = datetime.fromisoformat(receipt.decode())
                    row['outside_receipt_minute'] += not start <= timestamp < stop
                    row['receipt_regressions'] += previous is not None and timestamp < previous
                    previous = timestamp
                    if not row['events']:
                        row['first_receipt'] = receipt.decode()
                        row['first_sequence'] = event['sequence']
                    row['last_receipt'] = receipt.decode()
                    row['last_sequence'] = event['sequence']
                    if event['type'] == 'full_snapshot':
                        row.setdefault('snapshots', []).append(event['sequence'])
                    row['events'] += 1
                    out.write(payload + b'\n')
                    raw_digest.update(payload + b'\n')
                if not row['events']:
                    raise ValueError(f'Empty response for {day}, offset {offset}')
                metadata.append(row)
                time.sleep(0.6)
        if not any(row.get('snapshots') for row in metadata):
            raise ValueError(f'No snapshot for {day}')
        recorded = dict(day=day, gzip_sha256=sha256(temp.read_bytes()).hexdigest(),
                        jsonl_sha256=raw_digest.hexdigest(), slices=metadata)
        temp.replace(target)
        atomic_json(manifest, recorded)
        return recorded
    finally:
        temp.unlink(missing_ok=True)


if __name__ == '__main__':
    with requests.Session() as session:
        for day in DAYS:
            result = cache_day(session, day)
            print(day, result['gzip_sha256'], sum(row['events'] for row in result['slices']), flush=True)
