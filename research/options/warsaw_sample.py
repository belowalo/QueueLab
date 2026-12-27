"""Check the PEKAO schema. Adam Marszałek, WSELOB-2017 V1, CC BY 4.0.
https://doi.org/10.17632/3g4mhdp899.1 · https://creativecommons.org/licenses/by/4.0/
Local copies are unchanged. Only metadata and derived diagnostics are reported.
"""
import hashlib
from pathlib import Path
import requests

BASE = 'https://data.mendeley.com/public-api/datasets/3g4mhdp899/'
ROOT = Path(__file__).resolve().parents[2] / 'private/runs/07'

def api(path):
    response = requests.get(BASE + path, headers={'Accept':'application/vnd.mendeley-public-dataset.1+json'}, timeout=25)
    response.raise_for_status()
    return response.json()

def acquire():
    ROOT.mkdir(exist_ok=True, parents=True)
    for folder in api('folders/1'):
        files = api('files?folder_id=' + folder['id'] + '&version=1')
        entry = next(f for f in files if f['filename'].startswith('PEKAO_'))
        details = entry['content_details']
        path = ROOT / Path(entry['filename']).name
        stage = path.with_suffix('.part')
        source = path if path.exists() else stage
        if source == stage:
            with requests.get(details['download_url'], stream=True, timeout=60) as response:
                response.raise_for_status()
                with stage.open('wb') as out:
                    for chunk in response.iter_content(262144):
                        out.write(chunk)
        with source.open('rb') as data:
            digest = hashlib.file_digest(data,'sha256').hexdigest()
        if digest != details['sha256_hash']:
            raise ValueError('Checksum mismatch for ' + source.name)
        if source == stage:
            stage.replace(path)
        print(path.name, path.stat().st_size, digest, flush=True)

if __name__ == '__main__':
    acquire()
