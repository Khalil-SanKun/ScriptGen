"""Fast read-only preflight before submission or classroom demonstration."""
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data/clean_v2'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def verify():
    manifest = read(DATA / 'manifest.json')
    evidence = read(ROOT / 'results/v2/test/summary.json')
    assert evidence['hashes'] == manifest['hashes']
    for name, expected in manifest['hashes'].items():
        assert sha(DATA / name) == expected, name
    for name, expected in manifest['raw_hashes'].items():
        assert sha(ROOT / 'data/cornell movie-dialogs corpus' / name) == expected, name
    groups = [set(ids) for ids in manifest['movies'].values()]
    assert sum(map(len, groups)) == len(set.union(*groups))
    for kind in ('baseline', 'hierarchical'):
        run = ROOT / 'runs' / kind
        assert sha(run / 'best.pt') == evidence[kind]['checkpoint_sha256'], kind
        assert read(run / 'config.json') == evidence['training'][kind]['config']
        with (run / 'history.csv').open(newline='') as f:
            history = list(csv.DictReader(f))
        assert [int(r['epoch']) for r in history] == list(range(1, 13))
        best = min(history, key=lambda row: float(row['val_nll']))
        assert int(best['epoch']) == int(evidence['training'][kind]['best_epoch']['epoch'])
        assert math.isclose(float(best['val_ppl']), evidence['training'][kind]['best_epoch']['val_ppl'])
    notebook_names = ['01_Data_Preprocessing', '02_Model_Architecture', '03_Model_Training', '04_Evaluation_and_Generation']
    for name in notebook_names:
        notebook = read(ROOT / 'notebooks' / (name + '.ipynb'))
        cells = [c for c in notebook['cells'] if c['cell_type'] == 'code']
        assert cells and all(c.get('execution_count') is not None for c in cells), name
        assert all(o['output_type'] != 'error' for c in cells for o in c.get('outputs', [])), name
        assert any(c.get('outputs') for c in cells), name
        assert (ROOT / 'notebooks/html' / (name + '.html')).is_file(), name
    print('PASS: raw corpus, processed data, movie splits, checkpoint hashes, histories and four executed notebooks with HTML views.')
    print('For real model and Streamlit integration tests, run: python -m pytest -q tests')


if __name__ == '__main__':
    verify()
