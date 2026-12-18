"""Integration tests using the exact frozen artifacts and the Streamlit application."""
import hashlib
import json
from pathlib import Path

import torch
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def test_frozen_artifact_integrity():
    summary = json.loads((ROOT / 'results/v2/test/summary.json').read_text())
    data = ROOT / 'data/clean_v2'
    manifest = json.loads((data / 'manifest.json').read_text())
    assert manifest['hashes'] == summary['hashes']
    for name, expected in summary['hashes'].items():
        assert sha256(data / name) == expected
    for kind in ('baseline', 'hierarchical'):
        assert sha256(ROOT / 'runs' / kind / 'best.pt') == summary[kind]['checkpoint_sha256']
    movies = [set(v) for v in manifest['movies'].values()]
    assert sum(map(len, movies)) == len(set.union(*movies))


def app():
    torch.set_num_threads(min(4, torch.get_num_threads()))
    at = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=180).run()
    assert not at.exception and not at.error
    return at


def widget(widgets, label):
    return next(w for w in widgets if w.label == label)


def test_demo_side_by_side_runs_real_inference():
    at = app()
    widget(at.checkbox, 'Compare both models side by side').check()
    widget(at.slider, 'Number of generated lines').set_value(4)
    widget(at.slider, 'Candidates per line (reranking)').set_value(4)
    widget(at.button, 'Generate scene').click().run()
    assert not at.exception and not at.error
    headers = {h.value for h in at.subheader}
    assert 'Hierarchical Transformer (proposed)' in headers
    assert 'Baseline Transformer (flat)' in headers
    scenes = [m.value for m in at.markdown if '<div class="screenplay">' in m.value]
    assert len(scenes) == 2
    assert all(s.count('class="line') == 5 for s in scenes)
    assert all('unit seven' in s and 'vega' in s for s in scenes)


def test_demo_rejects_empty_opening():
    at = app()
    widget(at.text_input, 'Opening line (spoken by character 1)').set_value('')
    widget(at.button, 'Generate scene').click().run()
    assert not at.exception and not at.error
    assert any('opening line' in w.value for w in at.warning)


def test_demo_rejects_duplicate_names():
    at = app()
    names = [w for w in at.text_input if w.label == 'Name']
    names[1].set_value(names[0].value)
    widget(at.button, 'Generate scene').click().run()
    assert not at.exception and not at.error
    assert any('different names' in w.value for w in at.warning)


def test_classroom_comedy_preset():
    at = app()
    widget(at.selectbox, 'Start from an example').select('Comedy: roommates').run()
    assert not at.exception and not at.error
    widget(at.checkbox, 'Compare both models side by side').check()
    widget(at.slider, 'Number of generated lines').set_value(2)
    widget(at.slider, 'Candidates per line (reranking)').set_value(8)
    widget(at.button, 'Generate scene').click().run()
    assert not at.exception and not at.error
    scenes = [m.value for m in at.markdown if '<div class="screenplay">' in m.value]
    assert len(scenes) == 2 and all(s.count('class="line') == 3 for s in scenes)
    assert all('birthday cake' in s and 'kate' in s and 'max' in s for s in scenes)
