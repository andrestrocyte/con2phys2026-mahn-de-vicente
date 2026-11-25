"""Audit saved Q12 outputs without refitting the models."""
import csv
import hashlib
import json
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/q12-decoding'

def read(stem):
    with (OUT / (stem + '.csv')).open() as f:
        return list(csv.DictReader(f))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

scores = read('scores_by_mouse')
predictions = defaultdict(list)
for r in read('heldout_predictions'):
    predictions[(int(r['mouse']), r['condition'], int(r['epoch']), int(r['repeat']))].append(r)
fold_support = {(int(r['mouse']), r['condition'], int(r['epoch']), int(r['repeat']), int(r['fold']), int(r['label'])): r
                for r in read('fold_label_support')}
confusions = defaultdict(Counter)
reconstructed = defaultdict(list)
unseen = []
tested_instances = 0
for key, rows in predictions.items():
    mouse, condition, epoch, repeat = key
    rows.sort(key=lambda r: int(r['original_trial_index']))
    trial_indices = np.array([int(r['original_trial_index']) for r in rows])
    y = np.array([int(r['true_C']) for r in rows])
    yhat = np.array([int(r['predicted_C']) for r in rows])
    folds = np.array([int(r['fold']) for r in rows])
    assert len(np.unique(trial_indices)) == len(rows)
    assert all((r['correct'] == 'True') == (a == b) for r, a, b in zip(rows, y, yhat))
    with np.load(OUT / f'm{mouse:02d}_decoding.npz') as z:
        if condition == 'shifted_labels':
            np.testing.assert_array_equal(trial_indices, z['original_indices'])
            shift = int(rows[0]['label_shift_trials'])
            np.testing.assert_array_equal(y, np.roll(z['true_C'], shift))
        else:
            np.testing.assert_array_equal(trial_indices, z[condition + '_trial_indices'])
            np.testing.assert_array_equal(y, z[condition + '_true_C'])
            np.testing.assert_array_equal(yhat, z[condition + '_predicted_C'][:, epoch])
    labels = np.unique(y)
    recalls = [np.mean(yhat[y == c] == c) for c in labels]
    reconstructed[key[:3]].append((100 * np.mean(recalls), 100 * np.mean(yhat == y)))
    confusions[key[:3]].update(zip(y.tolist(), yhat.tolist()))
    # Derive independent block sizes and training exclusions from retained positions.
    block_sizes = [len(rows) // 5 + (i < len(rows) % 5) for i in range(5)]
    left = 0
    for fold, size in enumerate(block_sizes):
        test = np.arange(left, left + size)
        train = np.r_[np.arange(max(0, left - 2)), np.arange(min(len(rows), left + size + 2), len(rows))]
        assert np.all(folds[test] == fold)
        for c in labels:
            s = fold_support[(*key, fold, int(c))]
            assert int(s['train_trials']) == int(np.sum(y[train] == c))
            assert int(s['test_trials']) == int(np.sum(y[test] == c))
            assert int(s['train_total']) == len(train)
            assert int(s['test_total']) == len(test)
            if np.any(y[test] == c) and not np.any(y[train] == c):
                assert not np.any(yhat[test] == c)
                unseen.append(dict(mouse=mouse, condition=condition, epoch=epoch, repeat=repeat,
                                   fold=fold, C=int(c), test_trials=int(np.sum(y[test] == c))))
        left += size
    tested_instances += len(rows)

max_error = 0.0
for r in scores:
    key = (int(r['mouse']), r['condition'], int(r['epoch']))
    actual = np.mean(reconstructed[key], axis=0)
    expected = [float(r['balanced_accuracy']), float(r['raw_accuracy'])]
    max_error = max(max_error, float(np.max(abs(actual - expected))))
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)
    assert len(reconstructed[key]) == int(r['repeats'])
    assert sum(confusions[key].values()) == int(r['repeats']) * int(r['n_trials'])
for r in read('confusion_counts'):
    key = (int(r['mouse']), r['condition'], int(r['epoch']))
    assert confusions[key][int(r['true_C']), int(r['predicted_C'])] == int(r['count'])

retained, total, supports = 0, 0, []
for mouse in range(1, 19):
    with np.load(OUT / f'm{mouse:02d}_decoding.npz') as z:
        eligible = np.all(z['durations'] >= .2, axis=1)
        total += len(eligible); retained += int(eligible.sum())
        for condition in ('fixed_200ms', 'full_200ms_subset'):
            np.testing.assert_array_equal(z[condition + '_trial_indices'], z['original_indices'][eligible])
            np.testing.assert_array_equal(z[condition + '_true_C'], z['true_C'][eligible])
        supports.append(dict(mouse=mouse, all_complete=len(eligible), fixed_200ms=int(eligible.sum())))

checks = read('reconstruction_checks')
assert len(checks) == 270
assert max(float(r['absolute_difference']) for r in checks) < 1e-10
manifest = json.loads((OUT / 'analysis_manifest.json').read_text())
assert manifest['script_sha256'] == sha(ROOT / 'analysis/q12_decode_visuals.py')
assert manifest['template_sha256'] == sha(ROOT / 'analysis/q12_gallery.html')
for p, expected in manifest['inputs_sha256'].items():
    assert sha(ROOT / p) == expected, p
figures = []
for p in sorted(OUT.glob('*_manifest.json')):
    d = json.loads(p.read_text())
    if 'outputs_sha256' not in d:
        continue
    assert d['script_sha256'] == manifest['script_sha256']
    for category in ('tables_sha256', 'outputs_sha256'):
        for name, expected in d[category].items():
            assert sha(OUT / name) == expected, name
    stem = d['figure']
    assert len(PdfReader(OUT / (stem + '.pdf')).pages) == 1
    assert '<text ' in (OUT / (stem + '.svg')).read_text()
    figures.append(stem)
assert len(figures) == 6
result = dict(mouse_condition_segment_scores=len(scores), original_scores_reproduced=len(checks),
              prediction_groups=len(predictions), heldout_test_instances=tested_instances,
              max_absolute_score_error=max_error, all_class_supports_verified=True,
              confusion_counts_verified=True, fixed_window_trial_sets_identical=True,
              fixed_window_retained=retained, all_complete_trials=total,
              retention_percent=100 * retained / total, retention_by_mouse=supports,
              unseen_test_label_folds=unseen, figure_sets=figures,
              hashes_verified=True, pdfs_single_page=True, svgs_editable_text=True)
(OUT / 'verification.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps({k:v for k,v in result.items() if k not in ('unseen_test_label_folds','retention_by_mouse')}, indent=2))
