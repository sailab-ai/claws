"""Data pipeline on the synthetic game: the data contract, roots without replacement, zero transition conflicts."""
import numpy as np
import pytest

from claws.pipeline import bank, catalog, dataset, report, roots, rollout, select
from claws.pipeline.common import Study, read
from claws.pipeline.protocol import init


@pytest.fixture(scope='module')
def toy(tmp_path_factory):
    folder = tmp_path_factory.mktemp('toy') / 'study'
    init(folder, 'tests.toy_game:ToyGame', smoke=True)
    bank.main(folder, 2)
    roots.draw(folder)
    for name in Study(folder)['sets']:
        rollout.main(folder, name, 2)
    dataset.main(folder, list(Study(folder)['sets']))
    return Study(folder)


def test_data_contract(toy):
    game = toy.game
    for name in toy['sets']:
        d = {k: np.load(toy.path('data', name, f'{k}.npy')) for k in ('x', 'y', 'a', 'k', 'state')}
        assert np.array_equal(d['x'], game.project(d['state']))
        nxt, k, _, _ = game.step(d['state'], np.asarray(game.actions)[d['a']])
        assert np.array_equal(game.project(nxt), d['y']) and np.array_equal(k, d['k'])
        assert not game.terminal(d['state']).any()
    pairs = [(r['source'], r['frame']) for s in ('d0', 'pool') for r in read(toy.path('roots', f'{s}.json'))['roots']]
    assert len(pairs) == len(set(pairs)), 'train root sets must not share bank frames'
    assert read(toy.path('roots', 'dev.json'))['split'] == 'dev'
    assert all(c['conflicting_adjacent_pairs'] == 0 for c in read(toy.path('data', 'conflicts.json')).values())


def test_selection_and_training(toy, monkeypatch):
    """Teacher, selection, expansion, a model trained on D0 plus the supplement, and the report (small, on the CPU)."""
    pytest.importorskip('x_transformers')
    from claws.pipeline import train
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    study = str(toy.root)
    catalog.prepare(study)
    train.main(['--study', study, '--profile', 'teacher'])
    catalog.score(study, 0, 1, 256)
    catalog.merge(study, 1)
    for arm in toy['selection']['arms']:
        select.choose(study, arm)
        manifest = select.expand(study, arm, 2)
        assert manifest['rows'] == manifest['states'] * len(toy.game.actions)
    train.main(['--study', study, '--profile', 'screen', '--arm', 'selected'])
    report.main(study)
    rows = read(toy.path('results.json'))['rows']
    assert {r['run'] for r in rows} == {'teacher', 'screen-selected-order0'}
    assert toy.path('RESULTS.md').read_text().startswith('# ')
