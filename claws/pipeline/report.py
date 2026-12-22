"""Collect finished runs into results.json and RESULTS.md, with improvements relative to the reference arms."""
from .common import Study, read, utc, write_json

KEYS = ('wrong', 'event_wrong', 'non_event_wrong', 'entry_wrong', 'false_positive', 'missed_event')


def collect(study):
    rows = []
    horizon = study['evaluation']['horizon']
    for path in sorted(study.path('runs').glob('*/evaluation/summary.json')):
        run = path.parents[1]
        cfg = read(run / 'config.json')
        if not read(run / 'complete.json')['completed']:
            continue
        for key, m in read(path)['metrics'].items():
            weights, split = key.split('/')
            rows.append(dict(run=run.name, profile=cfg['profile'], arm=cfg['arm'], data_seed=cfg['training']['data_seed'],
                             weights=weights, split=split, wrong=m['wrong_rows'],
                             event_wrong=m['groups']['event']['wrong_rows'],
                             non_event_wrong=m['groups']['non_event']['wrong_rows'],
                             entry_wrong=m['groups']['event_entry']['wrong_rows'],
                             false_positive=m['false_positive_rows'], missed_event=m['missed_event_rows'],
                             H=m[f'H{horizon}']['rate']))
    return rows


def main(root_dir):
    study = Study(root_dir)
    rows = collect(study)
    index = {(r['profile'], r['arm'], r['data_seed'], r['weights'], r['split']): r for r in rows}
    comparisons = {}
    for profile in ('screen', 'final'):
        seeds = study['training'][profile]['data_seeds']
        arms = sorted({r['arm'] for r in rows if r['profile'] == profile})
        references = ['d0'] + [a for a, s in study['selection']['arms'].items() if s['positive_fraction'] == 0 and not s['uncertain']]
        for weights in study['evaluation']['weights']:
            for arm in arms:
                for reference in references:
                    if arm == reference:
                        continue
                    for split in study['evaluation']['splits']:
                        for key in KEYS:
                            values = []
                            for seed in seeds:
                                a, b = index.get((profile, arm, seed, weights, split)), index.get((profile, reference, seed, weights, split))
                                values.append((b[key] - a[key]) / b[key] if a and b and b[key] else None)
                            comparisons.setdefault(profile, {}).setdefault(weights, {}).setdefault(
                                f'{arm}_vs_{reference}', {}).setdefault(split, {})[key] = dict(
                                relative_improvement_by_order=values)
    write_json(study.path('results.json'), dict(rows=rows, comparisons=comparisons, completed_utc=utc()))
    horizon = study['evaluation']['horizon']
    text = [f"# {study['game']}: pipeline results ({study['recipe']})", '',
            'EMA and raw weights are both listed; `order` is the data-order seed.', '',
            f'| profile | weights | split | order | arm | wrong rows | event | non-event | entry | false positive | missed event | H{horizon} |',
            '|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in sorted(rows, key=lambda r: (r['profile'], r['weights'], r['split'], r['data_seed'], r['arm'])):
        h = f"{r['H']:.2%}" if r['H'] is not None else '-'
        text.append(f"| {r['profile']} | {r['weights']} | {r['split']} | {r['data_seed']} | {r['arm']} | {r['wrong']} | "
                    f"{r['event_wrong']} | {r['non_event_wrong']} | {r['entry_wrong']} | {r['false_positive']} | "
                    f"{r['missed_event']} | {h} |")
    text += ['', 'Relative improvements per metric are in `results.json`.']
    study.path('RESULTS.md').write_text('\n'.join(text) + '\n')
    print(f'{len(rows)} rows -> RESULTS.md', flush=True)
