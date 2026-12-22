"""Stage CLI. Every stage is idempotent and refuses to overwrite frozen outputs.

  python -m claws.pipeline init     --study S --game G [--scale 10] [--smoke]
  python -m claws.pipeline bank     --study S --workers N
  python -m claws.pipeline migrate  --study S --workers N   (re-encode the bank after a spec gained live fields)
  python -m claws.pipeline roots    --study S
  python -m claws.pipeline rollouts --study S [--set d0|pool|dev|final ...] --workers N
  python -m claws.pipeline closure  --study S --eliminate [--write-spec] [--workers N]
  python -m claws.pipeline dataset  --study S [--set ...]
  python -m claws.pipeline catalog  --study S
  torchrun ... -m claws.pipeline.train --study S --profile teacher
  python -m claws.pipeline score    --study S --rank R --world W [--batch B]   (one per GPU)
  python -m claws.pipeline merge    --study S --world W
  python -m claws.pipeline choose   --study S --arm A
  python -m claws.pipeline expand   --study S --arm A --workers N
  torchrun ... -m claws.pipeline.train --study S --profile screen --arm A --data-seed D
  python -m claws.pipeline report   --study S
  python -m claws.pipeline status   --study S
"""
import argparse
import json
import sys

from .common import Study


def status(root_dir):
    study = Study(root_dir)
    p = study.path
    checks = [('bank', p('bank', 'index.json'))]
    checks += [(f'roots/{s}', p('roots', f'{s}.json')) for s in study['sets']]
    checks += [(f'rollouts/{s}', p('rollouts', s, 'complete.json')) for s in study['sets']]
    checks += [('closure', p('closure', 'audit.json'))]
    checks += [(f'data/{s}', p('data', s, 'manifest.json')) for s in study['sets']]
    checks += [('conflicts', p('data', 'conflicts.json'))]
    checks += [('catalog', p('catalog', 'complete.json')), ('teacher', p('runs', 'teacher', 'complete.json')),
               ('confidence', p('confidence', 'complete.json'))]
    for arm in study['selection']['arms']:
        checks += [(f'selection/{arm}', p('selection', arm, 'complete.json')),
                   (f'supplement/{arm}', p('supplements', arm, 'manifest.json'))]
    for run in sorted(p('runs').glob('*/complete.json')) if p('runs').exists() else []:
        checks.append((f'run/{run.parent.name}/evaluated', run.parent / 'evaluation' / 'summary.json'))
    for name, path in checks:
        print(f"{'done' if path.exists() else '----'}  {name}")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == 'closure':
        from . import closure
        return closure.main(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage')
    parser.add_argument('--study', required=True)
    parser.add_argument('--game')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--scale', type=int, default=1)
    parser.add_argument('--wandb-group')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--set', action='append')
    parser.add_argument('--rank', type=int, default=0)
    parser.add_argument('--world', type=int, default=1)
    parser.add_argument('--batch', type=int, default=512)
    parser.add_argument('--arm')
    a = parser.parse_args(argv)
    if a.stage == 'init':
        from .protocol import init
        p = init(a.study, a.game, smoke=a.smoke, scale=a.scale, wandb_group=a.wandb_group)
        print(json.dumps(p['game_info']['provenance']), p['wandb']['group'])
    elif a.stage == 'bank':
        from . import bank
        bank.main(a.study, a.workers)
    elif a.stage == 'migrate':
        from . import migrate
        migrate.main(a.study, a.workers)
    elif a.stage == 'roots':
        from . import roots
        roots.draw(a.study)
    elif a.stage == 'rollouts':
        from . import rollout
        for name in a.set or list(Study(a.study)['sets']):
            rollout.main(a.study, name, a.workers)
    elif a.stage == 'dataset':
        from . import dataset
        dataset.main(a.study, a.set or list(Study(a.study)['sets']))
    elif a.stage == 'catalog':
        from . import catalog
        catalog.prepare(a.study)
    elif a.stage == 'score':
        from . import catalog
        catalog.score(a.study, a.rank, a.world, a.batch)
    elif a.stage == 'merge':
        from . import catalog
        catalog.merge(a.study, a.world)
    elif a.stage == 'choose':
        from . import select
        select.choose(a.study, a.arm)
    elif a.stage == 'expand':
        from . import select
        select.expand(a.study, a.arm, a.workers)
    elif a.stage == 'report':
        from . import report
        report.main(a.study)
    elif a.stage == 'status':
        status(a.study)
    else:
        parser.error(f'unknown stage {a.stage}')


if __name__ == '__main__':
    raise SystemExit(main())
