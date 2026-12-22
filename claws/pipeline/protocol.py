"""Default frozen recipe and study creation.

The recipe is shared across games. Rollouts plan with lazy planning (planner_override; the bank keeps the full planner), and
the model interface (target bytes, conditions) is not part of the protocol: it is fixed after collection by the
closure audit and recorded in each dataset manifest.
"""
import argparse
import copy
from datetime import date
from pathlib import Path

from .common import git_head, make_game, read, utc, write_json

SCHEDULE = dict(
    segment_frames=[32, 256],
    weights={'mpc': .5, 'noisy_mpc_low': .1, 'noisy_mpc_medium': .1, 'noisy_mpc_high': .1,
             'random_frame': .1, 'random_macro': .1},
    on_switch='clear pending plan/macro')

LAZY = {'lazy': 2}

MODEL = dict(k=1, d_model=512, n_layers=8, n_heads=8, ffn_mult=4, dropout=0.0, num_register_tokens=4,
             qk_norm=True, use_rmsnorm=True, use_swiglu=True, attn_flash=True)


def profile(residual, steps, world_size=4, per_gpu_batch=1024):
    return dict(residual=residual, steps=steps, warmup_fraction=.04, cooldown_fraction=.2, min_lr_ratio=.05,
                ema_decay=.999, seed=0, world_size=world_size, per_gpu_batch=per_gpu_batch,
                global_batch=world_size * per_gpu_batch, gradient_accumulation_steps=1, weight_decay=0.0,
                muon_lr=.02, adamw_lr=3e-4, grad_clip=1.0, precision='bf16', compile=True)


DEFAULT = dict(
    recipe='policy-switch-selection-v1',
    bank=dict(
        sources={'train': 1024, 'dev': 512, 'final': 256}, max_frames=20000, startup_cap=4096,
        warmup_frames=[128, 384],
        # Bank sources use the MPC family only (random sources would only cover the opening).
        policy_weights={'mpc': .5, 'noisy_mpc_low': 1 / 6, 'noisy_mpc_medium': 1 / 6, 'noisy_mpc_high': 1 / 6},
        planner_override={},
        root_rule='Frames from the first input_active() frame onward, excluding terminal states'),
    # Every root set: two-stage uniform (bank source, then eligible frame), without replacement
    # across all sets of the same split. per_source enumerates every source instead.
    # Rollouts use lazy planning (full search only every other replan); the same planner
    # in every set keeps dev/final on the training distribution.
    sets=dict(
        d0=dict(split='train', roots=20480, horizon=256, schedule=SCHEDULE, planner_override=LAZY),
        pool=dict(split='train', roots=8192, horizon=2048, schedule=SCHEDULE, planner_override=LAZY),
        dev=dict(split='dev', per_source=3, horizon=1024, schedule=SCHEDULE, planner_override=LAZY),
        final=dict(split='final', per_source=3, horizon=1024, schedule=SCHEDULE, planner_override=LAZY)),
    conflict_checks=[['d0'], ['dev'], ['d0', 'dev']],
    selection=dict(
        unit_states=65536, uncertain_threshold=.99, class_bytes=2, class_cap_fraction=.10,
        reserved_sets=['d0', 'dev', 'final'],
        arms={
            'selected': dict(states=262144, positive_fraction=.35, uncertain=True, uncertain_fraction=.38,
                             seed=2026100620),
            'background': dict(states=262144, positive_fraction=0.0, uncertain=False, uncertain_fraction=0.0,
                               seed=2026100621)},
        rules=dict(
            exclusion='Exact projected state of D0/dev/final rows; terminal current states',
            uncertainty='p_true_min = min over targets of teacher probability of the true next value',
            classes='Changed-target set reduced to the rarest class_bytes targets by D0 change frequency',
            budget='errors/(class rows+Q75)/sqrt(D0 independent states+Q75); class cap; source-balanced',
            shortfall='Redistribute only to other unstable classes; never fill with background',
            expansion='Every selected state executes every legal action in the real simulator')),
    model=MODEL,
    training=dict(
        teacher=dict(profile('attnres', 30000), arms=['d0']),
        screen=dict(profile('plain', 20000), data_seeds=[0, 2026100502]),
        final=dict(profile('attnres', 60000), data_seeds=[0])),
    evaluation=dict(
        horizon=512, weights=['ema', 'raw'], splits=['dev', 'final'],
        event_rule='Event bytes: targets whose D0 change frequency is in (0, event_max_change_frequency]',
        event_max_change_frequency=.01,
        entry_rule='An event byte leaves its D0 modal value'),
)


def scaled_smoke(protocol):
    """Tiny protocol with the same stage structure, for smoke checks and tests."""
    p = copy.deepcopy(protocol)
    p['bank'].update(sources={'train': 6, 'dev': 3, 'final': 3}, max_frames=400, warmup_frames=[8, 24])
    p['sets']['d0'].update(roots=48, horizon=48)
    p['sets']['pool'].update(roots=48, horizon=160)
    for name in ('dev', 'final'):
        p['sets'][name].update(per_source=2, horizon=96)
    for s in p['sets'].values():
        s['schedule'] = dict(s['schedule'], segment_frames=[8, 32])
    p['selection'].update(unit_states=64)
    p['selection']['arms'] = {
        'selected': dict(states=256, positive_fraction=.35, uncertain=True, uncertain_fraction=.38, seed=1),
        'background': dict(states=256, positive_fraction=0.0, uncertain=False, uncertain_fraction=0.0, seed=2)}
    p['model'] = dict(MODEL, d_model=32, n_layers=1, n_heads=2, num_register_tokens=1, attn_flash=False)
    for name, t in p['training'].items():
        t.update(steps=300, ema_decay=.95, world_size=1, per_gpu_batch=64, global_batch=64, precision='fp32',
                 compile=False)
    p['evaluation'].update(horizon=64, event_max_change_frequency=.1)
    return p


def scaled(protocol, factor):
    """Data scale: D0 roots, pool roots and supplement states x factor."""
    p = copy.deepcopy(protocol)
    p['sets']['d0']['roots'] *= factor
    p['sets']['pool']['roots'] *= factor
    for arm in p['selection']['arms'].values():
        arm['states'] *= factor
    if factor > 1:  # larger training sets may not fit next to the model on every GPU (train.placement)
        for profile in p['training'].values():
            if isinstance(profile, dict) and 'steps' in profile:
                profile['training_data'] = 'auto'
    p['scale'] = p.get('scale', 1) * factor
    return p


def init(study, game, *, smoke=False, scale=1, wandb_group=None):
    study = Path(study)
    if (study / 'protocol.json').exists():
        raise FileExistsError(f'{study}/protocol.json exists')
    g = make_game(game)
    p = copy.deepcopy(DEFAULT)
    if smoke:
        p = scaled_smoke(p)
    if scale != 1:
        p = scaled(p, scale)
    p.update(game=game, namespace=f'{g.name}-generic/{study.name}',
             game_info=dict(state_width=g.state_width, actions=list(g.actions), provenance=g.provenance()),
             wandb=dict(entity=None, project='claws',
                        group=wandb_group or f'{g.name}-{date.today():%Y%m%d}'),
             git_head=git_head(), created_utc=utc())
    p['model'] = dict(p['model'], num_actions=len(g.actions))
    write_json(study / 'protocol.json', p)
    return p


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--study', required=True)
    parser.add_argument('--game', required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--scale', type=int, default=1)
    parser.add_argument('--wandb-group')
    args = parser.parse_args(argv)
    p = init(args.study, args.game, smoke=args.smoke, scale=args.scale, wandb_group=args.wandb_group)
    print(read(Path(args.study) / 'protocol.json')['game_info'], p['wandb']['group'])


if __name__ == '__main__':
    main()
