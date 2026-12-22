"""Parameter routing only; all optimizer updates are implemented by PyTorch."""
import math

import torch
from torch import nn


def build_muon_optimizers(model, *, muon_lr=0.02, auxiliary_lr=3e-4):
    if not hasattr(torch.optim, 'Muon'):
        raise RuntimeError('Muon training requires PyTorch >= 2.9; no custom fallback')
    # Restrict Muon to actual hidden Linear weights. In particular, learned
    # registers and QK norm scales are NOT matrices representing linear maps.
    hidden_ids = {
        id(module.weight) for module in model.encoder.modules()
        if isinstance(module, nn.Linear) and module.weight.requires_grad
    }
    groups = {'muon': [], 'adamw': []}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            group = 'muon' if id(parameter) in hidden_ids else 'adamw'
            if group == 'muon' and parameter.ndim != 2:
                raise ValueError(f'Muon requires a matrix: {name}')
            groups[group].append((name, parameter))
    assigned = [id(p) for values in groups.values() for _, p in values]
    expected = {id(p) for p in model.parameters() if p.requires_grad}
    if len(assigned) != len(set(assigned)) or set(assigned) != expected:
        raise ValueError('Optimizer groups must be disjoint and exhaustive')
    if not all(groups.values()):
        raise ValueError('Expected hidden matrices and auxiliary parameters')
    optimizers = {
        'muon': torch.optim.Muon(
            [p for _, p in groups['muon']], lr=muon_lr, weight_decay=0.0,
            momentum=0.95, nesterov=True, ns_steps=5, adjust_lr_fn='original'),
        'adamw': torch.optim.AdamW(
            [p for _, p in groups['adamw']], lr=auxiliary_lr, weight_decay=0.0,
            betas=(0.9, 0.95), eps=1e-8),
    }
    report = {}
    for kind, values in groups.items():
        report[kind] = dict(
            implementation=f'torch.optim.{type(optimizers[kind]).__name__}',
            tensors=len(values), numel=sum(p.numel() for _, p in values),
            settings={k: v for k, v in optimizers[kind].param_groups[0].items() if k != 'params'},
            parameters=[dict(name=n, shape=list(p.shape), numel=p.numel(), **(
                dict(update_scale=math.sqrt(max(1, p.shape[0] / p.shape[1])),
                     peak_adjusted_lr=muon_lr * math.sqrt(max(1, p.shape[0] / p.shape[1])))
                if kind == 'muon' else {})) for n, p in values])
    return optimizers, groups, report
