"""World model: target bytes + dense action + per-frame conditions -> next target bytes.

The backbone is RAMTransformer, optionally with full attention residuals across depth (AttnRes). Conditions are
summed slot embeddings added to the action context.
"""
import math

import torch
from torch import nn

from .ram_transformer import RAMTransformer

# Some GPU / cuBLAS combinations return wrong bf16 matmuls with the reduced-precision reduction.
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False


class DepthPool(nn.Module):
    def __init__(self, dim, use_fla):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(dim))
        self.norm = nn.RMSNorm(dim, eps=1e-6)
        self.use_fla = use_fla

    def forward(self, values):
        residuals = tuple(v.float() for v in values)
        if self.use_fla:
            from fla.ops.attnres import fused_attnres
            return fused_attnres(query=self.query.float(), residuals=residuals, rms_weight=self.norm.weight.float(),
                                 rms_eps=self.norm.eps, scale=1., checkpoint_level=1)
        values = torch.stack(residuals)
        weights = torch.einsum('d,nbtd->nbt', self.query.float(), self.norm(values)).softmax(0)
        return torch.einsum('nbt,nbtd->btd', weights, values)


class AttentionResidual(nn.Module):
    """The encoder's attention/FFN blocks with attention across depth instead of the residual stream.

    Only the branch values are requested from attention (no attention-cache outputs, which AOTAutograd would turn
    into graph outputs), and each completed branch is converted once to the FP32 dtype used by depth pooling.
    """

    def __init__(self, original, dim, use_fla):
        super().__init__()
        self.layers = original.layers
        self.final_norm = original.final_norm
        self.layer_types = original.layer_types
        self.pools = nn.ModuleList([DepthPool(dim, use_fla) for _ in self.layers])

    def forward(self, x, *, attn_mask):
        completed = [x.float()]
        for i, (kind, (norms, block, _)) in enumerate(zip(self.layer_types, self.layers)):
            pre, post_branch, post_main = norms
            if post_branch is not None or post_main is not None:
                raise ValueError('Unsupported encoder normalization')
            x = completed[0] if i == 0 else self.pools[i - 1](completed)
            value = pre(x)
            if kind == 'a':
                value = block(value, attn_mask=attn_mask, return_intermediates=False)
            elif kind == 'f':
                value = block(value)
            else:
                raise ValueError(kind)
            completed.append(value.float())
        return self.final_norm(self.pools[-1](completed))


class WorldModel(nn.Module):
    def __init__(self, config, condition_width, *, plain=True, use_fla=False):
        super().__init__()
        self.backbone = RAMTransformer(**config)
        if not plain:
            self.backbone.encoder = AttentionResidual(self.backbone.encoder, config['d_model'], use_fla)
        self.targets = config['ram_size']
        self.slots = condition_width
        if condition_width:
            self.hardware_embed = nn.Embedding(condition_width * 257, 64)
            self.hardware_project = nn.Linear(64, config['d_model'], bias=False)
            nn.init.normal_(self.hardware_embed.weight, std=.02)
            self.register_buffer('condition_offsets', torch.arange(condition_width) * 257, persistent=False)
            self.condition_scale = math.sqrt(condition_width)

    @property
    def encoder(self):
        return self.backbone.encoder

    def forward(self, ram, action, condition):
        b = self.backbone
        x = b.value_embed(ram.long()) + b.index_embed(b.index_ids)[None]
        if b.register_tokens is not None:
            x = torch.cat((x, b.register_tokens[None].expand(len(ram), -1, -1)), 1)
        if self.slots:
            hardware = self.hardware_embed(condition.long() + self.condition_offsets).sum(1) / self.condition_scale
            context = b.action_embed(action.long()) + self.hardware_project(hardware) + b.time_embed.weight[0]
        else:
            context = b.action_embed(action.long()) + b.time_embed.weight[0]
        x = b.encoder(b.dropout(x + context[:, None]), attn_mask=b.causal_mask)
        return b.out_proj(x[:, :self.targets])


def build(model_config, condition_width, profile, device):
    """model_config includes ram_size (the number of target bytes); condition_width = slots of k."""
    plain = profile['residual'] == 'plain'
    from importlib.util import find_spec
    use_fla = (not plain and device.type == 'cuda' and profile.get('use_fla', True)
               and find_spec('fla') is not None)
    torch.manual_seed(profile['seed'])
    return WorldModel(model_config, condition_width, plain=plain, use_fla=use_fla).to(device)


def load(path, device, weights='ema'):
    from pathlib import Path
    if not Path(path).is_file():
        raise FileNotFoundError(f'Missing {path}. Fetch a released game with scripts/fetch.py or set CLAWS_MODELS.')
    payload = torch.load(path, map_location='cpu', weights_only=True)
    cfg = payload['config']
    model = build(cfg['model'], cfg['condition_width'], cfg['training'], device)
    model.load_state_dict(payload['ema']['shadow'] if weights == 'ema' else payload['model'], strict=True)
    return model.eval(), payload


def autocast(device, profile):
    if device.type == 'cuda' and profile.get('precision') == 'bf16':
        return torch.autocast('cuda', dtype=torch.bfloat16)
    return torch.autocast(device.type, enabled=False)


class GlobalShuffle:
    """A reproducible global shuffle which consumes the tail of every epoch."""

    def __init__(self, rows, seed, device):
        self.rows, self.seed, self.device, self.epoch, self.cursor = rows, seed, device, 0, 0
        self._permutation()

    def _permutation(self):
        generator = torch.Generator(device=self.device)
        generator.manual_seed(self.seed + self.epoch)
        self.permutation = torch.randperm(self.rows, generator=generator, device=self.device)

    def next(self, count):
        pieces = []
        while count:
            take = min(count, self.rows - self.cursor)
            pieces.append(self.permutation[self.cursor:self.cursor + take])
            self.cursor += take
            count -= take
            if self.cursor == self.rows:
                self.epoch += 1
                self.cursor = 0
                self._permutation()
        return torch.cat(pieces) if len(pieces) > 1 else pieces[0]

    def state_dict(self):
        return dict(rows=self.rows, seed=self.seed, epoch=self.epoch, cursor=self.cursor)

    def load_state_dict(self, state):
        if state['rows'] != self.rows or state['seed'] != self.seed:
            raise ValueError('Shuffle data or seed changed')
        self.epoch, self.cursor = state['epoch'], state['cursor']
        self._permutation()


def lr_ratio(step, cfg):
    """Linear warm-up, constant peak, linear cool-down to min_lr_ratio over the last cooldown_steps."""
    warm = min(1., step / max(1, cfg['warmup_steps']))
    cooldown_start = cfg['steps'] - cfg['cooldown_steps']
    fraction = max(0., min(1., (step - cooldown_start) / max(1, cfg['cooldown_steps'])))
    return warm * (1. - (1. - cfg['min_lr_ratio']) * fraction)


class WeightEMA:
    """Fixed-decay FP32 weight averages, initialized from the scratch model."""

    def __init__(self, model, decay=.999):
        if not 0 <= decay < 1:
            raise ValueError('EMA decay must lie in [0,1)')
        self.decay = float(decay)
        self.updates = 0
        self.shadow = {key: value.detach().clone() for key, value in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        floating, current = [], []
        for key, value in model.state_dict().items():
            if value.is_floating_point():
                floating.append(self.shadow[key])
                current.append(value.detach())
            else:
                self.shadow[key].copy_(value)
        torch._foreach_mul_(floating, self.decay)
        torch._foreach_add_(floating, current, alpha=1 - self.decay)
        self.updates += 1

    def state_dict(self):
        return dict(decay=self.decay, updates=self.updates, shadow=self.shadow)

    def load_state_dict(self, state):
        if state['decay'] != self.decay or state['shadow'].keys() != self.shadow.keys():
            raise ValueError('EMA recovery identity differs')
        for key, value in state['shadow'].items():
            self.shadow[key].copy_(value)
        self.updates = int(state['updates'])
