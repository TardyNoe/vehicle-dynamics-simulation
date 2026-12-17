"""Causal transformer for vehicle dynamics (PyTorch).

Drop-in counterpart of the state-feedback LSTM in numpy_lstm.py: it sees one
measured initial state, then driver commands only.

The LSTM feeds its predicted state back at every time step, which forces a slow
loop over time. Here the feedback happens between *layers* instead: every block
predicts a correction to the state derivative, the running derivative is
integrated over time, and the integrated state is given to the next block. All
time steps are therefore processed in parallel, while token t still depends
only on the initial state and commands 0..t.
"""
import json
import torch
from torch import nn
import torch.nn.functional as F

DT = .02


def rotary(x, positions):
    """Rotary position embedding. x: (batch, heads, time, head_dim)."""
    half = x.shape[-1] // 2
    freq = 1000. ** (-torch.arange(half, dtype=x.dtype, device=x.device) / half)
    angle = positions.to(x.dtype)[:, None] * freq
    cos, sin = angle.cos(), angle.sin()
    a, b = x[..., :half], x[..., half:]
    return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)


class Block(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.heads = heads
        self.state_in = nn.Linear(5, dim)
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self.drop = nn.Dropout(dropout)
        self.rate_out = nn.Linear(dim, 5)
        nn.init.normal_(self.rate_out.weight, std=.005)
        nn.init.zeros_(self.rate_out.bias)

    def forward(self, h, z, positions, mask, window, past=None):
        """Return features, derivative correction and the (key, value) cache."""
        h = h + self.state_in(z)
        batch, steps, dim = h.shape
        q, k, v = (a.view(batch, steps, self.heads, -1).transpose(1, 2)
                   for a in self.qkv(self.norm1(h)).chunk(3, -1))
        q, k = rotary(q, positions), rotary(k, positions)
        if past is not None:
            k, v = torch.cat([past[0], k], 2), torch.cat([past[1], v], 2)
        if mask is None:
            a = F.scaled_dot_product_attention(q, k, v)
        else:  # each chunk of queries only needs the keys inside its window
            w = window
            a = torch.cat([F.scaled_dot_product_attention(
                q[:, :, i:i + w], k[:, :, max(0, i - w + 1):i + w], v[:, :, max(0, i - w + 1):i + w],
                attn_mask=mask[i:i + w, max(0, i - w + 1):i + w]) for i in range(0, steps, w)], 2)
        h = h + self.drop(self.proj(a.transpose(1, 2).reshape(batch, steps, dim)))
        h = h + self.drop(self.mlp(self.norm2(h)))
        return h, self.rate_out(h), (k, v)


class DynamicsTransformer(nn.Module):
    def __init__(self, state_mean, state_std, control_mean, control_std,
                 dim=64, heads=4, layers=4, window=250, dropout=0.):
        super().__init__()
        self.config = dict(dim=dim, heads=heads, layers=layers, window=window, dropout=dropout)
        self.window = window
        for name, value in [('mean', state_mean), ('std', state_std),
                            ('umean', control_mean), ('ustd', control_std)]:
            self.register_buffer(name, torch.as_tensor(value, dtype=torch.float32).clone())
        self.embed = nn.Linear(3, dim)
        self.blocks = nn.ModuleList(Block(dim, heads, dropout) for _ in range(layers))

    def forward(self, controls, initial):
        """controls (B,T,3), initial (B,5) -> physical states (B,T+1,5)."""
        steps = controls.shape[1]
        h = self.embed((controls - self.umean) / self.ustd)
        z0 = ((initial - self.mean) / self.std)[:, None]
        positions = torch.arange(steps, device=controls.device)
        age = positions[:, None] - positions[None]
        mask = (age >= 0) & (age < self.window)  # causal, sliding window
        rate = 0.
        z = z0.expand(-1, steps + 1, -1)
        for block in self.blocks:
            h, correction, _ = block(h, z[:, :-1], positions, mask, self.window)
            rate = rate + correction
            z = torch.cat([z0, z0 + DT * torch.cumsum(rate, 1)], 1)
        return torch.cat([initial[:, None], z[:, 1:] * self.std + self.mean], 1)

    def memory(self, initial):
        """Start of a stream: each layer's integrated state and attention cache."""
        z0 = (initial - self.mean) / self.std
        return {'t': 0, 'z': [z0] * (len(self.blocks) + 1), 'kv': [None] * len(self.blocks)}

    def step(self, command, memory):
        """Advance one 20 ms tick. command (B,3) -> physical state (B,5), memory."""
        h = self.embed((command - self.umean) / self.ustd)[:, None]
        position = torch.tensor([memory['t']], device=command.device)
        rate, z, kv = 0., [memory['z'][0]], []
        for i, block in enumerate(self.blocks):
            h, correction, (k, v) = block(h, memory['z'][i][:, None], position, None, self.window, memory['kv'][i])
            rate = rate + correction[:, 0]
            z.append(memory['z'][i + 1] + DT * rate)
            keep = self.window - 1
            kv.append((k[:, :, -keep:], v[:, :, -keep:]))
        return z[-1] * self.std + self.mean, {'t': memory['t'] + 1, 'z': z, 'kv': kv}

    def save(self, path, metadata=None):
        torch.save({'weights': self.state_dict(), 'config': json.dumps(self.config),
                    'metadata': json.dumps(metadata or {})}, path)

    @classmethod
    def load(cls, path):
        data = torch.load(path, map_location='cpu', weights_only=True)
        model = cls(torch.zeros(5), torch.ones(5), torch.zeros(3), torch.ones(3), **json.loads(data['config']))
        model.load_state_dict(data['weights'])
        return model.eval(), json.loads(data['metadata'])


@torch.no_grad()
def predict(model, controls, initial, batch=32):
    """NumPy in, NumPy out. controls has one command per transition."""
    model.eval()
    out = [model(torch.from_numpy(controls[i:i + batch]), torch.from_numpy(initial[i:i + batch]))
           for i in range(0, len(controls), batch)]
    return torch.cat(out).numpy()


def geometry(states):
    """Torch version of numpy_lstm.geometry: integrate states to path and heading."""
    a, b = states[:, :-1], states[:, 1:]
    roll, pitch, r, u, v = ((a + b) * .5).unbind(-1)
    roll, pitch = roll.clamp(-.7, .7), pitch.clamp(-.7, .7)
    dh = (r * DT + (b[..., 1] - a[..., 1]) * roll.sin()) / (roll.cos() * pitch.cos())
    heading = F.pad(dh.cumsum(1), (1, 0))
    yaw = (heading[:, :-1] + heading[:, 1:]) * .5
    forward = u / pitch.cos()
    lateral = v / roll.cos() - u * roll.tan() * pitch.tan()
    velocity = torch.stack([yaw.cos() * forward - yaw.sin() * lateral,
                            yaw.sin() * forward + yaw.cos() * lateral], -1)
    return F.pad((velocity * DT).cumsum(1), (0, 0, 1, 0)), heading


def trajectory_loss(states, target_xy, target_heading):
    """Same path + endpoint + heading loss as the LSTM trainer."""
    xy, heading = geometry(states)
    error = xy - target_xy
    return (5 * (error.square().mean() + error[:, -1].square().mean()) / 25
            + .1 * (heading - target_heading).square().mean() / .04)
