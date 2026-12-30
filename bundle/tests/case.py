import io
import itertools
from functools import lru_cache
from types import SimpleNamespace
import torch


def _inputs(seed):
    g = torch.Generator(device='cpu').manual_seed(int(seed))
    def rand(lo, hi, shape):
        return torch.randint(lo, hi, shape, generator=g, device='cpu', dtype=torch.int64)
    x = rand(-8, 9, (8, 256)).float() / 8
    layers = []
    for n, m in ((256, 64), (64, 256)):
        idx = rand(0, 65536, (m, n // 8))
        su = (2 * rand(0, 2, (n,)) - 1).float()
        sv = (2 * rand(0, 2, (m,)) - 1).float()
        scale = torch.tensor([1.0 / n**0.5], dtype=torch.float32, device='cpu')
        layers.append((idx, su, sv, scale))
    return x, layers


@lru_cache(None)
def _absolute_grid():
    # 以半整数的两倍表示坐标，直接枚举绝对值，按字典序排列。
    rows = [v for v in itertools.product((1, 3, 5), repeat=8) if sum(t*t for t in v) <= 40]
    assert len(rows) == 227
    # E8P 规范中额外的 29 个范数平方为 12 的向量，记录值为 1/2 的坐标。
    small = ('123', '023', '013', '012',
             '367', '357', '347', '356', '346', '345',
             '267', '257', '247', '256', '246', '245',
             '167', '157', '147', '156', '146',
             '045', '067', '057', '047', '056', '046', '014', '237')
    for positions in small:
        rows.append(tuple(1 if str(j) in positions else 3 for j in range(8)))
    assert len(rows) == len(set(rows)) == 256
    grid = torch.tensor(rows, dtype=torch.float64, device='cpu') / 2
    odd = grid.sum(1).long().remainder(2).bool()
    grid[odd, 7] *= -1
    return grid


def _decode_cpu(idx):
    magnitude = _absolute_grid()[idx // 256]
    mask = idx.remainder(256)
    bits = torch.stack([(mask >> j) & 1 for j in range(8)], dim=-1)
    parity = bits.sum(-1).remainder(2)
    bits[..., 0] = bits[..., 0] ^ parity
    natural = torch.stack([bits[..., (j % 2) * 4 + j // 2] for j in range(8)], dim=-1)
    values = magnitude * (1 - 2 * natural) + (1 - 2 * parity[..., None]) * 0.25
    return values.reshape(idx.shape[0], -1)


@lru_cache(None)
def _had(n):
    assert n > 0 and n & (n - 1) == 0
    h = torch.ones((1, 1), dtype=torch.float64, device='cpu')
    h2 = torch.tensor([[1., 1.], [1., -1.]], dtype=torch.float64, device='cpu')
    while h.shape[0] < n:
        h = torch.kron(h, h2)
    return h / n**0.5


@torch.no_grad()
def reference(seed):
    x, states = _inputs(seed)
    layers = []
    for idx, su, sv, scale in states:
        w = _decode_cpu(idx)
        left = _had(su.numel())
        right = _had(sv.numel())
        su, sv, scale = su.double(), sv.double(), scale.double()
        dense = (right @ w @ left) * sv[:, None] * su[None, :] * scale
        layers.append((w, su, sv, scale, left, right, dense))

    def run(z, mode):
        z = z.double()
        for i, (w, su, sv, scale, left, right, dense) in enumerate(layers):
            if mode == 'dense':
                z = z @ dense.T
            else:
                # 仅在上游明确的 FP16 存储边界模拟舍入，矩阵运算使用双精度。
                t = ((z * su) @ left / 32).half().double()
                t = t @ w.T
                if mode == 'batch':
                    t = t.half().double()
                z = (t @ right) * sv * scale * 32
            if i == 0:
                z = torch.relu(z)
        return z

    result = torch.cat((run(x, 'dense'), run(x, 'batch'), run(x[:1], 'single')), dim=0)
    assert result.shape == (17, 256) and torch.isfinite(result).all()
    return result


@torch.no_grad()
def candidate(seed):
    from lib.codebook.latticee8_padded12 import QuantizedE8P12Linear
    from lib.utils.data_utils import load_quip

    device_id = torch.cuda.current_device()
    device = torch.device('cuda', device_id)
    x, states = _inputs(seed)
    args = SimpleNamespace(lora_rank=0, incoh_mode='had', rescale_WH=False)
    layers = []
    for idx, su, sv, scale in states:
        layer = QuantizedE8P12Linear(device).eval()
        packed = layer.codebook.maybe_pack_idxs(idx.to(device))
        assert packed.dtype == torch.int64
        assert packed.shape == (sv.numel(), su.numel() // 32)
        checkpoint = io.BytesIO()
        torch.save({'Qidxs': packed.cpu(), 'SU': su, 'SV': sv, 'Wscale': scale}, checkpoint)
        checkpoint.seek(0)
        dense = load_quip(checkpoint, layer.codebook, args, device_id)
        assert dense.is_cuda and dense.shape == (sv.numel(), su.numel())
        checkpoint.seek(0)
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        q = layer.maybe_unpack_idxs(saved['Qidxs'].contiguous())
        layers.append((layer, q, saved['SU'], saved['SV'] * saved['Wscale'], dense.double()))

    def run(z, dense_mode):
        for i, (layer, q, su, sv, dense) in enumerate(layers):
            if dense_mode:
                z = z.double() @ dense.T
            else:
                z = layer(z, q, su, sv, had_left_T=None, had_right=None,
                          K_left=1, K_right=1, train_mode=False)
            if i == 0:
                z = torch.relu(z)
        return z.double()

    x = x.to(device)
    result = torch.cat((run(x, True), run(x, False), run(x[:1], False)), dim=0)
    assert result.is_cuda and result.shape == (17, 256)
    assert torch.isfinite(result).all()
    return result
