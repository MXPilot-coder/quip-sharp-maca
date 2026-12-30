import torch
try:
    import quiptools_cuda
    _native_quiptools = True
except ModuleNotFoundError as exc:
    if exc.name != 'quiptools_cuda':
        raise
    import torch
    _native_quiptools = False

    class _TorchE8PBackend:
        @staticmethod
        def _tiles(packed, grid):
            if not packed.is_cuda or grid.device != packed.device:
                raise ValueError('E8P tensors must share a GPU')
            if (packed.ndim != 4 or packed.shape[2:] != (8, 4)
                    or packed.dtype != torch.int64 or not packed.is_contiguous()):
                raise ValueError('Invalid packed E8P weights')
            if grid.shape != (256,) or grid.dtype != torch.int32 or not grid.is_contiguous():
                raise ValueError('Invalid E8P absolute grid')
            mb, kb = packed.shape[:2]
            if not (0 < mb * 16 < 65536 and 0 < kb * 64 < 65536):
                raise ValueError('Invalid E8P dimensions')
            device = packed.device
            lanes = torch.arange(4, device=device, dtype=torch.int32)
            shifts = torch.arange(0, 32, 4, device=device, dtype=torch.int32)
            # Bound temporary storage to at most 1024 blocks of 16 x 64.
            step = max(1, 1024 // kb)
            for start in range(0, mb, step):
                block = packed[start:start + step]
                count = block.shape[0]
                a = block.to(torch.int32)
                b = (block >> 32).to(torch.int32)
                # Four interleaved sign streams share the upper 32 bits.
                folded = b ^ (b >> 4)
                folded = folded ^ (folded >> 8)
                parity = (folded ^ (folded >> 16)) & 15
                signs = (b ^ parity).unsqueeze(-1) >> lanes
                offsets = (parity.unsqueeze(-1) >> lanes) & 1
                ids = (a.unsqueeze(-1) >> (lanes * 8)) & 255
                words = grid.index_select(0, ids.reshape(-1).long()).view_as(ids)
                coords = ((words.unsqueeze(-1) >> shifts) & 15) - 8
                negative = (signs.unsqueeze(-1) >> shifts) & 1
                quarters = coords * (2 - 4 * negative) + 1 - 2 * offsets.unsqueeze(-1)
                # Restore the two adjacent rows, two vectors and even/odd coordinates.
                tile = quarters.reshape(count, kb, 8, 4, 2, 2, 2, 4)
                tile = tile.permute(0, 2, 5, 1, 3, 4, 7, 6)
                yield start * 16, tile.reshape(count * 16, kb * 64).half() * 0.25

        @classmethod
        def decompress_packed_e8p(cls, weights_compressed, codebook_abs):
            p = weights_compressed
            if p.ndim != 4 or not p.is_cuda:
                raise ValueError('Expected packed GPU weights')
            result = None
            for start, tile in cls._tiles(p, codebook_abs):
                if result is None:
                    result = torch.empty((p.shape[0] * 16, p.shape[1] * 64),
                                         dtype=torch.float16, device=p.device)
                result[start:start + tile.shape[0]].copy_(tile)
            return result

        @classmethod
        def decode_matvec_e8p(cls, x, weights_compressed, codebook_abs):
            p = weights_compressed
            if (p.ndim != 4 or not p.is_cuda or x.device != p.device
                    or x.dtype != torch.float16 or x.ndim != 1
                    or x.numel() != p.shape[1] * 64 or not x.is_contiguous()):
                raise ValueError('Invalid E8P matvec input')
            vector = x.float()
            result = torch.empty(p.shape[0] * 16, dtype=torch.float32, device=p.device)
            for start, tile in cls._tiles(p, codebook_abs):
                result[start:start + tile.shape[0]].copy_(torch.mv(tile.float(), vector))
            return result

    quiptools_cuda = _TorchE8PBackend

torch.library.define("quip_lib::decode_matvec_e8p", "(Tensor x, Tensor Qidxs, Tensor grid_packed_abs, int m, int n) -> Tensor")

@torch.library.impl_abstract("quip_lib::decode_matvec_e8p")
def decode_matvec_e8p_abstract(
        x: torch.Tensor,
        Qidxs: torch.Tensor,
        grid_packed_abs: torch.Tensor,
        m: int, n: int) -> torch.Tensor:
    return x.new_empty(m, dtype=torch.float32, device=x.device)

@torch.library.impl("quip_lib::decode_matvec_e8p", "cuda")
def decode_matvec_e8p_cuda(
        x: torch.Tensor,
        Qidxs: torch.Tensor,
        grid_packed_abs: torch.Tensor,
        m: int, n: int) -> torch.Tensor:
    return quiptools_cuda.decode_matvec_e8p(x, Qidxs, grid_packed_abs)


torch.library.define("quip_lib::decompress_packed_e8p", "(Tensor Qidxs, Tensor grid_packed_abs, int m, int n) -> Tensor")

@torch.library.impl_abstract("quip_lib::decompress_packed_e8p")
def decompress_packed_e8p_abstract(
        Qidxs: torch.Tensor,
        grid_packed_abs: torch.Tensor,
        m: int, n: int) -> torch.Tensor:
    return Qidxs.new_empty(m, n, dtype=torch.float16, device=Qidxs.device)

@torch.library.impl("quip_lib::decompress_packed_e8p", "cuda")
def decompress_packed_e8p_cuda(
        Qidxs: torch.Tensor,
        grid_packed_abs: torch.Tensor,
        m: int, n: int) -> torch.Tensor:
    return quiptools_cuda.decompress_packed_e8p(Qidxs, grid_packed_abs)


from . import latticee8_padded12

if not _native_quiptools:
    from importlib import import_module as _import_module
    from functools import partial as _partial

    def _construct_rvq(path, symbol, *args, **kwargs):
        implementation = _import_module(path, package=__package__)
        return getattr(implementation, symbol)(*args, **kwargs)

    class _DeferredRVQConstructors:
        def __init__(self, path):
            self.path = path

        def __getattr__(self, symbol):
            if not symbol.endswith(('_codebook', 'Linear')):
                raise AttributeError(symbol)
            return _partial(_construct_rvq, self.path, symbol)

    latticee8_padded12_rvq3bit = _DeferredRVQConstructors('.latticee8_padded12_rvq3bit')
    latticee8_padded12_rvq4bit = _DeferredRVQConstructors('.latticee8_padded12_rvq4bit')
else:
    from . import (latticee8_padded12_rvq3bit,
               latticee8_padded12_rvq4bit)

# name: (id, codebook class)
codebook_id = {
    'E8P12': (7, latticee8_padded12.E8P12_codebook),
    'E8P12RVQ4B': (17, latticee8_padded12_rvq4bit.E8P12RVQ4B_codebook),
    'E8P12RVQ3B': (18, latticee8_padded12_rvq3bit.E8P12RVQ3B_codebook),
}

# id from above: quantized linear implementation
quantized_class = {
    7: latticee8_padded12.QuantizedE8P12Linear,
    17: latticee8_padded12_rvq4bit.QuantizedE8P12RVQ4BLinear,
    18: latticee8_padded12_rvq3bit.QuantizedE8P12RVQ3BLinear,
}

cache_permute_set = {}


def get_codebook(name):
    return codebook_id[name][1]()


def get_id(name):
    return codebook_id[name][0]


def get_quantized_class(id):
    return quantized_class[id]
