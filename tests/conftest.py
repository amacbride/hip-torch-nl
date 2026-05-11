"""Shared fixtures and a brute-force reference implementation.

The reference mirrors the V1 HIP kernel byte for byte: it applies the minimum
image convention to each ordered (i, j) pair, negates the integer shift on
output, and uses strict ``dist_sq < cutoff_sq``. Tests should pick a cutoff
smaller than half the smallest cell height so V1 and V2 agree (no pair has
more than one image within range).
"""

from __future__ import annotations

import pytest
import torch

from hip_torch_nl import HIP_TORCH_NL_AVAILABLE


def _gpu_available() -> bool:
    return HIP_TORCH_NL_AVAILABLE and torch.cuda.is_available()


requires_gpu = pytest.mark.skipif(
    not _gpu_available(),
    reason="hip_torch_nl extension or HIP/CUDA device not available",
)


@pytest.fixture(scope="session")
def device() -> torch.device:
    if not _gpu_available():
        pytest.skip("HIP/CUDA device not available")
    return torch.device("cuda")


def reference_pairs(
    positions: torch.Tensor,
    cell: torch.Tensor,
    pbc: torch.Tensor,
    cutoff: float,
) -> set[tuple[int, int, int, int, int]]:
    """Brute-force MIC neighbor list matching the V1 HIP kernel.

    Returns a set of (i, j, sx, sy, sz) tuples representing directed pairs
    where ``|pos[j] - pos[i] + S @ cell| < cutoff`` and ``S`` is the
    output shift (i.e. the negated integer MIC shift). Self pairs with
    zero shift are excluded.
    """
    positions = positions.detach().to(torch.float64).cpu()
    cell = cell.detach().to(torch.float64).cpu()
    pbc_mask = pbc.detach().to(torch.bool).cpu()
    n = positions.shape[0]

    inv_cell = torch.linalg.inv(cell)
    # vec[i, j, :] = pos[j] - pos[i]
    vec = positions.unsqueeze(0) - positions.unsqueeze(1)
    # Fractional coordinates: frac[i, j, k] = sum_l inv_cell[k, l] * vec[i, j, l]
    frac = vec @ inv_cell.T
    # Round only along periodic dimensions
    rounded = torch.where(pbc_mask, torch.round(frac), torch.zeros_like(frac))
    shift = rounded.to(torch.long)
    frac_mic = frac - shift.to(frac.dtype)
    # Convert back to cartesian: mic_vec[i, j, :] = sum_l frac_mic[i, j, l] * cell[l, :]
    mic_vec = frac_mic @ cell
    dist_sq = (mic_vec * mic_vec).sum(dim=-1)

    valid = dist_sq < (cutoff * cutoff)
    eye = torch.eye(n, dtype=torch.bool)
    self_zero = eye & (shift == 0).all(dim=-1)
    valid = valid & ~self_zero

    idx = torch.nonzero(valid, as_tuple=False)
    out_shift = -shift[valid]
    pairs: set[tuple[int, int, int, int, int]] = set()
    for k, (i, j) in enumerate(idx.tolist()):
        sx, sy, sz = out_shift[k].tolist()
        pairs.add((i, j, sx, sy, sz))
    return pairs


def to_pair_set(
    mapping: torch.Tensor, shifts: torch.Tensor
) -> set[tuple[int, int, int, int, int]]:
    """Convert kernel output tensors to a comparable set of pair tuples."""
    mapping = mapping.detach().cpu().to(torch.long)
    shifts = shifts.detach().cpu().to(torch.long)
    n_pairs = mapping.shape[1]
    pairs: set[tuple[int, int, int, int, int]] = set()
    for k in range(n_pairs):
        i = int(mapping[0, k].item())
        j = int(mapping[1, k].item())
        sx, sy, sz = (int(v) for v in shifts[k].tolist())
        pairs.add((i, j, sx, sy, sz))
    return pairs


def fcc_lattice(n_cells: int, lattice_const: float = 4.0) -> torch.Tensor:
    """Generate FCC atom positions in an ``n_cells^3`` supercell."""
    basis = torch.tensor(
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]],
        dtype=torch.float64,
    )
    coords = []
    for ix in range(n_cells):
        for iy in range(n_cells):
            for iz in range(n_cells):
                origin = torch.tensor([ix, iy, iz], dtype=torch.float64)
                coords.append((basis + origin) * lattice_const)
    return torch.cat(coords, dim=0)
