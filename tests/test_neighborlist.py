"""Correctness tests for hip_torch_nl.

Each test picks a cutoff smaller than half the smallest cell height, which
keeps the kernel result identical to a brute-force minimum-image search and
makes V1 and V2 produce the same set of pairs.
"""

from __future__ import annotations

import pytest
import torch

from hip_torch_nl import HIP_TORCH_NL_AVAILABLE, hip_torch_nl

from .conftest import fcc_lattice, reference_pairs, requires_gpu, to_pair_set


def _cell(length: float = 10.0, device: torch.device | None = None) -> torch.Tensor:
    cell = torch.eye(3, dtype=torch.float64) * length
    return cell.to(device) if device is not None else cell


def _pbc(value: bool | tuple[bool, bool, bool], device: torch.device) -> torch.Tensor:
    if isinstance(value, bool):
        flags = (value, value, value)
    else:
        flags = value
    return torch.tensor(flags, dtype=torch.bool, device=device)


@requires_gpu
@pytest.mark.parametrize("algorithm", ["direct", "cell_list", "auto"])
def test_random_periodic_matches_reference(device, algorithm):
    torch.manual_seed(0)
    n_atoms = 64
    cell = _cell(10.0, device)
    positions = torch.rand(n_atoms, 3, dtype=torch.float64, device=device) * 10.0
    pbc = _pbc(True, device)
    cutoff = 3.0

    mapping, shifts = hip_torch_nl(
        positions, cell, pbc, torch.tensor(cutoff),
        compatible_mode=False, algorithm=algorithm,
    )
    got = to_pair_set(mapping, shifts)
    expected = reference_pairs(positions, cell, pbc, cutoff)
    assert got == expected


@requires_gpu
@pytest.mark.parametrize("algorithm", ["direct", "cell_list"])
def test_non_periodic_matches_reference(device, algorithm):
    torch.manual_seed(1)
    n_atoms = 50
    cell = _cell(20.0, device)  # large box so wrapping doesn't kick in
    positions = torch.rand(n_atoms, 3, dtype=torch.float64, device=device) * 8.0
    pbc = _pbc(False, device)
    cutoff = 2.5

    mapping, shifts = hip_torch_nl(
        positions, cell, pbc, torch.tensor(cutoff),
        compatible_mode=False, algorithm=algorithm,
    )
    got = to_pair_set(mapping, shifts)
    expected = reference_pairs(positions, cell, pbc, cutoff)
    assert got == expected
    # Non-periodic results must have all-zero shifts.
    assert torch.all(shifts == 0)


@requires_gpu
@pytest.mark.parametrize("algorithm", ["direct", "cell_list"])
def test_mixed_pbc_matches_reference(device, algorithm):
    torch.manual_seed(2)
    n_atoms = 80
    cell = _cell(10.0, device)
    positions = torch.rand(n_atoms, 3, dtype=torch.float64, device=device) * 10.0
    pbc = _pbc((True, False, True), device)
    cutoff = 2.5

    mapping, shifts = hip_torch_nl(
        positions, cell, pbc, torch.tensor(cutoff),
        compatible_mode=False, algorithm=algorithm,
    )
    got = to_pair_set(mapping, shifts)
    expected = reference_pairs(positions, cell, pbc, cutoff)
    assert got == expected
    # The non-periodic axis (y) must have zero shift on every pair.
    assert torch.all(shifts[:, 1] == 0)


@requires_gpu
def test_v1_and_v2_agree(device):
    """V1 and V2 must produce the same pair set for cutoff < min cell height / 2."""
    torch.manual_seed(3)
    n_atoms = 200
    cell = _cell(12.0, device)
    positions = torch.rand(n_atoms, 3, dtype=torch.float64, device=device) * 12.0
    pbc = _pbc(True, device)
    cutoff = 3.5

    m1, s1 = hip_torch_nl(
        positions, cell, pbc, torch.tensor(cutoff),
        compatible_mode=False, algorithm="direct",
    )
    m2, s2 = hip_torch_nl(
        positions, cell, pbc, torch.tensor(cutoff),
        compatible_mode=False, algorithm="cell_list",
    )
    assert to_pair_set(m1, s1) == to_pair_set(m2, s2)


@requires_gpu
def test_fcc_coordination_number(device):
    """In an FCC lattice, every atom has 12 nearest neighbors at r = a/sqrt(2)."""
    a = 4.0
    n_cells = 3
    positions = fcc_lattice(n_cells, lattice_const=a).to(device)
    cell = _cell(n_cells * a, device)
    pbc = _pbc(True, device)
    nearest = a / (2 ** 0.5)
    cutoff = nearest * 1.05  # tight cutoff: only 1st neighbor shell

    mapping, shifts = hip_torch_nl(
        positions, cell, pbc, torch.tensor(cutoff),
        compatible_mode=False, algorithm="cell_list",
    )
    n_atoms = positions.shape[0]
    counts = torch.bincount(mapping[0].cpu(), minlength=n_atoms)
    assert torch.all(counts == 12), f"unexpected coordination numbers: {counts.unique()}"


@requires_gpu
def test_sort_id_orders_first_index(device):
    torch.manual_seed(4)
    n_atoms = 100
    cell = _cell(10.0, device)
    positions = torch.rand(n_atoms, 3, dtype=torch.float64, device=device) * 10.0
    pbc = _pbc(True, device)
    cutoff = 2.5

    mapping, _ = hip_torch_nl(
        positions, cell, pbc, torch.tensor(cutoff),
        compatible_mode=False, sort_id=True, algorithm="direct",
    )
    first = mapping[0].cpu()
    assert torch.all(first[1:] >= first[:-1])


@requires_gpu
def test_dtype_preserved_for_float32_input(device):
    torch.manual_seed(5)
    positions = (torch.rand(40, 3, device=device) * 10.0).to(torch.float32)
    cell = _cell(10.0, device).to(torch.float32)
    pbc = _pbc(True, device)
    _, shifts = hip_torch_nl(
        positions, cell, pbc, torch.tensor(2.5),
        compatible_mode=False, algorithm="direct",
    )
    assert shifts.dtype == torch.float32


@requires_gpu
def test_pairs_are_symmetric(device):
    """If (i, j, S) is a pair then (j, i, -S) must be too (full directed list)."""
    torch.manual_seed(6)
    n_atoms = 60
    cell = _cell(10.0, device)
    positions = torch.rand(n_atoms, 3, dtype=torch.float64, device=device) * 10.0
    pbc = _pbc(True, device)

    mapping, shifts = hip_torch_nl(
        positions, cell, pbc, torch.tensor(2.5),
        compatible_mode=False, algorithm="direct",
    )
    pairs = to_pair_set(mapping, shifts)
    for i, j, sx, sy, sz in pairs:
        assert (j, i, -sx, -sy, -sz) in pairs


@requires_gpu
def test_empty_pair_list_for_tiny_cutoff(device):
    torch.manual_seed(7)
    positions = torch.rand(20, 3, dtype=torch.float64, device=device) * 10.0
    cell = _cell(10.0, device)
    pbc = _pbc(True, device)
    mapping, shifts = hip_torch_nl(
        positions, cell, pbc, torch.tensor(1e-6),
        compatible_mode=False, algorithm="direct",
    )
    assert mapping.shape[1] == 0
    assert shifts.shape[0] == 0


@requires_gpu
def test_rejects_cpu_positions(device):
    positions = torch.rand(10, 3, dtype=torch.float64)
    cell = _cell(10.0)
    pbc = torch.tensor([True, True, True])
    with pytest.raises((ValueError, RuntimeError)):
        hip_torch_nl(
            positions, cell, pbc, torch.tensor(2.5),
            compatible_mode=False, algorithm="direct",
        )


@requires_gpu
@pytest.mark.parametrize(
    "shape",
    [(10, 2), (10, 4), (3, 3, 3)],
)
def test_rejects_bad_position_shapes(device, shape):
    positions = torch.rand(*shape, dtype=torch.float64, device=device)
    cell = _cell(10.0, device)
    pbc = _pbc(True, device)
    with pytest.raises(RuntimeError):
        hip_torch_nl(
            positions, cell, pbc, torch.tensor(2.5),
            compatible_mode=False, algorithm="direct",
        )


def test_unavailable_extension_raises_clear_error(monkeypatch):
    """When the C extension isn't built, the public API must raise a clear error."""
    if HIP_TORCH_NL_AVAILABLE:
        monkeypatch.setattr("hip_torch_nl.HIP_TORCH_NL_AVAILABLE", False)
    positions = torch.zeros(1, 3)
    cell = torch.eye(3)
    pbc = torch.tensor([True, True, True])
    with pytest.raises(RuntimeError, match="not compiled"):
        hip_torch_nl(positions, cell, pbc, torch.tensor(1.0))
