"""Benchmark hip_torch_nl V1, V2, and the auto selector across system sizes.

Usage:
    python -m benchmarks.run_benchmarks --sizes 500 1000 2000 4000 8000
    python -m benchmarks.run_benchmarks --include-reference

The reference (``torch_sim.neighbors.standard_nl``) runs on CPU and is only
included when ``--include-reference`` is passed, since it dominates wall time
at larger sizes.
"""

from __future__ import annotations

import argparse
import statistics
import time
from dataclasses import dataclass

import torch

from hip_torch_nl import HIP_TORCH_NL_AVAILABLE, hip_torch_nl


@dataclass
class Result:
    label: str
    n_atoms: int
    n_pairs: int
    median_ms: float
    min_ms: float

    def fmt(self) -> str:
        return (
            f"{self.label:<14} n={self.n_atoms:>6}  "
            f"pairs={self.n_pairs:>9}  "
            f"median={self.median_ms:>8.2f} ms  "
            f"min={self.min_ms:>8.2f} ms"
        )


def make_inputs(n_atoms: int, density: float, cutoff: float, device: torch.device):
    """Build a cubic periodic box matching the requested number density."""
    box = (n_atoms / density) ** (1.0 / 3.0)
    cell = torch.eye(3, dtype=torch.float64, device=device) * box
    positions = torch.rand(n_atoms, 3, dtype=torch.float64, device=device) * box
    pbc = torch.tensor([True, True, True], dtype=torch.bool, device=device)
    cutoff_t = torch.tensor(cutoff, dtype=torch.float64)
    return positions, cell, pbc, cutoff_t, box


def time_callable(fn, *, warmup: int, repeats: int) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    samples_ms: list[float] = []
    for _ in range(repeats):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        samples_ms.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(samples_ms), min(samples_ms)


def bench_size(
    n_atoms: int,
    *,
    cutoff: float,
    density: float,
    repeats: int,
    warmup: int,
    device: torch.device,
    include_reference: bool,
) -> list[Result]:
    positions, cell, pbc, cutoff_t, box = make_inputs(n_atoms, density, cutoff, device)
    half_min_height = box / 2.0
    if cutoff >= half_min_height:
        raise ValueError(
            f"cutoff {cutoff} must be < half cell height {half_min_height:.3f} "
            f"for n={n_atoms} at density {density}; reduce cutoff or density"
        )

    out: list[Result] = []
    for label, algorithm in [("v1 direct", "direct"), ("v2 cell_list", "cell_list"), ("auto", "auto")]:
        try:
            mapping, _ = hip_torch_nl(
                positions, cell, pbc, cutoff_t, compatible_mode=False, algorithm=algorithm,
            )
            n_pairs = int(mapping.shape[1])
            median, fastest = time_callable(
                lambda alg=algorithm: hip_torch_nl(
                    positions, cell, pbc, cutoff_t, compatible_mode=False, algorithm=alg,
                ),
                warmup=warmup,
                repeats=repeats,
            )
            out.append(Result(label, n_atoms, n_pairs, median, fastest))
        except RuntimeError as e:
            out.append(Result(f"{label} [OOM]", n_atoms, 0, float("nan"), float("nan")))
            print(f"  {label} OOM at n={n_atoms}: {e}")

    if include_reference:
        try:
            from torch_sim.neighbors import standard_nl
        except ImportError:
            print("  --include-reference set but torch_sim is not installed; skipping")
        else:
            positions_cpu = positions.detach().cpu().to(torch.float32)
            cell_cpu = cell.detach().cpu().to(torch.float32)
            pbc_cpu = bool(pbc.detach().cpu().all().item())
            cutoff_cpu = torch.tensor(cutoff, dtype=torch.float32)
            mapping, _ = standard_nl(positions_cpu, cell_cpu, pbc_cpu, cutoff_cpu)
            n_pairs = int(mapping.shape[1])
            median, fastest = time_callable(
                lambda: standard_nl(positions_cpu, cell_cpu, pbc_cpu, cutoff_cpu),
                warmup=max(warmup // 2, 1),
                repeats=max(repeats // 2, 1),
            )
            out.append(Result("standard_nl", n_atoms, n_pairs, median, fastest))

    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=[500, 1000, 2000, 4000, 8000, 16000],
        help="System sizes (number of atoms) to benchmark.",
    )
    parser.add_argument("--cutoff", type=float, default=3.0, help="Neighbor cutoff distance.")
    parser.add_argument(
        "--density",
        type=float,
        default=0.05,
        help="Number density (atoms / volume) — sets cubic box size for each n.",
    )
    parser.add_argument("--repeats", type=int, default=10, help="Timed iterations per config.")
    parser.add_argument("--warmup", type=int, default=3, help="Warmup iterations per config.")
    parser.add_argument(
        "--include-reference",
        action="store_true",
        help="Also time torch_sim.neighbors.standard_nl on CPU for comparison.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Seed for deterministic positions.")
    args = parser.parse_args()

    if not HIP_TORCH_NL_AVAILABLE:
        print("hip_torch_nl extension is not built. Install with `pip install -e .` first.")
        return 1
    if not torch.cuda.is_available():
        print("HIP/CUDA device not available; cannot benchmark.")
        return 1

    torch.manual_seed(args.seed)
    device = torch.device("cuda")

    print(f"Device:   {torch.cuda.get_device_name(0)}")
    print(f"Cutoff:   {args.cutoff}")
    print(f"Density:  {args.density} atoms/vol  (cubic box ~ (n/density)^(1/3))")
    print(f"Repeats:  {args.repeats} (warmup {args.warmup})")
    print()

    all_results: list[Result] = []
    for n in args.sizes:
        print(f"--- n_atoms = {n} ---")
        try:
            results = bench_size(
                n,
                cutoff=args.cutoff,
                density=args.density,
                repeats=args.repeats,
                warmup=args.warmup,
                device=device,
                include_reference=args.include_reference,
            )
        except ValueError as e:
            print(f"  skipping: {e}")
            continue
        for r in results:
            print("  " + r.fmt())
        all_results.extend(results)
        print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
