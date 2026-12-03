"""Why is a bouquet step ~10x slower on the cluster than on a laptop?

Times a ladder of kernels that each isolate ONE candidate cause, so the
cluster/laptop ratio per kernel says which cause dominates:

  python_loop     interpreter speed (clock + IPC); no BLAS, no memory traffic
  torch_smallops  PyTorch dispatcher overhead on tiny tensors (LogEI is many small ops)
  gemm_256        in-cache f64 GEMM: raw core FLOPs + BLAS library (MKL vs Accelerate/AMX)
  stream_triad    memory bandwidth (numpy, 160 MB arrays)
  gemv_4000       f64 matrix-vector on a 128 MB matrix: bandwidth through BLAS
  trsm_4000_24    the acquisition's triangular solve (N=4000, 24 restarts), f64 and f32
  acq_call[_N520] one real LogEI forward+backward on a d=12 gradient GP (N~3900 / N=520)
  acq_opt_N*      the whole clash-constrained optimizer (24 restarts): its call count
                  exposes BoTorch falling off the batched L-BFGS-B fast path
  xtb_gfn2        one GFN2 single point on m275_d12 (fixed-seed RDKit geometry), fresh SCF

The env block also records package versions, BoTorch's fast-path blockers, and the
first cold GP fit (cold_fit_s on acq_call_N520), which carries any one-time
library-loading cost.

Reading the ratios:
  * all ratios ~equal (incl. python_loop)  -> slow clock / CPU throttling / time-sliced
  * python_loop ~1-2x, BLAS kernels >>     -> BLAS library / no AMX (laptop advantage)
  * stream/gemv/trsm >> gemm_256           -> memory bandwidth (worse with co-tenants)
  * cpu/wall < ~0.9 on any kernel          -> this process was descheduled (contention)
  * cgroup nr_throttled grows              -> CPU quota throttling (too many threads)

Usage
  # laptop baseline (once)
  KMP_DUPLICATE_LIB_OK=TRUE pixi run python scripts/node_diag.py --json diag_laptop.json
  # cluster (see scripts/node_diag.slurm for alone vs concurrent copies)
  pixi run python scripts/node_diag.py --json diag_node.json --compare diag_laptop.json
  # multi-threaded variant (is --cpus-per-task>1 per trial worth it?)
  NODE_DIAG_THREADS=4 pixi run python scripts/node_diag.py --json diag_t4.json
  # compare afterwards
  pixi run python scripts/node_diag.py --compare diag_laptop.json --load diag_node*.json
"""

import os

# NODE_DIAG_THREADS=k tests whether giving a trial k BLAS/torch threads helps
# (production pins 1 for bit-reproducibility; see _bench.runner.single_thread_env).
THREADS = int(os.environ.get("NODE_DIAG_THREADS", "1"))
for _v in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_v] = str(THREADS)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import socket  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(THREADS)


# ----------------------------------------------------------------- environment
def _read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def _cgroup_dir():
    """This process's cgroup v2 directory (None on macOS / cgroup v1)."""
    txt = _read("/proc/self/cgroup")
    if not txt:
        return None
    for line in txt.splitlines():
        if line.startswith("0::"):
            return Path("/sys/fs/cgroup") / line[3:].lstrip("/")
    return None


def cgroup_cpu_stat():
    d = _cgroup_dir()
    txt = _read(d / "cpu.stat") if d else None
    if not txt:
        return None
    return {k: int(v) for k, v in (l.split() for l in txt.splitlines())}


def environment():
    env = {
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "torch_blas": re.findall(
            r"(?:BLAS_INFO|LAPACK_INFO|USE_MKL|CPU capability usage)[=:] ?\w+",
            torch.__config__.show(),
        ),
        "numpy": np.__version__,
        "versions": _versions(),
        "botorch_fast_path_blockers": _fast_path_blockers(),
        "os_cpu_count": os.cpu_count(),
        "loadavg": os.getloadavg(),
        "thread_env": {
            k: os.environ.get(k)
            for k in (
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "KMP_BLOCKTIME",
                "OMP_PROC_BIND",
                "MKL_CBWR",
            )
        },
        "slurm": {
            k: v
            for k, v in os.environ.items()
            if k
            in (
                "SLURM_JOB_ID",
                "SLURM_ARRAY_TASK_ID",
                "SLURM_CPUS_PER_TASK",
                "SLURM_JOB_PARTITION",
                "SLURM_NODELIST",
                "SLURM_CPU_BIND",
            )
        },
    }
    if hasattr(os, "sched_getaffinity"):
        env["affinity"] = sorted(os.sched_getaffinity(0))
    d = _cgroup_dir()
    if d:
        env["cgroup_cpu_max"] = _read(d / "cpu.max")
        env["cgroup_cpuset"] = _read(d / "cpuset.cpus.effective")
    cpuinfo = _read("/proc/cpuinfo")
    if cpuinfo:
        lines = cpuinfo.splitlines()
        env["cpu_model"] = next(
            (l.split(":", 1)[1].strip() for l in lines if l.startswith("model name")), None
        )
        flags = next((l.split(":", 1)[1].split() for l in lines if l.startswith("flags")), [])
        env["cpu_flags"] = [
            f for f in ("avx2", "fma", "avx512f", "avx512_bf16", "amx_tile") if f in flags
        ]
        mhz = [float(l.split(":")[1]) for l in lines if l.startswith("cpu MHz")]
        if mhz:
            env["cpu_mhz_min_med_max"] = (min(mhz), statistics.median(mhz), max(mhz))
        # SMT sibling of our first core: if a co-tenant runs there we share the core.
        aff = env.get("affinity") or [0]
        env["smt_siblings_of_first_cpu"] = _read(
            f"/sys/devices/system/cpu/cpu{aff[0]}/topology/thread_siblings_list"
        )
        env["governor"] = _read(f"/sys/devices/system/cpu/cpu{aff[0]}/cpufreq/scaling_governor")
    else:
        try:
            env["cpu_model"] = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout.strip()
        except Exception:
            pass
    status = _read("/proc/self/status")
    if status:
        env["threads_after_import"] = next(
            (int(l.split()[1]) for l in status.splitlines() if l.startswith("Threads:")), None
        )
    return env


def _versions():
    import importlib.metadata as md

    out = {}
    for pkg in (
        "torch",
        "botorch",
        "gpytorch",
        "linear_operator",
        "scipy",
        "numpy",
        "xtb",
        "ase",
        "rdkit",
    ):
        try:
            out[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            out[pkg] = None
    return out


def _fast_path_blockers():
    """Why BoTorch would NOT use its batched L-BFGS-B for bouquet's call ([] = fast).
    The SciPy-version gate is the one that can differ between machines. Same check
    bouquet runs at startup; any failure is recorded rather than aborting the report."""
    try:
        from bouquet.surrogate import botorch_fast_path_blockers

        return botorch_fast_path_blockers()
    except Exception as e:
        return [f"unknown ({e!r})"]


# --------------------------------------------------------------------- timing
def bench(fn, reps, warmup=1):
    """Median wall and summed cpu/wall ratio over ``reps`` calls of ``fn``."""
    for _ in range(warmup):
        fn()
    walls, cpu0, w0 = [], time.process_time(), time.perf_counter()
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        walls.append(time.perf_counter() - t)
    cpu, wall = time.process_time() - cpu0, time.perf_counter() - w0
    return {
        "median_ms": 1e3 * statistics.median(walls),
        "min_ms": 1e3 * min(walls),
        "cpu_over_wall": cpu / wall if wall > 0 else None,
        "reps": reps,
    }


def k_python_loop():
    s = 0
    for i in range(2_000_000):
        s += i * i % 7
    return s


def k_torch_smallops():
    x = torch.rand(24, 12, dtype=torch.float64)
    for _ in range(500):
        x = (x * 1.0001 + 0.1).sin().clamp(-1, 1)
    return x


def make_kernels(quick):
    g = torch.Generator().manual_seed(0)
    ks = {}
    ks["python_loop"] = (k_python_loop, 3 if quick else 7)
    ks["torch_smallops"] = (k_torch_smallops, 5 if quick else 20)

    a256 = torch.rand(256, 256, dtype=torch.float64, generator=g)
    ks["gemm_256"] = (lambda: a256 @ a256, 50 if quick else 200)

    n = 20_000_000
    sa, sb, sc = np.empty(n), np.random.rand(n), np.random.rand(n)
    ks["stream_triad"] = (
        lambda: np.add(sb, np.multiply(sc, 3.0, out=sa), out=sa),
        3 if quick else 10,
    )

    N = 4000
    m = torch.rand(N, N, dtype=torch.float64, generator=g)
    L = torch.linalg.cholesky(m @ m.T / N + torch.eye(N, dtype=torch.float64))
    del m
    v = torch.rand(N, dtype=torch.float64, generator=g)
    rhs = torch.rand(N, 24, dtype=torch.float64, generator=g)
    L32, rhs32 = L.float(), rhs.float()
    ks["gemv_4000"] = (lambda: L @ v, 10 if quick else 40)
    ks["trsm_4000_24_f64"] = (
        lambda: torch.linalg.solve_triangular(L, rhs, upper=False),
        5 if quick else 20,
    )
    ks["trsm_4000_24_f32"] = (
        lambda: torch.linalg.solve_triangular(L32, rhs32, upper=False),
        5 if quick else 20,
    )
    return ks


def _synthetic_gp(n, n_cold, D=12):
    """A d=12 gradient GP the way gradfreeze builds it: cold-fit on the first
    ``n_cold`` points, then condition on all ``n`` with those hypers frozen.
    Returns (gp, best_f, timings)."""
    from bouquet import surrogate as S

    rng = np.random.default_rng(1)
    X = rng.uniform(0, 360, size=(n, D))
    t = np.deg2rad(X)
    E = 0.03 * np.cos(t).sum(1) + 0.01 * np.cos(2 * t[:, 0] - t[:, 1])
    G = -0.03 * np.sin(t)
    coupling = np.sin(2 * t[:, 0] - t[:, 1])
    G[:, 0] -= 0.02 * coupling
    G[:, 1] += 0.01 * coupling
    E = E - E[0]
    tx, raw, grad = torch.tensor(X / 360.0), torch.tensor(E), torch.tensor(G)
    big = torch.full((n,), 1e9, dtype=torch.float64)

    def prep(k):
        neg = -raw[:k, None]
        std = neg.std(0, keepdim=True)
        return tx[:k], (neg - neg.mean(0, keepdim=True)) / std, std

    x0, y0, s0 = prep(n_cold)
    t0 = time.perf_counter()
    gp = S.fit_gradient_gp(
        x0,
        y0,
        raw[:n_cold],
        big[:n_cold],
        grad[:n_cold],
        s0,
        gradient_matrix_cap=4000,
        gradient_window_min=50,
    )
    timings = {"cold_fit_s": time.perf_counter() - t0}
    if n > n_cold:
        hyp = {k: v.detach().clone() for k, v in gp.state_dict().items()}
        x1, y1, s1 = prep(n)
        t0 = time.perf_counter()
        gp = S.fit_gradient_gp(
            x1,
            y1,
            raw,
            big,
            grad,
            s1,
            frozen_hypers=hyp,
            gradient_matrix_cap=4000,
            gradient_window_min=50,
        )
        timings["condition_s"] = time.perf_counter() - t0
    else:
        y1 = y0
    return gp, y1.max(), timings


def _fake_feasible(deg):
    """Deterministic ~12% 'clash-free' region, so the clash-constrained path runs."""
    deg = np.atleast_2d(deg)
    h = np.sin(deg @ np.arange(1, deg.shape[1] + 1) * 0.0137) * 43758.5453
    return (h - np.floor(h)) < 0.12


def acq_kernels(quick):
    """LogEI per-call cost AND the whole clash-constrained optimizer (24 restarts),
    at an early-run (n=40, N=520) and a late-run (N~3900) operating point. The
    optimizer kernels record how many acquisition calls they made, so a cluster run
    that makes more calls (e.g. BoTorch off its batched L-BFGS-B fast path) shows up
    as acq_calls, not as a slower per-call cost."""
    D = 12
    out = {}
    bounds = torch.stack([torch.zeros(D, dtype=torch.float64), torch.ones(D, dtype=torch.float64)])
    for tag, (n, n_cold) in {"N520": (40, 40), "N3900": (300, 150)}.items():
        try:
            out.update(_acq_kernels_at(tag, n, n_cold, D, bounds, quick))
        except Exception as e:  # keep the other operating point
            out[f"acq_opt_{tag}"] = {"error": repr(e)}
    return out


def _acq_kernels_at(tag, n, n_cold, D, bounds, quick):
    """Per-call and whole-optimizer timings at one (n, N) operating point."""
    from botorch.acquisition.analytic import LogExpectedImprovement

    from bouquet import surrogate as S

    out = {}
    gp, best_f, tm = _synthetic_gp(n, n_cold, D)
    acqf = LogExpectedImprovement(gp, best_f=best_f, maximize=True)
    N = int(gp._L.shape[0])
    Xq = torch.rand(24, 1, D, dtype=torch.float64, requires_grad=True)

    def call():
        Xq.grad = None
        acqf(Xq).sum().backward()

    name = "acq_call" if tag == "N3900" else f"acq_call_{tag}"
    out[name] = dict(bench(call, 5 if quick else 30, warmup=2), N=N, **tm)
    print(
        f"  {name:18s} {out[name]['median_ms']:9.2f} ms  (N={N}, "
        f"cold fit {tm['cold_fit_s']:.2f} s)",
        flush=True,
    )

    # Count acquisition calls with our own hook (not the optimizer's ``stats``
    # argument), so this also works against an older bouquet checkout. The
    # Sobol-pool scoring call is included, so this is ~1 more than acq_calls.
    stats = {"calls": 0, "points": 0}

    def hook(_mod, args):
        stats["calls"] += 1
        stats["points"] += math.prod(args[0].shape[:-1])

    def opt():
        torch.manual_seed(7)
        stats.update(calls=0, points=0)
        handle = acqf.register_forward_pre_hook(hook)
        try:
            S.optimize_acqf_clash_free(acqf, bounds, 24, 24, _fake_feasible, seed_offset=7)
        finally:
            handle.remove()

    r = bench(opt, 1 if quick else 3, warmup=1)
    calls = stats["calls"]
    out[f"acq_opt_{tag}"] = dict(
        r,
        N=N,
        acq_calls=calls,
        acq_points=stats["points"],
        ms_per_call=r["median_ms"] / calls if calls else None,
    )
    print(f"  {'acq_opt_' + tag:18s} {r['median_ms']:9.2f} ms  ({calls} calls)", flush=True)
    return out


# A d=12 benchmark molecule (m275_d12), embedded with a fixed seed so every node
# computes the identical geometry; nothing outside the tracked repo is needed.
XTB_SMILES = "FC(F)(F)C(OB(OC(C(F)(F)F)C(F)(F)F)OC(C(F)(F)F)C(F)(F)F)C(F)(F)F"


def xtb_kernel(quick):
    from ase import Atoms
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from xtb.ase.calculator import XTB

    mol = Chem.AddHs(Chem.MolFromSmiles(XTB_SMILES))
    params = AllChem.ETKDGv3()
    params.randomSeed = 0xF00D
    AllChem.EmbedMolecule(mol, params)
    AllChem.MMFFOptimizeMolecule(mol)
    atoms = Atoms(
        [a.GetSymbol() for a in mol.GetAtoms()], positions=mol.GetConformer().GetPositions()
    )
    calc = XTB(method="GFN2-xTB")
    atoms.calc = calc

    def sp():
        calc.reset()  # fresh SCF guess every call, like a new geometry
        atoms.get_potential_energy()

    return sp, 3 if quick else 10, len(atoms)


# ----------------------------------------------------------------------- main
def run(quick, skip_acq, skip_xtb):
    out = {"env": environment(), "kernels": {}}
    cg0 = cgroup_cpu_stat()
    t0 = time.perf_counter()
    for name, (fn, reps) in make_kernels(quick).items():
        out["kernels"][name] = bench(fn, reps)
        print(f"  {name:18s} {out['kernels'][name]['median_ms']:9.2f} ms", flush=True)
    if not skip_acq:
        out["kernels"].update(acq_kernels(quick))
    if not skip_xtb:
        try:
            fn, reps, nat = xtb_kernel(quick)
            out["kernels"]["xtb_gfn2"] = dict(bench(fn, reps), natoms=nat)
            print(
                f"  {'xtb_gfn2':18s} {out['kernels']['xtb_gfn2']['median_ms']:9.2f} ms  ({nat} atoms)"
            )
        except Exception as e:
            out["kernels"]["xtb_gfn2"] = {"error": repr(e)}
    out["wall_s"] = time.perf_counter() - t0
    cg1 = cgroup_cpu_stat()
    if cg0 and cg1:
        out["cgroup_delta"] = {k: cg1[k] - cg0.get(k, 0) for k in cg1}
    status = _read("/proc/self/status")
    if status:
        out["env"]["threads_at_end"] = next(
            (int(l.split()[1]) for l in status.splitlines() if l.startswith("Threads:")), None
        )
    k = out["kernels"]
    if "stream_triad" in k:  # 3 arrays x 8 B x 20M per triad
        k["stream_triad"]["GBps"] = 3 * 8 * 20e6 / (k["stream_triad"]["median_ms"] / 1e3) / 1e9
    if "gemv_4000" in k:
        k["gemv_4000"]["GBps"] = 8 * 4000**2 / (k["gemv_4000"]["median_ms"] / 1e3) / 1e9
    if "gemm_256" in k:
        k["gemm_256"]["GFLOPs"] = 2 * 256**3 / (k["gemm_256"]["median_ms"] / 1e3) / 1e9
    return out


def compare(base, others):
    names = list(base["kernels"])
    for o in others:
        names += [n for n in o["kernels"] if n not in names]
    hdr = f"{'kernel':18s} {'base ms':>9s}" + "".join(
        f" {o['env']['host'][:10] + ':' + str(o['env'].get('slurm', {}).get('SLURM_ARRAY_TASK_ID', '')):>14s}"
        for o in others
    )
    print("\nratio = this run / base   (cpu/wall in brackets when < 0.9)")
    print(hdr)
    for n in names:
        b = base["kernels"].get(n, {})
        bm = b.get("median_ms")
        row = f"{n:18s} {'-' if bm is None else f'{bm:9.2f}':>9}"
        for o in others:
            r = o["kernels"].get(n, {})
            if bm and r.get("median_ms"):
                cell = f"{r['median_ms'] / bm:6.1f}x"
                cw = r.get("cpu_over_wall")
                if cw is not None and cw < 0.9:
                    cell += f" [{cw:.2f}]"
            else:
                cell = "-"
            row += f" {cell:>14s}"
        print(row)
    for o in others:
        e = o["env"]
        print(
            f"\n{e['host']}: {e.get('cpu_model')}  flags={e.get('cpu_flags')}  "
            f"MHz={e.get('cpu_mhz_min_med_max')}  load={e.get('loadavg')}  "
            f"affinity={e.get('affinity')}  smt={e.get('smt_siblings_of_first_cpu')}  "
            f"threads={e.get('threads_after_import')}->{e.get('threads_at_end')}  "
            f"blas={e.get('torch_blas')}"
        )
        print(
            f"  versions={e.get('versions')}  fast_path_blockers={e.get('botorch_fast_path_blockers')}"
        )
        k = o["kernels"]
        opt = "  ".join(
            f"{n}: {k[n].get('acq_calls')} calls, {k[n].get('ms_per_call') or 0:.2f} ms/call"
            for n in k
            if n.startswith("acq_opt_") and "acq_calls" in k[n]
        )
        fits = "  ".join(
            f"{n} cold fit {k[n]['cold_fit_s']:.2f} s"
            for n in k
            if n.startswith("acq_call") and "cold_fit_s" in k[n]
        )
        if opt or fits:
            print(f"  {opt}  {fits}")
        if o.get("cgroup_delta"):
            cd = o["cgroup_delta"]
            print(
                f"  cgroup: nr_throttled +{cd.get('nr_throttled')}  "
                f"throttled_usec +{cd.get('throttled_usec')}  usage_usec +{cd.get('usage_usec')}"
            )


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--json", help="write this run's results here")
    p.add_argument("--compare", help="baseline JSON (e.g. the laptop run)")
    p.add_argument("--load", nargs="*", help="compare these saved runs instead of running")
    p.add_argument("--quick", action="store_true", help="fewer reps (~1 min)")
    p.add_argument("--skip-acq", action="store_true")
    p.add_argument("--skip-xtb", action="store_true")
    a = p.parse_args()

    if a.load:
        runs = [json.loads(Path(f).read_text()) for f in a.load]
    else:
        print(f"node_diag on {socket.gethostname()}", flush=True)
        res = run(a.quick, a.skip_acq, a.skip_xtb)
        if a.json:
            Path(a.json).write_text(json.dumps(res, indent=1, default=str))
        runs = [res]
    if a.compare:
        compare(json.loads(Path(a.compare).read_text()), runs)
    elif not a.load:
        print(json.dumps(runs[0]["env"], indent=1, default=str))


if __name__ == "__main__":
    main()
