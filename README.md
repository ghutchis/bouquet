# 🌻 BOUQUET 💐

Generate beautiful ensembles of molecular geometries
**B**ayesian **O**ptimization **U**sing **QU**antum **E**nergy **T**ool

This repo contains code for optimizing conformers using Bayesian optimization for active learning and quantum chemistry computations.

*Background*

Conformers define the different geometries with the same molecular bonding graph but different coordinates.
Finding the lowest-energy conformation is a common task in molecular modeling, and one that often requires significant time to solve.
We implement optimal experimental design techniques to solve this problem
following [recent](https://jcheminf.biomedcentral.com/articles/10.1186/s13321-019-0354-7) [work](https://pubs.acs.org/doi/full/10.1021/acs.jctc.0c00648)
that uses Bayesian optimization to optimize dihedral angles.

## Installation

We recommend use of [`pixi`](https://pixi.prefix.dev/):
```bash
pixi install
```

Many parts of the code are available through `pip`:
```bash
pip install '.[all]'
```

### ML potentials

The machine-learned potentials are optional extras, each a drop-in `--energy` /
`--optimizer` choice:

| Method | Model | Install |
| --- | --- | --- |
| `ani` | ANI-2x | `pip install '.[ani]'` |
| `aimnet2`, `aimnet2nse` | AIMNet2 (closed-shell / open-shell) | `pip install '.[aimnet]'` |
| `egret1` | [Egret-1](https://github.com/rowansci/egret-public) (MIT) | `pip install '.[mace]'` or `pixi install -e mace` |
| `uma` | [UMA-S 1.2.1](https://huggingface.co/facebook/UMA) (gated weights, FAIR Chemistry License) | `pip install '.[uma]'` or `pixi install -e uma` |
| `maceoff` | [MACE-OFF24](https://github.com/ACEsuit/mace-off) medium (academic, non-commercial license) | `pip install '.[mace]'` or `pixi install -e mace` |

```bash
bouquet --smiles "C([C@@H](C(=O)O)N)S" --method egret1 --use-gradients
```

The MACE models download their weights on first use into
`~/.cache/bouquet/models` (or `$XDG_CACHE_HOME/bouquet/models`), checked against a
pinned SHA-256. On a cluster without internet access, put the files in a directory
and point `BOUQUET_MODEL_DIR` at it. They run in double precision, on a CUDA GPU
when one is available and otherwise on the CPU. Like ANI-2x, Egret-1 and MACE-OFF
cover neutral, closed-shell molecules in the gas phase (elements H, C, N, O, F, P,
S, Cl, Br, I); bouquet refuses anything else with an error instead of computing
the wrong system.

`uma` is Meta's UMA-S 1.2.1, run on its molecular (`omol`) task. It covers H to Bi, charged
and open-shell molecules included, in the gas phase. To download the weights, request
access on the [model page](https://huggingface.co/facebook/UMA), then log in with
`hf auth login` or set `HF_TOKEN`. On an A100, H100, H200, GB200 or GB300 GPU it uses
fairchem's fast `md` mode. That mode does not run anywhere else, so other GPUs and the CPU
use the general model in double precision, which is much slower on a CPU. It cannot share an
environment with the MACE models (`e3nn` versions conflict), so `.[all]` leaves it out.

### OpenFF force field

`sage` is the [Open Force Field](https://openforcefield.org) 2.3.0 small-molecule force
field, a fast `--energy` / `--optimizer` choice whose bonds and charges are fixed by the
input molecule. It is an optional extra for Python 3.12-3.14:

```bash
pip install '.[openff]'   # or: pixi install -e openff
bouquet --smiles "C([C@@H](C(=O)O)N)S" --method sage
```

It covers closed-shell molecules in the gas phase, charged ones included (elements H, C,
N, O, F, P, S, Cl, Br, I). Unusual functional groups without parameters are refused with
an error.

To score with GFN2-xTB instead, use `--energy gfn2 --optimizer sage`. That also needs
`xtb-python`, which the pixi environments include and `pip` does not install.

## Use

`bouquet` provides a simple interface to the code. To optimize cysteine with default arguments.

```bash
bouquet --smiles "C([C@@H](C(=O)O)N)S"
```

This will produce a folder in the `solutions` directory containing the optimized geometry
(`final.xyz`) and many other files for debugging.

### Common options

Call `bouquet --help` for the full list. The most useful flags:

**Input**

| Flag | Default | Description |
| --- | --- | --- |
| `--smiles` | — | SMILES string of the molecule to optimize |
| `--file` | — | Read the starting structure from a file instead of a SMILES string |
| `--conformer-file` | — | File of multiple conformers to use as initial guesses (overrides `--init-steps`) |
| `--name` | SMILES / file name | Output name for the run directory |
| `--out-dir` | `solutions/…` | Explicit output directory |
| `--seed` | random | Random seed for reproducible runs |

**Search budget & outputs**

| Flag | Default | Description |
| --- | --- | --- |
| `--auto` | off | Scale the number of steps to the number of detected dihedrals |
| `--num-steps` | `32` | Number of Bayesian-optimization steps |
| `--init-steps` | auto | Number of initial guesses before optimization begins (default `min(12, max(5, d + 2))` for `d` active dihedrals) |
| `--ensemble` | off | Harvest and tightly optimize a Boltzmann conformer ensemble (`ensemble_final.xyz` + `ensemble.csv`) |
| `--use-gradients` | off | Use analytic torsion gradients (`dE/dtheta`) in the GP surrogate |
| `--priors` | off | Enable PiBO torsion priors (bare flag uses bundled `gfn2_priors.json`, or pass a custom JSON) |

**Energy / geometry**

| Flag | Default | Description |
| --- | --- | --- |
| `--method` | — | Shorthand setting both `--energy` and `--optimizer` |
| `--energy` | `gfn2` | Energy method (`aimnet2`, `aimnet2nse`, `ani`, `b3lyp`, `b973c`, `egret1`, `gfn0`, `gfn2`, `gfnff`, `hf3c`, `maceoff`, `mmff`, `mp2`, `r2scan3c`, `sage`, `uff`, `uma`, `wb97x`; run `--list-methods` for installed ones) |
| `--optimizer` | `gfnff` | Method used for geometry relaxation |
| `--relax` / `--no-relax` | on | Relax non-dihedral degrees of freedom before scoring each energy |
| `--charge` / `--spin` | auto | Total molecular charge and spin multiplicity (`2S+1`) |
| `--solvent` | gas phase | Implicit solvent model (e.g. `water`; supported by `gfn2`, `gfnff`, and Psi4 methods) |
