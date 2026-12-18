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
| `--energy` | `gfn2` | Energy method (`aimnet2`, `aimnet2nse`, `ani`, `b3lyp`, `b973c`, `gfn0`, `gfn2`, `gfnff`, `hf3c`, `mmff`, `mp2`, `r2scan3c`, `uff`, `wb97x`; run `--list-methods` for installed ones) |
| `--optimizer` | `gfnff` | Method used for geometry relaxation |
| `--relax` / `--no-relax` | on | Relax non-dihedral degrees of freedom before scoring each energy |
| `--charge` / `--spin` | auto | Total molecular charge and spin multiplicity (`2S+1`) |
| `--solvent` | gas phase | Implicit solvent model (e.g. `water`; supported by `gfn2`, `gfnff`, and Psi4 methods) |
