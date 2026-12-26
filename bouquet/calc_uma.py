"""UMA machine-learned potentials (Meta FAIR Chemistry), run through fairchem-core."""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import TYPE_CHECKING

import torch
from ase.calculators.calculator import Calculator
from fairchem.core import FAIRChemCalculator, pretrained_mlip
from fairchem.core.units.mlip_unit.api.inference import (
    InferenceSettings,
    UMANitroNotSupportedError,
)
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from bouquet.calculator import float64_torch_device

if TYPE_CHECKING:
    from rdkit import Chem

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _predict_unit(model: str, formula: str, charge: int, multiplicity: int):
    """`model` set up for many evaluations of one molecule.

    The first evaluation specializes it to that molecule's composition, charge and spin
    (the cache key), and another molecule raises an error. The energy and optimizer
    calculators of a run share one: loading reads 2.3 GB.

    On a GPU that is fairchem's "md" mode. It needs a recent data-center GPU and never runs
    on a CPU, and fairchem does not fall back from it, so everywhere else the general model
    runs with the same specialization (merged experts). That is in float64: float32 forces
    are noisy at the 1e-3 eV/Å the tight relax converges to. On a CPU, float64 takes
    1.4-1.8x as long as float32.
    """
    device = float64_torch_device()
    if device == "cuda":
        try:
            return pretrained_mlip.get_predict_unit(model, "md", device=device)
        except UMANitroNotSupportedError as error:
            reason = str(error).splitlines()[0]
            logger.warning(f"UMA runs without its fast GPU mode: {reason}")
    settings = InferenceSettings(
        merge_mole=True,
        activation_checkpointing=False,
        base_precision_dtype=torch.float64,
        auto_add_default_untrained_tasks=False,  # no stress: molecules are not periodic
    )
    return pretrained_mlip.get_predict_unit(model, settings, device=device)


class UMACalculator(FAIRChemCalculator):
    """ASE calculator for a UMA model's molecular task (OMol25, ωB97M-V/def2-TZVPD)."""

    # fairchem's own also compares the charge and spin in atoms.info, which are fixed here.
    check_state = Calculator.check_state

    def __init__(self, model: str, mol: Chem.Mol, charge: int, multiplicity: int):
        unit = _predict_unit(model, CalcMolFormula(mol), charge, multiplicity)
        super().__init__(unit, task_name="omol")
        self._info = {"charge": charge, "spin": multiplicity}

    def calculate(self, atoms, properties, system_changes):
        atoms = atoms.copy()
        atoms.info.update(self._info)  # where fairchem reads them
        super().calculate(atoms, properties, system_changes)
