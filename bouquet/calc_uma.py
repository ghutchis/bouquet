"""UMA machine-learned potentials (Meta FAIR Chemistry), run through fairchem-core."""

from __future__ import annotations

import logging

import numpy as np
import torch
from ase.calculators.calculator import CalculationFailed
from fairchem.core import FAIRChemCalculator, pretrained_mlip
from fairchem.core.units.mlip_unit.api.inference import (
    InferenceSettings,
    UMANitroNotSupportedError,
)

logger = logging.getLogger(__name__)


def _predict_unit(model: str):
    """`model` set up for many evaluations of one molecule.

    On a GPU that is fairchem's "md" mode. It needs a data-center GPU (A100, H100, H200,
    GB200 or GB300) and never runs on a CPU, and fairchem does not fall back from it, so
    everywhere else the general model runs with the same specialization to one molecule
    (merged experts). That is in float64: float32 forces are noisy at the 1e-3 eV/Å the
    tight relax converges to. On a CPU, float64 takes 1.4-1.8x as long as float32.
    """
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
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
    """ASE calculator for a UMA model's molecular task (OMol25, ωB97M-V/def2-TZVPD).

    Each instance loads its own model, because the first evaluation specializes it to that
    molecule's composition, charge and spin; another molecule raises an error.
    """

    def __init__(self, model: str, charge: int = 0, multiplicity: int = 1):
        super().__init__(_predict_unit(model), task_name="omol")
        self._info = {"charge": charge, "spin": multiplicity}

    def _with_info(self, atoms):
        # fairchem reads charge and spin from atoms.info, where bouquet puts only the charge;
        # a missing spin would become a singlet and make every cached result look stale.
        atoms = atoms.copy()
        atoms.info.update(self._info)
        return atoms

    def check_state(self, atoms, tol=1e-15):
        return super().check_state(self._with_info(atoms), tol)

    def calculate(self, atoms, properties, system_changes):
        # An atom at NaN has no neighbours, so the model would return an ordinary energy.
        if not np.isfinite(atoms.positions).all():
            raise CalculationFailed("UMA was given a geometry with non-finite coordinates")
        super().calculate(self._with_info(atoms), properties, system_changes)
