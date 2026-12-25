"""OpenFF (SMIRNOFF) force field calculator, evaluated with OpenMM."""

from __future__ import annotations

# numpy/rdkit are only touched inside method bodies once annotations are strings
# (the ASE Calculator base class still loads eagerly). Python 3.15+.
__lazy_modules__ = [
    "numpy",
    "rdkit",
]

from functools import cache
from textwrap import shorten

import numpy as np
from ase.calculators.calculator import Calculator, all_changes
from ase.units import kJ, mol, nm
from rdkit import Chem

_KJ_PER_MOL = kJ / mol  # in eV


@cache
def _force_field(offxml: str):
    """The parsed force field, once per process: it holds no per-molecule state."""
    from openff.toolkit import ForceField

    return ForceField(offxml)


class OpenFFCalculator(Calculator):
    """ASE Calculator for an OpenFF force field.

    Bonds, atom parameters and partial charges are assigned once, from the RDKit
    molecule's connectivity, so no geometry can change them.

    Implemented properties:
        - energy (in eV)
        - forces
    """

    implemented_properties = ["energy", "forces"]

    def __init__(self, mol: Chem.Mol, offxml: str, **kwargs):
        """Initialize the OpenFF calculator.

        Args:
            mol: RDKit molecule with explicit hydrogens
            offxml: Force field file shipped by openff-forcefields. It must be an
                ``openff_unconstrained-*`` file: the plain ones constrain the X-H bonds
                and leave their energy out, so a hydrogen could drift off for free.
        """
        super().__init__(**kwargs)
        import openmm

        system = self._create_system(mol, offxml)
        if system.getNumConstraints():
            raise ValueError(
                f"{offxml} constrains {system.getNumConstraints()} bond(s) or angle(s) of this "
                "molecule, which leaves their energy out; use an unconstrained force field"
            )
        # The Reference platform is double precision and the faster one up to roughly 100
        # atoms; the CPU platform is ~3x faster at 650. The integrator is required but unused.
        self._context = openmm.Context(
            system,
            openmm.VerletIntegrator(0.001),
            openmm.Platform.getPlatformByName("Reference"),
        )

    @staticmethod
    def _create_system(mol: Chem.Mol, offxml: str):
        """The OpenMM system for `mol`; ValueError if the force field cannot describe it."""
        from openff.interchange.exceptions import InterchangeException
        from openff.toolkit import Molecule
        from openff.toolkit.utils.exceptions import OpenFFToolkitException

        try:
            # Undefined stereocenters are fine: the parameters do not depend on them.
            molecule = Molecule.from_rdkit(mol, allow_undefined_stereo=True)
            return _force_field(offxml).create_openmm_system(molecule.to_topology())
        except (InterchangeException, OpenFFToolkitException, ValueError) as e:
            # These messages list every unmatched term and toolkit, often over pages.
            reason = shorten(str(e), width=250, placeholder=" ...")
            raise ValueError(f"{offxml} cannot describe this molecule: {reason}") from e

    def calculate(
        self,
        atoms=None,
        properties: list[str] | None = None,
        system_changes=all_changes,
    ):
        """Calculate energy (and optionally forces) using the force field."""
        if properties is None:
            properties = ["energy"]
        super().calculate(atoms, properties, system_changes)

        from openmm import unit

        forces = "forces" in properties
        self._context.setPositions(self.atoms.get_positions() / nm)
        state = self._context.getState(getEnergy=True, getForces=forces)
        energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        self.results["energy"] = energy * _KJ_PER_MOL
        if forces:
            values = state.getForces(asNumpy=True).value_in_unit(
                unit.kilojoule_per_mole / unit.nanometer
            )
            self.results["forces"] = np.asarray(values) * (_KJ_PER_MOL / nm)
