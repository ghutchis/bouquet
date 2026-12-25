"""OpenFF (SMIRNOFF) force field calculator, evaluated with OpenMM."""

from __future__ import annotations

from functools import cache
from textwrap import shorten
from typing import TYPE_CHECKING

from ase.calculators.calculator import Calculator, all_changes
from ase.units import kJ, mol, nm

if TYPE_CHECKING:
    from rdkit import Chem

_KJ_PER_MOL = kJ / mol  # in eV
_KJ_PER_MOL_NM = _KJ_PER_MOL / nm  # in eV/Å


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

        # Otherwise OpenFF adds them itself, and the system has more atoms than `mol`.
        if any(atom.GetTotalNumHs() for atom in mol.GetAtoms()):
            raise ValueError("OpenFF needs a molecule with explicit hydrogens")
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
        """Calculate energy and forces, whichever was asked for: forces are nearly free,
        and a relaxation wants them next at the geometry it has just scored."""
        super().calculate(atoms, properties, system_changes)

        from openmm import unit

        self._context.setPositions(self.atoms.positions / nm)
        state = self._context.getState(getEnergy=True, getForces=True)
        # The MD unit system is kJ/mol and nm.
        energy = state.getPotentialEnergy().value_in_unit_system(unit.md_unit_system)
        forces = state.getForces(asNumpy=True).value_in_unit_system(unit.md_unit_system)
        self.results["energy"] = energy * _KJ_PER_MOL
        self.results["forces"] = forces * _KJ_PER_MOL_NM
