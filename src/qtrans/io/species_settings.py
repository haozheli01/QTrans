"""Species definitions used by both stages of gradient preparation."""

from pathlib import Path
import math
import re

from pymatgen.core.periodic_table import Element

from qtrans.data.species import (
    abacus_pao_dict, abacus_pot_pbe_dict, openmx_pao_dict, openmx_pot_dict,
)


def default_abacus_species(symbol):
    return dict(mass=f"{Element(symbol).atomic_mass:.4f}",
                pseudopotential=abacus_pot_pbe_dict[symbol], orbital=abacus_pao_dict[symbol])


def default_openmx_species(symbol, xc_func):
    return dict(orbital=openmx_pao_dict[symbol], pseudopotential=openmx_pot_dict[xc_func][symbol])


def read_abacus_species_settings(filepath):
    """Pair each orbital with its ATOMIC_SPECIES entry in declaration order."""
    blocks = {}
    current = None
    with open(filepath) as stream:
        for raw in stream:
            line = raw.split("#", 1)[0].split("//", 1)[0].strip()
            if not line:
                continue
            if line == "ATOMIC_POSITIONS":
                break
            if line in ("ATOMIC_SPECIES", "NUMERICAL_ORBITAL"):
                if line in blocks:
                    raise ValueError(f"{filepath}: duplicate {line}")
                current = blocks[line] = []
            elif line in ("LATTICE_CONSTANT", "LATTICE_VECTORS", "LATTICE_PARAMETERS",
                          "NUMERICAL_DESCRIPTOR", "ABFS_ORBITAL"):
                current = None
            elif current is not None:
                current.append(line.split())

    species = blocks.get("ATOMIC_SPECIES", [])
    orbitals = blocks.get("NUMERICAL_ORBITAL", [])
    if not species or len(species) != len(orbitals):
        raise ValueError(f"{filepath}: expected one NUMERICAL_ORBITAL entry per ATOMIC_SPECIES entry")
    settings = {}
    for fields, orbital in zip(species, orbitals):
        if len(fields) not in (3, 4) or len(orbital) != 1:
            raise ValueError(f"{filepath}: invalid species or orbital entry: {fields}, {orbital}")
        symbol, mass, potential = fields[:3]
        if symbol in settings:
            raise ValueError(f"{filepath}: duplicate species {symbol}")
        if not 0 < float(mass) < math.inf:
            raise ValueError(f"{filepath}: invalid mass for {symbol}: {mass}")
        settings[symbol] = dict(mass=mass, pseudopotential=potential, orbital=orbital[0],
                                pseudo_type=fields[3] if len(fields) == 4 else "")
    return settings


def read_openmx_species_settings(filepath):
    """Read the PAO specification and VPS name without changing their case."""
    settings = {}
    inside = False
    count = None
    with open(filepath) as stream:
        for raw in stream:
            fields = raw.split("#", 1)[0].split("//", 1)[0].split()
            if not fields:
                continue
            key = fields[0].lower()
            if key == "species.number":
                if len(fields) != 2 or count is not None:
                    raise ValueError(f"{filepath}: invalid or duplicate Species.Number")
                count = int(fields[1])
            elif key == "<definition.of.atomic.species":
                if inside or settings:
                    raise ValueError(f"{filepath}: duplicate Definition.of.Atomic.Species")
                inside = True
            elif key == "definition.of.atomic.species>":
                if not inside or not settings:
                    raise ValueError(f"{filepath}: invalid Definition.of.Atomic.Species")
                inside = False
            elif inside:
                if len(fields) != 3 or fields[0] in settings:
                    raise ValueError(f"{filepath}: invalid or duplicate species entry: {fields}")
                settings[fields[0]] = dict(orbital=fields[1], pseudopotential=fields[2])
    if inside or not settings or (count is not None and count != len(settings)):
        raise ValueError(f"{filepath}: missing or incomplete Definition.of.Atomic.Species")
    return settings


def _abacus_orbital_count(path, symbol):
    """Read radial multiplicities from the orbital header, independent of its filename."""
    shells = {}
    with path.open() as stream:
        for line in stream:
            if line.strip().startswith(("SUMMARY", "Mesh")):
                break
            fields = line.split()
            if fields and fields[0] == "Element" and fields[-1] != symbol:
                raise ValueError(f"{path}: expected {symbol}, found {line.strip()}")
            match = re.match(r"\s*Number\s+of\s+([SPDFGHI])orbital\s*-->\s*(\d+)", line, re.I)
            if match:
                shells[match[1].lower()] = int(match[2])
    if not shells:
        raise ValueError(f"{path}: missing orbital counts in ABACUS header")
    return _orbital_count(shells)


def _orbital_count(shells):
    return sum((2 * "spdfghi".index(channel) + 1) * n for channel, n in shells.items())


def check_species_files(symbol, settings, backend, potential_dir, orbital_dir, expected, required):
    """Check data files before dSon, allowing off-site supercell generation."""
    orbital = settings["orbital"]
    potential = settings["pseudopotential"]
    count = None
    if backend == "openmx":
        base, _, shells = orbital.rpartition("-")
        if not base or not re.fullmatch(r"(?:[spdfghi]\d+)+", shells):
            raise ValueError(f"{symbol}: invalid OpenMX PAO specification {orbital}")
        channels = re.findall(r"([spdfghi])(\d+)", shells)
        if len({s for s, _ in channels}) != len(channels):
            raise ValueError(f"{symbol}: duplicate PAO channel in {orbital}")
        count = _orbital_count({s: int(n) for s, n in channels})
        orbital = f"PAO/{base}.pao"
        potential = f"VPS/{potential}.vps"
    orb_path = Path(orbital_dir) / orbital
    pot_path = Path(potential_dir) / potential
    missing = [p for p in (pot_path, orb_path) if not p.is_file() or not p.stat().st_size]
    if missing:
        message = f"{symbol}: missing or empty data files: {', '.join(map(str, missing))}"
        if required:
            raise FileNotFoundError(message)
        print(f"Warning: {message}")
    if backend == "abacus" and orb_path not in missing:
        count = _abacus_orbital_count(orb_path, symbol)
    if count is not None and count != expected:
        raise ValueError(f"{symbol}: {settings['orbital']} specifies {count} orbitals, "
                         f"expected {expected} for the selected basis. Check nao_max and the orbital definition.")
