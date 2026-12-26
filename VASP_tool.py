# -*- coding: utf-8 -*-
"""
Created on Mon May 13 14:57:47 2024

@author: Shuangjie Zhao
"""
import collections
import gzip
import itertools
import os
import re
import warnings
import xml.etree.ElementTree as ET
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import is_color_like, to_rgb
from matplotlib.ticker import MaxNLocator
from scipy.signal import savgol_filter
from scipy.ndimage import gaussian_filter1d

# Files that can share a name with a vaspkit table but never hold one, such as a saved figure
NOT_DATA = (".PNG", ".JPG", ".JPEG", ".PDF", ".SVG", ".EPS", ".TIF", ".TIFF", ".PY", ".IPYNB", ".ZIP")

# Colors of the groups in a projected DOS that have no color of their own
GROUP_COLORS = {"frame": "green", "pyridine": "blue"}
OTHER_COLORS = ("tab:orange", "tab:purple", "tab:cyan", "tab:brown", "tab:pink", "tab:olive",
                "black", "gold", "navy", "teal")

# Names that stand for several d orbitals
ORBITAL_SETS = {"t2g": ("dxy", "dyz", "dxz"), "eg": ("dz2", "dx2-y2")}

# A band may pass E_F by this much (eV) and still count as fully occupied or empty.
# VASP can place E_F exactly on a band edge, where rounding decides the sign.
EDGE_TOLERANCE = 0.01


def _is_spin_file(name):
    """True if UP or DW is a separate word in an upper-case file name."""
    return re.search(r"(?<![A-Z])(UP|DW)(?![A-Z])", name) is not None


def _match_rank(key, name):
    """How well an upper-case file name fits a key: 0 is best, None is no match."""
    if key not in name or name.endswith(NOT_DATA):
        return None
    if key == "TDOS":
        if re.search(r"(?<![A-Z])ITDOS", name):  # vaspkit writes the integrated DOS next to TDOS.dat
            return None
        return 0 if name == "TDOS.DAT" else 1
    if key in ("UP", "DW"):
        if "PBAND" in name or "PDOS" in name:  # projected bands and DOS also have _UP and _DW files
            return None
        if not _is_spin_file(name):  # UP inside another word, such as SUPERCELL
            return 3
        if name in (f"REFORMATTED_BAND_{key}.DAT", f"BAND_REFORMATTED_{key}.DAT"):
            return 0
        return 1 if "REFORMATTED" in name else 2
    if key == "REFORMATTED":
        if _is_spin_file(name):
            return None
        return 0 if name in ("REFORMATTED_BAND.DAT", "BAND_REFORMATTED.DAT") else 1
    return 0 if name in (key, f"{key}.DAT") else 1  # KLABELS, KLINES


def _find_files(files_path, keys):
    """Finds the best matching file for every key, independent of the order on disk."""
    names = sorted(e.name for e in os.scandir(files_path) if e.is_file() and not e.name.startswith("."))
    files = {}
    missing = []
    for key in keys:
        ranked = [(_match_rank(key, name.upper()), name) for name in names]
        ranked = sorted(r for r in ranked if r[0] is not None)
        if not ranked:
            missing.append(key)
            continue
        best = [name for rank, name in ranked if rank == ranked[0][0]]
        if len(best) > 1:
            warnings.warn(f"Several files match {key}: {', '.join(best)}. Using {best[0]}.", stacklevel=5)
        files[key] = os.path.join(files_path, best[0])

    if "REFORMATTED" in missing and any("REFORMATTED" in n.upper() and _is_spin_file(n.upper()) for n in names):
        raise ValueError("Only spin-up/spin-down band files were found. Use spin_polarization=True.")
    if missing:
        raise FileNotFoundError(f"The following files are missing: {', '.join(missing)}")
    return files


def _list_names(files_path):
    """Names of the visible files that can hold data, in alphabetical order."""
    return sorted(e.name for e in os.scandir(files_path)
                  if e.is_file() and not e.name.startswith(".") and not e.name.upper().endswith(NOT_DATA))


def _spin_of(name):
    """Returns "UP", "DW" or "TOTAL" for a file name."""
    stem = os.path.splitext(name)[0].upper()
    word = re.search(r"(?<![A-Z])(UP|DW)(?![A-Z])", stem) or re.search(r"(UP|DW)$", stem)
    return word.group(1) if word else "TOTAL"


def _group_rank(group, name, prefix):
    """How well a file name fits a group of atoms: the smallest is best, None is no match."""
    if re.search(r"(?<![A-Z])I" + prefix, name.upper()):  # IPDOS files hold the integrated DOS
        return None
    word = r"(?<![A-Za-z0-9])" + re.escape(group) + r"(?![A-Za-z0-9])"
    if re.search(word, name):
        rank = 0
    elif re.search(word, name, re.IGNORECASE):
        rank = 1
    elif len(group) > 2 and group.lower() in name.lower():  # Short names, such as C, would also match Cu
        rank = 2
    else:
        return None
    return rank if prefix in name.upper() else rank + 3


def _find_group_files(files_path, groups, prefix, spin_polarization):
    """Finds the files of every group. Returns {group: {"UP": path, "DW": path} or {"TOTAL": path}}."""
    names = _list_names(files_path)
    files = {}
    missing = []
    for group in groups:
        found = {}
        for spin in ("UP", "DW", "TOTAL"):
            ranked = [(_group_rank(group, name, prefix), name) for name in names if _spin_of(name) == spin]
            ranked = sorted(r for r in ranked if r[0] is not None)
            best = [name for rank, name in ranked if rank == ranked[0][0]]
            if len(best) > 1:
                warnings.warn(f"Several files match {group}: {', '.join(best)}. Using {best[0]}.", stacklevel=5)
            if best:
                found[spin] = os.path.join(files_path, best[0])
        has_both_spins = "UP" in found and "DW" in found
        if has_both_spins and (spin_polarization or "TOTAL" not in found):
            files[group] = {"UP": found["UP"], "DW": found["DW"]}
        elif "TOTAL" in found:
            files[group] = {"TOTAL": found["TOTAL"]}
        elif found:
            missing.append(f"{group}_{'DW' if 'UP' in found else 'UP'}")
        else:
            missing.append(group)
    if missing:
        raise FileNotFoundError(f"The following files are missing: {', '.join(missing)}")
    return files


def _find_projected_bands(files_path, spin_polarization):
    """Finds the PBAND files if no groups are named. Returns {"UP": {group: [paths]}, "DW": ..., "TOTAL": ...}.

    PBAND_SUM_UP_1.dat belongs to group "1". PBAND files of atoms or elements are used if there is no PBAND_SUM file.
    """
    names = [name for name in _list_names(files_path) if "PBAND" in name.upper()]
    names = [name for name in names if "PBAND_SUM" in name.upper()] or names
    if not names:
        raise FileNotFoundError("The following files are missing: PBAND_SUM")
    files = {"UP": {}, "DW": {}, "TOTAL": {}}
    for name in names:
        words = re.split(r"[_\-. ]+", os.path.splitext(name)[0])
        words = [w for w in words if w.upper() not in ("PBAND", "SUM", "UP", "DW", "")]
        numbers = [w for w in words if w.isdigit()]
        group = numbers[0] if numbers else "_".join(words) or "SUM"
        files[_spin_of(name)].setdefault(group, []).append(os.path.join(files_path, name))
    if files["TOTAL"] and (files["UP"] or files["DW"]):  # Results with and without spin in one folder
        for spin in (("TOTAL",) if spin_polarization else ("UP", "DW")):
            files[spin] = {}
    return {spin: dict(sorted(groups.items(), key=lambda g: (g[0].isdigit(), int(g[0]) if g[0].isdigit() else 0, g[0])))
            for spin, groups in files.items()}


def _orbital_name(name):
    """Gives an orbital the same name for every VASP and vaspkit version."""
    name = name.strip().lower()
    return "dx2-y2" if name in ("x2-y2", "dx2") else name


def _matching_orbitals(wanted, available):
    """Returns the available orbitals that a name such as "pz", "p", "eg" or "px,py" stands for."""
    found = []
    for name in wanted.split(","):
        name = _orbital_name(name)
        if name in available:
            matches = [name]
        elif name in ORBITAL_SETS:
            matches = [orbital for orbital in ORBITAL_SETS[name] if orbital in available]
            matches = matches if len(matches) == len(ORBITAL_SETS[name]) else []
        else:
            matches = [orbital for orbital in available if name in ("s", "p", "d", "f") and orbital[0] == name]
        if not matches:
            hint = " VASP writes single orbitals such as pz only with LORBIT=11." if set(available) <= set("spdf") else ""
            raise ValueError(f"There are no {name} columns. Available: {', '.join(available) or 'none'}.{hint}")
        found += matches
    return list(dict.fromkeys(found))


def _named_columns(header, data, first, path):
    """Splits a vaspkit table into {orbital: values} and the total. Columns before first are not orbitals."""
    names = [_orbital_name(name) for name in header]
    if len(names) != data.shape[1]:
        return {}, data[:, -1]
    if "tot" not in names:
        if data.shape[1] > first + 1:
            warnings.warn(f"{path} has no 'tot' column. Using its last column, {header[-1]}.", stacklevel=6)
        return {}, data[:, -1]
    orbitals = {name: data[:, column] for column, name in enumerate(names)
                if column >= first and name != "tot" and name[0] in "spdf"}
    return orbitals, data[:, names.index("tot")]


def _read_projected_band(path):
    """Reads a vaspkit PBAND file.

    Returns the k-path, and the energies, the total weights and the weights per orbital with one column per band.
    """
    blocks = [[]]
    with open(path) as f:
        header = f.readline().replace("#", " ").split()
        for line in f:
            if line.strip() and not line.lstrip().startswith("#"):
                blocks[-1].append([float(x) for x in line.split()])
            elif blocks[-1]:  # A comment or an empty line ends the band
                blocks.append([])
    blocks = [np.array(block) for block in blocks if block]
    if not blocks or len({len(block) for block in blocks}) != 1:
        raise ValueError(f"{path} is empty or its bands have different numbers of k-points.")
    # vaspkit writes every second band from the end of the k-path to its start
    blocks = [block[::-1] if block[0, 0] > block[-1, 0] else block for block in blocks]
    kpath = blocks[0][:, 0]
    if not all(np.allclose(block[:, 0], kpath) for block in blocks):
        raise ValueError(f"The bands in {path} do not share one k-path.")
    orbitals, total = _named_columns(header, np.concatenate(blocks), 2, path)
    shape = (len(blocks), len(kpath))
    return (kpath, np.column_stack([block[:, 1] for block in blocks]), total.reshape(shape).T,
            {name: values.reshape(shape).T for name, values in orbitals.items()})


def _read_projected_dos(path):
    """Reads a vaspkit PDOS file. Returns the energies, the total DOS and the DOS of every orbital in the file."""
    with open(path) as f:
        header = f.readline().replace("#", " ").split()
    data = np.loadtxt(path, skiprows=1)
    orbitals, total = _named_columns(header, data, 1, path)
    if orbitals:
        difference = np.abs(sum(orbitals.values()) - total).max()
        if difference > 1e-3 * np.abs(total).max() + 1e-5 * len(header):
            warnings.warn(f"The orbitals in {path} do not add up to its 'tot' column (difference up to "
                          f"{difference:.3g}).", stacklevel=5)
    return data[:, 0], total, orbitals


class _VaspkitProjection:
    """Weights or DOS of the groups that vaspkit was run for: data[group][spin] = (total, {orbital: values})."""

    def __init__(self, data, energies=None):
        self.data = data
        self.energies = energies  # {spin: {group: band energies}}
        self.defaults = list(data)

    def bands(self, atoms, spin):
        groups = self._groups(atoms)
        first = self.energies[spin][groups[0]]
        for group in groups[1:]:
            other = self.energies[spin][group]
            if other.shape != first.shape or not np.allclose(other, first):
                raise ValueError(f"{groups[0]} and {group} do not have the same bands.")
        return first

    def _groups(self, atoms):
        known = {name.lower(): name for name in self.data}
        parts = [part.strip() for part in atoms.split(",")] if isinstance(atoms, str) else [str(a) for a in atoms]
        unknown = [part for part in parts if part not in self.data and part.lower() not in known]
        if unknown:
            raise ValueError(f"No data for {', '.join(unknown)}. Groups that were read: {', '.join(self.data)}. "
                             'To select other atoms, read vasprun.xml with source="vasprun".')
        return list(dict.fromkeys(part if part in self.data else known[part.lower()] for part in parts))

    def orbitals(self, atoms):
        """Names of the orbitals that every file of these groups has."""
        files = [spin[1] for group in self._groups(atoms) for spin in self.data[group].values()]
        return [name for name in files[0] if all(name in orbitals for orbitals in files)]

    def values(self, atoms, orbitals=None):
        """Returns {spin: values}, summed over groups and orbitals. No orbitals means the total."""
        groups = self._groups(atoms)
        names = _matching_orbitals(orbitals, self.orbitals(atoms)) if orbitals else None
        result = {}
        for group in groups:
            if set(self.data[group]) != set(self.data[groups[0]]):
                raise ValueError(f"{groups[0]} and {group} do not have the same spin channels.")
            for spin, (total, parts) in self.data[group].items():
                values = total if names is None else sum(parts[name] for name in names)
                result[spin] = result[spin] + values if spin in result else values
        return result


class _VasprunProjection:
    """Weights or DOS of every atom and orbital: data[spin] has the atoms and orbitals as its last two axes."""

    def __init__(self, data, elements, orbital_names, groups, first_index, energies=None):
        self.data = data
        self.energies = energies  # {spin: band energies}
        self.elements = elements
        self.orbital_names = orbital_names
        self.first_index = first_index
        self.groups = {}
        for name, atoms in (groups or {}).items():
            self.groups[name] = self.atoms(atoms)
        self.defaults = list(self.groups) or list(dict.fromkeys(elements))

    def atoms(self, atoms):
        """Returns the positions in the file, from 0, of atoms such as "C,N", "1-12,15", [1, 2, 3] or a group."""
        if isinstance(atoms, str):
            atoms = atoms.split(",")
        elif isinstance(atoms, (int, np.integer)):
            atoms = [atoms]
        count = len(self.elements)
        last = count - 1 + self.first_index
        chosen = set()
        for atom in atoms:
            if isinstance(atom, (bool, np.bool_)) or not isinstance(atom, (str, int, np.integer)):
                raise ValueError(f"{atom!r} is not an atom index, element or group.")
            name = str(atom).strip()
            group = name if name in self.groups else {g.lower(): g for g in self.groups}.get(name.lower())
            numbers = re.fullmatch(r"(-?\d+)(?:-(\d+))?", name)
            if name in ("", "all"):
                chosen.update(range(count))
            elif group is not None:
                chosen.update(self.groups[group])
            elif name in self.elements:
                chosen.update(i for i, element in enumerate(self.elements) if element == name)
            elif numbers:
                start = int(numbers.group(1))
                end = int(numbers.group(2) or start)
                if not self.first_index <= start <= end <= last:
                    raise ValueError(f"There is no atom {name}. The atoms are {self.first_index} to {last}; "
                                     "use first_index=0 if your indices count from 0, as in ASE.")
                chosen.update(range(start - self.first_index, end - self.first_index + 1))
            else:
                known = ", ".join(list(self.groups) + list(dict.fromkeys(self.elements)))
                raise ValueError(f"{name} is not an atom index, element or group. Known names: {known}.")
        return sorted(chosen)

    def bands(self, atoms, spin):
        return self.energies[spin]

    def orbitals(self, atoms):
        return self.orbital_names

    def values(self, atoms, orbitals=None):
        """Returns {spin: values}, summed over atoms and orbitals. No orbitals means all of them."""
        atoms = self.atoms(atoms)
        names = _matching_orbitals(orbitals, self.orbital_names) if orbitals else self.orbital_names
        columns = [self.orbital_names.index(name) for name in names]
        # Atom by atom, because a copy of all chosen atoms can be large
        return {spin: sum(data[..., atom, columns].sum(axis=-1, dtype=float) for atom in atoms)
                for spin, data in self.data.items()}


class _Vasprun:
    """Reads the parts of vasprun.xml that projected bands or projected DOS need."""

    def __init__(self, path, read_bands, fermi_energy=None, energy_range=None):
        self.path = path
        self.read_bands = read_bands
        self.energy_range = energy_range
        self.elements, self.rec_basis, self.efermi = [], None, fermi_energy
        self.fermi_energy = fermi_energy
        self.kpoints, self.k_used, self.divisions, self.mesh = None, None, None, None
        self.eigenvalues = None  # {spin: energies}, one row per k-point and one column per band
        self.weights, self.bands_kept, self.orbital_names = None, None, []
        self.dos_energy, self.total_dos, self.partial_dos = None, None, None

        parser = ET.XMLPullParser(events=("start", "end"))
        self._skipping = 0
        try:
            with (gzip.open if path.lower().endswith(".gz") else open)(path, "rb") as f:
                for number, line in enumerate(f):
                    tag = line.strip()
                    if tag.startswith(b"<projected"):  # Too large for the XML parser, so it is read line by line
                        self._handle(parser)  # The eigenvalues and the Fermi energy come first
                        if tag == b"<projected>" and self.eigenvalues is not None:
                            self._read_weights(f)
                        else:  # The projections on a KPOINTS_OPT path are skipped as well
                            end = b"</" + re.match(rb"<(\w+)", tag).group(1) + b">"
                            for skipped in f:
                                if skipped.strip() == end:
                                    break
                        continue
                    parser.feed(line)
                    if number % 1000 == 0:
                        self._handle(parser)
                parser.close()
                self._handle(parser)
        except (ET.ParseError, EOFError) as error:
            raise ValueError(f"{path} is incomplete, probably because VASP was stopped: {error}") from error

    def _handle(self, parser):
        for event, element in parser.read_events():
            is_opt = element.get("comment") == "kpoints_opt" or element.tag.endswith("_kpoints_opt")
            if event == "start":
                self._skipping += is_opt
            elif is_opt:
                self._skipping -= 1
                element.clear()
            elif self._skipping:
                continue
            elif element.tag == "atominfo":
                rows = element.findall("array[@name='atoms']/set/rc")
                self.elements = [row.find("c").text.strip() for row in rows]
            elif element.tag == "kpoints":
                self._read_kpoints(element)
            elif element.tag == "structure":
                self.rec_basis = _numbers(element.findall("crystal/varray[@name='rec_basis']/v"))
            elif element.tag == "eigenvalues" and self.read_bands:
                spins = element.findall("array/set/set")
                self.eigenvalues = {spin: np.array([_numbers(k.findall("r"))[:, 0] for k in block])[self.k_used]
                                    for spin, block in zip(_spin_names(len(spins)), spins)}
            elif element.tag == "dos":
                self._read_dos(element)
            if event == "end" and element.tag in ("scstep", "calculation", "eigenvalues", "dos"):
                element.clear()

    def _read_kpoints(self, element):
        generation = element.find("generation")
        if generation is not None:
            self.mesh = generation.get("param") if generation.get("param") != "listgenerated" else None
            divisions = generation.find("i[@name='divisions']")
            self.divisions = int(divisions.text) if divisions is not None else None
        self.kpoints = _numbers(element.findall("varray[@name='kpointlist']/v"))
        weights = _numbers(element.findall("varray[@name='weights']/v"))[:, 0]
        self.k_used = np.arange(len(weights))
        if (weights == 0).any() and (weights > 0).any():  # Hybrid functional: the path has the weight 0
            self.k_used = np.flatnonzero(weights == 0)
            self.divisions = self.mesh = None
        self.kpoints = self.kpoints[self.k_used]

    def _read_dos(self, element):
        if self.fermi_energy is None:
            self.efermi = float(element.find("i[@name='efermi']").text)
        if self.read_bands or element.find("partial") is None:
            return
        spins = element.findall("total/array/set/set")
        names = _spin_names(len(spins))
        total = [_numbers(spin.findall("r")) for spin in spins[:len(names)]]
        self.dos_energy = total[0][:, 0]
        self.total_dos = {name: values[:, 1] for name, values in zip(names, total)}
        fields = element.findall("partial/array/field")
        self.orbital_names = [_orbital_name(field.text) for field in fields][1:]
        ions = [[_numbers(spin.findall("r")) for spin in ion[:len(names)]]
                for ion in element.findall("partial/array/set/set")]
        if ions:
            energies = ions[0][0][:, 0]
            if energies.shape != self.dos_energy.shape or not np.allclose(energies, self.dos_energy):
                raise ValueError(f"The partial and total DOS in {self.path} have different energies.")
            self.partial_dos = {name: np.stack([ion[i][:, 1:] for ion in ions], axis=1)  # energy, atom, orbital
                                for i, name in enumerate(names)}

    def _read_weights(self, f):
        """Reads the projection of every band on every atom and orbital, for the bands inside energy_range."""
        spins = list(self.eigenvalues)
        bands = np.arange(self.eigenvalues[spins[0]].shape[1])
        if self.energy_range is not None and self.efermi is not None:
            low, high = self.energy_range
            inside = [(e - self.efermi >= low) & (e - self.efermi <= high) for e in self.eigenvalues.values()]
            bands = np.flatnonzero(np.any([i.any(axis=0) for i in inside], axis=0))
        self.bands_kept = bands
        band_position = {band: i for i, band in enumerate(bands)}
        k_position = {k: i for i, k in enumerate(self.k_used)}
        count = len(self.elements)

        for line in f:  # The section starts with a copy of the eigenvalues
            if b"</eigenvalues>" in line:
                break
        self.orbital_names, self.weights = [], None
        spin = k = None
        expected = seen = 0
        for line in f:
            tag = line.strip()
            if tag == b"</projected>":
                break
            if tag.startswith(b"<field>"):
                self.orbital_names.append(_orbital_name(re.sub(rb"<.*?>", b"", tag).decode()))
            elif tag.startswith(b"<set comment="):
                kind, number = re.search(rb'"([a-z]+)\s*(\d+)"', tag).groups()
                number = int(number) - 1
                if kind == b"spin":
                    spin = number
                elif kind == b"kpoint":
                    k = k_position.get(number)
                elif kind == b"band":
                    rows = itertools.islice(f, count)
                    if spin >= len(spins) or k is None or number not in band_position:
                        collections.deque(rows, maxlen=0)  # Spins 2 to 4 are the magnetization of a SOC run
                        continue
                    if self.weights is None:
                        shape = (len(self.k_used), len(bands), count, len(self.orbital_names))
                        self.weights = {name: np.zeros(shape, dtype=np.float32) for name in spins}
                        expected = len(spins) * shape[0] * shape[1]
                    text = b"".join(rows).replace(b"<r>", b" ").replace(b"</r>", b" ")
                    values = text.split()
                    if len(values) != count * len(self.orbital_names):
                        break  # The file ends here
                    self.weights[spins[spin]][k, band_position[number]] = np.reshape(
                        np.array(values, dtype=np.float32), (count, -1))
                    seen += 1
        if seen != expected:
            raise ValueError(f"{self.path} is incomplete: it has the projections of {seen} of {expected} states.")


def _spin_names(count):
    """1 set: no spin polarization. 2: up and down. 4: spin-orbit coupling, where the first set is the total."""
    return ("UP", "DW") if count == 2 else ("TOTAL",)


def _numbers(elements):
    """Converts XML rows of numbers to an array."""
    return np.array([element.text.split() for element in elements], dtype=float)


def _k_axis(kpoints, rec_basis, divisions):
    """Turns fractional k-points along a path into distances (1/Angstrom, as in vaspkit).

    Returns the distances and the high-symmetry points as (distance, k-points at this distance). Two different
    k-points share a distance where the path jumps, such as M|K.
    """
    count = len(kpoints)
    steps = np.diff(kpoints @ rec_basis * 2 * np.pi, axis=0)
    lengths = np.linalg.norm(steps, axis=1)
    if divisions and count % divisions == 0:  # Line mode: every segment has the same number of points
        joints = set(range(divisions - 1, count - 1, divisions))
        corners = set()
    else:  # List of k-points: find repeated points, jumps and corners
        directions = steps / np.maximum(lengths, 1e-12)[:, None]
        turn = [lengths[i] > 1e-6 and lengths[i + 1] > 1e-6 and directions[i] @ directions[i + 1] < 1 - 1e-6
                for i in range(count - 2)]
        joints = {i for i in range(count - 1) if lengths[i] <= 1e-6}
        joints |= {i for i in range(1, count - 2) if lengths[i] > 3 * max(lengths[i - 1], lengths[i + 1]) > 3e-6}
        corners = {i + 1 for i in range(count - 2) if turn[i] and i not in joints and i + 1 not in joints}
    lengths[list(joints)] = 0
    distance = np.concatenate([[0], np.cumsum(lengths)])
    points = [(0,)] + [(i, i + 1) if i in joints else (i,) for i in sorted(joints | corners)] + [(count - 1,)]
    return distance, [(distance[p[0]], p) for p in points]


def _read_k_labels(files_path):
    """Reads the names of high-symmetry points from KPOINTS or KPATH.in. Returns [(fractional k-point, name)]."""
    labels = []
    for name in ("KPOINTS", "KPATH.in"):
        path = os.path.join(files_path, name)
        if not os.path.isfile(path):
            continue
        with open(path, errors="replace") as f:
            lines = f.read().splitlines()
        if len(lines) < 5 or not lines[2].strip().lower().startswith("l") or \
                not lines[3].strip().lower().startswith("r"):
            continue  # Not a path in fractional coordinates
        for line in lines[4:]:
            words = line.replace("!", " ").replace("#", " ").split()
            if len(words) >= 4:
                point = words[-1].replace("\\", "").strip("$")
                labels.append((np.array(words[:3], dtype=float), "Γ" if point.upper() == "GAMMA" else point))
    return labels


def _spin_colors(color):
    """Returns the (up, down) colors. A single color is used for up, with red (or blue) for down."""
    if is_color_like(color):
        is_reddish = np.linalg.norm(np.subtract(to_rgb(color), (1, 0, 0))) < 0.5
        return color, "b" if is_reddish else "r"
    return color[0], color[1]


def _smooth_dos(dos, smoothing_method, window_length, polyorder, broadening_method, broadening_sigma):
    """Smooths a DOS curve and then broadens it. None switches either step off.

    The savgol filter leaves dips below zero beside sharp peaks. They are cut at zero, unless the file itself
    has a negative DOS there (some VASP smearing methods give small negative values).
    """
    lower_bound = np.minimum(dos, 0)
    if smoothing_method == 'savgol':
        dos = savgol_filter(dos, window_length, polyorder)
    elif smoothing_method == 'convolution':
        dos = np.convolve(dos, np.ones(window_length) / window_length, mode='same')
    elif smoothing_method is not None:
        raise ValueError("Invalid smoothing_method. Choose 'savgol', 'convolution' or None.")

    if broadening_method == 'gaussian':
        dos = gaussian_filter1d(dos, sigma=broadening_sigma)
    elif broadening_method is not None:
        raise ValueError("Invalid broadening_method. Choose 'gaussian' or None.")
    return np.maximum(dos, lower_bound)


class VASP_tool:
    def __init__(self, files_path, spin_polarization=False, function = None, fermi_level=0, groups=None,
                 source=None, energy_range=(-10, 10), fermi_energy=None, first_index=1):
        """
        Initializes the VASP_tool object and reads/processes data.

        Args:
            files_path (str): Path to the directory containing VASP output files.
            spin_polarization (bool, optional): Whether the calculation is spin-polarized. Defaults to False.
            function (str, optional): "regular band", "regular DOS", "Projected band" or "Projected DOS",
                the data to read.
            fermi_level (int or str, optional): Zero of energy for the bands. 0 keeps the Fermi level that
                vaspkit already subtracted. "VBM" or "CBM" moves the zero to that band edge, taken over both
                spin channels. A DOS always stays relative to the Fermi level. Defaults to 0.
            groups (list or dict, optional): Groups of atoms for the projected functions.
                A list holds names as they appear in the names of vaspkit's PDOS or PBAND files, such as
                ["Frame", "Pyridine"] for PDOS_Frame_UP.dat. A dict gives names to atoms of vasprun.xml, such as
                {"Frame": "1-60", "Pyridine": [61, 62, 63], "Metal": "Cu"}.
            source (str, optional): Where the projected functions read from. "vaspkit" reads PDOS or PBAND files.
                "vasprun" reads vasprun.xml, where every atom and orbital can be selected. By default, vaspkit files
                are used if the folder has them, unless groups is a dict.

        These apply to vasprun.xml only:
            energy_range (tuple, optional): Projections are kept for bands with an energy in this range (eV,
                relative to the Fermi level). This saves memory. None keeps all bands.
            fermi_energy (float, optional): Fermi energy in eV, such as that of the self-consistent run. Defaults to
                the value in vasprun.xml.
            first_index (int, optional): Index of the first atom. 1 as in VASP, vaspkit and VESTA, or 0 as in ASE.
        """
        if isinstance(fermi_level, str):
            fermi_level = fermi_level.upper()
            if fermi_level not in ("VBM", "CBM"):
                raise ValueError('Invalid fermi_level. Choose 0, "VBM" or "CBM".')
        elif fermi_level:
            warnings.warn(f"fermi_level={fermi_level} is ignored. vaspkit already sets the Fermi level to 0; "
                          'choose 0, "VBM" or "CBM".', stacklevel=2)
            fermi_level = 0
        self.fermi_level = fermi_level  # What the zero of energy stands for: 0 (E_F), "VBM" or "CBM"

        self.up, self.dw, self.totband = None, None, None  # Initialize band data
        self.up_dos, self.dw_dos, self.energy, self.totdos = None, None, None, None  # Initialize dos data
        self.KLABELS, self.KLINES, self.kpath = None, None, None  # Initialize k-point data
        self.Fermi, self.spin_polarized = None, None  # Initialize Fermi level and spin_polarization
        self.high_symmetry = None  # Initialize high symmetry k-point labels and coordinates
        self.all_proj_bands, self.all_proj_weights = None, None  # Initialize projected band data
        self.proj_dos, self.proj_orbitals = None, None  # Initialize projected dos data
        self._band_projection, self._dos_projection = None, None  # Atoms and orbitals that can be selected
        self._total_dos = None  # Total DOS of vasprun.xml
        if function is None:
            return
        if isinstance(groups, str):
            groups = [groups]
        name = function.lower()
        if name == "regular band":
            self._read_and_process_data_regularband(files_path, spin_polarization, fermi_level)  # Read and process data
        elif name == "regular dos":
            self._read_and_process_data_regulardos(files_path, spin_polarization, fermi_level)  # Read and process data
        elif name in ("projected band", "projected dos"):
            is_band = name == "projected band"
            if self._use_vasprun(files_path, groups, source, "PBAND" if is_band else "PDOS"):
                self._read_vasprun(files_path, is_band, fermi_level, groups, energy_range, fermi_energy, first_index)
            elif fermi_energy is not None:
                raise ValueError('fermi_energy needs source="vasprun". vaspkit files are already relative to E_F.')
            elif is_band:
                self._read_and_process_data_projectedband(files_path, spin_polarization, fermi_level, groups)
            elif not groups:
                raise ValueError("The 'groups' argument is required for 'Projected DOS' from vaspkit files.")
            else:
                self._read_and_process_data_projecteddos(files_path, groups, spin_polarization, fermi_level)
        else:
            raise ValueError('Invalid function. Choose "regular band", "regular DOS", "Projected band" or "Projected DOS".')

    def _read_and_process_data_regularband(self, files_path, spin_polarization, fermi_level):
        """Reads and processes VASP data files."""

        # Determine file keys based on spin polarization
        keys = ["UP", "DW", "KLABELS", "KLINES"] if spin_polarization else ["REFORMATTED", "KLABELS", "KLINES"]
        files = _find_files(files_path, keys)

        self._read_k_files(files)

        # Read and process band data
        if spin_polarization:
            up_data = np.loadtxt(files["UP"], skiprows=1)
            self.kpath = up_data[:, 0]
            self.up = up_data[:, 1:]
            self.dw = np.loadtxt(files["DW"], skiprows=1)[:, 1:]
            shift = self._band_edge(np.hstack([self.up, self.dw]), fermi_level)
            self.up -= shift
            self.dw -= shift
            self.totband = [self.up, self.dw]
        else:
            data = np.loadtxt(files["REFORMATTED"], skiprows=1)
            self.kpath = data[:, 0]
            self.totband = data[:, 1:]
            self.totband -= self._band_edge(self.totband, fermi_level)  # Shift bands relative to Fermi level
        self.Fermi = 0

        self.spin_polarized = spin_polarization
    
    def _read_k_files(self, files):
        # Read and process high-symmetry k-points
        high_symmetry_data = np.genfromtxt(files["KLABELS"], skip_header=1, dtype=str, comments="*")
        high_symmetry_data[high_symmetry_data[:, 0] == 'GAMMA', 0] = 'Γ'
        self.high_symmetry = high_symmetry_data
        self.KLABELS = high_symmetry_data[:, 1].astype(float)

        # Read K-lines data
        self.KLINES = np.loadtxt(files["KLINES"])

    @staticmethod
    def _band_edge(energies, fermi_level):
        """Returns the energy of the VBM or CBM, or 0 if the bands keep the Fermi level as zero.

        energies has one column per band, relative to the Fermi level.
        """
        if fermi_level not in ("VBM", "CBM"):
            return 0
        lowest, highest = energies.min(axis=0), energies.max(axis=0)
        below = energies.mean(axis=0) < 0
        occupied = below & (highest <= EDGE_TOLERANCE)
        empty = ~below & (lowest >= -EDGE_TOLERANCE)
        if not np.all(occupied | empty):
            warnings.warn(f"Some bands cross the Fermi level, so this is a metal and has no true {fermi_level}. "
                          "Using the nearest band that does not cross it.", stacklevel=4)
        chosen = occupied if fermi_level == "VBM" else empty
        if not chosen.any():
            raise ValueError(f"No {fermi_level} found: no band lies completely on that side of the Fermi level.")
        return highest[occupied].max() if fermi_level == "VBM" else lowest[empty].min()

    def _set_band_axes(self, ax, sym_point_color, sym_point_linestyle, kline_linewidth, fermi_color, fermi_linewidth,
                       xmargin, ylim, yticks, xtick_fontsize, ytick_fontsize):
        """Draws the k-point lines and the Fermi level, and sets limits and ticks."""
        # Highlight high symmetry k points
        for point in self.KLABELS:
            ax.axvline(x=point, color=sym_point_color, linestyle=sym_point_linestyle, linewidth=kline_linewidth)

        # Plot Fermi level 
        ax.axhline(y=self.Fermi, color=fermi_color, linestyle='-.', linewidth=fermi_linewidth)  

        # Automatic x-axis limit adjustment
        margin = xmargin  # Adjust this percentage value as needed
        data_min = self.kpath.min()
        data_max = self.kpath.max()
        x_range = data_max - data_min
        ax.set_xlim(data_min - margin * x_range, data_max + margin * x_range)
    
        # Add labels and yticks
        if yticks:  
            # Calculate yticks based on ylim and desired tick spacing
            if ylim:
                y_min, y_max = ylim
            else:
                y_min = ax.get_ylim()[0]
                y_max = ax.get_ylim()[1]

            yticks = np.arange(np.ceil(y_min / yticks) * yticks, 
                           np.floor(y_max / yticks) * yticks + yticks,
                           yticks)
            ax.set_yticks(yticks)

        ax.tick_params(axis='y', labelsize=ytick_fontsize)     
        ax.set_xticks(self.KLABELS)
        ax.set_xticklabels(self.high_symmetry[:, 0], fontsize=xtick_fontsize)

        # Set ylim and xlim if provided
        if ylim:
            ax.set_ylim(ylim)

    def _energy_label(self):
        return r'E-E$_{%s}$ (eV)' % (self.fermi_level or 'F')

    def plot_regular_band(self, save_path=None, figsize=(8, 6), band_color='k', band_linewidth=2,
                        sym_point_color='k', sym_point_linestyle='--', fermi_color = 'r', kline_linewidth=1,fermi_linewidth=1.5,
                        x_label='k-path', y_label=None, title='Band Structure', frame_linewidth = 1.5,
                        ylim=None, dpi=300, label_fontsize=20, xmargin=0, yticks=1,ytick_fontsize=16,xtick_fontsize=16,
                        legend_size=None, x_label_size=None, y_label_size=None):
        """
        Plots the band structure.

        legend_size, x_label_size and y_label_size default to label_fontsize.
        """
        if self.totband is None:
            raise ValueError('No band data. Create the object with function="regular band".')
        if y_label is None:
            y_label = self._energy_label()

        # Plotting
        fig, ax = plt.subplots(figsize=figsize)
        spin_polarization = self.spin_polarized
        if spin_polarization:
            band_color = _spin_colors(band_color)
            up_plot = ax.plot([], [], color=band_color[0], linewidth=band_linewidth, label="Spin-Up")[0]
            dw_plot = ax.plot([], [], color=band_color[1], linewidth=band_linewidth, label="Spin-Down")[0]
            # Plot band structure 
            for i,bcolor in zip(self.totband,band_color):
                for j in range(len(i[0])):
                    ax.plot(self.kpath, i[:, j], color=bcolor, linewidth=band_linewidth)
                    
            legend = ax.legend(handles=[up_plot, dw_plot], loc='upper right',
                               fontsize=label_fontsize if legend_size is None else legend_size)
            # Adjust legend to fit within the figure (optional)
            legend.get_frame().set_linewidth(0.5)  # Set legend frame width for visual appeal
            plt.tight_layout() 

        else:
            for i in range(len(self.totband[0])):
                ax.plot(self.kpath, self.totband[:, i], color=band_color, linewidth=band_linewidth)
        
        self._set_band_axes(ax, sym_point_color, sym_point_linestyle, kline_linewidth, fermi_color, fermi_linewidth,
                            xmargin, ylim, yticks, xtick_fontsize, ytick_fontsize)
        ax.set_xlabel(x_label, fontsize=label_fontsize if x_label_size is None else x_label_size)
        ax.set_ylabel(y_label, fontsize=label_fontsize if y_label_size is None else y_label_size)
        ax.set_title(title, fontsize=label_fontsize)

        for spine in ax.spines.values():
            spine.set_linewidth(frame_linewidth)

        # Save the plot if save_path is provided
        if save_path:
            plt.tight_layout()
            plt.savefig(save_path, dpi=dpi)
    
        plt.show()
        
##process dos data    
    def _read_and_process_data_regulardos(self, files_path, spin_polarization, fermi_level):

        files = _find_files(files_path, ["TDOS"])
        self._keep_fermi_level(fermi_level)

        data = np.loadtxt(files["TDOS"], skiprows=1)
        self.energy = data[:, 0]

        if spin_polarization:
            if data.shape[1] < 3:
                raise ValueError(f"{files['TDOS']} has no spin-down column. Use spin_polarization=False.")
            self.up_dos = data[:, 1]
            self.dw_dos = data[:, 2]
        elif data.shape[1] == 3:  # Spin-polarized file: the total is the sum of both channels
            self.totdos = self._upright(data[:, 1]) + self._upright(data[:, 2])
        else:
            self.totdos = data[:, 1]

        self.spin_polarized = spin_polarization

    def _keep_fermi_level(self, fermi_level):
        """Warns that a DOS cannot be moved to a band edge."""
        if fermi_level in ("VBM", "CBM"):
            warnings.warn(f"The band edges cannot be read from a DOS, so {fermi_level} is ignored and the DOS stays "
                          "relative to the Fermi level.", stacklevel=4)
        self.fermi_level = 0

    @staticmethod
    def _upright(dos):
        """Returns the DOS with positive peaks. vaspkit writes the spin-down DOS with negative ones."""
        return -dos if dos.sum() < 0 else dos

    def plot_regular_dos(self, save_path=None, figsize=(6, 12), line_color='k', fermi_color='r',
                    line_linewidth=2, fermi_linewidth=1.5, x_label=None,
                    y_label=None, title='DOS', xlim=None, ylim=None,
                    dpi=300, label_fontsize=20, legend_size=10, frame_linewidth = 1.5, xtick='auto', ytick='auto',
                    ytick_fontsize=None, xtick_fontsize=None, smoothing_method='savgol', window_length=11, polyorder=2,
                    broadening_method='gaussian', broadening_sigma=0.1,orientation = "vertical"):
        """
        Plots the total DOS. With spin polarization, spin-up is drawn as positive and spin-down as negative.

        Args:
            orientation (str): "vertical" puts the energy on the y axis, "horizontal" on the x axis.
            line_color: One color, or two colors (such as "rb") for spin-up and spin-down.
            x_label, y_label (str): Axis labels. By default they follow the orientation.
            xtick, ytick (float, "auto" or None): Tick spacing. None leaves the ticks to Matplotlib.
            xtick_fontsize, ytick_fontsize (float): Default to label_fontsize.
            smoothing_method (str or None): "savgol", "convolution" or None. Smoothing lowers narrow peaks, so use
                None (and broadening_method=None) to plot the values in the file.
            window_length (int): Width of the smoothing window in energy grid points, not in eV.
            broadening_method (str or None): "gaussian" or None.
            broadening_sigma (float): Width of the Gaussian in energy grid points, not in eV. Values below 0.125,
                such as the default, have no effect.
        """
        if self.energy is None:
            raise ValueError('No DOS data. Create the object with function="regular DOS".')
        if orientation not in ("vertical", "horizontal"):
            raise ValueError("Invalid orientation. Choose 'vertical' or 'horizontal'.")
        vertical = orientation == "vertical"

        # The peaks must point up when smoothing, so that the dips it leaves beside them can be cut at zero
        smoothing = (smoothing_method, window_length, polyorder, broadening_method, broadening_sigma)
        if self.spin_polarized:
            colors = _spin_colors(line_color)
            curves = [(_smooth_dos(self._upright(self.up_dos), *smoothing), colors[0], "Spin-Up"),
                      (-_smooth_dos(self._upright(self.dw_dos), *smoothing), colors[1], "Spin-Down")]
            max_dos = max(np.abs(self.up_dos).max(), np.abs(self.dw_dos).max())
        else:
            curves = [(_smooth_dos(self.totdos, *smoothing), line_color, None)]
            max_dos = np.abs(self.totdos).max()

        fig, ax = plt.subplots(figsize=figsize)
        curves = [(dos, dict(color=color, label=label)) for dos, color, label in curves]
        self._draw_dos(ax, curves, max_dos, self.spin_polarized, vertical, line_linewidth, fermi_color, fermi_linewidth,
                       xlim, ylim, xtick, ytick)

        default_labels = ('number of states', self._energy_label())
        if not vertical:
            default_labels = default_labels[::-1]
        ax.set_xlabel(default_labels[0] if x_label is None else x_label, fontsize=label_fontsize)
        ax.set_ylabel(default_labels[1] if y_label is None else y_label, fontsize=label_fontsize)
        ax.set_title(title, fontsize=label_fontsize)
        ax.tick_params(axis='x', labelsize=label_fontsize if xtick_fontsize is None else xtick_fontsize)
        ax.tick_params(axis='y', labelsize=label_fontsize if ytick_fontsize is None else ytick_fontsize)
        if self.spin_polarized:
            ax.legend(fontsize=legend_size,loc='upper right')
        for spine in ax.spines.values():
            spine.set_linewidth(frame_linewidth)

        if save_path is not None:
            plt.tight_layout()  # Otherwise the energy label is cut off
            plt.savefig(save_path, dpi=dpi)
        plt.show()

    def _draw_dos(self, ax, curves, max_dos, mirrored, vertical, line_linewidth, fermi_color, fermi_linewidth,
                  xlim, ylim, xtick, ytick):
        """Draws DOS curves, given as (dos, line style), with the Fermi level, limits and ticks."""
        for dos, style in curves:
            x, y = (dos, self.energy) if vertical else (self.energy, dos)
            ax.plot(x, y, linewidth=line_linewidth, **style)

        self.Fermi = 0
        if vertical:
            ax.axhline(y=self.Fermi, color=fermi_color, linestyle='-.', linewidth=fermi_linewidth)
            ax.axvline(x=0, color='gray', linestyle='--', linewidth=line_linewidth)
            self._set_dos_axis(ax.xaxis, ax.set_xlim, xlim, xtick, max_dos, mirrored)
            self._set_energy_axis(ax.yaxis, ax.set_ylim, ylim, ytick)
        else:
            ax.axvline(x=self.Fermi, color=fermi_color, linestyle='-.', linewidth=fermi_linewidth)
            ax.axhline(y=0, color='gray', linestyle='--', linewidth=line_linewidth)
            self._set_dos_axis(ax.yaxis, ax.set_ylim, ylim, ytick, max_dos, mirrored)
            self._set_energy_axis(ax.xaxis, ax.set_xlim, xlim, xtick)

    def _set_dos_axis(self, axis, set_lim, lim, step, max_dos, mirrored):
        """Sets limits and ticks of the DOS axis. Spin-down ticks are labelled without a minus sign."""
        auto_lim = lim is None
        if auto_lim:
            lim = [-max_dos if mirrored else 0, max_dos]
        set_lim(lim)
        if step is None:
            return
        largest = max(np.abs(lim[0]), np.abs(lim[1]))
        if step == 'auto':
            step = 20 if 20 <= largest <= 200 else np.diff(MaxNLocator(4).tick_values(0, largest))[0]
        ticks = np.arange(0, largest + step, step)
        if mirrored or min(lim) < 0:
            ticks = np.concatenate((-ticks[:0:-1], ticks))
        axis.set_ticks(ticks)
        axis.set_ticklabels([f"{abs(t):g}" for t in ticks])
        if not auto_lim:  # Ticks outside the limits would widen the axis
            set_lim(lim)

    def _set_energy_axis(self, axis, set_lim, lim, step):
        """Sets limits and ticks of the energy axis."""
        if step == 'auto':
            step = 2
        if lim is None:
            set_lim(self.energy.min(), self.energy.max())
            if step is not None:
                axis.set_ticks(np.arange(np.ceil(self.energy.min() / step),
                                         np.floor(self.energy.max() / step) + 1) * step)
            return
        if step is not None:
            axis.set_ticks(np.arange(lim[0], lim[1] + step, step))
        set_lim(lim)

##choose and read the source of the projected data
    @staticmethod
    def _vasprun_path(files_path):
        """Returns the path of vasprun.xml or vasprun.xml.gz, or None."""
        if os.path.isfile(files_path):
            return files_path
        names = [name for name in _list_names(files_path)
                 if "VASPRUN" in name.upper() and name.upper().endswith((".XML", ".XML.GZ"))]
        names.sort(key=lambda name: (name != "vasprun.xml", name != "vasprun.xml.gz", name))
        return os.path.join(files_path, names[0]) if names else None

    def _use_vasprun(self, files_path, groups, source, prefix):
        """Decides if the projected data come from vasprun.xml or from vaspkit files."""
        if source not in (None, "vaspkit", "vasprun"):
            raise ValueError('Invalid source. Choose "vaspkit" or "vasprun".')
        path = self._vasprun_path(files_path)
        if source is None:
            if isinstance(groups, dict) or os.path.isfile(files_path):
                source = "vasprun"
            else:
                has_vaspkit_files = any(prefix in name.upper() for name in _list_names(files_path))
                needs_groups = prefix == "PDOS" and not groups
                source = "vaspkit" if path is None or (has_vaspkit_files and not needs_groups) else "vasprun"
        if source == "vaspkit" and isinstance(groups, dict):
            raise ValueError("groups must be a list of names for vaspkit files.")
        if source == "vasprun" and path is None:
            raise FileNotFoundError("The following files are missing: vasprun.xml")
        return source == "vasprun"

    def _read_vasprun(self, files_path, is_band, fermi_level, groups, energy_range, fermi_energy, first_index):
        """Reads the projections of every atom and orbital from vasprun.xml."""
        path = self._vasprun_path(files_path)
        run = _Vasprun(path, is_band, fermi_energy, energy_range)
        named = groups if isinstance(groups, dict) else None
        if is_band:
            if run.mesh:
                raise ValueError(f"The k-points in {path} are a mesh, not a path. Use the vasprun.xml of the "
                                 "band structure run.")
            if run.efermi is None:
                raise ValueError(f"{path} has no Fermi energy. Give it as fermi_energy.")
            if run.weights is None:
                if run.bands_kept is not None and len(run.bands_kept) == 0:
                    raise ValueError(f"{path} has no bands inside energy_range.")
                raise ValueError(f"{path} has no projections. Run VASP with LORBIT=11.")
            self._set_k_axis(run, os.path.dirname(path))
            spins = {spin: energies - run.efermi for spin, energies in run.eigenvalues.items()}
            shift = self._band_edge(np.concatenate(list(spins.values()), axis=1), fermi_level)
            energies = {spin: energies[:, run.bands_kept] - shift for spin, energies in spins.items()}
            skipped = len(run.bands_kept) < run.eigenvalues[next(iter(spins))].shape[1]
            self._kept_range = tuple(np.subtract(energy_range, shift)) if skipped else None
            self._band_projection = _VasprunProjection(run.weights, run.elements, run.orbital_names, named, first_index,
                                                      energies)
            self.fermi_level = fermi_level
        else:
            if run.partial_dos is None:
                raise ValueError(f"{path} has no projected DOS. Run VASP with LORBIT=11.")
            self._keep_fermi_level(fermi_level)
            self.energy = run.dos_energy - run.efermi
            self._total_dos = run.total_dos
            self._dos_projection = _VasprunProjection(run.partial_dos, run.elements, run.orbital_names, named, first_index)
        projection = self._band_projection or self._dos_projection
        if groups is not None and named is None:
            projection.defaults = list(groups)

        self.spin_polarized = len(projection.data) == 2
        self.Fermi = 0
        if is_band:
            self.all_proj_bands = {"UP": {}, "DW": {}, "TOTAL": {}}
            self.all_proj_weights = {"UP": {}, "DW": {}, "TOTAL": {}}
            for name, _, spin, energies, weights in self._selected_bands(None, None, None):
                self.all_proj_bands[spin][name], self.all_proj_weights[spin][name] = energies, weights
        else:
            self._store_dos(projection)

    def _store_dos(self, projection):
        """Stores the DOS of each group or element as proj_dos, and that of its s, p, d and f as proj_orbitals."""
        self.proj_dos, self.proj_orbitals = {}, {}
        for name, atoms, values in self._selected_values(projection, None, None):
            self.proj_dos[name] = values
            self.proj_orbitals[name] = {spin: {} for spin in values}
            for kind in "spdf":
                if any(orbital[0] == kind for orbital in projection.orbitals(atoms)):
                    for spin, dos in projection.values(atoms, kind).items():
                        self.proj_orbitals[name][spin][kind] = dos

    def _set_k_axis(self, run, folder):
        """Sets the k-path and the high-symmetry points. Their names come from KLABELS, KPOINTS or KPATH.in."""
        self.kpath, points = _k_axis(run.kpoints, run.rec_basis, run.divisions)
        labels = _read_k_labels(folder)
        names = []
        for _, indices in points:
            point_names = []
            for index in indices:
                k = run.kpoints[index]
                name = next((label for point, label in labels if np.allclose(point, k, atol=1e-4)), None)
                point_names.append(name or ("Γ" if np.allclose(k, 0, atol=1e-6) else ""))
            names.append("|".join(dict.fromkeys(point_names)).strip("|"))
        self.KLABELS = np.array([position for position, _ in points])
        path = os.path.join(folder, "KLABELS")
        if not all(names) and os.path.isfile(path):
            table = np.genfromtxt(path, skip_header=1, dtype=str, comments="*")
            if table.ndim == 2 and len(table) == len(names) and \
                    np.allclose(table[:, 1].astype(float), self.KLABELS, atol=5e-3 * self.kpath[-1]):
                names = ["Γ" if name == "GAMMA" else name for name in table[:, 0]]
        self.high_symmetry = np.array([[name, str(position)] for name, position in zip(names, self.KLABELS)])

##select atoms, orbitals and spins
    @staticmethod
    def _parse_projections(projection, projections):
        """Returns [(name, atoms, orbitals)] for the projections that a plot function was given."""
        if projections is None:
            projections = projection.defaults
        if isinstance(projections, (str, tuple)):
            projections = [projections]
        items = projections.items() if isinstance(projections, dict) else [(None, spec) for spec in projections]
        parsed = []
        for name, spec in items:
            if isinstance(spec, tuple) and len(spec) == 2 and isinstance(spec[1], str):
                atoms, orbitals = spec  # Such as ([1, 2, 3], "pz")
            elif isinstance(spec, str):
                atoms, _, orbitals = spec.partition(":")  # Such as "C,N:pz"
            else:
                atoms, orbitals = spec, ""
            if name is None:
                text = atoms if isinstance(atoms, str) else ",".join(str(atom) for atom in np.atleast_1d(atoms))
                name = "_".join(part.strip() for part in (text or "all", orbitals) if part.strip())
            parsed.append((name, atoms.strip() if isinstance(atoms, str) else atoms, orbitals.replace(" ", "")))
        if not parsed:
            raise ValueError("No projections were given.")
        return parsed

    def _selected_values(self, projection, projections, orbitals):
        """Returns [(name, atoms, {spin: values})]. orbitals splits every projection into orbitals."""
        selected = []
        for name, atoms, own_orbitals in self._parse_projections(projection, projections):
            if not orbitals:
                selected.append((name, atoms, projection.values(atoms, own_orbitals)))
                continue
            if own_orbitals:
                raise ValueError(f"{name} already names orbitals, so it can't be split with the orbitals option.")
            available = projection.orbitals(atoms)
            split = [orbitals] if isinstance(orbitals, str) else orbitals
            if orbitals is True:
                split = [kind for kind in "spdf" if any(orbital[0] == kind for orbital in available)]
                if not split:
                    raise ValueError(f"There are no orbital columns for {name}.")
            selected += [(f"{name}_{orbital}", atoms, projection.values(atoms, orbital)) for orbital in split]
        names = [name for name, _, _ in selected]
        if len(set(names)) < len(names):
            raise ValueError("Two projections have the same name.")
        return selected

    def _selected_bands(self, projections, orbitals, spin):
        """Returns [(name, number, spin, energies, weights)], sorted by spin."""
        projection = self._band_projection
        selected = self._selected_values(projection, projections, orbitals)
        return [(name, number, channel, projection.bands(atoms, channel), values[channel])
                for channel in self._chosen_spins(spin, [values for _, _, values in selected])
                for number, (name, atoms, values) in enumerate(selected) if channel in values]

    def get_projection(self, projection, spin=None):
        """
        Returns the numbers behind the projected plots.

        Args:
            projection: One selection, such as "C:pz", "1-12,15:p" or ([1, 2, 3], "px,py").
            spin (str, optional): "up" or "down". By default, all spin channels are returned.

        Returns:
            For bands, {spin: (energies, weights)} with one row per k-point and one column per band.
            For a DOS, {spin: dos} on the energies in self.energy. The spins are "UP" and "DW", or "TOTAL".
        """
        source = self._band_projection or self._dos_projection
        if source is None:
            raise ValueError('No projected data. Create the object with function="Projected band" or "Projected DOS".')
        name, atoms, values = self._selected_values(source, [projection], None)[0]
        values = {channel: values[channel] for channel in self._chosen_spins(spin, [values]) if channel in values}
        if source is self._dos_projection:
            return values
        return {channel: (source.bands(atoms, channel), weights) for channel, weights in values.items()}

    @staticmethod
    def _chosen_spins(spin, values):
        """Returns the spin channels to draw for spin = None, "up" or "down"."""
        if spin is None:
            return ("UP", "DW", "TOTAL")
        channel = {"up": "UP", "down": "DW", "dw": "DW"}.get(str(spin).lower())
        if channel is None:
            raise ValueError(f"Invalid spin: {spin}.")
        if not all(channel in v for v in values):
            raise ValueError("The data have no spin channels, so leave out the spin option.")
        return (channel,)

##process projected band data
    def _read_and_process_data_projectedband(self, files_path, spin_polarization, fermi_level, groups=None):
        """Reads vaspkit PBAND files.

        The energies and the total weights are stored as all_proj_bands[spin][group] and all_proj_weights[spin][group],
        where spin is "UP", "DW" or "TOTAL". Both have one row per k-point and one column per band.
        """
        self._read_k_files(_find_files(files_path, ["KLABELS", "KLINES"]))
        if groups:
            files = {"UP": {}, "DW": {}, "TOTAL": {}}
            for group, paths in _find_group_files(files_path, groups, "PBAND", spin_polarization).items():
                for spin, path in paths.items():
                    files[spin][group] = [path]
        else:
            files = _find_projected_bands(files_path, spin_polarization)

        self.kpath = None
        self.all_proj_bands = {"UP": {}, "DW": {}, "TOTAL": {}}
        self.all_proj_weights = {"UP": {}, "DW": {}, "TOTAL": {}}
        data = {}
        for spin, spin_files in files.items():
            for group, paths in spin_files.items():
                bands, weights, orbitals = [], [], []
                for path in paths:
                    kpath, energies, weight, parts = _read_projected_band(path)
                    if self.kpath is None:
                        self.kpath = kpath
                    elif kpath.shape != self.kpath.shape or not np.allclose(kpath, self.kpath):
                        raise ValueError(f"{path} has a different k-path than the other PBAND files.")
                    bands.append(energies)
                    weights.append(weight)
                    orbitals.append(parts)
                self.all_proj_bands[spin][group] = np.concatenate(bands, axis=1)
                self.all_proj_weights[spin][group] = np.concatenate(weights, axis=1)
                data.setdefault(group, {})[spin] = (self.all_proj_weights[spin][group], {
                    name: np.concatenate([parts[name] for parts in orbitals], axis=1)
                    for name in orbitals[0] if all(name in parts for parts in orbitals)})

        all_bands = [bands for spin_bands in self.all_proj_bands.values() for bands in spin_bands.values()]
        shift = self._band_edge(np.concatenate(all_bands, axis=1), fermi_level)
        for bands in all_bands:
            bands -= shift  # Shift bands relative to Fermi level
        self._band_projection = _VaspkitProjection(data, self.all_proj_bands)
        self._kept_range = None
        self.fermi_level = fermi_level
        self.Fermi = 0
        self.spin_polarized = spin_polarization

    def plot_projected_band(self, save_path=None, figsize=(8, 6), color_scales=None,
                            projection_scale=100, alpha=0.5,
                            sym_point_color='k', sym_point_linestyle='--',
                            fermi_color='r', fermi_linewidth=1.5, kline_linewidth=1,
                            x_label='k-path', y_label=None,
                            title='Projected Band Structure', frame_linewidth=1.5,
                            ylim=None, dpi=300, label_fontsize=20, legend_labels=None,
                            xmargin=0, yticks=1, ytick_fontsize=16, xtick_fontsize=16,
                            marker_shapes=('o', 's'),
                            spin_colors=('blue', 'red', 'green', 'purple'),
                            legend_size=None, projections=None, orbitals=None, spin=None, style='bubble',
                            group_colors=None):
        """
        Plots the bands with the weight of chosen atoms and orbitals. Returns fig, ax.

        Args:
            projections (list or dict): What to show. Each entry names atoms, or atoms and orbitals after a colon:
                "C" (element), "1-12,15" (atom indices), "Frame" (group), "C:pz", "Frame:p", "Cu:dxy,dx2-y2" or
                ":pz" (all atoms). An entry can also be ([1, 2, 3], "pz"). A dict adds labels, such as
                {"Carbon pz": "C:pz"}. Defaults to every group, or to every element for vasprun.xml.
                For vaspkit files, the atoms are the names of the groups.
            orbitals (True or list of str): Splits every projection into orbitals. True gives s, p, d and f, and a
                list such as ["s", "pz"] gives these.
            spin (str): "up" or "down" plots one spin channel. By default, both are plotted.
            style (str): "bubble" draws markers whose area is the weight. "color" draws lines whose color is the
                weight of one projection or, for two projections, their share: weight 1 / (weight 1 + weight 2).
            group_colors (dict or list): Colors by name or in the order of the projections. Overrides spin_colors.
            projection_scale (float): Marker area, in points squared, for a weight of 1.
            marker_shapes (list): Marker for spin-up, and for spin-down or no spin polarization.
            spin_colors (list): One color per group, the same for both spin channels.
            legend_labels (list of str): One label per spin channel and group, in the order of the default legend.
            legend_size (float): Defaults to label_fontsize.
            color_scales (list): Colormaps for style="color": the first for spin-up or no spin polarization, and the
                second for spin-down.
        """
        if self._band_projection is None:
            raise ValueError('No projected band data. Create the object with function="Projected band".')
        if style not in ("bubble", "color"):
            raise ValueError("Invalid style. Choose 'bubble' or 'color'.")
        selected = self._selected_bands(projections, orbitals, spin)
        names = list(dict.fromkeys(name for name, *_ in sorted(selected, key=lambda entry: entry[1])))
        if self._kept_range and ylim and (min(ylim) < self._kept_range[0] or max(ylim) > self._kept_range[1]):
            warnings.warn("ylim goes beyond energy_range, so bands may be missing. Read the data again with a larger "
                          "energy_range.", stacklevel=2)
        fig, ax = plt.subplots(figsize=figsize)

        if style == 'color':
            self._draw_colored_bands(fig, ax, selected, names, color_scales, ylim, label_fontsize, ytick_fontsize)
        else:
            if group_colors is not None:
                colors = self._group_colors(names, group_colors)
            else:
                more = [color for color in OTHER_COLORS if color not in ('black', 'tab:purple')]
                colors = [color for color, _ in zip(itertools.cycle([*spin_colors, *more]), names)]
            for name, number, channel, bands, weights in selected:
                ax.scatter(np.tile(self.kpath[:, None], bands.shape[1]), bands,
                           s=np.maximum(weights, 0) * projection_scale, color=colors[names.index(name)],
                           alpha=alpha, marker=marker_shapes[0] if channel == 'UP' else marker_shapes[1],
                           label=f'{channel} {name}' if channel != 'TOTAL' else name)

        self._set_band_axes(ax, sym_point_color, sym_point_linestyle, kline_linewidth, fermi_color, fermi_linewidth,
                            xmargin, ylim, yticks, xtick_fontsize, ytick_fontsize)
        ax.set_xlabel(x_label, fontsize=label_fontsize)
        ax.set_ylabel(self._energy_label() if y_label is None else y_label, fontsize=label_fontsize)
        ax.set_title(title, fontsize=label_fontsize)
        if style == 'bubble':
            # The handles are named, because the k-point lines would otherwise take the first labels
            handles = list(ax.collections)
            ax.legend(handles, legend_labels or [handle.get_label() for handle in handles], loc='upper right',
                      fontsize=label_fontsize if legend_size is None else legend_size)

        for spine in ax.spines.values():
            spine.set_linewidth(frame_linewidth)
        if save_path:
            plt.tight_layout()
            plt.savefig(save_path, dpi=dpi)
        plt.show()
        return fig, ax

    def _draw_colored_bands(self, fig, ax, selected, names, color_scales, ylim, label_fontsize, tick_fontsize):
        """Draws the bands as lines, colored by the weight of one projection or the share of two."""
        if len(names) > 2:
            raise ValueError(f"style='color' shows one or two projections, not {len(names)}: {', '.join(names)}.")
        if isinstance(color_scales, str):
            color_scales = [color_scales]
        color_scales = color_scales or (['viridis', 'plasma'] if len(names) == 1 else ['coolwarm', 'PiYG'])
        channels = list(dict.fromkeys(channel for _, _, channel, _, _ in selected))
        # No line is drawn where the path jumps
        steps = np.flatnonzero(np.diff(self.kpath) > 0)
        lines = []
        for channel in channels:
            entries = [entry for entry in selected if entry[2] == channel]
            bands = entries[0][3]
            values = np.maximum(entries[0][4], 0)
            if len(entries) == 2:
                if entries[1][3].shape != bands.shape or not np.allclose(entries[1][3], bands):
                    raise ValueError(f"{names[0]} and {names[1]} do not have the same bands.")
                total = values + np.maximum(entries[1][4], 0)
                values = np.divide(values, total, out=np.full(total.shape, np.nan), where=total > 0)
            points = np.stack([np.broadcast_to(self.kpath[:, None], bands.shape), bands], axis=-1)
            segments = np.stack([points[steps], points[steps + 1]], axis=2).reshape(-1, 2, 2)
            colors = np.ma.masked_invalid((values[steps] + values[steps + 1]) / 2).ravel()
            lines.append((channel, segments, colors))

        largest = 1
        if len(names) == 1:
            low, high = (min(ylim), max(ylim)) if ylim else (-np.inf, np.inf)
            visible = [colors[((segments[..., 1] >= low) & (segments[..., 1] <= high)).any(axis=1)]
                       for _, segments, colors in lines]
            largest = max([colors.max() for colors in visible if colors.size] + [1e-3])
        for i, (channel, segments, colors) in enumerate(lines):
            scale = color_scales[1] if channel == 'DW' and len(color_scales) > 1 else color_scales[0]
            collection = LineCollection(segments, array=colors, cmap=scale, linewidths=2.5, capstyle='round')
            collection.set_clim(0, largest)
            ax.add_collection(collection)
            bar = fig.colorbar(collection, ax=ax, pad=0.03)
            spin_text = {'UP': ' (spin up)', 'DW': ' (spin down)'}.get(channel, '')
            if len(names) == 2:
                bar.set_ticks([0, 0.5, 1])
                bar.set_ticklabels([names[1], '50:50', names[0]])
                bar.set_label(spin_text.strip(), fontsize=label_fontsize * 0.8)
            else:
                bar.set_label(f'Weight of {names[0]}{spin_text}', fontsize=label_fontsize * 0.8)
            bar.ax.tick_params(labelsize=tick_fontsize * 0.8)
        ax.autoscale_view()

##process projected dos data
    def _read_and_process_data_projecteddos(self, files_path, groups, spin_polarization, fermi_level):
        """Reads the DOS of each group from vaspkit PDOS files.

        The total is stored as proj_dos[group][spin], where spin is "UP", "DW" or "TOTAL", and as the attributes
        <group>_up_dos, <group>_dw_dos and <group>_tot_dos. The DOS of each orbital type (s, p, d, f) is stored as
        proj_orbitals[group][spin][orbital].
        """
        self._keep_fermi_level(fermi_level)
        attributes = {"UP": "up_dos", "DW": "dw_dos", "TOTAL": "tot_dos"}
        self.energy = None
        data = {}
        for group, paths in _find_group_files(files_path, groups, "PDOS", spin_polarization).items():
            data[group] = {}
            for spin, path in paths.items():
                energy, dos, orbitals = _read_projected_dos(path)
                if self.energy is None:
                    self.energy = energy
                elif energy.shape != self.energy.shape or not np.allclose(energy, self.energy):
                    raise ValueError(f"{path} has different energies than the other PDOS files.")
                data[group][spin] = (dos, orbitals)
                setattr(self, f"{group}_{attributes[spin]}", dos)
        self._dos_projection = _VaspkitProjection(data)
        self._store_dos(self._dos_projection)
        self.spin_polarized = spin_polarization

    def plot_projected_dos(self, save_path=None, figsize=(6, 12),
                           spin_up_color=None, spin_down_color=None,
                           dos_color=None, fermi_color='r',
                           line_linewidth=2, fermi_linewidth=1.5,
                           title='Projected DOS', xlim=None, ylim=None, dpi=300,
                           label_fontsize=20, frame_linewidth=1.5,
                           xtick='auto', ytick='auto', ytick_fontsize=16, xtick_fontsize=16,
                           smoothing_method='savgol', window_length=11, polyorder=2,
                           broadening_method='gaussian', broadening_sigma=0.1,
                           orientation='vertical', groups=None, legend_size=None, group_colors=None,
                           orbitals=None, projections=None, spin=None, show_total=False):
        """
        Plots the DOS of chosen atoms and orbitals. Returns fig, ax.

        Spin-up is a solid line on the positive side and spin-down a dashed line on the negative side.
        Limits, ticks, smoothing and orientation work as in plot_regular_dos.

        Args:
            projections (list or dict): What to show, as in plot_projected_band: "C", "1-12,15", "Frame", "C:pz",
                "Frame:p", ([1, 2, 3], "pz") or a dict with labels. Defaults to every group, or to every element for
                vasprun.xml.
            groups (list of str): The same as projections, kept for older scripts.
            orbitals (True or list of str): Splits every projection into orbitals. True gives s, p, d and f, and a
                list such as ["s", "pz"] gives these.
            spin (str): "up" or "down" plots one spin channel, and "total" the sum of both. By default, both are
                plotted.
            show_total (bool): Adds the total DOS of vasprun.xml in gray. It is larger than the sum of all
                projections, because VASP projects only inside spheres around the atoms.
            group_colors (dict or list): Colors by group name, such as {"Frame": "green"}, or in the order of groups.
                The names are those in the legend, such as "C_pz" for "C:pz".
            dos_color: Color of groups without spin polarization. Defaults to black for one group, and to
                the group colors for several.
            legend_size (float): Defaults to label_fontsize - 4.
            spin_up_color, spin_down_color: Have no effect. They are accepted so that older scripts keep working.
        """
        if self._dos_projection is None:
            raise ValueError('No projected DOS data. Create the object with function="Projected DOS".')
        if orientation not in ("vertical", "horizontal"):
            raise ValueError("Invalid orientation. Choose 'vertical' or 'horizontal'.")
        vertical = orientation == "vertical"

        if projections is None:
            projections = groups
        elif groups is not None:
            raise ValueError("Give either projections or groups, not both.")
        data = [(name, dos) for name, _, dos in self._selected_values(self._dos_projection, projections, orbitals)]
        if str(spin).lower() == "total":
            data = [(name, {"TOTAL": sum(self._upright(d) for d in dos.values())}) for name, dos in data]
        else:
            channels = self._chosen_spins(spin, [dos for _, dos in data])
            data = [(name, {channel: d for channel, d in dos.items() if channel in channels}) for name, dos in data]
        colors = self._group_colors([name for name, _ in data], group_colors)
        if dos_color is None and len(data) == 1 and not group_colors:
            dos_color = 'black'

        smoothing = (smoothing_method, window_length, polyorder, broadening_method, broadening_sigma)
        curves = []
        for (name, dos), color in zip(data, colors):
            styles = {"TOTAL": dict(color=dos_color or color, label=f'{name}_total'),
                      "UP": dict(color=color, linestyle='-', label=f'{name}_up'),
                      "DW": dict(color=color, linestyle='--', label=f'{name}_dw')}
            curves += [(channel, _smooth_dos(self._upright(d), *smoothing), styles[channel]) for channel, d in dos.items()]
        if show_total:
            if self._total_dos is None:
                raise ValueError('show_total needs source="vasprun".')
            total = {"TOTAL": sum(self._total_dos.values())} if "TOTAL" in data[0][1] else self._total_dos
            curves += [(channel, _smooth_dos(total[channel], *smoothing),
                        dict(color='gray', linestyle='--' if channel == "DW" else '-', alpha=0.7,
                             label={"TOTAL": "Total", "UP": "Total_up", "DW": "Total_dw"}[channel]))
                       for channel in data[0][1]]
        curves = [(-dos if channel == "DW" else dos, style) for channel, dos, style in curves]
        mirrored = any("DW" in dos for _, dos in data)
        energy_lim = ylim if vertical else xlim
        shown = np.ones(len(self.energy), dtype=bool)
        if energy_lim is not None:  # A peak outside the plotted energies must not set the DOS limit
            shown = (self.energy >= min(energy_lim)) & (self.energy <= max(energy_lim))
        max_dos = 1.1 * max(np.abs(dos[shown]).max(initial=0) for dos, _ in curves) or 1

        fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
        self._draw_dos(ax, curves, max_dos, mirrored, vertical, line_linewidth, fermi_color, fermi_linewidth,
                       xlim, ylim, xtick, ytick)

        labels = ('Number of States', self._energy_label())
        ax.set_xlabel(labels[0 if vertical else 1], fontsize=label_fontsize)
        ax.set_ylabel(labels[1 if vertical else 0], fontsize=label_fontsize)
        ax.set_title(title, fontsize=label_fontsize)
        ax.legend(loc='upper right', fontsize=label_fontsize - 4 if legend_size is None else legend_size)
        ax.tick_params(axis='x', labelsize=xtick_fontsize)
        ax.tick_params(axis='y', labelsize=ytick_fontsize)
        for spine in ax.spines.values():
            spine.set_linewidth(frame_linewidth)

        if save_path is not None:
            plt.savefig(save_path, dpi=dpi)
        plt.show()
        return fig, ax

    @staticmethod
    def _group_colors(groups, group_colors):
        """Returns one color per group. Groups without a given or a fixed color get different ones."""
        if group_colors is not None and not isinstance(group_colors, dict):
            if is_color_like(group_colors):
                group_colors = [group_colors]
            if len(group_colors) < len(groups):
                raise ValueError(f"group_colors has {len(group_colors)} colors for {len(groups)} groups.")
            return list(group_colors[:len(groups)])
        fixed = dict(GROUP_COLORS, **{name.lower(): color for name, color in (group_colors or {}).items()})
        others = itertools.cycle(OTHER_COLORS)
        return [fixed[group.lower()] if group.lower() in fixed else next(others) for group in groups]
