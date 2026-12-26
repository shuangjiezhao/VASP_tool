# -*- coding: utf-8 -*-
"""
Created on Mon May 13 14:57:47 2024

@author: Shuangjie Zhao
"""
import itertools
import os
import re
import warnings
import numpy as np
import matplotlib.pyplot as plt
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


def _read_projected_band(path):
    """Reads a vaspkit PBAND file. Returns the k-path, and the energies and total weights with one column per band."""
    blocks = [[]]
    with open(path) as f:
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
    return kpath, np.column_stack([b[:, 1] for b in blocks]), np.column_stack([b[:, -1] for b in blocks])


def _read_projected_dos(path):
    """Reads a vaspkit PDOS file. Returns the energies, the total DOS and the DOS per orbital type.

    The orbital types are s, p, d and f, as far as the file has them. For example, p is py + pz + px.
    """
    with open(path) as f:
        header = f.readline().replace("#", " ").lower().split()
    data = np.loadtxt(path, skiprows=1)
    energy, total, orbitals = data[:, 0], data[:, -1], {}
    if len(header) != data.shape[1] or data.shape[1] == 2:
        return energy, total, orbitals
    if "tot" not in header:
        warnings.warn(f"{path} has no 'tot' column. Using its last column, {header[-1]}.", stacklevel=5)
        return energy, total, orbitals

    total = data[:, header.index("tot")]
    for column, name in enumerate(header[1:], start=1):
        name = "d" if name == "x2-y2" else name
        if name != "tot" and name[0] in "spdf":
            orbitals[name[0]] = orbitals.get(name[0], 0) + data[:, column]
    if orbitals:
        difference = np.abs(sum(orbitals.values()) - total).max()
        if difference > 1e-3 * np.abs(total).max() + 1e-5 * len(header):
            warnings.warn(f"The orbitals in {path} do not add up to its 'tot' column (difference up to "
                          f"{difference:.3g}).", stacklevel=5)
    return energy, total, orbitals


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
    def __init__(self, files_path, spin_polarization=False, function = None, fermi_level=0, groups=None):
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
            groups (list of str, optional): Groups of atoms, as they appear in the names of the PDOS or PBAND
                files, such as ["Frame", "Pyridine"] for PDOS_Frame_UP.dat. Required for "Projected DOS".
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
        if function is None:
            return
        if isinstance(groups, str):
            groups = [groups]
        name = function.lower()
        if name == "regular band":
            self._read_and_process_data_regularband(files_path, spin_polarization, fermi_level)  # Read and process data
        elif name == "regular dos":
            self._read_and_process_data_regulardos(files_path, spin_polarization, fermi_level)  # Read and process data
        elif name == "projected band":
            self._read_and_process_data_projectedband(files_path, spin_polarization, fermi_level, groups)  # Read and process data
        elif name == "projected dos":
            if not groups:
                raise ValueError("The 'groups' argument is required for 'Projected DOS'.")
            self._read_and_process_data_projecteddos(files_path, groups, spin_polarization, fermi_level)  # Read and process data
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
        for spin, spin_files in files.items():
            for group, paths in spin_files.items():
                bands, weights = [], []
                for path in paths:
                    kpath, energies, weight = _read_projected_band(path)
                    if self.kpath is None:
                        self.kpath = kpath
                    elif kpath.shape != self.kpath.shape or not np.allclose(kpath, self.kpath):
                        raise ValueError(f"{path} has a different k-path than the other PBAND files.")
                    bands.append(energies)
                    weights.append(weight)
                self.all_proj_bands[spin][group] = np.concatenate(bands, axis=1)
                self.all_proj_weights[spin][group] = np.concatenate(weights, axis=1)

        all_bands = [bands for spin_bands in self.all_proj_bands.values() for bands in spin_bands.values()]
        shift = self._band_edge(np.concatenate(all_bands, axis=1), fermi_level)
        for bands in all_bands:
            bands -= shift  # Shift bands relative to Fermi level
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
                            legend_size=None):
        """
        Plots the bands as markers whose area shows the weight of each group of atoms. Returns fig, ax.

        Args:
            projection_scale (float): Marker area, in points squared, for a weight of 1.
            marker_shapes (list): Marker for spin-up, and for spin-down or no spin polarization.
            spin_colors (list): One color per group, the same for both spin channels.
            legend_labels (list of str): One label per spin channel and group, in the order of the default legend.
            legend_size (float): Defaults to label_fontsize.
            color_scales: Has no effect. It is accepted so that older scripts keep working.
        """
        if self.all_proj_bands is None:
            raise ValueError('No projected band data. Create the object with function="Projected band".')
        fig, ax = plt.subplots(figsize=figsize)

        names = list(dict.fromkeys(group for groups in self.all_proj_bands.values() for group in groups))
        for spin, groups in self.all_proj_bands.items():
            for group, bands in groups.items():
                weights = self.all_proj_weights[spin][group]
                ax.scatter(np.tile(self.kpath[:, None], bands.shape[1]), bands,
                           s=np.maximum(weights, 0) * projection_scale,
                           color=spin_colors[names.index(group) % len(spin_colors)],
                           alpha=alpha, marker=marker_shapes[0] if spin == 'UP' else marker_shapes[1],
                           label=f'{spin} {group}' if spin != 'TOTAL' else group)

        self._set_band_axes(ax, sym_point_color, sym_point_linestyle, kline_linewidth, fermi_color, fermi_linewidth,
                            xmargin, ylim, yticks, xtick_fontsize, ytick_fontsize)
        ax.set_xlabel(x_label, fontsize=label_fontsize)
        ax.set_ylabel(self._energy_label() if y_label is None else y_label, fontsize=label_fontsize)
        ax.set_title(title, fontsize=label_fontsize)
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
        self.proj_dos, self.proj_orbitals = {}, {}
        for group, paths in _find_group_files(files_path, groups, "PDOS", spin_polarization).items():
            self.proj_dos[group], self.proj_orbitals[group] = {}, {}
            for spin, path in paths.items():
                energy, dos, orbitals = _read_projected_dos(path)
                if self.energy is None:
                    self.energy = energy
                elif energy.shape != self.energy.shape or not np.allclose(energy, self.energy):
                    raise ValueError(f"{path} has different energies than the other PDOS files.")
                self.proj_dos[group][spin] = dos
                self.proj_orbitals[group][spin] = orbitals
                setattr(self, f"{group}_{attributes[spin]}", dos)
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
                           orbitals=None):
        """
        Plots the DOS of each group of atoms. Returns fig, ax.

        Spin-up is a solid line on the positive side and spin-down a dashed line on the negative side.
        Limits, ticks, smoothing and orientation work as in plot_regular_dos.

        Args:
            groups (list of str): The groups to plot. Defaults to all groups that were read.
            orbitals (True or list of str): Splits every group into orbital types. True plots all types in the files,
                and a list such as ["s", "p"] plots only those. By default, the total of each group is plotted.
            group_colors (dict or list): Colors by group name, such as {"Frame": "green"}, or in the order of groups.
                With orbitals, the names are such as "C_p" and the order is C_s, C_p, ..., H_s, ...
            dos_color: Color of groups without spin polarization. Defaults to black for one group, and to
                the group colors for several.
            legend_size (float): Defaults to label_fontsize - 4.
            spin_up_color, spin_down_color: Have no effect. They are accepted so that older scripts keep working.
        """
        if self.proj_dos is None:
            raise ValueError('No projected DOS data. Create the object with function="Projected DOS".')
        if orientation not in ("vertical", "horizontal"):
            raise ValueError("Invalid orientation. Choose 'vertical' or 'horizontal'.")
        vertical = orientation == "vertical"

        known = {name.lower(): name for name in self.proj_dos}
        groups = list(self.proj_dos) if groups is None else [groups] if isinstance(groups, str) else groups
        unknown = [group for group in groups if group.lower() not in known]
        if unknown:
            raise ValueError(f"No data for {', '.join(unknown)}. Groups that were read: {', '.join(self.proj_dos)}.")
        data = [(group, self.proj_dos[known[group.lower()]]) for group in groups]
        if orbitals:
            data = [entry for group in groups for entry in self._split_orbitals(group, known[group.lower()], orbitals)]
        colors = self._group_colors([name for name, _ in data], group_colors)
        if dos_color is None and len(data) == 1 and not group_colors:
            dos_color = 'black'

        smoothing = (smoothing_method, window_length, polyorder, broadening_method, broadening_sigma)
        curves = []
        for (name, dos), color in zip(data, colors):
            if "TOTAL" in dos:
                curves.append((_smooth_dos(dos["TOTAL"], *smoothing),
                               dict(color=dos_color or color, label=f'{name}_total')))
            else:
                curves.append((_smooth_dos(self._upright(dos["UP"]), *smoothing),
                               dict(color=color, linestyle='-', label=f'{name}_up')))
                curves.append((-_smooth_dos(self._upright(dos["DW"]), *smoothing),
                               dict(color=color, linestyle='--', label=f'{name}_dw')))
        mirrored = any("UP" in dos for _, dos in data)
        max_dos = 1.1 * max(np.abs(dos).max() for dos, _ in curves)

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

    def _split_orbitals(self, label, group, orbitals):
        """Returns the DOS of each orbital type of a group as (name, {spin: dos})."""
        spins = self.proj_orbitals[group]
        available = [orbital for orbital in "spdf" if all(orbital in spin for spin in spins.values())]
        if orbitals is True:
            orbitals = available
        missing = [orbital for orbital in orbitals if orbital not in available]
        if missing or not orbitals:
            raise ValueError(f"The files of {group} have no {', '.join(missing) or 'orbital'} columns. "
                             f"Available: {', '.join(available) or 'none'}.")
        return [(f"{label}_{orbital}", {spin: dos[orbital] for spin, dos in spins.items()}) for orbital in orbitals]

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
