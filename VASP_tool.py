# -*- coding: utf-8 -*-
"""
Created on Mon May 13 14:57:47 2024

@author: Shuangjie Zhao
"""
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
NOT_DATA = (".png", ".jpg", ".jpeg", ".pdf", ".svg", ".eps", ".tif", ".tiff", ".py", ".ipynb", ".zip")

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
    def __init__(self, files_path, spin_polarization=False, function = None, fermi_level=0):
        """
        Initializes the VASP_tool object and reads/processes data.

        Args:
            files_path (str): Path to the directory containing VASP output files.
            spin_polarization (bool, optional): Whether the calculation is spin-polarized. Defaults to False.
            function (str, optional): "regular band" or "regular DOS", the data to read.
            fermi_level (int or str, optional): Zero of energy for the bands. 0 keeps the Fermi level that
                vaspkit already subtracted. "VBM" or "CBM" moves the zero to that band edge, taken over both
                spin channels. A DOS always stays relative to the Fermi level. Defaults to 0.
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
        if function is not None and function.lower() not in ("regular band", "regular dos"):
            raise ValueError('Invalid function. Choose "regular band" or "regular DOS".')
        if function is not None and function.lower() == "regular band":
            self._read_and_process_data_regularband(files_path, spin_polarization, fermi_level)  # Read and process data
        if function is not None and function.lower() == "regular dos":
            self._read_and_process_data_regulardos(files_path, spin_polarization, fermi_level)  # Read and process data

    def _read_and_process_data_regularband(self, files_path, spin_polarization, fermi_level):
        """Reads and processes VASP data files."""

        # Determine file keys based on spin polarization
        keys = ["UP", "DW", "KLABELS", "KLINES"] if spin_polarization else ["REFORMATTED", "KLABELS", "KLINES"]
        files = _find_files(files_path, keys)

        # Read and process high-symmetry k-points
        high_symmetry_data = np.genfromtxt(files["KLABELS"], skip_header=1, dtype=str, comments="*")
        high_symmetry_data[high_symmetry_data[:, 0] == 'GAMMA', 0] = 'Γ'
        self.high_symmetry = high_symmetry_data
        self.KLABELS = high_symmetry_data[:, 1].astype(float)

        # Read K-lines data
        self.KLINES = np.loadtxt(files["KLINES"])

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

    def _energy_label(self):
        return r'E-E$_{%s}$ (eV)' % (self.fermi_level or 'F')

    def plot_regular_band(self, save_path=None, figsize=(8, 6), band_color='k', band_linewidth=2,
                        sym_point_color='k', sym_point_linestyle='--', fermi_color = 'r', kline_linewidth=1,fermi_linewidth=1.5,
                        x_label='k-path', y_label=None, title='Band Structure', frame_linewidth = 1.5,
                        ylim=None, dpi=300, label_fontsize=20, xmargin=0, yticks=1,ytick_fontsize=16,xtick_fontsize=16):
        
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
                    
            legend = ax.legend(handles=[up_plot, dw_plot], loc='upper right', fontsize=label_fontsize)
            # Adjust legend to fit within the figure (optional)
            legend.get_frame().set_linewidth(0.5)  # Set legend frame width for visual appeal
            plt.tight_layout() 

        else:
            for i in range(len(self.totband[0])):
                ax.plot(self.kpath, self.totband[:, i], color=band_color, linewidth=band_linewidth)
        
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
        ax.set_xlabel(x_label, fontsize=label_fontsize)
        ax.set_ylabel(y_label, fontsize=label_fontsize)
        ax.set_title(title, fontsize=label_fontsize)
        
    
        # Set ylim and xlim if provided
        if ylim:
            ax.set_ylim(ylim)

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
        if fermi_level in ("VBM", "CBM"):
            warnings.warn(f"The band edges cannot be read from a DOS, so {fermi_level} is ignored and the DOS stays "
                          "relative to the Fermi level.", stacklevel=3)
            self.fermi_level = 0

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
        for dos, color, label in curves:
            x, y = (dos, self.energy) if vertical else (self.energy, dos)
            ax.plot(x, y, color=color, linewidth=line_linewidth, label=label)

        self.Fermi = 0
        if vertical:
            ax.axhline(y=self.Fermi, color=fermi_color, linestyle='-.', linewidth=fermi_linewidth)
            ax.axvline(x=0, color='gray', linestyle='--', linewidth=line_linewidth)
            self._set_dos_axis(ax.xaxis, ax.set_xlim, xlim, xtick, max_dos)
            self._set_energy_axis(ax.yaxis, ax.set_ylim, ylim, ytick)
        else:
            ax.axvline(x=self.Fermi, color=fermi_color, linestyle='-.', linewidth=fermi_linewidth)
            ax.axhline(y=0, color='gray', linestyle='--', linewidth=line_linewidth)
            self._set_dos_axis(ax.yaxis, ax.set_ylim, ylim, ytick, max_dos)
            self._set_energy_axis(ax.xaxis, ax.set_xlim, xlim, xtick)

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

    def _set_dos_axis(self, axis, set_lim, lim, step, max_dos):
        """Sets limits and ticks of the DOS axis. Spin-down ticks are labelled without a minus sign."""
        auto_lim = lim is None
        if auto_lim:
            lim = [-max_dos if self.spin_polarized else 0, max_dos]
        set_lim(lim)
        if step is None:
            return
        largest = max(np.abs(lim[0]), np.abs(lim[1]))
        if step == 'auto':
            step = 20 if 20 <= largest <= 200 else np.diff(MaxNLocator(4).tick_values(0, largest))[0]
        ticks = np.arange(0, largest + step, step)
        if self.spin_polarized or min(lim) < 0:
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
