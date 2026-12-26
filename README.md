# VASP_tool: A Python Toolkit for VASP Data Analysis
VASP_tool is a Python library designed to streamline the analysis and visualization of data from VASP (Vienna Ab initio Simulation Package) calculations. It supports both band structure and density of states (DOS) computations with advanced customization options for publication-quality plots.

## Features
- Band Structure Analysis

- Regular and spin-polarized band structure visualization.
  - Automatic handling of Fermi-level shifts.
  - High symmetry k-point annotations.
  - Projected bands for groups of atoms.
  - Density of States (DOS) Analysis

- Regular DOS with support for spin polarization.
  - Projected DOS by group of atoms, element or orbital.
  - Smoothing and peak broadening using Savitzky-Golay filters and Gaussian functions.
  - Flexible orientations (vertical and horizontal plots).
  - Highly Customizable Plots

- Adjustable colors, labels, linewidths, and tick styles.
  - Publication-ready plotting with Matplotlib.

## Installation
```bash
1. Clone the repository:
git clone https://github.com/shuangjiezhao/VASP_tool.git

2. Install the required Python dependencies:
pip install numpy matplotlib scipy
```

## Usage

### Data preparation
This code uses the output of processed band and DOS data from vaspkit, please refer to vaspkit about how to generate data from band and DOS calculations.

### Initialization
To start analyzing VASP data, create an instance of the VASP_tool class:
```python
from VASP_tool import VASP_tool

vasp = VASP_tool(
    files_path="path/to/vasp/output", 
    spin_polarization=True, 
    function="regular band", 
    fermi_level="VBM"
)
```
`fermi_level` sets the zero of energy of the bands:
- `0` (default) keeps the Fermi level, which vaspkit already sets to zero.
- `"VBM"` or `"CBM"` moves the zero to that band edge, taken over both spin channels. If a band crosses the Fermi level, a warning is given.

A DOS always stays relative to the Fermi level, so do not place it next to bands that were shifted to the VBM or CBM.

### Band Structure Plotting
```python
vasp.plot_regular_band(
    save_path="band_structure.png",
    figsize=(8, 6),
    band_color=["blue", "red"],  # spin-up, spin-down; one color without spin polarization
    ylim=(-5, 5)
)
```

### DOS Plotting
```python
dos = VASP_tool(
    files_path="path/to/vasp/output", 
    spin_polarization=True, 
    function="regular DOS"
)
dos.plot_regular_dos(
    save_path="dos.png",
    line_color=["green", "orange"],
    xlim=(-10, 10),   # number of states
    ylim=(-5, 5)      # energy
)
```
The curve is smoothed by default, which lowers narrow peaks. To plot the values exactly as in the file, use `smoothing_method=None, broadening_method=None`. `window_length` and `broadening_sigma` are in energy grid points, not in eV.

### Projected Bands and Projected DOS
Both functions can read VASP's `vasprun.xml` directly. There is no need to run vaspkit for every selection. VASP must be run with `LORBIT=11` (with `LORBIT=10`, only s, p and d are available, not single orbitals such as pz).

```python
bands = VASP_tool("path/to/band_run", function="Projected band", source="vasprun",
                  groups={"Frame": "1-60", "Pyridine": "61-70"})   # optional names for groups of atoms
bands.plot_projected_band(projections=["Frame:pz", "Pyridine"], ylim=(-3, 3))

dos = VASP_tool("path/to/dos_run", function="Projected DOS", source="vasprun")
dos.plot_projected_dos(projections=["C:pz", "N", "Cu:d"], show_total=True, ylim=(-3, 3))
```

`projections` is a list of selections, written as `atoms` or `atoms:orbitals`:

| Selection | Meaning |
|---|---|
| `"C"`, `"C,N"` | elements |
| `"5"`, `"1-12,15"` | atom indices, counted from 1 as in VASP, vaspkit and VESTA |
| `"Frame"` | a group named in `groups` |
| `"C:p"`, `"C:pz"`, `"1-12:px,py"` | orbitals of these atoms: s, p, d, f, or single ones |
| `"Cu:t2g"`, `"Cu:eg"` | dxy + dyz + dxz, or dz2 + dx2-y2 |
| `":pz"` | all atoms |
| `([1, 2, 3], "pz")` | a Python list of indices with orbitals |

Atoms and orbitals in one selection are added up. Use a dict to choose the labels: `projections={"Carbon pz": "C:pz"}`. Without `projections`, every group or element is plotted.

Options for both plots:
- `orbitals=True` splits every selection into s, p, d and f, and `orbitals=["s", "pz"]` into these orbitals.
- `spin="up"` or `spin="down"` plots one spin channel. A DOS also has `spin="total"`.
- `group_colors={"C_pz": "red"}` sets the colors.

For bands, `style="color"` draws lines instead of markers. With one selection, the color is its weight. With two, such as `projections=["C", "N"]`, it is the share of the first one.

`get_projection("C:pz")` returns the numbers behind the plots.

Options for reading `vasprun.xml`:
- `first_index=0` if your indices count from 0, as in ASE.
- `energy_range=(-10, 10)` limits the bands whose projections are kept, to save memory.
- `fermi_energy=...` replaces the Fermi energy in the file, for example with that of the self-consistent run.

The names of the high-symmetry points come from `KPOINTS`, `KPATH.in` or `KLABELS` in the same folder. For hybrid functionals, only the k-points with zero weight are used.

The projections of all atoms add up to less than the total, because VASP projects only inside spheres around the atoms.

#### From vaspkit files
If the folder has `PBAND` or `PDOS` files, these are used unless you set `source="vasprun"`. The atoms in a selection are then the groups that vaspkit was run for.
```python
tool = VASP_tool("path/to/PDOS", spin_polarization=True, function="Projected DOS",
                 groups=["Frame", "Pyridine"])    # PDOS_Frame_UP.dat, PDOS_Frame_DW.dat, ...
tool.plot_projected_dos(projections=["Frame:p", "Pyridine:pz"], xlim=(-30, 30), ylim=(-2, 2))

tool = VASP_tool("path/to/projected_band", spin_polarization=True, function="Projected band")
tool.plot_projected_band(ylim=(-3, 3))            # PBAND_SUM_UP_1.dat is group "1"
```

## Input Requirements
- For Band Structure:
Files with names containing KLABELS, KLINES, and REFORMATTED (without spin polarization) or UP and DW (with spin polarization).
- For DOS:
A file with a name containing TDOS. The integrated DOS (ITDOS.dat) is skipped.
- For Projected Bands:
vasprun.xml (or vasprun.xml.gz), or KLABELS, KLINES and PBAND files.
- For Projected DOS:
vasprun.xml (or vasprun.xml.gz), or PDOS files with the group name in the file name, and UP or DW for spin polarization. The integrated DOS (IPDOS) is skipped.

If several files match, the standard vaspkit name is used first. Figures and projected band files (PBAND) are skipped.
Ensure files are named appropriately and placed in the same directory specified by files_path.

## Dependencies
- Python 3.7+
- NumPy
- Matplotlib
- SciPy

## Tests
```bash
pip install pytest
python -m pytest tests
```

## Contributing
Contributions, suggestions, and bug reports are welcome. Please fork the repository and submit a pull request or open an issue.

## License
This project is licensed under the MIT License.
