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

### Projected Bands
Marker area shows the weight of each group of atoms (vaspkit `PBAND` files).
```python
tool = VASP_tool(
    files_path="path/to/projected_band", 
    spin_polarization=True, 
    function="Projected band", 
    fermi_level="VBM"
)
fig, ax = tool.plot_projected_band(projection_scale=100, ylim=(-3, 3))
```
Files such as `PBAND_SUM_UP_1.dat` and `PBAND_SUM_DW_1.dat` are read as group `1`. For other names, list the groups, for example `groups=["Mo", "S"]` for `PBAND_Mo.dat` and `PBAND_S.dat`.

### Projected DOS
```python
tool = VASP_tool(
    files_path="path/to/PDOS", 
    spin_polarization=True, 
    function="Projected DOS", 
    groups=["Frame", "Pyridine"]    # PDOS_Frame_UP.dat, PDOS_Frame_DW.dat, ...
)
fig, ax = tool.plot_projected_dos(xlim=(-30, 30), ylim=(-2, 2), group_colors={"Frame": "green"})
```
A group can also be an element (`groups=["C", "H"]` for `PDOS_C_UP.dat` and so on). To split the groups into s, p, d and f, use `plot_projected_dos(orbitals=True)`, or `orbitals=["s", "p"]` for some of them. The values are in `tool.proj_orbitals["C"]["UP"]["p"]`.

The projected DOS of all atoms does not add up to the total DOS exactly, because VASP projects only inside spheres around the atoms.

## Input Requirements
- For Band Structure:
Files with names containing KLABELS, KLINES, and REFORMATTED (without spin polarization) or UP and DW (with spin polarization).
- For DOS:
A file with a name containing TDOS. The integrated DOS (ITDOS.dat) is skipped.
- For Projected Bands:
KLABELS, KLINES and PBAND files.
- For Projected DOS:
PDOS files with the group name in the file name, and UP or DW for spin polarization. The integrated DOS (IPDOS) is skipped.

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
