"""Tests on small made-up files written in the vaspkit format.

Run from the repository root with: python -m pytest tests
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import VASP_tool as module
from VASP_tool import VASP_tool

KPATH = np.linspace(0, 2, 41)
WAVE = np.cos(np.pi * KPATH)


def bands(centers, width=0.5):
    """Cosine bands. A band at center c spans c - width to c + width."""
    return np.column_stack([c + width * WAVE for c in centers])


# E_F = 0. VBM = -0.7 + 0.5 = -0.2 eV, CBM = 1.9 - 0.5 = 1.4 eV.
INSULATOR = bands([-4.0, -2.0, -0.7, 1.9, 3.5, 6.0])


def write_band(folder, name, energies):
    np.savetxt(folder / name, np.column_stack([KPATH, energies]), fmt="%12.6f",
               header="K-Path    Energy-Level")


def write_k_files(folder):
    (folder / "KLABELS").write_text(
        "K-Label    K-Coordinate in band-structure plots \n"
        "GAMMA              0.000\nM                  1.000\nGAMMA              2.000\n\n"
        "* Give the label for each high symmetry point in KPOINTS (KPATH.in) file.\n")
    np.savetxt(folder / "KLINES.dat", np.array([[0, -30], [2, -30], [2, 30]]), fmt="%12.6f",
               header="K-Path Energy(eV)")


ENERGY = np.linspace(-10, 10, 401)


def peak(center, height, sigma=0.08):
    return height * np.exp(-(ENERGY - center) ** 2 / (2 * sigma ** 2))


UP = peak(-3, 40) + peak(2, 25)
DOWN = peak(-2, 30) + peak(4, 20)


def write_dos(folder, name="TDOS.dat", columns=(UP, -DOWN)):
    np.savetxt(folder / name, np.column_stack([ENERGY, *columns]), fmt="%14.5f", header="Energy TDOS")


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture
def scandir_order(monkeypatch):
    """Make os.scandir return the files in a chosen order, as different disks do."""
    real = os.scandir

    def use(reverse):
        def ordered(path):
            return iter(sorted(real(path), key=lambda e: e.name, reverse=reverse))
        monkeypatch.setattr(module.os, "scandir", ordered)
    return use


@pytest.fixture
def band_dir(tmp_path):
    write_k_files(tmp_path)
    write_band(tmp_path, "BAND_REFORMATTED.dat", INSULATOR)
    return tmp_path


@pytest.fixture
def spin_dir(tmp_path):
    write_k_files(tmp_path)
    write_band(tmp_path, "REFORMATTED_BAND_UP.dat", INSULATOR)
    # Down channel: VBM -0.4 eV, CBM 0.9 eV, so the CBM of the system is in this channel.
    write_band(tmp_path, "REFORMATTED_BAND_DW.dat", bands([-4.0, -2.0, -0.9, 1.4, 3.5, 6.0]))
    return tmp_path


def load_band(folder, spin=False, level=0):
    return VASP_tool(str(folder), spin_polarization=spin, function="regular band", fermi_level=level)


def load_dos(folder, spin=True, **kw):
    return VASP_tool(str(folder), spin_polarization=spin, function="regular DOS", **kw)


# ---- band edges ----

@pytest.mark.parametrize("level, edge", [(0, 0), ("VBM", -0.2), ("CBM", 1.4)])
def test_zero_of_energy(band_dir, level, edge):
    np.testing.assert_allclose(load_band(band_dir, level=level).totband, INSULATOR - edge, atol=2e-6)


@pytest.mark.parametrize("level, edge", [(0, 0), ("VBM", -0.2), ("CBM", 0.9)])
def test_zero_of_energy_spin(spin_dir, level, edge):
    tool = load_band(spin_dir, spin=True, level=level)
    np.testing.assert_allclose(tool.up, INSULATOR - edge, atol=2e-6)
    np.testing.assert_allclose(tool.totband[0], tool.up)
    np.testing.assert_allclose(tool.totband[1], tool.dw)


@pytest.mark.parametrize("offset", [0.0, 0.001, -0.001])
def test_vbm_when_fermi_level_sits_on_it(band_dir, offset):
    """VASP can put E_F on the VBM, so rounding decides the sign of the highest valence energy."""
    energies = INSULATOR + 0.2 + offset
    write_band(band_dir, "BAND_REFORMATTED.dat", energies)
    assert load_band(band_dir, level="VBM").totband[:, 2].max() == pytest.approx(0, abs=1e-5)
    assert load_band(band_dir, level="CBM").totband[:, 3].min() == pytest.approx(0, abs=1e-5)


def test_metal_warns(band_dir):
    write_band(band_dir, "BAND_REFORMATTED.dat", bands([-3, 0.1, 3]))
    with pytest.warns(UserWarning, match="cross"):
        tool = load_band(band_dir, level="VBM")
    assert tool.totband[:, 0].max() == pytest.approx(0, abs=1e-5)


def test_unknown_level_is_an_error(band_dir):
    with pytest.raises(ValueError, match="fermi_level"):
        load_band(band_dir, level="valence")


def test_number_as_level_warns(band_dir):
    with pytest.warns(UserWarning, match="ignored"):
        tool = load_band(band_dir, level=-3.2)
    np.testing.assert_allclose(tool.totband, INSULATOR, atol=2e-6)


@pytest.mark.parametrize("level, text", [(0, "F"), ("VBM", "VBM"), ("CBM", "CBM")])
def test_energy_label_names_the_zero(band_dir, level, text):
    load_band(band_dir, level=level).plot_regular_band(ylim=(-3, 3))
    assert plt.gca().get_ylabel() == r"E-E$_{%s}$ (eV)" % text


# ---- choice of files ----

@pytest.mark.parametrize("reverse", [False, True])
def test_integrated_dos_is_not_read(tmp_path, scandir_order, reverse):
    scandir_order(reverse)
    write_dos(tmp_path)
    write_dos(tmp_path, "ITDOS.dat", (np.cumsum(UP), -np.cumsum(DOWN)))
    np.testing.assert_allclose(load_dos(tmp_path).up_dos, UP, atol=1e-5)


@pytest.mark.parametrize("reverse", [False, True])
def test_saved_figure_is_not_read(tmp_path, scandir_order, reverse):
    scandir_order(reverse)
    write_dos(tmp_path)
    (tmp_path / "Fe_TDOS.png").write_bytes(b"\x89PNG not a table")
    (tmp_path / "tdos.png").write_bytes(b"\x89PNG not a table")
    np.testing.assert_allclose(load_dos(tmp_path).up_dos, UP, atol=1e-5)


@pytest.mark.parametrize("reverse", [False, True])
def test_projected_bands_are_not_read(spin_dir, scandir_order, reverse):
    scandir_order(reverse)
    for name in ("PBAND_SUM_UP.dat", "PBAND_SUM_DW.dat", "SUPERCELL.dat"):
        write_band(spin_dir, name, INSULATOR[:, :3] * 0)
    np.testing.assert_allclose(load_band(spin_dir, spin=True).up, INSULATOR, atol=2e-6)


@pytest.mark.parametrize("reverse", [False, True])
def test_spin_files_need_spin_polarization(spin_dir, scandir_order, reverse):
    """One spin channel must not be plotted as the whole band structure."""
    scandir_order(reverse)
    with pytest.raises(ValueError, match="spin_polarization=True"):
        load_band(spin_dir)
    write_band(spin_dir, "BAND_REFORMATTED.dat", INSULATOR + 1)
    np.testing.assert_allclose(load_band(spin_dir).totband, INSULATOR + 1, atol=2e-6)


def test_other_file_names_still_work(tmp_path):
    write_k_files(tmp_path)
    (tmp_path / "KLABELS").rename(tmp_path / "graphene_klabels.txt")
    write_band(tmp_path, "graphene_reformatted.txt", INSULATOR)
    write_dos(tmp_path, "graphene_tdos.txt")
    np.testing.assert_allclose(load_band(tmp_path).totband, INSULATOR, atol=2e-6)
    np.testing.assert_allclose(load_dos(tmp_path).up_dos, UP, atol=1e-5)


def test_missing_file(tmp_path):
    write_k_files(tmp_path)
    with pytest.raises(FileNotFoundError, match="REFORMATTED"):
        load_band(tmp_path)


# ---- DOS ----

def test_total_dos_of_spin_polarized_file(tmp_path):
    write_dos(tmp_path)
    np.testing.assert_allclose(load_dos(tmp_path, spin=False).totdos, UP + DOWN, atol=2e-5)


def test_spin_dos_from_unpolarized_file(tmp_path):
    write_dos(tmp_path, columns=(UP,))
    with pytest.raises(ValueError, match="spin_polarization=False"):
        load_dos(tmp_path)


def test_dos_ignoring_vbm_warns(tmp_path):
    write_dos(tmp_path)
    with pytest.warns(UserWarning, match="Fermi level"):
        load_dos(tmp_path, fermi_level="VBM")


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("orientation", ["vertical", "horizontal"])
def test_smoothing_makes_no_extra_peaks(tmp_path, orientation, sign):
    """Smoothing dips below zero beside a sharp peak. The dip must not be drawn as a peak of either spin."""
    write_dos(tmp_path, columns=(UP, sign * DOWN))
    load_dos(tmp_path).plot_regular_dos(orientation=orientation, xlim=(-40, 40), ylim=(-40, 40))
    get = "get_xdata" if orientation == "vertical" else "get_ydata"
    up, down = [getattr(line, get)() for line in plt.gca().get_lines()[:2]]
    from scipy.signal import savgol_filter
    np.testing.assert_allclose(up, savgol_filter(UP, 11, 2).clip(min=0), atol=1e-4)
    np.testing.assert_allclose(down, -savgol_filter(DOWN, 11, 2).clip(min=0), atol=1e-4)


def test_negative_dos_in_the_file_is_kept(tmp_path):
    """Methfessel-Paxton smearing gives small negative values, which are data and not a smoothing dip."""
    dos = UP - peak(-6, 2, sigma=0.5)
    write_dos(tmp_path, columns=(dos, -DOWN))
    load_dos(tmp_path).plot_regular_dos(ylim=(-8, 5))
    assert plt.gca().get_lines()[0].get_xdata().min() == pytest.approx(-2, abs=0.05)


@pytest.mark.parametrize("spin", [True, False])
@pytest.mark.parametrize("orientation", ["vertical", "horizontal"])
@pytest.mark.parametrize("method", ["savgol", "convolution", None])
def test_dos_plots_with_defaults(tmp_path, spin, orientation, method):
    write_dos(tmp_path, columns=(UP, -DOWN) if spin else (UP,))
    load_dos(tmp_path, spin=spin).plot_regular_dos(orientation=orientation, smoothing_method=method)


@pytest.mark.parametrize("orientation", ["vertical", "horizontal"])
def test_dos_axes(tmp_path, orientation):
    write_dos(tmp_path)
    dos, energy = (-50, 50), (-5, 4)
    vertical = orientation == "vertical"
    xlim, ylim = (dos, energy) if vertical else (energy, dos)
    load_dos(tmp_path).plot_regular_dos(orientation=orientation, xlim=xlim, ylim=ylim)
    ax = plt.gca()
    assert ax.get_xlim() == xlim and ax.get_ylim() == ylim
    labels = (ax.get_xlabel(), ax.get_ylabel())
    assert labels[::1 if vertical else -1] == ("number of states", r"E-E$_{F}$ (eV)")


def test_fractional_ticks(tmp_path):
    write_dos(tmp_path, columns=(UP / 40, -DOWN / 40))
    load_dos(tmp_path).plot_regular_dos(xlim=(-1, 1), ylim=(-5, 5), xtick=0.5)
    ax = plt.gca()
    np.testing.assert_allclose(ax.get_xticks(), [-1, -0.5, 0, 0.5, 1])
    assert [t.get_text() for t in ax.get_xticklabels()] == ["1", "0.5", "0", "0.5", "1"]


# ---- plotting ----

@pytest.mark.parametrize("color, expected", [
    ("rb", ["r", "b"]), (["green", "orange"], ["green", "orange"]),
    ("k", ["k", "r"]), ("blue", ["blue", "r"]), ("red", ["red", "b"])])
def test_spin_colors(spin_dir, color, expected):
    from matplotlib.colors import same_color
    load_band(spin_dir, spin=True).plot_regular_band(band_color=color, ylim=(-5, 5))
    handles = plt.gca().get_legend().get_lines()
    assert [same_color(h.get_color(), e) for h, e in zip(handles, expected)] == [True, True]


@pytest.mark.parametrize("kind", ["band", "dos"])
def test_frame_width_is_in_the_saved_file(band_dir, monkeypatch, kind):
    write_dos(band_dir)
    widths = []
    monkeypatch.setattr(plt, "savefig", lambda *a, **k: widths.extend(
        s.get_linewidth() for s in plt.gca().spines.values()))
    if kind == "band":
        load_band(band_dir).plot_regular_band(save_path="x.png", frame_linewidth=3)
    else:
        load_dos(band_dir).plot_regular_dos(save_path="x.png", frame_linewidth=3, ylim=(-5, 5))
    assert widths == [3] * 4


def test_function_name(band_dir):
    with pytest.raises(ValueError, match="regular band"):
        VASP_tool(str(band_dir), function="band")
    assert VASP_tool(str(band_dir), function="Regular Band").totband is not None
    with pytest.raises(ValueError, match="regular DOS"):
        load_band(band_dir).plot_regular_dos()
