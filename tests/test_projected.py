"""Tests of the projected bands and projected DOS.

They use a chain with two sites per cell, A (one s orbital) and B (one pz orbital), which has an exact solution.
With site energies +D and -D and hopping t(k), the bands are E = -/+ sqrt(D^2 + t^2) around their center, and
site A has the weight (1 + D / E) / 2 in each band.
"""
import os

import numpy as np
import pytest
import matplotlib.pyplot as plt

from test_vasp_tool import VASP_tool, close_figures, write_k_files  # noqa: F401

ORBITALS = ["s", "py", "pz", "px", "dxy", "dyz", "dz2", "dxz", "dx2"]
# The path is not symmetric, so a band that is read backwards does not look like itself
KPATH = np.linspace(0, 2, 41)
PHASE = np.pi * KPATH / 2


def chain(delta, center):
    """Returns the energies and the weights of A and B, with one column per band."""
    hopping = 0.2 + np.cos(PHASE / 2)
    energy = np.sqrt(delta ** 2 + hopping ** 2)
    energies = np.column_stack([-energy, energy])
    weight_a = (1 + delta / energies) / 2
    return energies + center, weight_a, 1 - weight_a


def two_chains(delta):
    """Four bands: the lower chain is occupied except for the gap at E = 0."""
    low, high = chain(delta, -3), chain(delta, 3)
    return [np.hstack(pair) for pair in zip(low, high)]


SPIN = {"UP": two_chains(0.5), "DW": two_chains(0.8)}


def write_pband(path, energies, weights, orbital, count_line=True, reverse_even=True):
    """Writes a PBAND file as vaspkit does: every second band runs from the end of the path to its start."""
    lines = ["#K-Path          Energy     " + "    ".join(ORBITALS) + "    tot"]
    if count_line:
        lines.append("# NKPTS & NBANDS:  %d  %d" % energies.shape)
    for band in range(energies.shape[1]):
        lines.append("# Band-Index:    %d" % (band + 1))
        rows = range(len(KPATH))
        for k in reversed(rows) if reverse_even and band % 2 else rows:
            values = [weights[k, band] if name == orbital else 0 for name in ORBITALS]
            lines.append("%10.5f %13.6f" % (KPATH[k], energies[k, band])
                         + "".join("%7.3f" % v for v in values + [sum(values)]))
        lines.append(" ")
    path.write_text("\n".join(lines) + "\n")


@pytest.fixture
def pband_dir(tmp_path):
    write_k_files(tmp_path)
    for spin, (energies, a, b) in SPIN.items():
        write_pband(tmp_path / f"PBAND_SUM_{spin}_1.dat", energies, a, "s")
        write_pband(tmp_path / f"PBAND_SUM_{spin}_2.dat", energies, b, "pz")
    return tmp_path


def load_pband(folder, spin=True, **kw):
    return VASP_tool(files_path=str(folder), spin_polarization=spin, function="Projected band", **kw)


# ---- projected bands ----

def test_weights_stay_with_band_k_point_and_spin(pband_dir):
    tool = load_pband(pband_dir)
    np.testing.assert_allclose(tool.kpath, KPATH, atol=1e-5)
    for spin, (energies, a, b) in SPIN.items():
        for group, weights in (("1", a), ("2", b)):
            np.testing.assert_allclose(tool.all_proj_bands[spin][group], energies, atol=1e-6)
            np.testing.assert_allclose(tool.all_proj_weights[spin][group], weights, atol=6e-4)
        total = tool.all_proj_weights[spin]["1"] + tool.all_proj_weights[spin]["2"]
        np.testing.assert_allclose(total, 1, atol=1.1e-3)


@pytest.mark.parametrize("options", [dict(count_line=False), dict(reverse_even=False)])
def test_other_layouts_of_the_file(tmp_path, options):
    write_k_files(tmp_path)
    energies, a, _ = SPIN["UP"]
    write_pband(tmp_path / "PBAND_SUM.dat", energies, a, "s", **options)
    tool = load_pband(tmp_path, spin=False)
    np.testing.assert_allclose(tool.all_proj_bands["TOTAL"]["SUM"], energies, atol=1e-6)
    np.testing.assert_allclose(tool.all_proj_weights["TOTAL"]["SUM"], a, atol=6e-4)


def test_markers_are_drawn_where_the_weight_is(pband_dir):
    _, ax = load_pband(pband_dir).plot_projected_band(projection_scale=50)
    energies, a, _ = SPIN["UP"]
    points = ax.collections[0]
    np.testing.assert_allclose(points.get_offsets()[:, 0], np.repeat(KPATH, 4), atol=1e-5)
    np.testing.assert_allclose(points.get_offsets()[:, 1], energies.ravel(), atol=1e-6)
    np.testing.assert_allclose(points.get_sizes(), 50 * a.ravel(), atol=0.03)


@pytest.mark.parametrize("level", ["VBM", "CBM"])
def test_projected_bands_use_the_band_edge(pband_dir, level):
    tool = load_pband(pband_dir, fermi_level=level)
    energies = np.hstack([SPIN["UP"][0], SPIN["DW"][0]])
    edge = energies[energies < 0].max() if level == "VBM" else energies[energies > 0].min()
    for spin in SPIN:
        np.testing.assert_allclose(tool.all_proj_bands[spin]["2"], SPIN[spin][0] - edge, atol=2e-6)
    _, ax = tool.plot_projected_band()
    assert level in ax.get_ylabel()


def test_group_ten_is_not_group_one(pband_dir):
    energies, a, _ = SPIN["UP"]
    for spin in SPIN:
        write_pband(pband_dir / f"PBAND_SUM_{spin}_10.dat", energies, a * 0, "s")
    tool = load_pband(pband_dir)
    assert list(tool.all_proj_bands["UP"]) == ["1", "2", "10"]
    assert tool.all_proj_bands["UP"]["1"].shape == energies.shape


def test_named_groups_and_many_groups(pband_dir):
    energies, a, _ = SPIN["UP"]
    for name in "Mo", "S", "Se", "W", "O":
        write_pband(pband_dir / f"PBAND_{name}.dat", energies, a, "s")
    tool = load_pband(pband_dir, spin=False, groups=["W", "S", "Mo", "Se", "O"])
    assert list(tool.all_proj_bands["TOTAL"]) == ["W", "S", "Mo", "Se", "O"]
    _, ax = tool.plot_projected_band(legend_labels=["a", "b", "c", "d", "e"])
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["a", "b", "c", "d", "e"]


def test_missing_projected_bands(tmp_path):
    write_k_files(tmp_path)
    with pytest.raises(FileNotFoundError, match="PBAND"):
        load_pband(tmp_path)


# ---- projected DOS ----

ENERGY = np.linspace(-6, 6, 601)


def chain_dos(spin):
    """DOS of A and B on the energy grid, as a sum of Gaussians over all k-points and bands."""
    energies, a, b = SPIN[spin]
    width = 0.05
    shape = np.exp(-(ENERGY[:, None, None] - energies) ** 2 / (2 * width ** 2)) / (width * np.sqrt(2 * np.pi))
    return (shape * a).sum(axis=(1, 2)) / len(KPATH), (shape * b).sum(axis=(1, 2)) / len(KPATH)


def write_pdos(path, columns):
    """columns maps orbital names to values. The other orbitals are zero."""
    values = [columns.get(name, np.zeros_like(ENERGY)) for name in ORBITALS]
    np.savetxt(path, np.column_stack([ENERGY] + values + [sum(values)]), fmt="%12.5f", comments="     ",
               header="#Energy " + " ".join(ORBITALS) + " tot  ")


@pytest.fixture
def pdos_dir(tmp_path):
    for spin, sign in (("UP", 1), ("DW", -1)):
        a, b = chain_dos(spin)
        # The frame has an s and a d part, and pyridine is split over the three p orbitals
        frame = {"s": 0.7 * a, "dxy": 0.2 * a, "dx2": 0.1 * a}
        pyridine = {"py": 0.5 * b, "pz": 0.3 * b, "px": 0.2 * b}
        for name, columns in (("Frame", frame), ("Pyridine", pyridine)):
            columns = {k: sign * v for k, v in columns.items()}
            write_pdos(tmp_path / f"PDOS_{name}_{spin}.dat", columns)
            write_pdos(tmp_path / f"IPDOS_{name}_{spin}.dat", {k: v.cumsum() for k, v in columns.items()})
    return tmp_path


def load_pdos(folder, groups=("Frame", "Pyridine"), spin=True, **kw):
    return VASP_tool(files_path=str(folder), groups=list(groups), function="Projected DOS",
                     spin_polarization=spin, **kw)


def lines(ax, axis="x"):
    return {line.get_label(): getattr(line, f"get_{axis}data")() for line in ax.get_lines()}


def test_projected_dos_values(pdos_dir):
    tool = load_pdos(pdos_dir)
    np.testing.assert_allclose(tool.Frame_up_dos, chain_dos("UP")[0], atol=2e-5)
    np.testing.assert_allclose(tool.Pyridine_dw_dos, -chain_dos("DW")[1], atol=2e-5)
    # Each spin channel has four bands, shared by the two groups
    for spin, sign in (("UP", 1), ("DW", -1)):
        states = sum(np.trapezoid(tool.proj_dos[g][spin], ENERGY) if hasattr(np, "trapezoid")
                     else np.trapz(tool.proj_dos[g][spin], ENERGY) for g in ("Frame", "Pyridine"))
        assert states == pytest.approx(sign * 4, abs=1e-3)


@pytest.mark.parametrize("orientation, axis", [("vertical", "x"), ("horizontal", "y")])
def test_groups_and_spins_are_drawn_on_their_side(pdos_dir, orientation, axis):
    _, ax = load_pdos(pdos_dir).plot_projected_dos(orientation=orientation, smoothing_method=None)
    drawn = lines(ax, axis)
    np.testing.assert_allclose(drawn["Frame_up"], chain_dos("UP")[0], atol=2e-5)
    np.testing.assert_allclose(drawn["Pyridine_dw"], -chain_dos("DW")[1], atol=2e-5)
    energy_label = ax.get_ylabel() if axis == "x" else ax.get_xlabel()
    assert energy_label == r"E-E$_{F}$ (eV)"


def test_orbitals_add_up(pdos_dir):
    tool = load_pdos(pdos_dir)
    for group, expected in (("Frame", {"s": 1, "p": 0, "d": 0}), ("Pyridine", {"s": 0, "p": 1, "d": 0})):
        for spin in ("UP", "DW"):
            parts = tool.proj_orbitals[group][spin]
            assert list(parts) == ["s", "p", "d"]
            np.testing.assert_allclose(sum(parts.values()), tool.proj_dos[group][spin], atol=6e-5)
    np.testing.assert_allclose(tool.proj_orbitals["Frame"]["UP"]["d"], 0.3 * chain_dos("UP")[0], atol=2e-5)
    np.testing.assert_allclose(tool.proj_orbitals["Pyridine"]["DW"]["p"], -chain_dos("DW")[1], atol=4e-5)


def test_orbitals_match_the_sums_in_the_notebook(pdos_dir):
    """unitcell_number_change.ipynb sums the columns of a PDOS file by hand."""
    b = np.loadtxt(pdos_dir / "PDOS_Frame_DW.dat", skiprows=1)[:, 1:]
    b = np.hstack((b[:, 0:1], b[:, 1:4].sum(axis=1, keepdims=True), b[:, 4:9].sum(axis=1, keepdims=True), b[:, 9::]))
    tool = load_pdos(pdos_dir)
    parts = tool.proj_orbitals["Frame"]["DW"]
    np.testing.assert_allclose(np.column_stack([parts["s"], parts["p"], parts["d"], tool.Frame_dw_dos]), b)


def test_plot_by_orbital(pdos_dir):
    tool = load_pdos(pdos_dir)
    _, ax = tool.plot_projected_dos(orbitals=True, smoothing_method=None)
    drawn = lines(ax)
    np.testing.assert_allclose(drawn["Pyridine_p_up"], chain_dos("UP")[1], atol=4e-5)
    styles = [(line.get_color(), line.get_linestyle()) for line in ax.get_lines()[:12]]
    assert len(set(styles)) == 12
    _, ax = tool.plot_projected_dos(orbitals=["p"], groups=["Pyridine"], group_colors={"Pyridine_p": "teal"})
    assert ax.get_lines()[0].get_color() == "teal"
    with pytest.raises(ValueError, match="no f columns"):
        tool.plot_projected_dos(orbitals=["f"])


def test_f_orbitals_and_lorbit_10(tmp_path):
    """The columns are found by name, so files with f orbitals or with s, p, d only also work."""
    dos = np.exp(-ENERGY ** 2)
    np.savetxt(tmp_path / "PDOS_Ce.dat", np.column_stack([ENERGY, dos, 2 * dos, 3 * dos, 4 * dos, 10 * dos]),
               header="Energy s p d f tot", fmt="%12.5f")
    tool = load_pdos(tmp_path, ["Ce"], spin=False)
    np.testing.assert_allclose(tool.proj_orbitals["Ce"]["TOTAL"]["f"], 4 * dos, atol=1e-5)
    np.testing.assert_allclose(tool.Ce_tot_dos, 10 * dos, atol=1e-5)


def test_wrong_total_warns(tmp_path):
    dos = np.exp(-ENERGY ** 2)
    np.savetxt(tmp_path / "PDOS_C.dat", np.column_stack([ENERGY, dos, dos, 3 * dos]), header="Energy s p tot")
    with pytest.warns(UserWarning, match="add up"):
        load_pdos(tmp_path, ["C"], spin=False)


def test_element_names_are_not_mixed_up(tmp_path):
    for name, height in (("C", 1), ("Cu", 2), ("Co", 3), ("CO", 4)):
        write_pdos(tmp_path / f"PDOS_{name}.dat", {"s": height + 0 * ENERGY})
    write_pdos(tmp_path / "IPDOS_C.dat", {"s": 9 + 0 * ENERGY})
    tool = load_pdos(tmp_path, ["C", "Cu", "Co", "CO"], spin=False)
    assert [tool.proj_dos[g]["TOTAL"][0] for g in ("C", "Cu", "Co", "CO")] == [1, 2, 3, 4]
    (tmp_path / "PDOS_C.dat").unlink()
    with pytest.raises(FileNotFoundError, match="missing: C$"):
        load_pdos(tmp_path, ["C"], spin=False)


def test_missing_spin_channel_and_group(pdos_dir):
    (pdos_dir / "PDOS_Frame_DW.dat").unlink()
    with pytest.raises(FileNotFoundError, match="Frame_DW"):
        load_pdos(pdos_dir)
    with pytest.raises(ValueError, match="COF"):
        load_pdos(pdos_dir, ["Pyridine"]).plot_projected_dos(groups=["COF"])


def test_other_group_names_have_their_own_colors(tmp_path):
    names = ["COF", "graphene", "linker"]
    for name in names:
        write_pdos(tmp_path / f"PDOS_{name}.dat", {"s": 1 + 0 * ENERGY})
    tool = load_pdos(tmp_path, names, spin=False)
    _, ax = tool.plot_projected_dos()
    assert len({line.get_color() for line in ax.get_lines()[:3]}) == 3
    assert ax.get_xlim()[0] == 0
    _, ax = tool.plot_projected_dos(group_colors=["k", "g", "b"], groups=["graphene", "cof", "linker"])
    assert [line.get_color() for line in ax.get_lines()[:3]] == ["k", "g", "b"]


# ---- the calls in Shuangjie's notebook, Untitled2.ipynb ----

def test_notebook_projected_dos(pdos_dir):
    tool = VASP_tool(files_path=str(pdos_dir) + "/", groups=['Frame', 'Pyridine'], function="Projected DOS",
                     spin_polarization=True)
    fig, ax = tool.plot_projected_dos(
        save_path=str(pdos_dir / "PDOS_1.png"), orientation='vertical', ylim=(-2, 2), window_length=11, polyorder=4,
        broadening_method='gaussian', broadening_sigma=0.01, xlim=(-30, 30), xtick=10, ytick=1, ytick_fontsize=29,
        xtick_fontsize=29, title=None, figsize=(5, 8), label_fontsize=26, legend_size=24)
    assert (pdos_dir / "PDOS_1.png").exists()
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["Frame_up", "Frame_dw", "Pyridine_up", "Pyridine_dw"]
    assert [line.get_color() for line in ax.get_lines()[:4]] == ["green", "green", "blue", "blue"]
    assert ax.get_xlim() == (-30, 30) and ax.get_ylim() == (-2, 2)
    assert list(ax.get_yticks()) == [-2, -1, 0, 1, 2]
    assert [t.get_text() for t in ax.get_xticklabels()] == ["30", "20", "10", "0", "10", "20", "30"]
    load_pdos(pdos_dir)  # The saved figure in the folder is not read as data


def test_notebook_projected_band(pband_dir):
    data_path = str(pband_dir) + "/"
    vasp_tool = VASP_tool(files_path=data_path, spin_polarization=True, function="Projected band", fermi_level=0)
    vasp_tool._read_and_process_data_projectedband(files_path=data_path, spin_polarization=True, fermi_level=0)
    fig, ax = vasp_tool.plot_projected_band(
        color_scales=['viridis', 'plasma'], projection_scale=100, alpha=0.6, figsize=(4, 6), sym_point_color='black',
        sym_point_linestyle='--', fermi_color='red', kline_linewidth=1.2, ylim=(-3, 3), yticks=1, xtick_fontsize=14,
        ytick_fontsize=14, label_fontsize=16)
    legend_labels = [f'{spin} {group}' for spin in ['UP', 'DW'] for group in vasp_tool.all_proj_bands[spin].keys()]
    assert legend_labels == ["UP 1", "UP 2", "DW 1", "DW 2"]
    assert [scatter.get_label() for scatter in ax.collections] == legend_labels
    for i, scatter in enumerate(ax.collections):
        scatter.set_label(legend_labels[i])
    ax.legend(fontsize=14, loc='upper right')
    plt.tight_layout()


def test_notebook_regular_band(tmp_path):
    from test_vasp_tool import INSULATOR, write_band
    write_k_files(tmp_path)
    write_band(tmp_path, "REFORMATTED_BAND_UP.dat", INSULATOR)
    write_band(tmp_path, "REFORMATTED_BAND_DW.dat", INSULATOR)
    tool = VASP_tool(str(tmp_path) + "/", function="regular band", spin_polarization=True, fermi_level=0)
    tool.plot_regular_band(save_path=str(tmp_path / "band_1.png"), figsize=(5.2, 6), band_color=['r', 'k'],
                           ylim=(-2.1, 2.1), yticks=1, ytick_fontsize=20, xtick_fontsize=18, label_fontsize=14,
                           x_label_size=16, y_label_size=18, legend_size=20)
    ax = plt.gca()
    sizes = ax.xaxis.label.get_size(), ax.yaxis.label.get_size(), ax.get_legend().get_texts()[0].get_size()
    assert sizes == (16, 18, 20)
    assert os.path.exists(tmp_path / "band_1.png")
