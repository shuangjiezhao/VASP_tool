"""Tests of projections read from vasprun.xml.

The files are written in VASP's format with random weights, so every selection of atoms, orbitals and spins has its
own value and can be compared with a sum over the same random numbers.
"""
import gzip

import numpy as np
import pytest
import matplotlib.pyplot as plt

from test_vasp_tool import VASP_tool, close_figures  # noqa: F401
import test_projected as chain

ELEMENTS = ["C", "C", "N", "H", "Cu", "C"]
FIELDS = ["s", "py", "pz", "px", "dxy", "dyz", "dz2", "dxz", "x2-y2"]
PZ, P, D = [2], [1, 2, 3], [4, 5, 6, 7, 8]
EFERMI = 1.5
A = 2.46
LATTICE = np.array([[A, 0, 0], [-A / 2, A * np.sqrt(3) / 2, 0], [0, 0, 20.0]])
GAMMA, M, K = np.array([0, 0, 0]), np.array([0.5, 0, 0]), np.array([1 / 3, 1 / 3, 0])
G_M, M_K, K_G = 2 * np.pi / (np.sqrt(3) * A), 2 * np.pi / (3 * A), 4 * np.pi / (3 * A)
POINTS = 11
RNG = np.random.default_rng(0)


def path(*segments, points=POINTS):
    return np.concatenate([np.linspace(a, b, points) for a, b in segments])


def rows(values, digits=4):
    return [" <r> " + " ".join(f"{v:.{digits}f}" for v in row) + " </r>" for row in np.atleast_2d(values)]


def varray(name, values):
    return [f' <varray name="{name}" >'] + ["  <v> " + " ".join(f"{v:.8f}" for v in row) + " </v>" for row in values] \
        + [" </varray>"]


def nested(comment, blocks):
    lines = []
    for i, block in enumerate(blocks, start=1):
        lines += [f'<set comment="{comment} {i}">'] + block + ["</set>"]
    return lines


def write_vasprun(target, kpoints=None, eigenvalues=None, weights=None, divisions=POINTS, k_weights=None,
                  dos=None, extra=(), fields=FIELDS, elements=ELEMENTS):
    """eigenvalues: spin, k, band. weights: spin, k, band, atom, orbital. dos: energies, total, partial.

    total: spin, energy. partial: atom, spin, energy, orbital.
    """
    lines = ['<?xml version="1.0" encoding="ISO-8859-1"?>', "<modeling>"]
    if kpoints is not None:
        k_weights = np.full(len(kpoints), 1 / len(kpoints)) if k_weights is None else k_weights
        lines += [" <kpoints>"]
        if divisions:
            lines += ['  <generation param="listgenerated">', f'   <i type="int" name="divisions"> {divisions} </i>',
                      "  </generation>"]
        lines += varray("kpointlist", kpoints) + varray("weights", k_weights[:, None]) + [" </kpoints>"]
    lines += [" <atominfo>", f"  <atoms> {len(elements)} </atoms>", '  <array name="atoms" >', "   <set>"]
    lines += [f"    <rc><c>{e:<2}</c><c>   1</c></rc>" for e in elements]
    lines += ["   </set>", "  </array>", " </atominfo>"]
    rec = np.linalg.inv(LATTICE).T
    structure = [" <structure>", "  <crystal>"] + varray("basis", LATTICE) + varray("rec_basis", rec) \
        + ["  </crystal>", " </structure>"]
    lines += [" <calculation>"] + structure
    if eigenvalues is not None:
        eigen = ["  <eigenvalues>", "   <array>", "    <field>eigene</field>", "    <field>occ</field>", "    <set>"]
        eigen += nested("spin", [nested("kpoint", [rows(np.column_stack([k, k < EFERMI])) for k in spin])
                                 for spin in eigenvalues])
        eigen += ["    </set>", "   </array>", "  </eigenvalues>"]
        lines += eigen
    lines += ["  <dos>", f'   <i name="efermi"> {EFERMI:.8f} </i>']
    if dos is not None:
        energies, total, partial = dos
        lines += ["   <total>", "    <array>", "     <field>energy</field>", "     <set>"]
        lines += nested("spin", [rows(np.column_stack([energies, t, t.cumsum()])) for t in total])
        lines += ["     </set>", "    </array>", "   </total>", "   <partial>", "    <array>",
                  "     <field>energy</field>"] + [f"     <field>{f:>3}</field>" for f in fields] + ["     <set>"]
        lines += nested("ion", [nested("spin", [rows(np.column_stack([energies, s])) for s in atom])
                                for atom in partial])
        lines += ["     </set>", "    </array>", "   </partial>"]
    lines += ["  </dos>"]
    if weights is not None:
        lines += ["  <projected>"] + eigen + ["   <array>"] + [f"    <field>{f:>3}</field>" for f in fields]
        lines += ["    <set>"]
        for s, spin in enumerate(weights, start=1):
            lines += [f'<set comment="spin{s}">']
            lines += nested("kpoint", [nested("band", [rows(band) for band in k]) for k in spin]) + ["</set>"]
        lines += ["    </set>", "   </array>", "  </projected>"]
    lines += list(extra) + [" </calculation>"] + structure + ["</modeling>"]
    text = "\n".join(lines) + "\n"
    if str(target).endswith(".gz"):
        with gzip.open(target, "wt") as f:
            f.write(text)
    else:
        target.write_text(text)


KPOINTS = path((GAMMA, M), (M, K), (K, GAMMA))
CENTERS = np.array([-30, -3, -1, 4, 9])  # relative to E_F


def make_bands(spins=2, count=len(KPOINTS)):
    wave = 0.5 * np.cos(np.linspace(0, 5, count))
    energies = np.stack([EFERMI + CENTERS + (wave + 0.1 * s)[:, None] for s in range(spins)])
    return energies.round(4), RNG.random((spins, count, len(CENTERS), len(ELEMENTS), len(FIELDS))).round(4)


KPOINTS_FILE = """k-path
11
Line-mode
Reciprocal
  0.0 0.0 0.0  GAMMA
  0.5 0.0 0.0  M

  0.5 0.0 0.0  M
  0.333333 0.333333 0.0  ! K

  0.333333 0.333333 0.0  K
  0.0 0.0 0.0  \\Gamma
"""


@pytest.fixture
def bands(tmp_path):
    energies, weights = make_bands()
    write_vasprun(tmp_path / "vasprun.xml", KPOINTS, energies, weights)
    (tmp_path / "KPOINTS").write_text(KPOINTS_FILE)
    return tmp_path, energies - EFERMI, weights


def load(folder, function="Projected band", **kw):
    return VASP_tool(str(folder), function=function, **kw)


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-5)


# ---- the k-path ----

def test_k_path_of_graphene(bands):
    tool = load(bands[0])
    close(tool.KLABELS, np.cumsum([0, G_M, M_K, K_G]))
    assert list(tool.high_symmetry[:, 0]) == ["Γ", "M", "K", "Γ"]
    close(tool.kpath[POINTS:2 * POINTS], G_M + np.linspace(0, M_K, POINTS))


@pytest.mark.parametrize("line_mode", [True, False])
def test_jump_in_the_path(tmp_path, line_mode):
    """Gamma-M|K-Gamma: the jump from M to K has no width, also in a plain list of k-points."""
    kpoints = path((GAMMA, M), (K, GAMMA))
    write_vasprun(tmp_path / "vasprun.xml", kpoints, *make_bands(1, len(kpoints)), divisions=POINTS if line_mode else None)
    (tmp_path / "KPOINTS").write_text(KPOINTS_FILE)
    tool = load(tmp_path)
    close(tool.KLABELS, [0, G_M, G_M + K_G])
    assert list(tool.high_symmetry[:, 0]) == ["Γ", "M|K", "Γ"]
    _, ax = tool.plot_projected_band(projections=["C"], style="color", ylim=(-5, 5))
    widths = np.ptp([s[:, 0] for s in ax.collections[0].get_segments()], axis=1)
    assert (widths > 0).all()


def test_list_without_repeated_points(tmp_path):
    keep = np.r_[0:POINTS, POINTS + 1:2 * POINTS, 2 * POINTS + 1:3 * POINTS]
    write_vasprun(tmp_path / "vasprun.xml", KPOINTS[keep], *make_bands(1, len(keep)), divisions=None)
    close(load(tmp_path).KLABELS, np.cumsum([0, G_M, M_K, K_G]))


def test_hybrid_functional(tmp_path):
    """The k-points of the mesh have a weight, and those of the path have none."""
    mesh = RNG.random((7, 3))
    energies, weights = make_bands(2, 7 + len(KPOINTS))
    write_vasprun(tmp_path / "vasprun.xml", np.vstack([mesh, KPOINTS]), energies, weights, divisions=None,
                  k_weights=np.r_[np.full(7, 1 / 7), np.zeros(len(KPOINTS))])
    tool = load(tmp_path, energy_range=None)
    close(tool.KLABELS, np.cumsum([0, G_M, M_K, K_G]))
    e, w = tool.get_projection("N", spin="down")["DW"]
    close(e, energies[1, 7:] - EFERMI)
    close(w, weights[1, 7:, :, 2].sum(-1))


def test_names_from_klabels(bands):
    folder = bands[0]
    (folder / "KPOINTS").unlink()
    assert list(load(folder).high_symmetry[:, 0]) == ["Γ", "", "", "Γ"]
    (folder / "KLABELS").write_text("K-Label    K-Coordinate in band-structure plots \n" + "".join(
        f"{n:<12}{x:.3f}\n" for n, x in zip(["GAMMA", "M", "K", "GAMMA"], np.cumsum([0, G_M, M_K, K_G]))) + "\n* note\n")
    assert list(load(folder).high_symmetry[:, 0]) == ["Γ", "M", "K", "Γ"]


# ---- selections ----

ALL = list(range(6))
SELECTIONS = [
    ("C", [0, 1, 5], None), ("N", [2], None), ("C,N", [0, 1, 2, 5], None), ("1", [0], None), ("2-4", [1, 2, 3], None),
    ("1-3,6", [0, 1, 2, 5], None), ("C,1", [0, 1, 5], None), ([1, 2, 3], [0, 1, 2], None), (np.array([5]), [4], None),
    ("C:pz", [0, 1, 5], PZ), ("C:p", [0, 1, 5], P), ("Cu:d", [4], D), ("Cu:dx2-y2", [4], [8]), ("Cu:dx2", [4], [8]),
    ("Cu:t2g", [4], [4, 5, 7]), ("Cu:eg", [4], [6, 8]), (":pz", ALL, PZ), ("all", ALL, None),
    ("5:s, d", [4], [0] + D), (([1, 3], "px,py"), [0, 2], [3, 1]), ("Ring:pz", [0, 2], PZ), ("ring,H", [0, 2, 3], None),
]


@pytest.mark.parametrize("spec, atoms, orbitals", SELECTIONS, ids=[str(s[0]) for s in SELECTIONS])
def test_selection(bands, spec, atoms, orbitals):
    folder, energies, weights = bands
    tool = load(folder, groups={"Ring": [1, 3]}, energy_range=None)
    result = tool.get_projection(spec)
    for s, spin in enumerate(("UP", "DW")):
        close(result[spin][0], energies[s])
        expected = weights[s][:, :, atoms][..., orbitals or list(range(9))].sum(axis=(2, 3))
        np.testing.assert_allclose(result[spin][1], expected, atol=1e-5)


def test_index_from_zero(bands):
    folder, _, weights = bands
    tool = load(folder, first_index=0, energy_range=None, groups={"Layer": [0, 1]})
    close(tool.get_projection("Layer")["UP"][1], weights[0][:, :, [0, 1]].sum(axis=(2, 3)))
    close(tool.get_projection("5")["UP"][1], weights[0][:, :, 5].sum(-1))


@pytest.mark.parametrize("spec, message", [
    ("0", "first_index=0"), ("7", "no atom 7"), ("4-9", "no atom"), ("Fe", "Known names: C, N, H, Cu"),
    ("C:f", "no f"), ("C:pq", "no pq"), ([1.5], "not an atom")])
def test_wrong_selection(bands, spec, message):
    with pytest.raises(ValueError, match=message):
        load(bands[0]).get_projection(spec)


def test_lorbit_10(tmp_path):
    energies, weights = make_bands(1)
    write_vasprun(tmp_path / "vasprun.xml", KPOINTS, energies, weights[..., :3], fields=["s", "p", "d"])
    tool = load(tmp_path, energy_range=None)
    close(tool.get_projection("N:p")["TOTAL"][1], weights[0, :, :, 2, 1])
    with pytest.raises(ValueError, match="LORBIT=11"):
        tool.get_projection("N:pz")


def test_elements_add_up_to_all_atoms(bands):
    folder, _, weights = bands
    tool = load(folder, energy_range=None)
    assert list(tool.all_proj_weights["UP"]) == ["C", "N", "H", "Cu"]
    close(sum(tool.all_proj_weights["DW"].values()), weights[1].sum(axis=(2, 3)))


def test_energy_range(bands):
    folder, energies, weights = bands
    tool = load(folder, energy_range=(-5, 5), fermi_level="VBM")
    e, w = tool.get_projection("H")["UP"]
    vbm = energies[..., 2].max()
    close(e, energies[0][:, 1:4] - vbm)
    close(w, weights[0][:, 1:4, 3].sum(-1))
    with pytest.warns(UserWarning, match="energy_range"):
        tool.plot_projected_band(ylim=(-8, 8))


def test_fermi_energy(bands):
    folder, energies, _ = bands
    close(load(folder, fermi_energy=2.0, energy_range=None).get_projection("C")["UP"][0], energies[0] + EFERMI - 2)


def test_spin_orbit_coupling(tmp_path):
    """The file has four sets of weights: the total, which is used, and three for the magnetization."""
    energies, weights = make_bands(1)
    write_vasprun(tmp_path / "vasprun.xml", KPOINTS, energies, np.concatenate([weights, weights * 0 - 1, weights, weights]))
    tool = load(tmp_path, energy_range=None)
    assert not tool.spin_polarized
    close(tool.get_projection("C")["TOTAL"][1], weights[0][:, :, [0, 1, 5]].sum(axis=(2, 3)))


def test_kpoints_opt_is_ignored(bands):
    """VASP 6.3 can add a second set of k-points. It must not replace the first."""
    folder, energies, weights = bands
    extra = ["  <eigenvalues_kpoints_opt>", "  <kpoints>"] + varray("kpointlist", [[9, 9, 9]]) + ["  </kpoints>",
             "  <eigenvalues><array><set/></array></eigenvalues>", "  </eigenvalues_kpoints_opt>",
             "  <projected_kpoints_opt>", "  <junk>", "  </projected_kpoints_opt>"]
    write_vasprun(folder / "vasprun.xml", KPOINTS, energies + EFERMI, weights, extra=extra)
    close(load(folder, energy_range=None).get_projection("C")["UP"][0], energies[0])


def test_compressed_file(bands):
    folder, energies, _ = bands
    (folder / "vasprun.xml.gz").write_bytes(gzip.compress((folder / "vasprun.xml").read_bytes()))
    (folder / "vasprun.xml").unlink()
    close(load(folder, energy_range=None).get_projection("C")["UP"][0], energies[0])


@pytest.mark.parametrize("part", [0.3, 0.7, 0.99])
def test_incomplete_file(bands, part):
    text = (bands[0] / "vasprun.xml").read_text()
    (bands[0] / "vasprun.xml").write_text(text[:int(part * len(text))])
    with pytest.raises(ValueError, match="incomplete"):
        load(bands[0])


def test_mesh_and_missing_projections(tmp_path):
    energies, _ = make_bands()
    write_vasprun(tmp_path / "vasprun.xml", KPOINTS, energies)
    with pytest.raises(ValueError, match="LORBIT"):
        load(tmp_path)
    with pytest.raises(ValueError, match="LORBIT"):
        load(tmp_path, "Projected DOS")
    text = (tmp_path / "vasprun.xml").read_text().replace("listgenerated", "Gamma")
    (tmp_path / "vasprun.xml").write_text(text)
    with pytest.raises(ValueError, match="mesh"):
        load(tmp_path)


# ---- both sources give the same ----

def test_vaspkit_files_and_vasprun_agree(tmp_path):
    """The exactly solvable chain, once in PBAND files and once in vasprun.xml."""
    vaspkit, vasp = tmp_path / "vaspkit", tmp_path / "vasp"
    vaspkit.mkdir()
    vasp.mkdir()
    chain.write_k_files(vaspkit)
    all_energies, all_weights = [], []
    for spin, (energies, a, b) in chain.SPIN.items():
        chain.write_pband(vaspkit / f"PBAND_A_{spin}.dat", energies, a, "s")
        chain.write_pband(vaspkit / f"PBAND_B_{spin}.dat", energies, b, "pz")
        weights = np.zeros(energies.shape + (2, 9))
        weights[..., 0, 0], weights[..., 1, 2] = a, b
        all_energies.append(energies + EFERMI)
        all_weights.append(weights)
    kpoints = np.linspace(GAMMA, M, len(chain.KPATH))
    write_vasprun(vasp / "vasprun.xml", kpoints, all_energies, all_weights, divisions=None, elements=["N", "C"])
    first = load(vaspkit, groups=["A", "B"], spin_polarization=True)
    second = load(vasp, groups={"A": "N", "B": "C"})
    for spec in ("A", "B", "A:s", "B:pz", "B:p", "A,B"):
        for spin in ("UP", "DW"):
            one, two = first.get_projection(spec)[spin], second.get_projection(spec)[spin]
            np.testing.assert_allclose(one[0], two[0], atol=1e-4)
            np.testing.assert_allclose(one[1], two[1], atol=1.2e-3)


def test_choice_of_source(bands):
    folder, energies, _ = bands
    chain.write_k_files(folder)
    for spin, (e, a, b) in chain.SPIN.items():
        chain.write_pband(folder / f"PBAND_SUM_{spin}_1.dat", e, a, "s")
    assert list(load(folder, spin_polarization=True).all_proj_bands["UP"]) == ["1"]
    assert list(load(folder, source="vasprun").all_proj_bands["UP"]) == ["C", "N", "H", "Cu"]
    assert list(load(folder, groups={"Metal": "Cu"}).all_proj_bands["UP"]) == ["Metal"]
    with pytest.raises(ValueError, match='source="vasprun"'):
        load(folder, spin_polarization=True).get_projection("Cu")
    with pytest.raises(FileNotFoundError, match="vasprun.xml"):
        (folder / "vasprun.xml").unlink()
        load(folder, source="vasprun")


# ---- band plots ----

def test_bubble_plot(bands):
    folder, energies, weights = bands
    tool = load(folder, energy_range=None)
    _, ax = tool.plot_projected_band(projections={"Ring pz": "1,2:pz", "Copper": "Cu"}, spin="down", projection_scale=10,
                                     group_colors={"Copper": "k"})
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["DW Ring pz", "DW Copper"]
    ring = ax.collections[0]
    close(ring.get_offsets()[:, 1], energies[1].ravel())
    np.testing.assert_allclose(ring.get_sizes(), 10 * weights[1][:, :, [0, 1], 2].sum(-1).ravel(), atol=1e-4)
    assert [t.get_text() for t in ax.get_xticklabels()] == ["Γ", "M", "K", "Γ"]


def test_split_by_orbital(bands):
    tool = load(bands[0])
    _, ax = tool.plot_projected_band(projections=["C", "Cu"], orbitals=["s", "pz", "d"], spin="up")
    assert [c.get_label() for c in ax.collections] == ["UP C_s", "UP C_pz", "UP C_d", "UP Cu_s", "UP Cu_pz", "UP Cu_d"]
    assert len({tuple(c.get_facecolor()[0]) for c in ax.collections}) == 6
    with pytest.raises(ValueError, match="already"):
        tool.plot_projected_band(projections=["C:pz"], orbitals=True)


def test_color_plot(bands):
    folder, energies, weights = bands
    tool = load(folder, energy_range=None)
    _, ax = tool.plot_projected_band(projections=["C", "N:p"], style="color", spin="up", ylim=(-5, 5))
    lines = ax.collections[0]
    count = 3 * (POINTS - 1)
    c, n = weights[0][:, :, [0, 1, 5]].sum(axis=(2, 3)), weights[0][:, :, 2, 1:4].sum(-1)
    share = c / (c + n)
    keep = np.setdiff1d(np.arange(len(KPOINTS) - 1), [POINTS - 1, 2 * POINTS - 1])
    np.testing.assert_allclose(lines.get_array(), ((share[:-1] + share[1:]) / 2)[keep].ravel(), atol=1e-5)
    segments = np.array(lines.get_segments()).reshape(count, len(CENTERS), 2, 2)
    close(segments[:, :, 0, 1], energies[0][keep])
    assert lines.get_clim() == (0, 1)
    fig, ax = tool.plot_projected_band(projections=["C"], style="color")
    assert len(fig.axes) == 3  # One color bar for each spin
    with pytest.raises(ValueError, match="one or two"):
        tool.plot_projected_band(style="color")


# ---- DOS ----

ENERGIES = np.linspace(-8, 12, 201).round(4)


@pytest.fixture
def dos(tmp_path):
    partial = RNG.random((len(ELEMENTS), 2, len(ENERGIES), len(FIELDS))).round(4)
    total = partial.sum(axis=(0, 3)) * 1.3
    write_vasprun(tmp_path / "vasprun.xml", dos=(ENERGIES, total, partial))
    return tmp_path, total, partial


@pytest.mark.parametrize("spec, atoms, orbitals", SELECTIONS, ids=[str(s[0]) for s in SELECTIONS])
def test_dos_selection(dos, spec, atoms, orbitals):
    folder, _, partial = dos
    tool = load(folder, "Projected DOS", groups={"Ring": [1, 3]})
    close(tool.energy, ENERGIES - EFERMI)
    result = tool.get_projection(spec)
    for s, spin in enumerate(("UP", "DW")):
        expected = partial[atoms][:, s][..., orbitals or list(range(9))].sum(axis=(0, 2))
        np.testing.assert_allclose(result[spin], expected, atol=1e-9)


def drawn(ax):
    return {line.get_label(): line.get_xdata() for line in ax.get_lines() if not line.get_label().startswith("_")}


def test_dos_plot(dos):
    folder, total, partial = dos
    tool = load(folder, "Projected DOS")
    raw = dict(smoothing_method=None, broadening_method=None)
    _, ax = tool.plot_projected_dos(projections=["C:pz", "Cu"], show_total=True, **raw)
    lines = drawn(ax)
    assert list(lines) == ["C_pz_up", "C_pz_dw", "Cu_up", "Cu_dw", "Total_up", "Total_dw"]
    np.testing.assert_allclose(lines["C_pz_up"], partial[[0, 1, 5], 0][..., 2].sum(0))
    np.testing.assert_allclose(lines["Cu_dw"], -partial[4, 1].sum(-1))
    np.testing.assert_allclose(lines["Total_dw"], -total[1], atol=1e-4)

    _, ax = tool.plot_projected_dos(projections=["N"], spin="total", show_total=True, **raw)
    np.testing.assert_allclose(drawn(ax)["N_total"], partial[2].sum(axis=(0, 2)))
    np.testing.assert_allclose(drawn(ax)["Total"], total.sum(0), atol=2e-4)
    assert ax.get_xlim()[0] == 0

    _, ax = tool.plot_projected_dos(projections=["N", "H"], spin="up", orbitals=["px", "s"], **raw)
    assert list(drawn(ax)) == ["N_px_up", "N_s_up", "H_px_up", "H_s_up"]


def test_automatic_dos_limit_uses_the_plotted_energies(tmp_path):
    partial = np.ones((len(ELEMENTS), 1, len(ENERGIES), len(FIELDS)))
    partial[:, :, ENERGIES < -5] = 100
    write_vasprun(tmp_path / "vasprun.xml", dos=(ENERGIES, partial.sum(axis=(0, 3)), partial))
    tool = load(tmp_path, "Projected DOS")
    _, ax = tool.plot_projected_dos(projections=["C"], ylim=(-2, 2))
    assert 27 < ax.get_xlim()[1] <= 40
    _, ax = tool.plot_projected_dos(projections=["C"], xlim=(-2, 2), orientation="horizontal")
    assert 27 < ax.get_ylim()[1] <= 40


def test_dos_without_spin(tmp_path):
    partial = RNG.random((len(ELEMENTS), 1, len(ENERGIES), len(FIELDS))).round(4)
    write_vasprun(tmp_path / "vasprun.xml", dos=(ENERGIES, partial.sum(axis=(0, 3)), partial))
    tool = load(tmp_path, "Projected DOS", groups=["C", "5"])
    np.testing.assert_allclose(tool.proj_dos["5"]["TOTAL"], partial[4, 0].sum(-1))
    np.testing.assert_allclose(tool.proj_orbitals["C"]["TOTAL"]["d"], partial[[0, 1, 5], 0][..., D].sum(axis=(0, 2)))
    with pytest.raises(ValueError, match="no spin"):
        tool.plot_projected_dos(spin="up")


def test_single_orbitals_of_vaspkit_files(tmp_path):
    values = {"py": 1 + 0 * chain.ENERGY, "pz": 2 + 0 * chain.ENERGY, "dx2": 3 + 0 * chain.ENERGY}
    chain.write_pdos(tmp_path / "PDOS_C.dat", values)
    chain.write_pdos(tmp_path / "PDOS_N.dat", values)
    tool = VASP_tool(str(tmp_path), function="Projected DOS", groups=["C", "N"])
    for spec, expected in (("C:pz", 2), ("C:py,pz", 3), ("C:eg", 3), ("C,N:p", 6), ("C,N", 12)):
        close(tool.get_projection(spec)["TOTAL"], expected)
    with pytest.raises(ValueError, match="vasprun"):
        tool.plot_projected_dos(show_total=True)
