from arc import ShirleyMethod, StarkMap, Rubidium
from arc.wigner import CG
import numpy as np
from scipy.constants import h as C_h
from scipy.constants import physical_constants


def testStark_Rb():
    calc = StarkMap(Rubidium())
    n = 75
    minEfield = 0.003e2
    maxEfield = 0.2e2
    calc.defineBasis(n, 0, 0.5, 0.5, n - 5, n + 5, 20)
    calc.diagonalise(np.linspace(minEfield, maxEfield, 100))
    assert (
        abs(calc.getPolarizability(minStateContribution=0.9) - 8.532e02) < 0.1
    )


def test_zeeman_matrix_element_diagonal_matches_old_sum():
    atom = Rubidium()
    l = 1
    j = 1.5
    mj = 0.5
    b_z = 0.01
    s = 0.5

    gs = -physical_constants["electron g factor"][0]
    expected = 0.0
    for ml in np.linspace(mj - s, mj + s, round(2 * s + 1)):
        if abs(ml) <= l + 0.1:
            ms = mj - ml
            expected += (
                atom.gL * ml + gs * ms
            ) * abs(CG(l, ml, s, ms, j, mj)) ** 2
    expected *= physical_constants["Bohr magneton"][0] * b_z

    assert np.isclose(
        atom.getZeemanMatrixElement(l, j, mj, j, mj, b_z, s=s), expected
    )


def test_zeeman_matrix_element_off_diagonal_fine_structure_partner():
    atom = Rubidium()
    coupling = atom.getZeemanMatrixElement(1, 0.5, 0.5, 1.5, 0.5, 0.01)

    assert abs(coupling) > 0
    assert atom.getZeemanMatrixElement(1, 0.5, 0.5, 1.5, 1.5, 0.01) == 0


def test_stark_map_includes_off_diagonal_zeeman_blocks():
    calc = StarkMap(Rubidium())
    n = 20
    b_z = 0.01

    calc.defineBasis(n, 1, 0.5, 0.5, n, n + 1, 1, Bz=b_z)
    p12 = calc.basisStates.index([n, 1, 0.5, 0.5])
    p32 = calc.basisStates.index([n, 1, 1.5, 0.5])
    s12 = calc.basisStates.index([n, 0, 0.5, 0.5])
    next_p12 = calc.basisStates.index([n + 1, 1, 0.5, 0.5])

    expected = (
        calc.atom.getZeemanMatrixElement(1, 0.5, 0.5, 1.5, 0.5, b_z)
        / C_h
        * 1e-9
    )

    assert np.isclose(calc.mat1[p12][p32], expected)
    assert np.isclose(calc.mat1[p32][p12], expected)
    assert calc.mat1[p12][s12] == 0
    assert calc.mat1[p12][next_p12] == 0


def test_stark_map_has_no_off_diagonal_zeeman_block_at_zero_field():
    calc = StarkMap(Rubidium())
    n = 20

    calc.defineBasis(n, 1, 0.5, 0.5, n, n, 1, Bz=0)
    p12 = calc.basisStates.index([n, 1, 0.5, 0.5])
    p32 = calc.basisStates.index([n, 1, 1.5, 0.5])

    assert calc.mat1[p12][p32] == 0


def test_shirley_hamiltonian_uses_off_diagonal_zeeman_blocks():
    calc = ShirleyMethod(Rubidium())
    n = 20
    b_z = 0.01

    calc.defineBasis(n, 1, 0.5, 0.5, 0, n, n, 1, Bz=b_z)
    p12 = calc.basisStates.index([n, 1, 0.5, 0.5])
    p32 = calc.basisStates.index([n, 1, 1.5, 0.5])

    assert abs(calc.H[p12][p32]) > 0

    calc.defineShirleyHamiltonian(1)

    assert np.isclose(calc.H0[p12, p32], calc.H[p12][p32])
