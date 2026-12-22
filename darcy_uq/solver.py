"""Finite-volume solver for steady Darcy flow on the unit square.

Problem:  -div( a(x, y) grad u ) = f   inside the unit square,   u = 0 on the edge.

The square is cut into n x n equal cells. Each unknown is the pressure at a cell
centre. The flow between two neighbouring cells uses the harmonic mean of their
permeabilities, which is the correct average for flow in series through two
materials. This gives the classic 5-point scheme, a sparse symmetric matrix,
which is solved directly.

Array convention used everywhere in this project: a[i, j] is the value in the
cell whose centre is x = (i + 0.5) / n, y = (j + 0.5) / n.
"""

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve


def cell_centres(n):
    """Return the 1D coordinates of the n cell centres on [0, 1]."""
    return (np.arange(n) + 0.5) / n


def assemble_matrix(a):
    """Build the sparse matrix of the 5-point scheme for permeability field `a`.

    Returns a CSC matrix A such that A @ u.ravel() = f.ravel().
    """
    n = a.shape[0]
    if a.shape != (n, n):
        raise ValueError("the permeability field must be square")
    if np.any(a <= 0):
        raise ValueError("permeability must be positive everywhere")
    h = 1.0 / n

    # Face values between neighbouring cells: harmonic mean of the two cells.
    face_x = 2.0 * a[:-1, :] * a[1:, :] / (a[:-1, :] + a[1:, :])   # shape (n-1, n)
    face_y = 2.0 * a[:, :-1] * a[:, 1:] / (a[:, :-1] + a[:, 1:])   # shape (n, n-1)

    # Diagonal: sum of the four face values of each cell. A boundary face is only
    # half a cell away from the centre and u = 0 there, so it contributes 2 * a.
    diagonal = np.zeros((n, n))
    diagonal[:-1, :] += face_x
    diagonal[1:, :] += face_x
    diagonal[:, :-1] += face_y
    diagonal[:, 1:] += face_y
    diagonal[0, :] += 2.0 * a[0, :]
    diagonal[-1, :] += 2.0 * a[-1, :]
    diagonal[:, 0] += 2.0 * a[:, 0]
    diagonal[:, -1] += 2.0 * a[:, -1]

    # Unknown number of cell (i, j) is i * n + j, so x-neighbours are n apart and
    # y-neighbours are 1 apart. Cells at the end of a row have no y-neighbour in
    # the next row, hence the zero padding.
    off_x = -face_x.ravel()
    off_y = np.zeros((n, n))
    off_y[:, :-1] = -face_y
    off_y = off_y.ravel()[:-1]

    matrix = sp.diags(
        [diagonal.ravel(), off_x, off_x, off_y, off_y],
        [0, n, -n, 1, -1],
        format="csc",
    )
    return matrix / h**2


def solve_darcy(a, f=1.0):
    """Solve -div(a grad u) = f with u = 0 on the boundary.

    a : (n, n) array of positive cell permeabilities.
    f : a number, or an (n, n) array of source values at the cell centres.
    Returns u as an (n, n) array of cell-centre pressures.
    """
    a = np.asarray(a, dtype=np.float64)
    n = a.shape[0]
    rhs = np.broadcast_to(np.asarray(f, dtype=np.float64), (n, n)).ravel()
    # The matrix is symmetric, so we ask SuperLU for an ordering made for
    # symmetric patterns; it gives the same answer with less fill-in and time.
    u = spsolve(assemble_matrix(a), rhs, permc_spec="MMD_AT_PLUS_A")
    return u.reshape(n, n)


# ---------------------------------------------------------------------------
# Verification helpers
# ---------------------------------------------------------------------------

def manufactured_problem(n):
    """A problem with a known exact answer, used to check the solver.

    We pick a smooth u that is zero on the boundary and a smooth, non-constant
    permeability a, then work out by hand the source f that makes them satisfy
    the equation. Returns (a, f, u_exact) sampled at the cell centres.
    """
    c = cell_centres(n)
    x, y = np.meshgrid(c, c, indexing="ij")
    pi = np.pi

    u = np.sin(pi * x) * np.sin(pi * y)
    u_x = pi * np.cos(pi * x) * np.sin(pi * y)
    u_y = pi * np.sin(pi * x) * np.cos(pi * y)
    laplace_u = -2.0 * pi**2 * u

    a = 1.0 + 0.5 * np.sin(2 * pi * x) * np.cos(2 * pi * y)
    a_x = pi * np.cos(2 * pi * x) * np.cos(2 * pi * y)
    a_y = -pi * np.sin(2 * pi * x) * np.sin(2 * pi * y)

    f = -(a_x * u_x + a_y * u_y + a * laplace_u)
    return a, f, u


def convergence_study(grids=(16, 32, 64, 128)):
    """Solve the manufactured problem on finer and finer grids.

    Returns a dict with the grids, the relative L2 error on each grid, and the
    observed order of accuracy between consecutive grids (should approach 2).
    """
    errors = []
    for n in grids:
        a, f, u_exact = manufactured_problem(n)
        u = solve_darcy(a, f)
        errors.append(float(np.linalg.norm(u - u_exact) / np.linalg.norm(u_exact)))
    orders = [
        float(np.log(errors[k] / errors[k + 1]) / np.log(grids[k + 1] / grids[k]))
        for k in range(len(grids) - 1)
    ]
    return {"grids": list(grids), "relative_l2_errors": errors, "observed_orders": orders}


def series_solution_constant(n, terms=200):
    """Exact solution of -laplace(u) = 1, u = 0 on the unit square (a = 1, f = 1).

    Classical double sine series, summed over odd indices up to `terms`:
        u = sum 16 / (pi^4 m k (m^2 + k^2)) sin(m pi x) sin(k pi y)
    Returned at the n x n cell centres.
    """
    c = cell_centres(n)
    odd = np.arange(1, terms, 2)
    sines = np.sin(np.pi * np.outer(odd, c))                      # (modes, n)
    m, k = np.meshgrid(odd, odd, indexing="ij")
    coefficients = 16.0 / (np.pi**4 * m * k * (m**2 + k**2))     # (modes, modes)
    return sines.T @ coefficients @ sines
