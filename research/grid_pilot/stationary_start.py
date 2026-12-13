"""CPU warm start for expensive reference checks, not a different flow model.

At tau=1 a full update depends only on density and velocity (three unknowns
per fluid cell). Solve x - macros(LBM_update(x)) = 0 with a frozen sparse
Jacobian at rest. The caller then time-steps the ordinary production equations.
"""
import csv
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from .reference import macros
from .pilot import peak_rss_mib


def stationary_problem(evo):
    fluid = ~evo.case.solid
    y, x = np.nonzero(fluid)
    ids = np.full(fluid.shape, -1, dtype=int)
    ids[y,x] = np.arange(len(y))

    def defect(state, f):
        # state[:,0] is a density perturbation about one.
        full = np.zeros((3,*fluid.shape), dtype=state.dtype)
        full[:,y,x] = state.T
        evo.update(1+full[0], full[1], full[2], f)
        rho, ux, uy = macros(f)
        return state - np.column_stack((rho[y,x]-1, ux[y,x], uy[y,x]))

    return y, x, ids, defect


def rest_jacobian(y, x, ids, defect):
    # One step has Chebyshev radius one, including reflected links and open
    # ports. Same-color input cells have disjoint 3x3 output neighborhoods.
    rows, cols, values = [], [], []
    f = np.empty((9,*ids.shape), dtype=complex)
    for cy in range(3):
        for cx in range(3):
            sources = np.flatnonzero((y%3 == cy) & (x%3 == cx))
            src, dst = [], []
            for dy in (-1,0,1):
                for dx in (-1,0,1):
                    yy, xx = y[sources]+dy, x[sources]+dx
                    valid = (yy >= 0) & (yy < ids.shape[0]) & (xx >= 0) & (xx < ids.shape[1])
                    targets = ids[yy[valid],xx[valid]]
                    src.append(sources[valid][targets >= 0])
                    dst.append(targets[targets >= 0])
            src, dst = np.concatenate(src), np.concatenate(dst)
            state = np.zeros((len(y),3), dtype=complex)
            for j in range(3):
                state[sources,j] = 1e-24j
                derivatives = defect(state,f).imag[dst]/1e-24
                state[sources,j] = 0
                sites, components = np.nonzero(abs(derivatives) > 1e-15)
                rows.append(3*dst[sites]+components)
                cols.append(3*src[sites]+j)
                values.append(derivatives[sites,components])
    return coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),
                      shape=(3*len(y),3*len(y))).tocsc()


def initialize(evo, f, history):
    start = time.perf_counter()
    y, x, ids, defect = stationary_problem(evo)
    factor = splu(rest_jacobian(y,x,ids,defect))
    state = np.zeros((len(y),3))
    with history.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("iteration","max_abs_defect","max_abs_correction","seconds","peak_mib"))
        for i in range(15):
            error = defect(state,f)
            delta = factor.solve(error.ravel()).reshape(state.shape)
            state -= delta
            writer.writerow((i+1,np.max(abs(error)),np.max(abs(delta)),
                             time.perf_counter()-start,peak_rss_mib()))
            stream.flush()
            if np.max(abs(delta)) < 2e-11:
                defect(state,f)  # set populations from the corrected state
                return
    raise RuntimeError("Stationary warm start failed to settle.")
