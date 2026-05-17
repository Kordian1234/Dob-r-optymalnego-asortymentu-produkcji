from __future__ import annotations
import numpy as np
from scipy.optimize import linprog

EPS = 1e-9

# Funkcja rozwiązująca problem najpierw LP a potem uwzględniająca poprawki cięciami
def gomory_ilp_linprog(A, b, c, L=None, U=None, integer_vars=None, max_cuts=50):

    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    c = np.array(c, dtype=float)
    m, n = A.shape
    if integer_vars is None:
        integer_vars = n

    if L is None:
        L = [0] * n
    if U is None:
        U = [None] * n

    bounds = []
    for j in range(n):
        lj = int(L[j]) if L[j] is not None else 0
        uj = None if (U[j] is None) else int(U[j])
        bounds.append((lj, uj))

    A_ub = A.copy()
    b_ub = b.copy()
    history = []

    best_x_int = None
    best_obj_int = None

    last_x = None
    last_obj = None

    for k in range(max_cuts + 1):
        # Rozwiązywanie LP
        res = linprog(c=-c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="simplex")
        if not res.success:
            history.append({"phase": "LP_fail", "msg": res.message})
            if best_x_int is not None:
                history.append({"phase": "RETURN_BEST_INT_AFTER_LP_FAIL", "obj": float(best_obj_int)})
                return best_x_int, float(best_obj_int), history

            return None, None, history

        x = res.x
        obj = float(c @ x)

        last_x = x
        last_obj = obj

        history.append({"phase": "LP", "iter": k, "obj": obj, "x": x.copy()})

        if np.allclose(x[:integer_vars], np.round(x[:integer_vars]), atol=EPS):
            x_int = np.round(x[:integer_vars]).astype(int)
            obj_int = float(c[:integer_vars] @ x_int) if integer_vars == n else float(c @ x)
            history.append({"phase": "INT_FOUND", "iter": k, "obj": obj_int})
            return x_int, obj_int, history

        frac = np.abs(x[:integer_vars] - np.floor(x[:integer_vars]))
        i = int(np.argmax(frac))

        if frac[i] < EPS:
            x_int = np.round(x[:integer_vars]).astype(int)
            obj_int = float(c[:integer_vars] @ x_int) if integer_vars == n else float(c @ x)
            history.append({"phase": "INT_FOUND_FRAC_EPS", "iter": k, "obj": obj_int})
            return x_int, obj_int, history

        new_row = np.zeros(n)
        new_row[i] = 1.0

        cut_bound = np.floor(x[i])
        if bounds[i][1] is not None:
            cut_bound = min(cut_bound, bounds[i][1])

        if cut_bound < bounds[i][0] - EPS:
            history.append({"phase": "INFEASIBLE_BY_CUT", "iter": k, "var": i, "bound": float(cut_bound)})

            if best_x_int is not None:
                history.append({"phase": "RETURN_BEST_INT_AFTER_INFEASIBLE_CUT", "obj": float(best_obj_int)})
                return best_x_int, float(best_obj_int), history

            return None, None, history

        A_ub = np.vstack([A_ub, new_row])
        b_ub = np.concatenate([b_ub, [cut_bound]])
        history.append({"phase": "CUT", "iter": k, "var": i, "type": "rounding", "bound": float(cut_bound)})

        x_floor = np.floor(x[:integer_vars]).astype(int)
        ok_bounds = True
        for j in range(integer_vars):
            lj, uj = bounds[j]
            if x_floor[j] < lj:
                ok_bounds = False
                break
            if uj is not None and x_floor[j] > uj:
                ok_bounds = False
                break

        if ok_bounds:
            if integer_vars == n:
                if np.all(A @ x_floor <= b + 1e-7):
                    cand_obj = float(c @ x_floor)
                    if (best_obj_int is None) or (cand_obj > best_obj_int + 1e-9):
                        best_x_int = x_floor.copy()
                        best_obj_int = float(cand_obj)
                        history.append({"phase": "BEST_INT_UPDATE", "iter": k, "obj": float(best_obj_int)})

    history.append({"phase": "MAX_CUTS_REACHED", "last_obj": float(last_obj) if last_obj is not None else None})

    if best_x_int is not None:
        history.append({"phase": "RETURN_BEST_INT_AT_END", "obj": float(best_obj_int)})
        return best_x_int, float(best_obj_int), history

    history.append({"phase": "NO_INTEGER_SOLUTION_FOUND"})
    return None, None, history


def gomory_ilp(A, b, c, L=None, U=None, integer_vars=None, max_cuts=50):
    return gomory_ilp_linprog(A, b, c, L=L, U=U, integer_vars=integer_vars, max_cuts=max_cuts)
