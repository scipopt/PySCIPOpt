"""
Tests the usage of sub solutions found in heuristics with copyLargeNeighborhoodSearch()
"""
import pytest
from pyscipopt import Model, Heur, SCIP_HEURTIMING, SCIP_PARAMSETTING, SCIP_RESULT


class MyHeur(Heur):
    def __init__(self, model: Model, fix_vars, fix_vals):
        super().__init__()
        self.original_model = model
        self.used = False
        self.fix_vars = fix_vars
        self.fix_vals = fix_vals

    def heurexec(self, heurtiming, nodeinfeasible):
        self.used = True
        # fix z to 2 and optimize the remaining problem
        m2 = self.original_model.copyLargeNeighborhoodSearch(self.fix_vars, self.fix_vals)
        m2.optimize()

        # translate the solution to the original problem
        sub_sol = m2.getBestSol()
        sol_translation = self.original_model.translateSubSol(m2, sub_sol, self)

        accepted = self.original_model.trySol(sol_translation)
        assert accepted
        m2.freeProb()
        return {"result": SCIP_RESULT.FOUNDSOL}


def test_sub_sol():
    m = Model("sub_sol_test")
    x = m.addVar(name="x", lb=0, ub=3, obj=1)
    y = m.addVar(name="y", lb=0, ub=3, obj=2)
    z = m.addVar(name="z", lb=0, ub=3, obj=3)

    m.addCons(4 <= x + y + z)

    # include the heuristic
    my_heur = MyHeur(m, fix_vars= [z], fix_vals = [2])
    m.includeHeur(my_heur, "name", "description", "Y", timingmask=SCIP_HEURTIMING.BEFOREPRESOL, usessubscip=True)

    #optimize
    m.optimize()
    # assert the heuristic did run
    assert my_heur.used

    heur_sol = [2, 0, 2]
    opt_sol = [3, 1, 0]

    found_solutions = []
    for sol in m.getSols():
        found_solutions.append([sol[x], sol[y], sol[z]])

    # both the sub_solution and the real optimum should be in the solution pool
    assert heur_sol in found_solutions
    assert opt_sol in found_solutions


class TranslateHeur(Heur):
    """Solves a copy of the model and stores the solution's values before and after translating it."""

    def __init__(self):
        super().__init__()
        self.main_order = None

    def heurexec(self, heurtiming, nodeinfeasible):
        if self.main_order is not None:
            return {"result": SCIP_RESULT.DIDNOTRUN}

        main_vars = self.model.getVars(transformed=True)
        self.main_order = [var.name for var in main_vars]
        self.relaxation_only = [var.name for var in main_vars if var.isRelaxationOnly()]

        sub_model = self.model.copyLargeNeighborhoodSearch([], [])
        sub_model.hideOutput()
        sub_model.optimize()
        sub_sol = sub_model.getBestSol()
        self.sub_order = [var.name for var in sub_model.getVars()]
        self.sub_vals = {var.name: sub_model.getSolVal(sub_sol, var) for var in sub_model.getVars()}

        sol = self.model.translateSubSol(sub_model, sub_sol, self)
        self.main_vals = {var.name: self.model.getSolVal(sol, var) for var in main_vars}
        self.accepted = self.model.trySol(sol)
        return {"result": SCIP_RESULT.FOUNDSOL if self.accepted else SCIP_RESULT.DIDNOTFIND}


def solve_with_translate_heur(m):
    m.hideOutput()
    m.setPresolve(SCIP_PARAMSETTING.OFF)
    m.setSeparating(SCIP_PARAMSETTING.OFF)
    m.setHeuristics(SCIP_PARAMSETTING.OFF)
    heur = TranslateHeur()
    m.includeHeur(heur, "translate", "", "Y", timingmask=SCIP_HEURTIMING.AFTERLPNODE, usessubscip=True)
    m.optimize()
    return heur


def test_translate_sub_sol_different_order():
    m = Model()
    x = m.addVar("x", "I", ub=9)
    y = m.addVar("y", "I", ub=9)
    m.addCons(2 * x + 7 * y <= 13)  # propagation tightens y to [0, 1], so y is binary in the copy
    m.setObjective(x + 3 * y, "maximize")

    heur = solve_with_translate_heur(m)

    assert heur.main_order == ["t_x", "t_y"]
    assert heur.sub_order == ["t_y", "t_x"]
    assert heur.main_vals == pytest.approx(heur.sub_vals)
    assert heur.accepted


@pytest.mark.parametrize("vtype", ["C", "I"])
def test_translate_sub_sol_relaxation_only_vars(vtype):
    m = Model()
    x = m.addVar("x", vtype, ub=4)
    y = m.addVar("y", vtype, ub=4)
    z = m.addVar("z", ub=4)
    m.addCons(x * y + z <= 6.5)
    m.addCons(x * x + y * y <= 14)
    m.setObjective(x + 2 * y + z, "maximize")

    heur = solve_with_translate_heur(m)

    # the auxiliary variables of the nonlinear constraints are not copied
    assert heur.relaxation_only
    assert set(heur.main_order) - set(heur.sub_order) == set(heur.relaxation_only)
    if vtype == "I":  # some of them are integral, so they come before the continuous z
        assert heur.main_order.index(heur.relaxation_only[0]) < heur.main_order.index("t_z")
    assert {name: heur.main_vals[name] for name in heur.sub_vals} == pytest.approx(heur.sub_vals)
    assert heur.accepted
