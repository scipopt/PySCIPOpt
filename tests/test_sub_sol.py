"""
Tests the usage of sub solutions found in heuristics with copyLargeNeighborhoodSearch()
"""
import pytest
from pyscipopt import Model, Heur, SCIP_HEURTIMING, SCIP_RESULT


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


def build_model():
    """Returns a model and its variables by name. Presolving keeps x, y and z and removes the others as their names say."""
    m = Model()
    m.hideOutput()
    fixed = m.addVar("fixed", "I", lb=3, ub=3)
    x, y, z = (m.addVar(name, "I", ub=9) for name in "xyz")
    aggregated = m.addVar("aggregated", "I", ub=30)
    multi_aggregated = m.addVar("multi_aggregated", "C", ub=100)

    m.addCons(aggregated == 2 * x + 1)
    m.addCons(multi_aggregated == x + 2 * y + 3 * z + fixed)
    m.addCons(2 * x + 3 * y + z >= 17)
    m.addCons(4 * x + y + 2 * z >= 23)
    m.addCons(3 * x + 4 * y + 2 * z >= 25)
    m.setObjective(5 * x + 4 * y + 3 * z)

    return m, {var.name: var for var in m.getVars()}


@pytest.mark.parametrize("transformed", [False, True])
@pytest.mark.parametrize("fixings", [
    {"x": 2},
    {"x": 2, "z": 5},
    {"fixed": 3},
    {"aggregated": 5},
    {"multi_aggregated": 30},
    {"fixed": 3, "z": 2, "aggregated": 11},
    # infeasible
    {"fixed": 4},
    {"x": 3, "aggregated": 5},
])
def test_copy_after_presolving(fixings, transformed):
    # fixing the variables before presolving shows what the copy has to find
    reference, variables = build_model()
    for name, val in fixings.items():
        reference.addCons(variables[name] == val)
    reference.optimize()

    m, variables = build_model()
    m.presolve()
    status = {name: m.getTransformedVar(var).getStatus() for name, var in variables.items()}
    assert status == {"fixed": "FIXED", "x": "LOOSE", "y": "LOOSE", "z": "LOOSE",
                      "aggregated": "AGGREGATED", "multi_aggregated": "MULTAGGR"}

    to_fix = [variables[name] for name in fixings]
    if transformed:
        to_fix = [m.getTransformedVar(var) for var in to_fix]
    copy = m.copyLargeNeighborhoodSearch(to_fix, list(fixings.values()))
    copy.hideOutput()
    copy.optimize()

    assert copy.getStatus() == reference.getStatus()
    if copy.getStatus() == "optimal":
        assert copy.isEQ(copy.getObjVal(), reference.getObjVal())


def test_copy_before_solving():
    m, variables = build_model()
    copy = m.copyLargeNeighborhoodSearch([variables["x"]], [2])
    copy.hideOutput()
    copy.optimize()
    assert copy.isEQ(copy.getObjVal(), 39)


def test_sub_sol_after_presolving():
    m, variables = build_model()
    z, aggregated = variables["z"], variables["aggregated"]

    my_heur = MyHeur(m, fix_vars=[z, aggregated], fix_vals=[2, 11])
    m.includeHeur(my_heur, "name", "description", "Y", timingmask=SCIP_HEURTIMING.BEFORENODE, usessubscip=True)
    m.optimize()

    assert my_heur.used
    assert [2, 11] in [[sol[z], sol[aggregated]] for sol in m.getSols()]
    assert m.isEQ(m.getObjVal(), 36)
