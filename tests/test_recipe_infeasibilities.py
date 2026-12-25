from pyscipopt import Model
from pyscipopt.recipes.infeasibilities import get_infeasible_constraints


def test_get_infeasible_constraints():
    m = Model()

    x = m.addVar(lb=0)
    m.setObjective(2*x)

    m.addCons(x <= 4)
    
    n_infeasibilities_detected = get_infeasible_constraints(m)[0]
    assert n_infeasibilities_detected == 0

    m.addCons(x <= -1)

    n_infeasibilities_detected = get_infeasible_constraints(m)[0]
    assert n_infeasibilities_detected == 1

    m.addCons(x == 2)

    n_infeasibilities_detected = get_infeasible_constraints(m)[0]
    assert n_infeasibilities_detected == 1

    m.addCons(x == -4)

    n_infeasibilities_detected = get_infeasible_constraints(m)[0]
    assert n_infeasibilities_detected == 2


def test_get_infeasible_constraints_equal_names():
    m = Model()
    x = m.addVar(lb=0, ub=1)

    # the generated names depend on the number of constraints, so they can repeat after delCons
    cons = m.addCons(x <= 1)
    m.addCons(x >= 2)
    m.delCons(cons)
    m.addCons(x <= 0.5)
    assert len({c.name for c in m.getConss()}) == 1

    n_infeasibilities_detected, aux = get_infeasible_constraints(m)
    assert n_infeasibilities_detected == 1
    assert len(aux) == 2


def test_get_infeasible_constraints_equal_names_all_infeasible():
    m = Model()
    x = m.addVar(lb=0, ub=1)
    for bound in (2, 3, 4):
        m.addCons(x >= bound, name="c")

    n_infeasibilities_detected, aux = get_infeasible_constraints(m)
    assert n_infeasibilities_detected == 3
    assert list(aux) == ["c", "c (2)", "c (3)"]
