from pyscipopt import Eventhdlr, Model, quicksum, SCIP_EVENTTYPE, SCIP_PARAMSETTING
from pyscipopt.scip import Row
import random
import numpy as np
import pytest


def test_getConsNVars():
    n_vars = random.randint(100, 1000)
    m = Model()
    x = {}
    for i in range(n_vars):
        x[i] = m.addVar("%i" % i)

    c = m.addCons(quicksum(x[i] for i in x) <= 10)
    assert m.getConsNVars(c) == n_vars

    m.optimize()
    assert m.getConsNVars(c) == n_vars


def test_getConsVars():
    n_vars = random.randint(100, 1000)
    m = Model()
    x = {}
    for i in range(n_vars):
        x[i] = m.addVar("%i" % i)

    c = m.addCons(quicksum(x[i] for i in x) <= 1)
    assert m.getConsVars(c) == [x[i] for i in x]

def test_getConsVals():
    n_vars = 100
    m = Model()
    x = {}
    for i in range(n_vars):
        x[i] = m.addVar("%i" % i, vtype="B")

    c1 = m.addCons(quicksum(x[i] for i in x) <= 1)
    c2 = m.addConsKnapsack([x[i] for i in x], [i for i in range(1, n_vars+1)], 10)
    vals1 = m.getConsVals(c1)
    vals2 = m.getConsVals(c2)

    assert len(vals1) == n_vars
    assert all(isinstance(v, float) for v in vals1)
    assert len(vals2) == n_vars
    assert all(isinstance(v, float) for v in vals2)
    assert m.getConsVals(c2) == [i for i in range(1, n_vars+1)]

def test_constraint_option_setting():
    m = Model()
    x = m.addVar()
    c = m.addCons(x >= 3)

    for option in [True, False]:
        m.setCheck(c, option)
        m.setEnforced(c, option)
        m.setRemovable(c, option)
        m.setInitial(c, option)

        assert c.isChecked() == option
        assert c.isEnforced() == option
        assert c.isRemovable() == option
        assert c.isInitial() == option


def test_cons_logical():
    m = Model()
    x1 = m.addVar(vtype="B")
    x2 = m.addVar(vtype="B")
    x3 = m.addVar(vtype="B")
    x4 = m.addVar(vtype="B")
    result1 = m.addVar(vtype="B")
    result2 = m.addVar(vtype="B")

    m.addCons(x3 == 1 - x1)
    m.addCons(x4 == 1 - x2)

    # result1 true
    m.addConsAnd([x1, x2], result1)
    m.addConsOr([x1, x2], result1)
    m.addConsXor([x1, x3], True)

    # result2 false
    m.addConsOr([x3, x4], result2)
    m.addConsAnd([x1, x3], result2)
    m.addConsXor([x1, x2], False)

    m.optimize()

    assert m.isEQ(m.getVal(result1), 1)
    assert m.isEQ(m.getVal(result2), 0)

def test_cons_and():
    m = Model()
    x1 = m.addVar(vtype="B")
    x2 = m.addVar(vtype="B")
    result = m.addVar(vtype="B")

    and_cons = m.addConsAnd([x1, x2], result)

    assert m.getNVarsAnd(and_cons) == 2
    assert m.getVarsAnd(and_cons) == [x1, x2]
    resultant_var = m.getResultantAnd(and_cons)
    assert resultant_var is result
    m.optimize()

    m.sortAndCons(and_cons)
    assert m.isAndConsSorted(and_cons)
    
def test_cons_logicor():
    m = Model()
    x1 = m.addVar(vtype="B")
    x2 = m.addVar(vtype="B")
    x3 = m.addVar(vtype="B")

    logicor_cons = m.addConsLogicor([x1, x2])

    assert m.getNVarsLogicor(logicor_cons) == 2
    assert m.getVarsLogicor(logicor_cons) == [x1, x2]

    m.addCoefLogicor(logicor_cons, x3)
    assert m.getNVarsLogicor(logicor_cons) == 3
    assert m.getVarsLogicor(logicor_cons) == [x1, x2, x3]

    # the constraint forces one of the three to be set, so minimising their
    # sum costs exactly one rather than zero
    m.setObjective(x1 + x2 + x3, "minimize")
    m.hideOutput()
    m.optimize()

    assert m.getStatus() == "optimal"
    assert m.isEQ(m.getObjVal(), 1.0)


def test_cons_logicor_duals():
    m = Model()
    x1 = m.addVar(vtype="B")
    x2 = m.addVar(vtype="B")

    # passed as an original constraint, so the accessors have to look the
    # transformed one up before asking SCIP for a dual value
    logicor_cons = m.addConsLogicor([x1, x2])
    linear_cons = m.addCons(x1 + x2 <= 2)

    m.setObjective(x1 + x2, "minimize")
    m.hideOutput()
    m.optimize()

    assert isinstance(m.getDualsolLogicor(logicor_cons), float)
    assert isinstance(m.getDualfarkasLogicor(logicor_cons), float)

    with pytest.raises(Warning):
        m.getDualsolLogicor(linear_cons)
    with pytest.raises(Warning):
        m.getDualfarkasLogicor(linear_cons)


def test_cons_logical_fail():
    m = Model()
    x1 = m.addVar(vtype="B")
    x2 = m.addVar(vtype="B")
    x3 = m.addVar(vtype="B")
    x4 = m.addVar(vtype="B")
    result1 = m.addVar(vtype="B")

    m.addCons(x3 == 1 - x1)
    m.addCons(x4 == 1 - x2)

    # result1 false
    with pytest.raises(TypeError):
        m.addConsOr([x1*x3, x2*x4], result1)

    m.optimize()

def test_SOScons():
    m = Model()
    x = {}
    for i in range(6):
        x[i] = m.addVar(vtype="B", obj=-i)

    c1 = m.addConsSOS1([x[0]], [1])
    c2 = m.addConsSOS2([x[1]], [1])

    m.addVarSOS1(c1, x[2], 1)
    m.addVarSOS2(c2, x[3], 1)

    m.appendVarSOS1(c1, x[4])
    m.appendVarSOS2(c2, x[5])

    m.optimize()

    assert m.isEQ(m.getVal(x[0]), 0)
    assert m.isEQ(m.getVal(x[1]), 0)
    assert m.isEQ(m.getVal(x[2]), 0)
    assert m.isEQ(m.getVal(x[3]), 1)
    assert m.isEQ(m.getVal(x[4]), 1)
    assert m.isEQ(m.getVal(x[5]), 1)
    assert c1.getConshdlrName() == "SOS1"
    assert c2.getConshdlrName() == "SOS2"


def test_cons_indicator():
    m = Model()
    x = m.addVar(lb=0, obj=1)
    binvar = m.addVar(vtype="B", lb=1)

    c1 = m.addConsIndicator(x >= 1, binvar) 

    assert c1.name == "c1"

    c2 = m.addCons(x <= 3)

    c3 = m.addConsIndicator(x >= 0, binvar)
    assert c3.name == "c4"

    # because addConsIndicator actually adds two constraints
    assert m.getNConss() == 5

    slack = m.getSlackVarIndicator(c1)

    lin_cons = m.getLinearConsIndicator(c1)

    m.optimize()

    assert m.getNConss(transformed=False) == 5
    assert m.isEQ(m.getVal(slack), 0)
    assert m.isEQ(m.getVal(binvar), 1)
    assert m.isEQ(m.getVal(x), 1)
    assert c1.getConshdlrName() == "indicator"

def test_cons_indicator_geq():
    m = Model()
    m.hideOutput()

    x = m.addVar(lb=0, ub=10, name="x")
    b = m.addVar(vtype="B", name="b", lb=1)

    m.addConsIndicator(x >= 5, binvar=b)
    m.setObjective(x)
    m.optimize()

    assert m.getVal(x) == 5

def test_cons_indicator_with_matrix_binvar():
    # test matrix variable binvar #1043
    m = Model()
    x = m.addVar(vtype="B")

    # test binvar with int
    with pytest.raises(TypeError):
        m.addConsIndicator(x <= 0, 1)

    # test binvar with (1, 1, 1) shape of matrix variable
    with pytest.raises(ValueError):
        m.addConsIndicator(x <= 0, m.addMatrixVar(((1, 1, 1)), vtype="B"))

    # test binvar with (2, 3) shape of matrix variable
    with pytest.raises(ValueError):
        m.addConsIndicator(x <= 0, m.addMatrixVar(((2, 3)), vtype="B"))

    # test binvar with (2, 1) shape of list of lists
    with pytest.raises(ValueError):
        m.addConsIndicator(x <= 0, [[m.addVar(vtype="B")], [m.addVar(vtype="B")]])

    # test binvar with requiring type and dimension
    binvar = m.addMatrixVar(1, vtype="B")
    m.addConsIndicator(x >= 1, binvar, activeone=True)
    m.addConsIndicator(x <= 0, binvar, activeone=False)

    m.setObjective(binvar.sum(), "maximize")
    m.optimize()

    assert m.isEQ(m.getVal(x), 1)

def test_cons_knapsack_with_matrix_vars():
    # test matrix variable vars #1043
    m = Model()
    vars = m.addMatrixVar(3, vtype="B")
    m.addConsKnapsack(vars, [1, 2, 3], 5)

    m.setObjective(vars.sum(), "maximize")
    m.optimize()

    assert (m.getVal(vars) == [0, 1, 1]).all()

@pytest.mark.xfail(
    reason="addConsIndicator doesn't behave as expected when binary variable is False. See Issue #717."
)
def test_cons_indicator_fail():
    m = Model()
    binvar = m.addVar(vtype="B")
    x = m.addVar(vtype="C", lb=1, ub=3)
    m.addConsIndicator(x <= 2, binvar)

    m.setObjective(x, "maximize")

    sol = m.createSol(None)
    m.setSolVal(sol, x, 3)
    m.setSolVal(sol, binvar, 0)
    assert m.checkSol(sol)  # solution should be feasible

def test_addConsCardinality():
    m = Model()
    x = {}
    for i in range(5):
        x[i] = m.addVar(ub=1, obj=-1)

    m.addConsCardinality([x[i] for i in range(5)], 3)
    m.optimize()

    assert m.isEQ(m.getVal(quicksum(x[i] for i in range(5))), 3)

def test_getOrigConss():
    m = Model()
    x = m.addVar("x", lb=0, ub=2, obj=-1)
    y = m.addVar("y", lb=0, ub=4, obj=0)
    z = m.addVar("z", lb=0, ub=5, obj=2)
    m.addCons(x <= y + z)
    m.addCons(x <= z + 100)
    m.addCons(y >= -100)
    m.addCons(x + y <= 1000)
    m.addCons(2* x + 2 * y <= 1000)
    m.addCons(x + y + z <= 7)
    m.optimize()
    assert len(m.getConss(transformed=False)) == m.getNConss(transformed=False)
    assert m.getNConss(transformed=False) == 6
    assert m.getNConss(transformed=True) < m.getNConss(transformed=False)


def test_printCons():
    m = Model()
    x = m.addVar()
    y = m.addVar()
    c = m.addCons(x * y <= 5)

    m.printCons(c)


def test_addConsElemDisjunction():
    m = Model()
    x = m.addVar(vtype="c", lb=-10, ub=2)
    y = m.addVar(vtype="c", lb=-10, ub=5)
    o = m.addVar(vtype="c")

    m.addCons(o <= (x + y))
    disj_cons = m.addConsDisjunction([])
    c1 = m.createConsFromExpr(x <= 1)
    c2 = m.createConsFromExpr(x <= 0)
    c3 = m.createConsFromExpr(y <= 0)
    m.addConsElemDisjunction(disj_cons, c1)
    disj_cons = m.addConsElemDisjunction(disj_cons, c2)
    disj_cons = m.addConsElemDisjunction(disj_cons, c3)
    m.setObjective(o, "maximize")
    m.optimize()
    assert m.isEQ(m.getVal(x), 1)
    assert m.isEQ(m.getVal(y), 5)
    assert m.isEQ(m.getVal(o), 6)


def test_addConsDisjunction_expr_init():
    m = Model()
    x = m.addVar(vtype="c", lb=-10, ub=2)
    y = m.addVar(vtype="c", lb=-10, ub=5)
    o = m.addVar(vtype="c")

    m.addCons(o <= (x + y))
    m.addConsDisjunction([x <= 1, x <= 0, y <= 0])
    m.setObjective(o, "maximize")
    m.optimize()
    assert m.isEQ(m.getVal(x), 1)
    assert m.isEQ(m.getVal(y), 5)
    assert m.isEQ(m.getVal(o), 6)

def test_cons_knapsack():
    m = Model()
    x = m.addVar("x", vtype="B", obj=-1)
    y = m.addVar("y", vtype="B", obj=0)
    z = m.addVar("z", vtype="B", obj=2)
    
    knapsack_cons = m.addConsKnapsack([x,y], [4,2], 10)
    assert knapsack_cons.getConshdlrName() == "knapsack"
    assert knapsack_cons.isKnapsack()

    assert m.getConsNVars(knapsack_cons) == 2
    assert m.getConsVars(knapsack_cons) == [x, y]

    m.chgCapacityKnapsack(knapsack_cons, 5)

    assert m.getCapacityKnapsack(knapsack_cons) == 5
    assert m.getRhs(knapsack_cons) == 5
    assert m.getLhs(knapsack_cons) == -m.infinity()

    m.addCoefKnapsack(knapsack_cons, z, 3)
    weights = m.getWeightsKnapsack(knapsack_cons)
    assert weights["x"] == 4
    assert weights["y"] == 2
    assert weights["z"] == 3

    m.optimize()
    assert m.getDualsolKnapsack(knapsack_cons) == 0
    assert m.getDualfarkasKnapsack(knapsack_cons) == 0


@pytest.mark.parametrize("handler", ["Linear", "Knapsack", "Logicor"])
@pytest.mark.parametrize("accessor", ["getDualsol", "getDualfarkas"])
def test_dual_accessors_for_removed_constraints(handler, accessor):
    m = Model()
    m.hideOutput()
    x = m.addVar(vtype="B", obj=-1)
    y = m.addVar(vtype="B", obj=2)
    if handler == "Linear":
        cons = m.addCons(x + y <= 2)
    elif handler == "Knapsack":
        cons = m.addConsKnapsack([x, y], [4, 2], 5)
    else:
        cons = m.addConsLogicor([x, y])
    m.optimize()

    # Presolve removes the constraint after solving this two-variable model.
    with pytest.raises(Warning, match="NULL"):
        m.getTransformedCons(cons)
    assert getattr(m, accessor + handler)(cons) == 0.0


def _lp_only_model():
    # presolve, heuristics, separation and propagation off, so the constraint
    # stays in the LP and its dual values are still there after the solve
    m = Model()
    m.hideOutput()
    m.setPresolve(SCIP_PARAMSETTING.OFF)
    m.setHeuristics(SCIP_PARAMSETTING.OFF)
    m.setSeparating(SCIP_PARAMSETTING.OFF)
    m.disablePropagation()
    return m


def test_cons_knapsack_dualsol_on_original_constraint():
    m = _lp_only_model()
    x = m.addVar(vtype="B")
    y = m.addVar(vtype="B")
    knapsack_cons = m.addConsKnapsack([x, y], [1, 1], 1)
    m.setObjective(-x - y, "minimize")
    m.optimize()

    # the knapsack is binding and its dual is unique here, so asking through
    # the original constraint has to give the same value as the transformed one
    transformed = m.getTransformedCons(knapsack_cons)
    assert m.isEQ(m.getDualsolKnapsack(knapsack_cons), -1.0)
    assert m.isEQ(m.getDualsolKnapsack(knapsack_cons), m.getDualsolKnapsack(transformed))


def test_cons_knapsack_dualfarkas_on_original_constraint():
    m = _lp_only_model()
    x = m.addVar(vtype="B")
    y = m.addVar(vtype="B")
    knapsack_cons = m.addConsKnapsack([x, y], [1, 1], 1)
    m.addCons(x + y >= 2)
    m.optimize()

    assert m.getStatus() == "infeasible"
    transformed = m.getTransformedCons(knapsack_cons)
    assert not m.isZero(m.getDualfarkasKnapsack(knapsack_cons))
    assert m.isEQ(m.getDualfarkasKnapsack(knapsack_cons), m.getDualfarkasKnapsack(transformed))


def test_getVarsAnd_rejects_other_constraint_types():
    m = Model()
    x = m.addVar(vtype="B")
    linear_cons = m.addCons(x <= 1)

    with pytest.raises(AssertionError):
        m.getVarsAnd(linear_cons)


def test_cons_cumulative():
    """Three jobs on a resource with capacity 3 must not overlap in demand.

    Job 1: duration 3, demand 2
    Job 2: duration 2, demand 3
    Job 3: duration 2, demand 1

    Jobs 2 and 3 cannot run together (demand 3+1 > 3). Minimizing the sum of
    start times yields start1=0, start2=3, start3=0.
    """
    m = Model()
    start1 = m.addVar("start1", vtype="I", lb=0, ub=10, obj=1)
    start2 = m.addVar("start2", vtype="I", lb=0, ub=10, obj=1)
    start3 = m.addVar("start3", vtype="I", lb=0, ub=10, obj=1)
    durations = [3, 2, 2]
    demands = [2, 3, 1]
    capacity = 3

    cumulative_cons = m.addConsCumulative([start1, start2, start3], durations, demands, capacity)
    assert cumulative_cons.getConshdlrName() == "cumulative"
    assert cumulative_cons.isCumulative()

    assert m.getConsNVars(cumulative_cons) == 3
    assert m.getConsVars(cumulative_cons) == [start1, start2, start3]

    m.setObjective(start1 + start2 + start3, "minimize")
    m.optimize()

    assert m.isEQ(m.getVal(start1), 0)
    assert m.isEQ(m.getVal(start2), 3)
    assert m.isEQ(m.getVal(start3), 0)
    assert m.isEQ(m.getObjVal(), 3)

def test_addConsLinear():
    m = Model()
    x = m.addVar("x", lb=0, ub=2, obj=-1)
    y = m.addVar("y", lb=0, ub=4, obj=-1)
    z = m.addVar("z", lb=0, ub=5, obj=2)

    c1 = m.addConsLinear([x, y], [2, 1], rhs=5, name="c1")
    c2 = m.addConsLinear((x, z), (1.0, 4.0), lhs=1, rhs=5)
    c3 = m.addConsLinear([y], [1], lhs=1)
    assert c1.getConshdlrName() == "linear"
    assert c1.name == "c1"
    assert m.getValsLinear(c1) == {'x': 2, 'y': 1}
    assert m.getValsLinear(c2) == {'x': 1, 'z': 4}
    assert (m.getLhs(c1), m.getRhs(c1)) == (-m.infinity(), 5)
    assert (m.getLhs(c2), m.getRhs(c2)) == (1, 5)
    assert (m.getLhs(c3), m.getRhs(c3)) == (1, m.infinity())
    assert m.getConss() == [c1, c2, c3]

    m.optimize()
    assert m.getObjVal() == -4.25
    assert m.getActivity(c1, m.getBestSol()) == 5

    with pytest.raises(ValueError):
        m.addConsLinear([x, y], [1])
    with pytest.raises(TypeError):
        m.addConsLinear([x, 1], [1, 1])

def test_getValsLinear():
    m = Model()
    x = m.addVar("x", lb=0, ub=2, obj=-1)
    y = m.addVar("y", lb=0, ub=4, obj=0)
    z = m.addVar("z", lb=0, ub=5, obj=2)
    
    c1 = m.addCons(2*x + y <= 5)
    c2 = m.addCons(x + 4*z <= 5)
    assert m.getValsLinear(c1) == {'x': 2, 'y': 1}

    m.optimize() # just to check if constraint transformation matters

    assert m.getValsLinear(c2) == {'x': 1, 'z': 4}


def test_getRowLinear_for_linear_constraints():
    class RowAddedEvent(Eventhdlr):
        def __init__(self, cons):
            super().__init__()
            self.cons_by_name = {con.name: con for con in cons}
            self.matched = {con: False for con in cons}

        def eventinit(self):
            self.model.catchEvent(SCIP_EVENTTYPE.ROWADDEDLP, self)

        def eventexit(self):
            self.model.dropEvent(SCIP_EVENTTYPE.ROWADDEDLP, self)

        def eventexec(self, event):
            row = event.getRow()
            con = self.cons_by_name[row.name]

            trans_con = self.model.getTransformedCons(con)
            row_from_con = self.model.getRowLinear(trans_con)

            assert isinstance(row_from_con, Row)
            assert row == row_from_con
            assert row.getNNonz() == row_from_con.getNNonz()
            assert row.getVals() == row_from_con.getVals()
            assert row.getRhs() == row_from_con.getRhs()
            assert row.getLhs() == row_from_con.getLhs()
            self.matched[con] = True

    m = Model()
    x = m.addVar("x", lb=0, ub=10)
    y = m.addVar("y", lb=0, ub=10)
    z = m.addVar("z", lb=0, ub=10)

    m.setObjective(x + 2 * y + 3 * z, "maximize")
    con_1 = m.addCons(x + y <= 5)
    con_2 = m.addCons(2 * x + 3 * y - z <= 12)
    con_3 = m.addCons(x - y <= 2)
    cons = [con_1, con_2, con_3]

    hdlr = RowAddedEvent(cons)
    m.includeEventhdlr(hdlr, "rowadded", "row added to LP")

    # turn off presolve to ensure that the constraints are not removed or modified before the LP is created
    m.setPresolve(SCIP_PARAMSETTING.OFF)
    m.optimize()

    for con in cons:
        assert con.isLinear()
    assert all(hdlr.matched.values()), "Not all constraints matched the added rows in the LP"


def test_getRowLinear_for_nonlinear_constraints():
    m = Model()
    x = m.addVar("x", lb=0, ub=2)
    y = m.addVar("y", lb=0, ub=4)

    con_1 = m.addCons(x * y + 3 * y <= 5)
    con_2 = m.addCons(x**2 + y**2 <= 10)

    assert con_1.isNonlinear()
    assert con_2.isNonlinear()
    with pytest.raises(Warning):
        m.getRowLinear(con_1)
    with pytest.raises(Warning):
        m.getRowLinear(con_2)


@pytest.mark.parametrize("weights, capacity", [([2, 2.9], 4), ([2, 2], 4.5)])
def test_knapsack_fractional_values(weights, capacity):
    m = Model()
    x = [m.addVar(vtype="B") for _ in range(2)]
    with pytest.raises(ValueError):
        m.addConsKnapsack(x, weights, capacity)
    assert m.getNConss() == 0


def test_knapsack_change_fractional_values():
    m = Model()
    x = [m.addVar(vtype="B") for _ in range(3)]
    c = m.addConsKnapsack(x[:2], [2, 2], 4)
    with pytest.raises(ValueError):
        m.addCoefKnapsack(c, x[2], 1.5)
    with pytest.raises(ValueError):
        m.addConsCoeff(c, x[2], 1.5)
    with pytest.raises(ValueError):
        m.chgCapacityKnapsack(c, 3.5)
    assert m.getWeightsKnapsack(c) == {"x1": 2, "x2": 2}
    assert m.getCapacityKnapsack(c) == 4


def test_knapsack_integral_floats():
    m = Model()
    x = [m.addVar(vtype="B") for _ in range(3)]
    # 0.29 * 100 is 28.999999999999996
    c = m.addConsKnapsack(x[:2], [np.float64(2), 0.29 * 100], np.int64(40))
    m.addCoefKnapsack(c, x[2], 2.0**62)
    assert m.getWeightsKnapsack(c) == {"x1": 2, "x2": 29, "x3": 2**62}
    m.chgCapacityKnapsack(c, 30.0)
    assert m.getCapacityKnapsack(c) == 30
    m.chgCapacityKnapsack(c, 2**62 + 1)
    assert m.getCapacityKnapsack(c) == 2**62 + 1


def test_knapsack_without_limit():
    m = Model()
    m.hideOutput()
    x = [m.addVar(vtype="B", obj=-1) for _ in range(3)]
    c = m.addConsKnapsack(x, [2, 2, 2], 4)
    m.chgCapacityKnapsack(c, None)
    m.optimize()
    assert m.getStatus() == "optimal"
    assert m.isEQ(m.getObjVal(), -3)


@pytest.mark.parametrize(
    "durations, demands, capacity",
    [([2.5, 2], [1, 1], 1), ([2, 2], [1, 1.5], 1), ([2, 2], [1, 1], 1.5)],
)
def test_cumulative_fractional_values(durations, demands, capacity):
    m = Model()
    x = [m.addVar(vtype="I", ub=10) for _ in range(2)]
    with pytest.raises(ValueError):
        m.addConsCumulative(x, durations, demands, capacity)
    m.addConsCumulative(x, [2.0, 2], [1.0, 1], 1.0)
