import operator
from time import time
from timeit import timeit

import numpy as np
import pytest

from pyscipopt import (
    Expr,
    ExprCons,
    MatrixConstraint,
    MatrixExpr,
    MatrixExprCons,
    MatrixVariable,
    Model,
    Variable,
    cos,
    exp,
    log,
    sin,
    sqrt,
)
from pyscipopt.scip import CONST, GenExpr


def test_catching_errors():
    m = Model()

    x = m.addVar()
    y = m.addMatrixVar(shape=(3, 3))
    rhs = np.ones((2, 1))

    # require ExprCons
    with pytest.raises(Exception):
        m.addCons(y <= 3)

    # require MatrixExprCons or ExprCons
    with pytest.raises(Exception):
        m.addMatrixCons(x)

    # test shape mismatch
    with pytest.raises(Exception):
        m.addMatrixCons(y <= rhs)


def test_add_matrixVar():
    m = Model()
    m.hideOutput()
    vtypes = np.ndarray((3, 3, 4), dtype=object)
    for i in range(3):
        for j in range(3):
            for k in range(4):
                if i == 0:
                    vtypes[i][j][k] = "C"
                elif i == 1:
                    vtypes[i][j][k] = "B"
                else:
                    vtypes[i][j][k] = "I"

    matrix_variable = m.addMatrixVar(shape=(3, 3, 4), name="", vtype=vtypes, ub=8.5, obj=1.0,
                                     lb=np.ndarray((3, 3, 4), dtype=object))

    assert (isinstance(matrix_variable, MatrixVariable))
    for i in range(3):
        for j in range(3):
            for k in range(4):
                if i == 0:
                    assert matrix_variable[i][j][k].vtype() == "CONTINUOUS"
                    assert m.isInfinity(-matrix_variable[i][j][k].getLbOriginal())
                    assert m.isEQ(matrix_variable[i][j][k].getUbOriginal(), 8.5)
                elif i == 1:
                    assert matrix_variable[i][j][k].vtype() == "BINARY"
                    assert m.isEQ(matrix_variable[i][j][k].getLbOriginal(), 0)
                    assert m.isEQ(matrix_variable[i][j][k].getUbOriginal(), 1)
                else:
                    assert matrix_variable[i][j][k].vtype() == "INTEGER"
                    assert m.isInfinity(-matrix_variable[i][j][k].getLbOriginal())
                    assert m.isEQ(matrix_variable[i][j][k].getUbOriginal(), 8.5)

                assert isinstance(matrix_variable[i][j][k], Variable)
                assert matrix_variable[i][j][k].name == f"x{i * 12 + j * 4 + k + 1}"

    sum_all_expr = matrix_variable.sum()
    m.setObjective(sum_all_expr, "maximize")
    m.addCons(sum_all_expr <= 1)
    assert m.getNVars() == 3 * 3 * 4

    m.optimize()

    assert m.getStatus() == "optimal"
    assert m.getObjVal() == 1

    sol = m.getBestSol()

    sol_matrix = sol[matrix_variable]
    assert sol_matrix.shape == (3, 3, 4)
    assert m.isEQ(sol_matrix.sum(), 1)


@pytest.mark.parametrize("shape", [3, (3,), np.int64(3)])
def test_addMatrixVar_1d_arrays(shape):
    m = Model()

    x = m.addMatrixVar(
        shape,
        name=np.array(["a", "b", "c"]),
        vtype=np.array(["C", "I", "B"]),
        lb=np.array([-1, 0, 1]),
        ub=np.array([1, 2, 1]),
        obj=np.array([3, 4, 5]),
    )

    assert x.shape == (3,)
    assert [var.name for var in x] == ["a", "b", "c"]
    assert [var.vtype() for var in x] == ["CONTINUOUS", "INTEGER", "BINARY"]
    assert [var.getLbOriginal() for var in x] == [-1, 0, 1]
    assert [var.getUbOriginal() for var in x] == [1, 2, 1]
    assert [var.getObj() for var in x] == [3, 4, 5]


def test_addMatrixVar_wrong_array_shape():
    m = Model()

    with pytest.raises(AssertionError):
        m.addMatrixVar(3, ub=np.array([1, 2]))


@pytest.mark.parametrize("vtype", ["CONTINUOUS", "BINARY", "INTEGER", "IMPLINT", "M"])
def test_addMatrixVar_vtype_names(vtype):
    m = Model()

    var = m.addVar(vtype=vtype)
    matrix_var = m.addMatrixVar((1,), vtype=vtype)[0]

    assert matrix_var.vtype() == var.vtype()


def test_addMatrixVar_rejects_misspelled_vtype():
    m = Model()

    with pytest.raises(Warning, match="unrecognized variable type"):
        m.addMatrixVar((1,), vtype="Binar")


def index_from_name(name: str) -> list:
    name = name[2:]
    return list(map(int, name.split("_")))


def test_expr_from_matrix_vars():
    m = Model()

    mvar = m.addMatrixVar(shape=(2, 2), vtype="B", name="A")
    mvar2 = m.addMatrixVar(shape=(2, 2), vtype="B", name="B")

    mvar_double = 2 * mvar
    assert isinstance(mvar_double, MatrixExpr)
    for expr in np.nditer(mvar_double, flags=["refs_ok"]):
        expr = expr.item()
        assert (isinstance(expr, Expr))
        assert expr.degree() == 1
        expr_list = list(expr.terms.items())
        assert len(expr_list) == 1
        first_term, coeff = expr_list[0]
        assert coeff == 2
        vars_in_term = list(first_term)
        first_var_in_term = vars_in_term[0]
        assert isinstance(first_var_in_term, Variable)
        assert first_var_in_term.vtype() == "BINARY"

    sum_expr = mvar + mvar2
    assert isinstance(sum_expr, MatrixExpr)
    for expr in np.nditer(sum_expr, flags=["refs_ok"]):
        expr = expr.item()
        assert (isinstance(expr, Expr))
        assert expr.degree() == 1
        expr_list = list(expr.terms.items())
        assert len(expr_list) == 2

    dot_expr = mvar * mvar2
    assert isinstance(dot_expr, MatrixExpr)
    for expr in np.nditer(dot_expr, flags=["refs_ok"]):
        expr = expr.item()
        assert (isinstance(expr, Expr))
        assert expr.degree() == 2
        expr_list = list(expr.terms.items())
        assert len(expr_list) == 1
        for term, coeff in expr_list:
            assert coeff == 1
            assert len(term) == 2
            vars_in_term = list(term)
            indices = [index_from_name(var.name) for var in vars_in_term]
            assert indices[0] == indices[1]

    mul_expr = mvar @ mvar2
    assert isinstance(mul_expr, MatrixExpr)
    for expr in np.nditer(mul_expr, flags=["refs_ok"]):
        expr = expr.item()
        assert (isinstance(expr, Expr))
        assert expr.degree() == 2
        expr_list = list(expr.terms.items())
        assert len(expr_list) == 2
        for term, coeff in expr_list:
            assert coeff == 1

            assert len(term) == 2

    power_3_expr = mvar ** 3
    assert isinstance(power_3_expr, MatrixExpr)
    for expr in np.nditer(power_3_expr, flags=["refs_ok"]):
        expr = expr.item()
        assert (isinstance(expr, Expr))
        assert expr.degree() == 3
        expr_list = list(expr.terms.items())
        assert len(expr_list) == 1
        for term, coeff in expr_list:
            assert coeff == 1
            assert len(term) == 3

    power_3_mat_expr = np.linalg.matrix_power(mvar, 3)
    assert isinstance(power_3_expr, MatrixExpr)
    for expr in np.nditer(power_3_mat_expr, flags=["refs_ok"]):
        expr = expr.item()
        assert (isinstance(expr, Expr))
        assert expr.degree() == 3
        expr_list = list(expr.terms.items())
        for term, coeff in expr_list:
            assert len(term) == 3


def test_matrix_sum_error():
    m = Model()
    x = m.addMatrixVar((2, 3), "x", "I", ub=4)

    # test axis type
    with pytest.raises(TypeError):
        x.sum("0")

    # test axis value (out of range)
    with pytest.raises(ValueError):
        x.sum(2)

    # test axis value (out of range)
    with pytest.raises(ValueError):
        x.sum((-3,))

    # test axis value (duplicate)
    with pytest.raises(ValueError):
        x.sum((0, 0))


def test_matrix_sum_axis():
    # compare the result of summing matrix variable after optimization
    m = Model()

    # Return a array when axis isn't None
    res = m.addMatrixVar((3, 1)).sum(axis=0)
    assert isinstance(res, MatrixExpr) and res.shape == (1,)

    # compare the result of summing 2d array to a scalar with a scalar
    x = m.addMatrixVar((2, 3), "x", "I", ub=4)
    # `axis=tuple(range(x.ndim))` is `axis=None`
    m.addMatrixCons(x.sum(axis=tuple(range(x.ndim))) == 24)

    # compare the result of summing 2d array to 1d array
    y = m.addMatrixVar((2, 4), "y", "I", ub=4)
    m.addMatrixCons(x.sum(axis=1) == y.sum(axis=1))

    # compare the result of summing 3d array to a 2d array with a 2d array
    z = m.addMatrixVar((2, 3, 4), "z", "I", ub=4)
    m.addMatrixCons(z.sum(2) == x)
    m.addMatrixCons(z.sum(axis=1) == y)

    # to fix the element values
    m.addMatrixCons(z == np.ones((2, 3, 4)))

    m.setObjective(x.sum() + y.sum() + z.sum(tuple(range(z.ndim))), "maximize")
    m.optimize()

    assert (m.getVal(x) == np.full((2, 3), 4)).all().all()
    assert (m.getVal(y) == np.full((2, 4), 3)).all().all()


@pytest.mark.parametrize(
    "axis, keepdims",
    [
        (0, False),
        (0, True),
        (1, False),
        (1, True),
        ((0, 2), False),
        ((0, 2), True),
    ],
)
def test_matrix_sum_result(axis, keepdims):
    # directly compare the result of np.sum and MatrixExpr.sum
    _getVal = np.vectorize(lambda e: e[CONST])
    a = np.arange(6).reshape((1, 2, 3))

    np_res = a.sum(axis, keepdims=keepdims)
    scip_res = _getVal(a.view(MatrixExpr).sum(axis, keepdims=keepdims)).view(np.ndarray)
    assert (np_res == scip_res).all()
    assert np_res.shape == scip_res.shape


@pytest.mark.parametrize(
    "axis, keepdims, kwargs",
    [
        (None, False, {"initial": 5}),
        ((0, 2), True, {"initial": 5, "where": [[True], [False]]}),
        (1, False, {"where": np.arange(6).reshape((1, 2, 3)) % 2 == 0}),
        (0, True, {"where": False}),
    ],
)
def test_matrix_sum_initial_where(axis, keepdims, kwargs):
    _getVal = np.vectorize(lambda e: e[CONST])
    a = np.arange(1, 7).reshape((1, 2, 3))

    np_res = np.sum(a, axis=axis, keepdims=keepdims, **kwargs)
    scip_res = np.sum(a.view(MatrixExpr), axis=axis, keepdims=keepdims, **kwargs)
    scip_res = np.asarray(_getVal(scip_res))
    assert np.shape(np_res) == scip_res.shape
    assert (np_res == scip_res).all()


def test_matrix_sum_initial_expr():
    m = Model()
    x = m.addMatrixVar((2, 3))
    y = m.addVar()

    for initial in (y, 2 * y + 1, y * y):
        res = x.sum(axis=0, initial=initial)
        expected = x.sum(axis=0)
        assert np.shape(res) == np.shape(expected)
        for expr, without in zip(np.ravel(res), np.ravel(expected)):
            assert expr.terms == (without + initial).terms

    # nonlinear expressions
    res = x.sum(axis=0, initial=sqrt(y))
    assert all(isinstance(expr, GenExpr) for expr in np.ravel(res))

    with pytest.raises(ValueError, match="`initial` must be a scalar"):
        x.sum(axis=0, initial=x[0])


def test_matrix_sum_where_variables():
    m = Model()
    x = m.addMatrixVar(3, ub=1)

    m.setObjective(x.sum(where=[True, False, True]), "maximize")
    assert [v.getObj() for v in x] == [1, 0, 1]

    with pytest.raises(ValueError):
        x.sum(where=[True, False])


def test_matrix_sum_out():
    m = Model()
    x = m.addMatrixVar((2, 3))
    out = np.empty(3, dtype=object)

    np.sum(x, axis=0, out=out)
    for expr, expected in zip(out, x.sum(axis=0)):
        assert expr.terms == expected.terms

    # would be broadcast without the check
    with pytest.raises(ValueError, match="`out` has shape"):
        np.sum(x, axis=0, out=np.empty((5, 3), dtype=object))


@pytest.mark.skip(reason="Performance test")
@pytest.mark.parametrize("n", [100])
def test_matrix_sum_axis_is_none_performance(n):
    model = Model()
    x = model.addMatrixVar((n, n))

    number = 5
    # Optimized sum via `quicksum`
    matrix = timeit(lambda: x.sum(), number=number) / number
    # Original sum via `np.ndarray.sum`
    orig = timeit(lambda: x.view(np.ndarray).sum(), number=number) / number

    assert model.isGE(orig * 1.25, matrix)


@pytest.mark.skip(reason="Performance test")
@pytest.mark.parametrize("n", [100])
def test_matrix_sum_axis_not_none_performance(n):
    model = Model()
    x = model.addMatrixVar((n, n))

    number = 5
    # Optimized sum via `quicksum`
    matrix = timeit(lambda: x.sum(axis=0), number=number) / number
    # Original sum via `np.ndarray.sum`
    orig = timeit(lambda: x.view(np.ndarray).sum(axis=0), number=number) / number

    assert model.isGE(orig * 1.25, matrix)


@pytest.mark.skip(reason="Performance test")
@pytest.mark.parametrize("n", [100])
def test_matrix_mean_performance(n):
    model = Model()
    x = model.addMatrixVar((n, n))

    number = 5
    # Original mean via `np.ndarray.mean`
    matrix = timeit(lambda: x.mean(axis=0), number=number) / number
    # Optimized mean via `quicksum`
    orig = timeit(lambda: x.view(np.ndarray).mean(axis=0), number=number) / number

    assert model.isGE(orig * 1.25, matrix)


def test_matrix_mean():
    model = Model()
    x = model.addMatrixVar((2, 2))

    assert isinstance(x.mean(), Expr)
    assert isinstance(x.mean(1), MatrixExpr)


def test_matrix_mean_where():
    model = Model()
    x = model.addMatrixVar(3)

    model.setObjective(x.mean(where=[True, False, True]))
    assert [v.getObj() for v in x] == [0.5, 0, 0.5]


@pytest.mark.skip(reason="Performance test")
@pytest.mark.parametrize("n", [100])
def test_matrix_dot_performance(n):
    model = Model()
    x = model.addMatrixVar((n, n))
    a = np.vstack((np.zeros((n // 2, n)), np.ones((n // 2, n))))

    number = 5
    matrix = timeit(lambda: a @ x, number=number) / number
    orig = timeit(lambda: a @ x.view(np.ndarray), number=number) / number

    assert model.isGE(orig * 1.25, matrix)


def test_matrix_dot_value():
    model = Model()
    x = model.addMatrixVar(3, lb=[1, 2, 3], ub=[1, 2, 3])
    y = model.addMatrixVar((3, 2), lb=1, ub=1)
    model.optimize()

    assert model.getVal(np.ones(3) @ x) == 6
    assert (model.getVal(np.ones((2, 2, 3)) @ y) == np.full((2, 2, 2), 3)).all()


def test_add_cons_matrixVar():
    m = Model()
    matrix_variable = m.addMatrixVar(shape=(3, 3), vtype="B", name="A", obj=1)
    other_matrix_variable = m.addMatrixVar(shape=(3, 3), vtype="B", name="B")
    single_var = m.addVar(vtype="B", name="x")

    # all supported use cases
    c = matrix_variable <= np.ones((3, 3))
    assert isinstance(c, MatrixExprCons)
    d = matrix_variable <= 1
    assert isinstance(c, MatrixExprCons)
    for i in range(3):
        for j in range(3):
            expr_c = c[i][j].expr
            expr_d = d[i][j].expr
            assert isinstance(expr_c, Expr)
            assert isinstance(expr_d, Expr)
            assert m.isEQ(c[i][j]._rhs, 1)
            assert m.isEQ(d[i][j]._rhs, 1)
            for _, coeff in list(expr_c.terms.items()):
                assert m.isEQ(coeff, 1)
            for _, coeff in list(expr_d.terms.items()):
                assert m.isEQ(coeff, 1)
    c = matrix_variable <= other_matrix_variable
    assert isinstance(c, MatrixExprCons)
    c = matrix_variable <= single_var
    assert isinstance(c, MatrixExprCons)
    c = 1 <= matrix_variable
    assert isinstance(c, MatrixExprCons)
    c = np.ones((3, 3)) <= matrix_variable
    assert isinstance(c, MatrixExprCons)
    c = other_matrix_variable <= matrix_variable
    assert isinstance(c, MatrixExprCons)
    c = single_var <= matrix_variable
    assert isinstance(c, MatrixExprCons)
    c = single_var >= matrix_variable
    assert isinstance(c, MatrixExprCons)
    c = single_var == matrix_variable
    assert isinstance(c, MatrixExprCons)

    sum_expr = matrix_variable + single_var
    assert isinstance(sum_expr, MatrixExpr)
    sum_expr = single_var + matrix_variable
    assert isinstance(sum_expr, MatrixExpr)

    m.addMatrixCons(matrix_variable >= 1)

    log(matrix_variable)
    exp(matrix_variable)
    cos(matrix_variable)
    sin(matrix_variable)
    sqrt(matrix_variable)
    log(log(matrix_variable))
    log(log(matrix_variable)) <= 9

    m.addMatrixCons(matrix_variable <= other_matrix_variable)
    m.addMatrixCons(log(matrix_variable) <= other_matrix_variable)
    m.addMatrixCons(exp(matrix_variable) <= other_matrix_variable)
    m.addMatrixCons(sqrt(matrix_variable) <= other_matrix_variable)
    m.addMatrixCons(sin(matrix_variable) <= 37)
    m.addMatrixCons(cos(matrix_variable) <= other_matrix_variable)

    m.optimize()


def test_add_conss_matrixCons():
    m = Model()
    matrix_variable = m.addMatrixVar(shape=(2, 3, 4, 5), vtype="B", name="A", obj=1)

    conss = m.addConss(matrix_variable <= 2)

    assert len(conss) == 2 * 3 * 4 * 5
    assert m.getNConss() == 2 * 3 * 4 * 5


def test_correctness():
    m = Model()
    x = m.addMatrixVar(shape=(2, 2), vtype="I", name="x", obj=np.array([[5, 1], [4, 9]]), lb=np.array([[1, 2], [3, 4]]))
    y = m.addMatrixVar(shape=(2, 2), vtype="I", name="y", obj=np.array([[3, 4], [8, 3]]), lb=np.array([[5, 6], [7, 8]]))

    res = x * y
    m.addMatrixCons(res >= 15)
    m.optimize()

    assert np.array_equal(m.getVal(res), np.array([[15, 18], [21, 32]]))


def test_documentation():
    m = Model()
    shape = (2, 2)
    x = m.addMatrixVar(shape, vtype='C', name='x', ub=8)
    assert x[0][0].name == "x_0_0"
    assert x[0][1].name == "x_0_1"
    assert x[1][0].name == "x_1_0"
    assert x[1][1].name == "x_1_1"

    x = m.addMatrixVar(shape, vtype='C', name='x', ub=np.array([[5, 6], [2, 8]]))
    assert x[0][0].getUbGlobal() == 5
    assert x[0][1].getUbGlobal() == 6
    assert x[1][0].getUbGlobal() == 2
    assert x[1][1].getUbGlobal() == 8

    x = m.addMatrixVar(shape=(2, 2), vtype="B", name="x")
    y = m.addMatrixVar(shape=(2, 2), vtype="C", name="y", ub=5)
    z = m.addVar(vtype="C", name="z", ub=7)

    c1 = m.addMatrixCons(x + y <= z)
    c2 = m.addMatrixCons(exp(x) + sin(sqrt(y)) == z + y)
    e1 = x @ y
    c3 = m.addMatrixCons(y <= e1)
    c4 = m.addMatrixCons(e1 <= x)
    c4 = m.addCons(x.sum() <= 2)

    assert (isinstance(x, MatrixVariable))
    assert (isinstance(c1, MatrixConstraint))
    assert (isinstance(e1, MatrixExpr))

    x = m.addVar()
    matrix_x = m.addMatrixVar(shape=(2, 2))

    assert (x.vtype() == matrix_x[0][0].vtype())

    x = m.addMatrixVar(shape=(2, 2))
    assert (isinstance(x, MatrixVariable))
    assert (isinstance(x[0][0], Variable))
    cons = x <= 2
    assert (isinstance(cons, MatrixExprCons))
    assert (isinstance(cons[0][0], ExprCons))

def test_MatrixVariable_attributes():
    m = Model()
    x = m.addMatrixVar(shape=(2,2), vtype='C', name='x', ub=np.array([[5, 6], [2, 8]]), obj=1)
    assert x.vtype().tolist() == [['CONTINUOUS', 'CONTINUOUS'], ['CONTINUOUS', 'CONTINUOUS']]
    assert x.isInLP().tolist() == [[False, False], [False, False]]
    assert x.getIndex().tolist() == [[0, 1], [2, 3]]
    assert x.getLbGlobal().tolist() == [[0, 0], [0, 0]]
    assert x.getUbGlobal().tolist() == [[5, 6], [2, 8]]
    assert x.getObj().tolist() == [[1, 1], [1, 1]]
    m.setMaximize()
    m.optimize()
    assert x.getUbLocal().tolist() == [[5, 6], [2, 8]]
    assert x.getLbLocal().tolist() == [[5, 6], [2, 8]]
    assert x.getLPSol().tolist() == [[5, 6], [2, 8]]
    assert x.getAvgSol().tolist() == [[5, 6], [2, 8]]
    assert x.varMayRound().tolist() == [[True, True], [True, True]]


def test_matrix_var_may_round_direction():
    m = Model()
    x = m.addMatrixVar((2,), vtype="I")
    # downward rounding is blocked; upward rounding is allowed
    m.addVarLocks(x[0], nlocksdown=1, nlocksup=0)
    # downward rounding is allowed; upward rounding is blocked
    m.addVarLocks(x[1], nlocksdown=0, nlocksup=1)

    assert x.varMayRound().tolist() == [False, True]
    assert x.varMayRound("down").tolist() == [False, True]
    assert x.varMayRound("up").tolist() == [True, False]


@pytest.mark.skip(reason="Performance test")
def test_add_cons_performance():
    start_orig = time()
    m = Model()
    x = {}
    for i in range(1000):
        for j in range(100):
            x[(i, j)] = m.addVar(vtype="C", obj=1)

    for i in range(1000):
        for j in range(100):
            m.addCons(x[i, j] <= 1)

    end_orig = time()

    m = Model()
    start_matrix = time()
    x = m.addMatrixVar(shape=(1000, 100), vtype="C", obj=1)
    m.addMatrixCons(x <= 1)
    end_matrix = time()

    matrix_time = end_matrix - start_matrix
    orig_time = end_orig - start_orig

    assert m.isGT(orig_time, matrix_time)


def test_matrix_cons_indicator():
    m = Model()
    x = m.addMatrixVar((2, 3), vtype="I", ub=10)
    y = m.addMatrixVar(x.shape, vtype="I", ub=10)
    is_equal = m.addMatrixVar((1, 2), vtype="B")

    # shape of cons is not equal to shape of is_equal
    with pytest.raises(Exception):
        m.addMatrixConsIndicator(x >= y, is_equal)

    # require MatrixExprCons or ExprCons
    with pytest.raises(TypeError):
        m.addMatrixConsIndicator(x)

    # test MatrixExprCons
    for i in range(2):
        m.addMatrixConsIndicator(x[i] >= y[i], is_equal[0, i])
        m.addMatrixConsIndicator(x[i] <= y[i], is_equal[0, i])

        m.addMatrixConsIndicator(x[i] >= 5, is_equal[0, i])
        m.addMatrixConsIndicator(y[i] <= 5, is_equal[0, i])

    for i in range(3):
        m.addMatrixConsIndicator(x[:, i] >= y[:, i], is_equal[0])
        m.addMatrixConsIndicator(x[:, i] <= y[:, i], is_equal[0])

    # test ExprCons
    z = m.addVar(vtype="B")
    binvar = m.addVar(vtype="B")
    m.addMatrixConsIndicator(z >= 1, binvar, activeone=True)
    m.addMatrixConsIndicator(z <= 0, binvar, activeone=False)

    m.setObjective(is_equal.sum() + binvar, "maximize")
    m.optimize()

    assert m.getVal(is_equal).sum() == 2
    assert (m.getVal(x) == m.getVal(y)).all().all()
    assert (m.getVal(x) == np.array([[5, 5, 5], [5, 5, 5]])).all().all()
    assert m.getVal(z) == 1


def test_matrix_cons_disjunction():
    m = Model()
    x = m.addMatrixVar((2, 1), vtype="C", lb=-10, ub=2)
    y = m.addMatrixVar((2, 1), vtype="C", lb=-10, ub=5)

    # shape mismatch between MatrixExprCons entries
    b = m.addMatrixVar((3, 1), vtype="C")
    with pytest.raises(Exception):
        m.addMatrixConsDisjunction([x <= 1, b <= 1])

    # require MatrixExprCons or ExprCons in the list
    with pytest.raises(TypeError):
        m.addMatrixConsDisjunction([x])

    # MatrixExprCons -> elementwise MatrixConstraint
    o = m.addMatrixVar((2, 1), vtype="C")
    m.addMatrixCons(o <= x + y)
    cons = m.addMatrixConsDisjunction([x <= 1, x <= 0, y <= 0])
    assert isinstance(cons, MatrixConstraint)
    assert cons.shape == (2, 1)

    m.setObjective(o.sum(), "maximize")
    m.optimize()
    for i in range(2):
        # each row picks the (x<=1) option: x=1, y=5, o=6
        assert m.isEQ(m.getVal(o[i, 0]), 6)

    # ExprCons-only fallback returns a scalar Constraint
    m2 = Model()
    p = m2.addVar(vtype="C", lb=-10, ub=2)
    q = m2.addVar(vtype="C", lb=-10, ub=5)
    o2 = m2.addVar(vtype="C")
    m2.addCons(o2 <= p + q)
    m2.addMatrixConsDisjunction([p <= 1, p <= 0, q <= 0])
    m2.setObjective(o2, "maximize")
    m2.optimize()
    assert m2.isEQ(m2.getVal(o2), 6)


@pytest.mark.parametrize(
    "switch_cost, expected_switch, expected_starts",
    [
        pytest.param(1, 1, [0, 4, 8, 12], id="broadcast-switch"),
        pytest.param(3, 0, [2, 6, 10, 14], id="avoid-reserved-slots"),
    ],
)
def test_matrix_disjunction_scalar_broadcast(switch_cost, expected_switch, expected_starts):
    """Minimize the initial delay plus the cost of switching channels.

    Four transmissions are spaced four slots apart. They can switch together
    to a free channel and start immediately, or delay the whole schedule by
    up to three slots to avoid reserved slots on the original channel.
    """
    m = Model()
    m.hideOutput()
    starts = m.addMatrixVar(4, vtype="I")
    switch = m.addVar(vtype="B")

    m.addMatrixCons(starts[1:] == starts[:-1] + 4)
    m.addCons(starts[0] <= 3 * (1 - switch))

    # At cost 1, the scalar switch must bypass conflicts at both slots 0 and 12.
    # At cost 3, delaying by 2 is cheaper. The third transmission must go
    # before its reserved slot (10 < 11) and the others must go after theirs.
    reserved = np.array([0, 5, 11, 12])
    m.addMatrixConsDisjunction([switch == 1, starts <= reserved - 1, starts >= reserved + 1])
    m.setObjective(starts[0] + switch_cost * switch)
    m.optimize()

    assert m.getStatus() == "optimal"
    assert m.isEQ(m.getObjVal(), min(switch_cost, 2))
    assert m.isEQ(m.getVal(switch), expected_switch)
    assert np.allclose(m.getVal(starts), expected_starts)


def test_matrix_compare_with_expr():
    m = Model()
    var = m.addVar(vtype="B", ub=0)

    # test "<=" and ">=" operator
    x = m.addMatrixVar(3)
    m.addMatrixCons(x <= var + 1)
    m.addMatrixCons(x >= var + 1)

    # test "==" operator
    y = m.addMatrixVar(3)
    m.addMatrixCons(y == var + 1)

    m.setObjective(x.sum() + y.sum())
    m.optimize()

    assert (m.getVal(x) == np.ones(3)).all()
    assert (m.getVal(y) == np.ones(3)).all()


def test_ranged_matrix_cons_with_expr():
    m = Model()
    x = m.addMatrixVar(3)
    var = m.addVar(vtype="B", ub=0)

    # test MatrixExprCons vs Variable
    with pytest.raises(TypeError):
        m.addMatrixCons((x <= 1) >= var)

    # test "==" operator
    with pytest.raises(NotImplementedError):
        m.addMatrixCons((x <= 1) == 1)

    # test "<=" and ">=" operator
    m.addMatrixCons((x <= 1) >= 1)

    m.setObjective(x.sum())
    m.optimize()

    assert (m.getVal(x) == np.ones(3)).all()


_binop_model = Model()

def var():
    return _binop_model.addVar()

def genexpr():
    return _binop_model.addVar() ** 0.6

def matvar():
    return _binop_model.addMatrixVar((1,))

@pytest.mark.parametrize("right", [var(), genexpr(), matvar()], ids=["var", "genexpr", "matvar"])
@pytest.mark.parametrize("left", [var(), genexpr(), matvar()], ids=["var", "genexpr", "matvar"])
@pytest.mark.parametrize("op", [operator.add, operator.sub, operator.mul, operator.truediv])
def test_binop(op, left, right):
    res = op(left, right)
    assert isinstance(res, (Expr, GenExpr, MatrixExpr))


def test_matrix_matmul_return_type():
    # test #1058, require returning type is MatrixExpr not MatrixVariable
    m = Model()

    # test 1D @ 1D → 0D
    x = m.addMatrixVar(3)
    assert type(np.ones(3) @ x) is Expr

    # test 1D @ 1D → 2D
    assert type(x[:, None] @ x[None, :]) is MatrixExpr

    # test 2D @ 2D → 2D
    y = m.addMatrixVar((2, 3))
    z = m.addMatrixVar((3, 4))
    assert type(y @ z) is MatrixExpr

    # test ND @ 2D → ND
    assert type(np.ones((2, 4, 3)) @ z) is MatrixExpr


def test_matrix_matmul_zero_row():
    m = Model()
    m.hideOutput()
    x = m.addMatrixVar(3, ub=5)
    a = np.array([[1, 2, 3], [0, 0, 0]])

    for expr in (a @ x, x @ a.T):
        assert type(expr) is MatrixExpr
        assert all(type(i) is Expr for i in expr)
    assert type(np.zeros(3) @ x) is Expr

    # the all-zero row is a redundant constraint here
    m.addMatrixCons(a @ x <= np.array([6, 1]))
    m.setObjective(x.sum(), "maximize")
    m.optimize()
    assert m.getStatus() == "optimal"
    assert m.isEQ(m.getObjVal(), 5.5)
    assert np.allclose(m.getVal(a @ x), [6, 0])


def test_matrix_matmul_zero_row_infeasible():
    m = Model()
    m.hideOutput()
    x = m.addMatrixVar(3, ub=5)

    m.addMatrixCons(np.zeros((2, 3)) @ x >= 1)
    m.optimize()
    assert m.getStatus() == "infeasible"


def test_matrix_sum_return_type():
    # test #1117, require returning type is MatrixExpr not MatrixVariable
    m = Model()

    x = m.addMatrixVar((3, 2))
    assert type(x.sum(axis=1)) is MatrixExpr


def test_broadcast():
    # test #1065
    m = Model()
    x = m.addMatrixVar((2, 3), ub=10)

    m.addMatrixCons(x == np.zeros((2, 1)))

    m.setObjective(x.sum(), "maximize")
    m.optimize()

    assert (m.getVal(x) == np.zeros((2, 3))).all()


def test_evaluate():
    m = Model()
    x = m.addMatrixVar((1, 1), lb=1, ub=1)
    m.optimize()

    assert type(m.getVal(x)) is np.ndarray
    assert m.getVal(x).sum() == 1
