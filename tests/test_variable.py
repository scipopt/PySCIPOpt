import pytest

from pyscipopt import Model, quicksum, sqrt
from pyscipopt.scip import (
    CONST,
    Constant,
    Expr,
    ExprCons,
    ExprLike,
    GenExpr,
    Term,
    Variable,
)


@pytest.fixture
def model():
    """Tests for the M4 semantics: Variable is an ExprLike, not an Expr."""
    m = Model()
    m.hideOutput()
    x = m.addVar(name="x", lb=0, ub=10)
    y = m.addVar(name="y", lb=0, ub=10)
    return m, x, y


def test_isinstance_semantics(model):
    _, x, _ = model
    assert isinstance(x, ExprLike)
    assert not isinstance(x, Expr)
    assert isinstance(x, Variable)

    expr = x + 1
    assert isinstance(expr, Expr)
    assert not isinstance(expr, Variable)

    gen = sqrt(x)
    assert isinstance(gen, GenExpr)
    assert isinstance(gen, ExprLike)


def test_add_variables(model):
    _, x, y = model
    expr = x + y
    assert isinstance(expr, Expr)
    assert len(expr.terms) == 2
    assert expr[x] == 1.0
    assert expr[y] == 1.0
    assert expr[CONST] == 0.0


def test_multiply_variable_with_itself(model):
    _, x, _ = model
    square = x * x
    assert isinstance(square, Expr)
    assert len(square.terms) == 1
    assert square[Term(x) * Term(x)] == 1.0
    assert square[x] == 0.0


def test_subtract_variable_from_itself(model):
    _, x, _ = model
    diff = x - x
    assert isinstance(diff, Expr)
    assert diff[x] == 0.0
    assert diff[CONST] == 0.0

    # Normalization through ExprCons drops the zero coefficient.
    cons = ExprCons(diff, lhs=0.0)
    assert cons.expr.terms == {}


def test_quicksum_matches_addition(model):
    _, x, y = model
    quick = quicksum([x, y])
    added = x + y
    assert isinstance(quick, Expr)
    # quicksum starts from an Expr carrying an explicit zero constant term,
    # so compare the coefficients instead of the raw dict.
    assert quick[CONST] == added[CONST]
    assert len(quick.terms) - 1 == len(added.terms)
    for var in (x, y):
        assert quick[var] == added[var]


def test_operations_do_not_mutate_variable_view(model):
    _, x, y = model
    _ = x + y
    _ = 2 * x
    _ = quicksum([x, y])
    # x still represents exactly the variable term x
    assert str(x) == "x"
    assert x[x] == 1.0
    assert x[y] == 0.0


def test_direct_instantiation_is_rejected():
    # A Variable must be backed by a SCIP_VAR*, so it can only come from a Model.
    with pytest.raises(TypeError, match="cannot create 'Variable' instances"):
        Variable()


def test_degree_and_membership(model):
    _, x, y = model
    assert x.degree() == 1.0

    expr = 2 * x + 3 * y
    assert x in expr
    assert y in expr
    assert x not in (y + 1)
    assert set(expr) == {Term(x), Term(y)}


def test_chgReoptObjective_with_variable(model):
    m, x, y = model
    m.enableReoptimization()
    m.addCons(x + y <= 15)
    m.setObjective(x + y, sense="maximize")
    m.optimize()
    assert m.getObjVal() == pytest.approx(15.0)

    m.freeReoptSolve()
    # Regression: Variable used to be an Expr with a .terms attribute.
    m.chgReoptObjective(x, sense="maximize")
    m.optimize()
    assert m.getVal(x) == pytest.approx(10.0)


class _VariableOnlyOperand:
    """Right operand that accepts Variable but rejects its Expr view.

    Guards the reflected-dispatch contract: when ExprLike.__add__ (resp.
    __mul__/__truediv__) answers NotImplemented, Python must retry with the
    original Variable, not with the erased Expr view returned by as_expr().
    """

    def __init__(self, tag):
        self.tag = tag

    def __radd__(self, other):
        if isinstance(other, Variable):
            return ("radd", other)
        return NotImplemented

    def __rmul__(self, other):
        if isinstance(other, Variable):
            return ("rmul", other)
        return NotImplemented

    def __rtruediv__(self, other):
        if isinstance(other, Variable):
            return ("rtruediv", other)
        return NotImplemented


def test_reflected_add_dispatch_keeps_variable(model):
    _, x, _ = model
    operand = _VariableOnlyOperand("add")
    result = x + operand
    assert result == ("radd", x)
    assert result[1] is x


def test_reflected_mul_dispatch_keeps_variable(model):
    _, x, _ = model
    operand = _VariableOnlyOperand("mul")
    result = x * operand
    assert result == ("rmul", x)
    assert result[1] is x


def test_reflected_truediv_dispatch_keeps_variable(model):
    _, x, _ = model
    operand = _VariableOnlyOperand("truediv")
    result = x / operand
    assert result == ("rtruediv", x)
    assert result[1] is x


def test_pow_with_modulo(model):
    _, x, _ = model
    # Python's ternary pow() ignores the modulus for expressions, as before.
    for target in (x, x + 1, sqrt(x)):
        assert type(pow(target, 2, 3)) is type(pow(target, 2))
        assert type(pow(target, 3, 5)) is type(pow(target, 3))
    assert type(pow(2, x, 3)).__name__ == "ExpExpr"
    assert type(pow(2, x + 1, 3)).__name__ == "ExpExpr"
    assert type(pow(2, sqrt(x), 3)).__name__ == "ExpExpr"


def test_pow_dispatch(model):
    _, x, _ = model
    assert isinstance(x**2, Expr)
    assert isinstance(x**0.5, GenExpr)
    assert isinstance(sqrt(x) ** 2, GenExpr)
    with pytest.raises(NotImplementedError):
        sqrt(x) ** (x + 1)
    with pytest.raises(TypeError):
        "2" ** x
    with pytest.raises(ValueError):
        (-2) ** x


def test_rtruediv_rejects_incompatible(model):
    _, x, _ = model
    for target in (x, x + 1, sqrt(x)):
        with pytest.raises(TypeError):
            "y" / target


def test_iadd_rebinds_variable_without_mutating_it(model):
    _, x, y = model
    alias = x
    alias += y
    assert isinstance(alias, Expr)
    # Removing Variable.__iadd__ keeps += a rebinding operation: x unchanged.
    assert x[x] == 1.0
    assert x[y] == 0.0


def test_pow_zero_and_one(model):
    _, x, y = model
    # Integer powers of Variable/Expr stay in the polynomial path.
    assert x ** 0 == 1 and type(x ** 0) is int
    assert (x + y) ** 0 == 1 and type((x + y) ** 0) is int
    # x ** 1 and expr ** 1 must return independent Expr copies.
    x1 = x ** 1
    expr = x + y
    e1 = expr ** 1
    assert type(x1) is Expr and type(e1) is Expr
    assert x1 is not x and e1 is not expr
    assert e1[x] == 1.0 and e1[y] == 1.0
    x1 += y
    assert x[x] == 1.0 and x[y] == 0.0
    e1 += y
    assert expr[x] == 1.0 and expr[y] == 1.0
    assert e1[x] == 1.0 and e1[y] == 2.0
    # General integer powers are unchanged.
    assert ((x + y) ** 2).terms == (x * x + 2 * x * y + y * y).terms
    assert type((x + 1) ** 3) is Expr

def test_constant_pow_stays_real_for_integral_exponents():
    # Cython's C double ** double goes through complex power and can produce a
    # tiny imaginary part; Constant powers must keep real Python float semantics.
    assert type(Constant(-2.0) ** 5) is Constant
    assert (Constant(-2.0) ** 5).number == -32.0
    assert (Constant(-2.0) ** 10).number == 1024.0
    assert (Constant(-2.0) ** Constant(5.0)).number == -32.0
    with pytest.raises(ValueError, match="math domain error"):
        Constant(-2.0) ** 2.5
    with pytest.raises(ZeroDivisionError):
        Constant(0.0) ** -1
