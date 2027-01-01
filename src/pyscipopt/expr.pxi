##@file expr.pxi
#@brief In this file we implemenet the handling of expressions
#@details @anchor ExprDetails <pre> We have two types of expressions: Expr and GenExpr.
# The Expr can only handle polynomial expressions.
# In addition, one can recover easily information from them.
# A polynomial is a dictionary between `terms` and coefficients.
# A `term` is a tuple of variables
# For examples, 2*x*x*y*z - 1.3 x*y*y + 1 is stored as a
# {Term(x,x,y,z) : 2, Term(x,y,y) : -1.3, Term() : 1}
# (the keys above are reprs: a Term holds a single variable, and multi-variable
#  terms are produced by multiplying Terms, e.g. Term(x) * Term(x) * Term(y))
# Addition of common terms and expansion of exponents occur automatically.
# Given the way `Expr`s are stored, it is easy to access the terms: e.g.
# expr = 2*x*x*y*z - 1.3 x*y*y + 1
# expr[Term(x) * Term(x) * Term(y) * Term(z)] returns 1.3
# expr[Term(x)] returns 0.0
#
# On the other hand, when dealing with expressions more general than polynomials,
# that is, absolute values, exp, log, sqrt or any general exponent, we use GenExpr.
# GenExpr stores expression trees in a rudimentary way.
# Basically, it stores the operator and the list of children.
# We have different types of general expressions that in addition
# to the operation and list of children stores
# SumExpr: coefficients and constant
# ProdExpr: constant
# Constant: constant
# VarExpr: variable
# PowExpr: exponent
# UnaryExpr: nothing
# We do not provide any way of accessing the internal information of the expression tree,
# nor we simplify common terms or do any other type of simplification.
# The `GenExpr` is pass as is to SCIP and SCIP will do what it see fits during presolving.
#
# TODO: All this is very complicated, so we might wanna unify Expr and GenExpr.
# Maybe when consexpr is released it makes sense to revisit this.
# TODO: We have to think about the operations that we define: __isub__, __add__, etc
# and when to copy expressions and when to not copy them.
# For example: when creating a ExprCons from an Expr expr, we store the expression expr
# and then we normalize. When doing the normalization, we do
# ```
# c = self.expr[CONST]
# self.expr -= c
# ```
# which should, in princple, modify the expr. However, since we do not implement __isub__, __sub__
# gets called (I guess) and so a copy is returned.
# Modifying the expression directly would be a bug, given that the expression might be re-used by the user. </pre>
import warnings
from typing import TYPE_CHECKING, Literal, Optional, Union

import numpy as np

from cpython.dict cimport PyDict_Next, PyDict_GetItem
from cpython.float cimport PyFloat_Check
from cpython.long cimport PyLong_Check
from cpython.number cimport PyNumber_Check
from cpython.object cimport Py_LE, Py_EQ, Py_GE, Py_TYPE
from cpython.ref cimport PyObject
from cpython.tuple cimport PyTuple_GET_ITEM, PyTuple_GET_SIZE
from libc.math cimport cos as c_cos
from libc.math cimport exp as c_exp
from libc.math cimport fabs as c_fabs
from libc.math cimport floor as c_floor
from libc.math cimport log as c_log
from libc.math cimport pow as c_pow
from libc.math cimport sqrt as c_sqrt
from libc.math cimport sin as c_sin
from libc.math cimport INFINITY

cimport numpy as cnp
from pyscipopt.scip cimport Variable, Solution


if TYPE_CHECKING:
    double = float


cdef class Term:
    """This is a monomial term.

    A Term holds a single variable; ``Term()`` (or ``Term(None)``) is the
    constant term. Multi-variable terms are produced by multiplying Terms.
    """

    cdef readonly tuple vartuple
    cdef Py_ssize_t hashval

    def __init__(self, Variable var=None):
        if var is None:
            # The constant term
            self.vartuple = ()
            self.hashval = <Py_ssize_t>hash(self.vartuple)
        else:
            # Avoid sorting single variable
            self.vartuple = (var,)
            self.hashval = <Py_ssize_t>hash((var.ptr(),))

    def __getitem__(self, idx):
        return self.vartuple[idx]

    def __hash__(self) -> Py_ssize_t:
        return self.hashval

    def __eq__(self, other) -> bool:
        if other is self:
            return True
        if <type>Py_TYPE(other) is not Term:
            return False

        cdef Py_ssize_t n = PyTuple_GET_SIZE(self.vartuple)
        cdef Term _other = <Term>other
        if n != PyTuple_GET_SIZE(_other.vartuple) or self.hashval != _other.hashval:
            return False

        cdef Py_ssize_t i
        cdef Variable var1, var2
        for i in range(n):
            var1 = <Variable>PyTuple_GET_ITEM(self.vartuple, i)
            var2 = <Variable>PyTuple_GET_ITEM(_other.vartuple, i)
            if var1.ptr() != var2.ptr():
                return False
        return True

    def __len__(self):
        return PyTuple_GET_SIZE(self.vartuple)

    def __mul__(self, Term other):
        # NOTE: This merge algorithm requires a sorted `Term.vartuple`.
        # This should be ensured in the constructor of Term.
        cdef Py_ssize_t n1 = PyTuple_GET_SIZE(self.vartuple)
        cdef Py_ssize_t n2 = PyTuple_GET_SIZE(other.vartuple)
        if n1 == 0: return other
        if n2 == 0: return self

        cdef Py_ssize_t m = n1 + n2
        cdef list vartuple = [None] * m
        cdef list ptrs = [None] * m
        cdef Py_ssize_t i = 0, j = 0, k = 0
        cdef Variable var1, var2
        while i < n1 and j < n2:
            var1 = <Variable>PyTuple_GET_ITEM(self.vartuple, i)
            var2 = <Variable>PyTuple_GET_ITEM(other.vartuple, j)
            if var1.getIndex() <= var2.getIndex():
                vartuple[k] = var1
                ptrs[k] = var1.ptr()
                i += 1
            else:
                vartuple[k] = var2
                ptrs[k] = var2.ptr()
                j += 1
            k += 1
        while i < n1:
            var1 = <Variable>PyTuple_GET_ITEM(self.vartuple, i)
            vartuple[k] = var1
            ptrs[k] = var1.ptr()
            i += 1
            k += 1
        while j < n2:
            var2 = <Variable>PyTuple_GET_ITEM(other.vartuple, j)
            vartuple[k] = var2
            ptrs[k] = var2.ptr()
            j += 1
            k += 1

        cdef Term res = Term.__new__(Term)
        res.vartuple = tuple(vartuple)
        res.hashval = <Py_ssize_t>hash(tuple(ptrs))
        return res

    def __repr__(self) -> str:
        return 'Term(%s)' % ', '.join([str(v) for v in self.vartuple])

    cpdef double _evaluate(self, Solution sol) except *:
        cdef double res = 1.0
        cdef Py_ssize_t i, n = PyTuple_GET_SIZE(self.vartuple)
        cdef Variable var

        for i in range(n):
            var = <Variable>PyTuple_GET_ITEM(self.vartuple, i)
            res *= var._evaluate(sol)
            if res == 0:  # early stop
                return 0.0
        return res


CONST = Term()


# helper function
def buildGenExprObj(expr: Union[int, float, np.number, ExprLike]) -> GenExpr:
    """helper function to generate an object of type GenExpr"""
    if not _is_genexpr_compatible(expr):
        raise TypeError(f"unsupported type {type(expr).__name__!s}")

    if _is_number(expr):
        return Constant(expr)

    elif isinstance(expr, (Variable, Expr)):
        # loop over terms and create a sumexpr with the sum of each term
        # each term is either a variable (which gets transformed into varexpr)
        # or a product of variables (which gets tranformed into a prod)
        sumexpr = SumExpr()
        for vars, coef in (<ExprLike>expr).as_expr().terms.items():
            if len(vars) == 0:
                sumexpr += coef
            elif len(vars) == 1:
                varexpr = VarExpr(vars[0])
                sumexpr += coef * varexpr
            else:
                prodexpr = ProdExpr()
                for v in vars:
                    varexpr = VarExpr(v)
                    prodexpr *= varexpr
                sumexpr += coef * prodexpr
        return sumexpr

    return expr


cdef class ExprLike:

    def __array_ufunc__(
        self,
        ufunc: np.ufunc,
        method: Literal["__call__", "reduce", "reduceat", "accumulate", "outer", "at"],
        *args,
        **kwargs,
    ):
        if kwargs.get("out", None) is not None:
            raise TypeError(
                f"{self.__class__.__name__!s} doesn't support the 'out' parameter in __array_ufunc__"
            )

        if method == "__call__":
            if arrays := [a for a in args if isinstance(a, np.ndarray) and a.ndim >= 1]:
                if any(a.dtype.kind not in "fiub" for a in arrays):
                    return NotImplemented
                # If the np.ndarray is of numeric type, all arguments are converted to
                # MatrixExpr or MatrixGenExpr and then the ufunc is applied.
                return ufunc(*[_ensure_matrix(a) for a in args], **kwargs)

            # Convert `np.generic` and 0-dim `np.ndarray` to native Python types to stop
            # __array_ufunc__ recursion from `np.generic + MatrixExpr/Expr` or
            # `0-dim np.ndarray + MatrixExpr/Expr`.
            args = [
                a.item()
                if (
                    isinstance(a, np.generic)
                    or (isinstance(a, np.ndarray) and a.ndim == 0)
                )
                else a
                for a in args
            ]

            if ufunc is np.add:
                return args[0] + args[1]
            elif ufunc is np.subtract:
                return args[0] - args[1]
            elif ufunc is np.multiply:
                return args[0] * args[1]
            elif ufunc in {np.divide, np.true_divide}:
                return args[0] / args[1]
            elif ufunc is np.power:
                return args[0] ** args[1]
            elif ufunc is np.negative:
                return -args[0]
            elif ufunc is np.less_equal:
                return args[0] <= args[1]
            elif ufunc is np.greater_equal:
                return args[0] >= args[1]
            elif ufunc is np.equal:
                return args[0] == args[1]
            elif ufunc is np.absolute:
                return abs(args[0])
            elif ufunc is np.exp:
                return args[0].exp()
            elif ufunc is np.log:
                return args[0].log()
            elif ufunc is np.sqrt:
                return args[0].sqrt()
            elif ufunc is np.sin:
                return args[0].sin()
            elif ufunc is np.cos:
                return args[0].cos()

        return NotImplemented

    def __getitem__(self, key) -> float:
        if key is None:
            raise TypeError("index must be a Term or Variable, got None")
        if not isinstance(key, Term):
            try:
                key = Term(key)
            except TypeError:
                raise TypeError(
                    f"index must be a Term or Variable, got {type(key).__name__}"
                ) from None
        return self.as_expr().terms.get(key, 0.0)

    def __iter__(self):
        return iter(self.as_expr().terms)

    def __contains__(self, key) -> bool:
        if key is None:
            return False
        if not isinstance(key, Term):
            try:
                key = Term(key)
            except TypeError:
                return False
        return key in self.as_expr().terms

    def __add__(self, other, /):
        return _expr_add(self, other)

    def __radd__(self, other, /):
        return self + other

    def __sub__(self, other, /):
        return self + (-other)

    def __rsub__(self, other, /):
        return (-self) + other

    def __mul__(self, other, /):
        return _expr_mul(self, other)

    def __rmul__(self, other, /):
        return self * other

    def __truediv__(self, other, /):
        return _expr_truediv(self, other)

    def __rtruediv__(self, other, /) -> GenExpr:
        return buildGenExprObj(other) / self

    def __pow__(self, other, /):
        return self.as_expr() ** other

    def __rpow__(self, other, /):
        return other ** self.as_expr()

    def __richcmp__(self, other, int op):
        return _expr_richcmp(self, other, op)

    def __neg__(self, /) -> Union[Expr, GenExpr]:
        return self * -1.0

    def __pos__(self, /) -> ExprLike:
        return self.copy()

    def __abs__(self, /) -> AbsExpr:
        return AbsExpr(Operator.fabs, buildGenExprObj(self))

    def exp(self, /) -> ExpExpr:
        return ExpExpr(Operator.exp, buildGenExprObj(self))

    def log(self, /) -> LogExpr:
        return LogExpr(Operator.log, buildGenExprObj(self))

    def sqrt(self, /) -> SqrtExpr:
        return SqrtExpr(Operator.sqrt, buildGenExprObj(self))

    def sin(self, /) -> SinExpr:
        return SinExpr(Operator.sin, buildGenExprObj(self))

    def cos(self, /) -> CosExpr:
        return CosExpr(Operator.cos, buildGenExprObj(self))

    cpdef double degree(self) except? -1:
        cdef Expr expr = self.as_expr()
        cdef double deg = 0, res = 0
        cdef Term t
        for t in expr.terms:
            deg = len(t)
            if deg > res:
                res = deg
        return res

    cdef Expr as_expr(self):
        raise NotImplementedError(
            f"{self.__class__.__name__!s} need to implement as_expr() method"
        )

    cdef void normalize(self):
        self.as_expr().normalize()

    cpdef double _evaluate(self, Solution sol) except *:
        return self.as_expr()._evaluate(sol)

    cdef ExprLike copy(self, bint copy=True):
        raise NotImplementedError(
            f"{self.__class__.__name__!s} need to implement copy() method"
        )


##@details Polynomial expressions of variables with operator overloading. \n
#See also the @ref ExprDetails "description" in the expr.pxi. 
cdef class Expr(ExprLike):

    def __init__(self, terms=None):
        '''terms is a dict of variables to coefficients.

        CONST is used as key for the constant term.'''
        self.terms = {} if terms is None else terms

        if len(self.terms) == 0:
            self.terms[CONST] = 0.0

    def __iadd__(self, other, /):
        if not _is_expr_compatible(other):
            return NotImplemented

        if _is_number(other):
            self.terms[CONST] = self.terms.get(CONST, 0.0) + <double>other
        else:
            _to_dict(self, other, copy=False)

        return self

    def __rtruediv__(self, other, /) -> GenExpr:
        if not _is_expr_compatible(other):
            return NotImplemented
        return super().__rtruediv__(other)

    def __pow__(self, other, /):
        if float(other).is_integer() and other >= 0:
            exp = int(other)
        else: # need to transform to GenExpr
            return buildGenExprObj(self)**other

        res = 1
        for _ in range(exp):
            res *= self
        return res

    def __rpow__(self, other, /):
        """
        Implements base**x as scip.exp(x * scip.log(base)).
        Note: base must be positive.
        """
        if not _is_number(other):
            raise TypeError(f"Unsupported base type {type(other)} for exponentiation.")

        if (base := <double>other) <= 0.0:
            raise ValueError("Base of a**x must be positive, as expression is reformulated to scip.exp(x * scip.log(a)); got %g" % base)
        return (self * Constant(base).log()).exp()

    def __repr__(self) -> str:
        return 'Expr(%s)' % repr(self.terms)

    cdef Expr as_expr(self):
        return self

    cdef void normalize(self):
        '''remove terms with coefficient of 0'''
        self.terms =  {t:c for (t,c) in self.terms.items() if c != 0.0}

    cpdef double _evaluate(self, Solution sol) except *:
        cdef double res = 0
        cdef Py_ssize_t pos = <Py_ssize_t>0
        cdef PyObject* key_ptr
        cdef PyObject* val_ptr
        cdef Term term
        cdef double coef

        while PyDict_Next(self.terms, &pos, &key_ptr, &val_ptr):
            term = <Term>key_ptr
            coef = <double>(<object>val_ptr)
            res += coef * term._evaluate(sol)
        return res

    cdef Expr copy(self, bint copy=True):
        cdef object cls = <type>Py_TYPE(self)
        cdef Expr res = cls.__new__(cls)
        res.terms = self.terms.copy() if copy else self.terms
        return res


cdef class ExprCons:
    '''Constraints with a polynomial expressions and lower/upper bounds.'''

    cdef readonly ExprLike expr
    cdef readonly object _lhs
    cdef readonly object _rhs
    cdef double _constant

    def __init__(
        self,
        ExprLike expr not None,
        lhs: Optional[float]=None,
        rhs: Optional[float]=None,
    ):
        self.expr = expr
        self._lhs = lhs
        self._rhs = rhs
        assert not (lhs is None and rhs is None)
        self.normalize()
        assert not isinstance(self.expr, Variable), \
            "ExprCons.expr must be a plain Expr after normalize()"

    cdef void normalize(self):
        '''move constant terms in expression to bounds'''
        if isinstance(self.expr, (Variable, Expr)):
            c = self.expr[CONST]
            self._constant += c
            self.expr -= c
            assert self.expr[CONST] == 0.0
            (<ExprLike>self.expr).normalize()
        else:
            assert isinstance(self.expr, GenExpr)
            return

        if not self._lhs is None:
            self._lhs -= c
        if not self._rhs is None:
            self._rhs -= c

    def __richcmp__(self, other, op):
        '''turn it into a constraint'''
        if not _is_number(other):
            raise TypeError('Ranged ExprCons is not well defined!')

        if op == 1: # <=
            if not self._rhs is None:
                raise TypeError('ExprCons already has upper bound')
            assert not self._lhs is None

            return ExprCons(self.expr, lhs=self._lhs, rhs=float(other) - self._constant)
        elif op == 5: # >=
            if not self._lhs is None:
                raise TypeError('ExprCons already has lower bound')
            assert self._lhs is None
            assert not self._rhs is None

            return ExprCons(self.expr, lhs=float(other) - self._constant, rhs=self._rhs)
        else:
            raise NotImplementedError("Ranged ExprCons can only support with '<=' or '>='.")

    def __repr__(self) -> str:
        return 'ExprCons(%s, %s, %s)' % (self.expr, self._lhs, self._rhs)

    def __bool__(self):
        '''Make sure that equality of expressions is not asserted with =='''

        msg = """Can't evaluate constraints as booleans.

If you want to add a ranged constraint of the form
   lhs <= expression <= rhs
you have to use parenthesis to break the Python syntax for chained comparisons:
   lhs <= (expression <= rhs)
"""
        raise TypeError(msg)

def quicksum(termlist):
    '''add linear expressions and constants much faster than Python's sum
    by avoiding intermediate data structures and adding terms inplace
    '''
    result = Expr()
    for term in termlist:
        result += term
    return result

def quickprod(termlist):
    '''multiply linear expressions and constants by avoiding intermediate 
    data structures and multiplying terms inplace
    '''
    result = Expr() + 1
    for term in termlist:
        result *= term
    return result


class Op:
    """Deprecated internal operator enum; will be removed in the next release.

    Use type(expr) to check the expression type instead of this enum.
    """
    const = 'const'
    varidx = 'var'
    exp, log, sqrt, sin, cos = 'exp', 'log', 'sqrt', 'sin', 'cos'
    plus, minus, mul, div, power = '+', '-', '*', '/', '**'
    add = 'sum'
    prod = 'prod'
    fabs = 'abs'

Operator = Op()


##@details <pre> General expressions of variables with operator overloading.
#
#@note
#   - these expressions are not smart enough to identify equal terms
#   - in contrast to polynomial expressions, __getitem__ is not implemented
#     so expr[x] will generate an error instead of returning the coefficient of x </pre>
#
#See also the @ref ExprDetails "description" in the expr.pxi. 
cdef class GenExpr(ExprLike):

    cdef public _op
    cdef readonly list children

    def __init__(self): # do we need it
        ''' '''

    def __getitem__(self, _):
        raise TypeError(f"{self.__class__.__name__!s} cannot be indexed")

    def __iter__(self):
        raise TypeError(f"{self.__class__.__name__!s} cannot be iterated")

    def __contains__(self, _):
        raise TypeError(f"{self.__class__.__name__!s} cannot be used with 'in'")

    def __add__(self, other, /):
        if not _is_genexpr_compatible(other):
            return NotImplemented

        left = buildGenExprObj(self)
        right = buildGenExprObj(other)
        ans = SumExpr()

        # add left term
        if <type>Py_TYPE(left) is SumExpr:
            ans.children.extend(left.children)
            ans.constant += left.constant
        elif <type>Py_TYPE(left) is Constant:
            ans.constant += left.number
        else:
            ans.children.append(left)

        # add right term
        if <type>Py_TYPE(right) is SumExpr:
            ans.children.extend(right.children)
            ans.constant += right.constant
        elif <type>Py_TYPE(right) is Constant:
            ans.constant += right.number
        else:
            ans.children.append(right)

        return ans

    #def __iadd__(self, other):
    #''' in-place addition, i.e., expr += other '''
    #    assert isinstance(self, Expr)
    #    right = buildGenExprObj(other)
    #
    #    # transform self into sum
    #    if <type>Py_TYPE(self) is not SumExpr:
    #        newsum = SumExpr()
    #        if <type>Py_TYPE(self) is Constant:
    #            newsum.constant += self.number
    #        else:
    #            newsum.children.append(self.copy()) # TODO: what is copy?
    #        self = newsum
    #    # add right term
    #    if <type>Py_TYPE(right) is SumExpr:
    #        self.children.extend(right.children)
    #        self.constant += right.constant
    #    elif <type>Py_TYPE(right) is Constant:
    #        self.constant += right.number
    #    else:
    #        self.children.append(right)
    #    return self

    def __mul__(self, other, /):
        if not _is_genexpr_compatible(other):
            return NotImplemented

        left = buildGenExprObj(self)
        right = buildGenExprObj(other)
        ans = ProdExpr()

        # multiply left factor
        if <type>Py_TYPE(left) is ProdExpr:
            ans.children.extend(left.children)
            ans.constant *= left.constant
        elif <type>Py_TYPE(left) is Constant:
            ans.constant *= left.number
        else:
            ans.children.append(left)

        # multiply right factor
        if <type>Py_TYPE(right) is ProdExpr:
            ans.children.extend(right.children)
            ans.constant *= right.constant
        elif <type>Py_TYPE(right) is Constant:
            ans.constant *= right.number
        else:
            ans.children.append(right)

        return ans

    #def __imul__(self, other):
    #''' in-place multiplication, i.e., expr *= other '''
    #    assert isinstance(self, Expr)
    #    right = buildGenExprObj(other)
    #    # transform self into prod
    #    if <type>Py_TYPE(self) is not ProdExpr:
    #        newprod = ProdExpr()
    #        if <type>Py_TYPE(self) is Constant:
    #            newprod.constant *= self.number
    #        else:
    #            newprod.children.append(self.copy()) # TODO: what is copy?
    #        self = newprod
    #    # multiply right factor
    #    if <type>Py_TYPE(right) is ProdExpr:
    #        self.children.extend(right.children)
    #        self.constant *= right.constant
    #    elif <type>Py_TYPE(right) is Constant:
    #        self.constant *= right.number
    #    else:
    #        self.children.append(right)
    #    return self

    def __pow__(self, other, /):
        expo = buildGenExprObj(other)
        if <type>Py_TYPE(expo) is not Constant:
            raise NotImplementedError("exponents must be numbers")
        if <type>Py_TYPE(self) is Constant:
            return Constant(self.number**expo.number)
        ans = PowExpr()
        ans.children.append(self)
        ans.expo = expo.number

        return ans

    def __rpow__(self, other, /):
        """
        Implements base**x as scip.exp(x * scip.log(base)). 
        Note: base must be positive.
        """
        if not _is_number(other):
            raise TypeError(f"Unsupported base type {type(other)} for exponentiation.")

        if (base := <double>other) <= 0.0:
            raise ValueError("Base of a**x must be positive, as expression is reformulated to scip.exp(x * scip.log(a)); got %g" % base)
        return (self * Constant(base).log()).exp()

    #TODO: ipow, idiv, etc
    def __truediv__(self,other, /):
        if not _is_genexpr_compatible(other):
            return NotImplemented

        divisor = buildGenExprObj(other)
        # we can't divide by 0
        if <type>Py_TYPE(divisor) is Constant and divisor.number == 0.0:
            raise ZeroDivisionError("cannot divide by 0")
        return self * divisor**(-1)

    def __rtruediv__(self, other, /) -> GenExpr:
        if not _is_genexpr_compatible(other):
            return NotImplemented
        return super().__rtruediv__(other)

    cpdef double degree(self) except? -1:
        '''Note: none of these expressions should be polynomial'''
        return INFINITY

    def getOp(self):
        """returns operator of GenExpr

        .. deprecated:: 6.3.0
            This method is deprecated and will be removed in a future version, use
            `type(expr)` instead.
        """
        warnings.warn(
            "`GenExpr.getOp` is deprecated and will be removed in a future version, use "
            "`type(expr)` instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self._op

    cdef SCIP_EXPR* to_scip_expr(self, SCIP* scip) except *:
        raise NotImplementedError(
            f"{self.__class__.__name__!s} need to implement to_scip_expr() method"
        )

    cdef void normalize(self):
        ...

    cdef GenExpr copy(self, bint copy=True):
        cdef object cls = <type>Py_TYPE(self)
        cdef GenExpr res = cls.__new__(cls)
        res._op = self._op
        res.children = self.children.copy() if copy else self.children
        return res


# Sum Expressions
cdef class SumExpr(GenExpr):

    cdef readonly double constant

    def __init__(self):
        self.constant = 0.0
        self.children = []
        self._op = Operator.add

    def __repr__(self) -> str:
        return f"sum({self.constant},{','.join(map(str, self.children))})"

    cdef SCIP_EXPR* to_scip_expr(self, SCIP* scip) except *:
        cdef Py_ssize_t i
        cdef int n = len(self.children) + (1 if self.constant != 0 else 0)
        cdef SCIP_EXPR* expr
        cdef SCIP_EXPR** children_expr = <SCIP_EXPR**> malloc(n * sizeof(SCIP_EXPR*))
        cdef SCIP_Real* coefs = <SCIP_Real*> malloc(n * sizeof(SCIP_Real))

        for i in range(len(self.children)):
            children_expr[i] = (<GenExpr>self.children[i]).to_scip_expr(scip)
            coefs[i] = 1

        if self.constant != 0:
            i = len(self.children)
            PY_SCIP_CALL(SCIPcreateExprValue(scip, &children_expr[i], <SCIP_Real>self.constant, NULL, NULL))
            coefs[i] = 1

        PY_SCIP_CALL(SCIPcreateExprSum(scip, &expr, n, children_expr, coefs, 0, NULL, NULL))

        for i in range(n):
            PY_SCIP_CALL(SCIPreleaseExpr(scip, &children_expr[i]))

        free(coefs)
        free(children_expr)
        return expr

    cpdef double _evaluate(self, Solution sol) except *:
        cdef double res = self.constant
        cdef int i = 0, n = len(self.children)
        cdef list children = self.children
        for i in range(n):
            res += (<GenExpr>children[i])._evaluate(sol)
        return res

    cdef SumExpr copy(self, bint copy=True):
        cdef SumExpr res = SumExpr.__new__(SumExpr)
        res._op = self._op
        res.children = self.children.copy() if copy else self.children
        res.constant = self.constant
        return res


# Prod Expressions
cdef class ProdExpr(GenExpr):

    cdef readonly double constant

    def __init__(self):
        self.constant = 1.0
        self.children = []
        self._op = Operator.prod

    def __neg__(self, /) -> ProdExpr:
        cdef ProdExpr res = self.copy(copy=True)
        res.constant = -res.constant
        return res

    def __repr__(self) -> str:
        return f"prod({self.constant},{','.join(map(str, self.children))})"

    cdef SCIP_EXPR* to_scip_expr(self, SCIP* scip) except *:
        cdef Py_ssize_t i
        cdef int n = len(self.children) + (1 if self.constant != 1 else 0)
        cdef SCIP_EXPR* expr
        cdef SCIP_EXPR** children_expr = <SCIP_EXPR**> malloc(n * sizeof(SCIP_EXPR*))

        for i in range(len(self.children)):
            children_expr[i] = (<GenExpr>self.children[i]).to_scip_expr(scip)

        if self.constant != 1:
            i = len(self.children)
            PY_SCIP_CALL(SCIPcreateExprValue(scip, &children_expr[i], <SCIP_Real>self.constant, NULL, NULL))

        PY_SCIP_CALL(SCIPcreateExprProduct(scip, &expr, n, children_expr, 1, NULL, NULL))

        for i in range(n):
            PY_SCIP_CALL(SCIPreleaseExpr(scip, &children_expr[i]))

        free(children_expr)
        return expr

    cpdef double _evaluate(self, Solution sol) except *:
        cdef double res = self.constant
        cdef list children = self.children
        cdef int i = 0, n = len(children)
        for i in range(n):
            res *= (<GenExpr>children[i])._evaluate(sol)
            if res == 0:  # early stop
                return 0.0
        return res

    cdef ProdExpr copy(self, bint copy=True):
        cdef ProdExpr res = ProdExpr.__new__(ProdExpr)
        res._op = self._op
        res.children = self.children.copy() if copy else self.children
        res.constant = self.constant
        return res


# Var Expressions
cdef class VarExpr(GenExpr):

    def __init__(self, var):
        self.children = [var]
        self._op = Operator.varidx

    def __repr__(self) -> str:
        return str(self.children[0])

    cdef SCIP_EXPR* to_scip_expr(self, SCIP* scip) except *:
        cdef SCIP_EXPR* expr
        cdef Variable var = <Variable>self.children[0]
        PY_SCIP_CALL(SCIPcreateExprVar(scip, &expr, var.scip_var, NULL, NULL))
        return expr

    cpdef double _evaluate(self, Solution sol) except *:
        return (<ExprLike>self.children[0])._evaluate(sol)


# Pow Expressions
cdef class PowExpr(GenExpr):

    cdef readonly double expo

    def __init__(self):
        self.expo = 1.0
        self.children = []
        self._op = Operator.power

    def __repr__(self) -> str:
        return f"**({self.children[0]},{self.expo})"

    cdef SCIP_EXPR* to_scip_expr(self, SCIP* scip) except *:
        cdef SCIP_EXPR* expr
        cdef SCIP_EXPR* child = (<GenExpr>self.children[0]).to_scip_expr(scip)
        PY_SCIP_CALL(SCIPcreateExprPow(scip, &expr, child, <SCIP_Real>self.expo, NULL, NULL))
        PY_SCIP_CALL(SCIPreleaseExpr(scip, &child))
        return expr

    cpdef double _evaluate(self, Solution sol) except *:
        cdef double base = (<GenExpr>self.children[0])._evaluate(sol)
        if base == 0.0 and self.expo < 0:
            raise ZeroDivisionError("0.0 cannot be raised to a negative power")
        elif base < 0.0 and self.expo != c_floor(self.expo):
            raise ValueError("math domain error")

        cdef double res = c_pow(base, self.expo)
        if c_fabs(res) == INFINITY and c_fabs(base) != INFINITY and c_fabs(self.expo) != INFINITY:
            raise OverflowError("math range error")
        return res

    cdef PowExpr copy(self, bint copy=True):
        cdef PowExpr res = PowExpr.__new__(PowExpr)
        res._op = self._op
        res.children = self.children.copy() if copy else self.children
        res.expo = self.expo
        return res


cdef class UnaryExpr(GenExpr):

    def __init__(self, op, GenExpr expr not None):
        self._op = op
        self.children = [expr]


cdef class AbsExpr(UnaryExpr):

    def __abs__(self) -> AbsExpr:
        return <AbsExpr>self.copy()

    def __repr__(self) -> str:
        return f"abs({self.children[0]})"

    cdef SCIP_EXPR* to_scip_expr(self, SCIP* scip) except *:
        cdef SCIP_EXPR* expr
        cdef SCIP_EXPR* child = (<GenExpr>self.children[0]).to_scip_expr(scip)
        PY_SCIP_CALL(SCIPcreateExprAbs(scip, &expr, child, NULL, NULL))
        PY_SCIP_CALL(SCIPreleaseExpr(scip, &child))
        return expr

    cpdef double _evaluate(self, Solution sol) except *:
        return c_fabs((<GenExpr>self.children[0])._evaluate(sol))


cdef class ExpExpr(UnaryExpr):

    def __repr__(self) -> str:
        return f"exp({self.children[0]})"

    cdef SCIP_EXPR* to_scip_expr(self, SCIP* scip) except *:
        cdef SCIP_EXPR* expr
        cdef SCIP_EXPR* child = (<GenExpr>self.children[0]).to_scip_expr(scip)
        PY_SCIP_CALL(SCIPcreateExprExp(scip, &expr, child, NULL, NULL))
        PY_SCIP_CALL(SCIPreleaseExpr(scip, &child))
        return expr

    cpdef double _evaluate(self, Solution sol) except *:
        return c_exp((<GenExpr>self.children[0])._evaluate(sol))


cdef class LogExpr(UnaryExpr):

    def __repr__(self) -> str:
        return f"log({self.children[0]})"

    cdef SCIP_EXPR* to_scip_expr(self, SCIP* scip) except *:
        cdef SCIP_EXPR* expr
        cdef SCIP_EXPR* child = (<GenExpr>self.children[0]).to_scip_expr(scip)
        PY_SCIP_CALL(SCIPcreateExprLog(scip, &expr, child, NULL, NULL))
        PY_SCIP_CALL(SCIPreleaseExpr(scip, &child))
        return expr

    cpdef double _evaluate(self, Solution sol) except *:
        cdef double val = (<GenExpr>self.children[0])._evaluate(sol)
        if val <= 0.0:
            raise ValueError("math domain error")
        return c_log(val)


cdef class SqrtExpr(UnaryExpr):

    def __repr__(self) -> str:
        return f"sqrt({self.children[0]})"

    cdef SCIP_EXPR* to_scip_expr(self, SCIP* scip) except *:
        cdef SCIP_EXPR* expr
        cdef SCIP_EXPR* child = (<GenExpr>self.children[0]).to_scip_expr(scip)
        PY_SCIP_CALL(SCIPcreateExprPow(scip, &expr, child, <SCIP_Real>0.5, NULL, NULL))
        PY_SCIP_CALL(SCIPreleaseExpr(scip, &child))
        return expr

    cpdef double _evaluate(self, Solution sol) except *:
        cdef double val = (<GenExpr>self.children[0])._evaluate(sol)
        if val < 0.0:
            raise ValueError("math domain error")
        return c_sqrt(val)


cdef class SinExpr(UnaryExpr):

    def __repr__(self) -> str:
        return f"sin({self.children[0]})"

    cdef SCIP_EXPR* to_scip_expr(self, SCIP* scip) except *:
        cdef SCIP_EXPR* expr
        cdef SCIP_EXPR* child = (<GenExpr>self.children[0]).to_scip_expr(scip)
        PY_SCIP_CALL(SCIPcreateExprSin(scip, &expr, child, NULL, NULL))
        PY_SCIP_CALL(SCIPreleaseExpr(scip, &child))
        return expr

    cpdef double _evaluate(self, Solution sol) except *:
        cdef double val = (<GenExpr>self.children[0])._evaluate(sol)
        if c_fabs(val) == INFINITY:
            raise ValueError("math domain error")
        return c_sin(val)


cdef class CosExpr(UnaryExpr):

    def __repr__(self) -> str:
        return f"cos({self.children[0]})"

    cdef SCIP_EXPR* to_scip_expr(self, SCIP* scip) except *:
        cdef SCIP_EXPR* expr
        cdef SCIP_EXPR* child = (<GenExpr>self.children[0]).to_scip_expr(scip)
        PY_SCIP_CALL(SCIPcreateExprCos(scip, &expr, child, NULL, NULL))
        PY_SCIP_CALL(SCIPreleaseExpr(scip, &child))
        return expr

    cpdef double _evaluate(self, Solution sol) except *:
        cdef double val = (<GenExpr>self.children[0])._evaluate(sol)
        if c_fabs(val) == INFINITY:
            raise ValueError("math domain error")
        return c_cos(val)


cdef class Constant(GenExpr):

    cdef readonly double number

    def __init__(self, number: Union[int, float]):
        self.number = number
        self._op = Operator.const

    def __neg__(self, /) -> Constant:
        return Constant(-self.number)

    def __repr__(self) -> str:
        return str(self.number)

    cdef SCIP_EXPR* to_scip_expr(self, SCIP* scip) except *:
        cdef SCIP_EXPR* expr
        PY_SCIP_CALL(SCIPcreateExprValue(scip, &expr, <SCIP_Real>self.number, NULL, NULL))
        return expr

    cpdef double _evaluate(self, Solution sol) except *:
        return self.number

    cdef Constant copy(self, bint copy=True):
        # The copy parameter doesn't work; this is for compatibility.
        cdef Constant res = Constant.__new__(Constant)
        res._op = self._op
        res.number = self.number
        return res


def exp(x):
    """
    returns expression with exp-function

    Parameters
    ----------
    x : Variable, Expr, GenExpr, number, np.ndarray, list, or tuple
        - If x is a scalar expression or number, apply the exp function directly to it.
          And if it's a number, convert it to a Constant expression first.
        - If x is a vector (np.ndarray, list, or tuple), apply the exp function
          element-wise using np.frompyfunc to convert each element to a Constant if it's
          a number, and then apply the exp function.

    Returns
    -------
    GenExpr or MatrixGenExpr
        - If x is a scalar expression or number, returns the result of applying the exp
          function to it.
        - If x is a vector, returns an np.ndarray of the same shape with the exp
          function applied element-wise.
    """
    return _wrap_ufunc(x, np.exp)


def log(x):
    """
    returns expression with log-function

    Parameters
    ----------
    x : Variable, Expr, GenExpr, number, np.ndarray, list, or tuple
        - If x is a scalar expression or number, apply the log function directly to it.
          And if it's a number, convert it to a Constant expression first.
        - If x is a vector (np.ndarray, list, or tuple), apply the log function
          element-wise using np.frompyfunc to convert each element to a Constant if it's
          a number, and then apply the log function.

    Returns
    -------
    GenExpr or MatrixGenExpr
        - If x is a scalar expression or number, returns the result of applying the log
          function to it.
        - If x is a vector, returns an np.ndarray of the same shape with the log
          function applied element-wise.
    """
    return _wrap_ufunc(x, np.log)


def sqrt(x):
    """
    returns expression with sqrt-function

    Parameters
    ----------
    x : Variable, Expr, GenExpr, number, np.ndarray, list, or tuple
        - If x is a scalar expression or number, apply the sqrt function directly to it.
          And if it's a number, convert it to a Constant expression first.
        - If x is a vector (np.ndarray, list, or tuple), apply the sqrt function
          element-wise using np.frompyfunc to convert each element to a Constant if it's
          a number, and then apply the sqrt function.

    Returns
    -------
    GenExpr or MatrixGenExpr
        - If x is a scalar expression or number, returns the result of applying the sqrt
          function to it.
        - If x is a vector, returns an np.ndarray of the same shape with the sqrt
          function applied element-wise.
    """
    return _wrap_ufunc(x, np.sqrt)


def sin(x):
    """
    returns expression with sin-function

    Parameters
    ----------
    x : Variable, Expr, GenExpr, number, np.ndarray, list, or tuple
        - If x is a scalar expression or number, apply the sin function directly to it.
          And if it's a number, convert it to a Constant expression first.
        - If x is a vector (np.ndarray, list, or tuple), apply the sin function
          element-wise using np.frompyfunc to convert each element to a Constant if it's
          a number, and then apply the sin function.

    Returns
    -------
    GenExpr or MatrixGenExpr
        - If x is a scalar expression or number, returns the result of applying the sin
          function to it.
        - If x is a vector, returns an np.ndarray of the same shape with the sin
          function applied element-wise.
    """
    return _wrap_ufunc(x, np.sin)


def cos(x):
    """
    returns expression with cos-function

    Parameters
    ----------
    x : Variable, Expr, GenExpr, number, np.ndarray, list, or tuple
        - If x is a scalar expression or number, apply the cos function directly to it.
          And if it's a number, convert it to a Constant expression first.
        - If x is a vector (np.ndarray, list, or tuple), apply the cos function
          element-wise using np.frompyfunc to convert each element to a Constant if it's
          a number, and then apply the cos function.

    Returns
    -------
    GenExpr or MatrixGenExpr
        - If x is a scalar expression or number, returns the result of applying the cos
          function to it.
        - If x is a vector, returns an np.ndarray of the same shape with the cos
          function applied element-wise.
    """
    return _wrap_ufunc(x, np.cos)


cdef inline object _to_const(object x):
    return Constant(<double>x) if _is_number(x) else x


cdef object _vec_to_const = np.frompyfunc(_to_const, 1, 1)


cdef inline object _wrap_ufunc(object x, object ufunc):
    """
    Apply a universal function (ufunc) to an expression or a collection of expressions.

    Parameters
    ----------
    x : Variable, Expr, GenExpr, number, np.ndarray, list, or tuple
        - If x is a scalar expression or number, apply the ufunc directly to it. And if
          it's a number, convert it to a Constant expression first.
        - If x is a vector (np.ndarray, list, or tuple), apply the ufunc element-wise
          using np.frompyfunc to convert each element to a Constant if it's a number,
          and then apply the ufunc.

    ufunc : np.ufunc
        The universal function to be applied to x.

    Returns
    -------
    GenExpr or MatrixGenExpr
        - If x is a scalar expression or number, returns the result of applying the
          ufunc to it.
        - If x is a vector, returns an np.ndarray of the same shape with the ufunc
          applied element-wise.
    """
    if isinstance(x, (np.ndarray, list, tuple)):
        res = ufunc(_vec_to_const(x))
        return res.view(MatrixGenExpr) if isinstance(res, np.ndarray) else res
    return ufunc(_to_const(x))


cdef inline object _ensure_matrix(object arg):
    if type(arg) is np.ndarray:
        return arg.view(MatrixExpr)
    matrix = MatrixExpr if isinstance(arg, (Variable, Expr)) else MatrixGenExpr
    return np.array(arg, dtype=object).view(matrix)


cdef dict _to_dict(
    expr: Union[Variable, Expr],
    other: Union[Variable, Expr],
    bool copy = True,
):
    cdef Expr _expr = (<ExprLike>expr).as_expr()
    cdef Expr _other = (<ExprLike>other).as_expr()
    cdef dict children = _expr.terms.copy() if copy else _expr.terms
    cdef Py_ssize_t pos = <Py_ssize_t>0
    cdef PyObject* k_ptr = NULL
    cdef PyObject* v_ptr = NULL
    cdef PyObject* old_v_ptr = NULL
    cdef double other_v
    cdef object k_obj

    while PyDict_Next(_other.terms, &pos, &k_ptr, &v_ptr):
        other_v = <double>(<object>v_ptr)
        k_obj = <object>k_ptr
        old_v_ptr = PyDict_GetItem(children, k_obj)
        if old_v_ptr != NULL:
            children[k_obj] = <double>(<object>old_v_ptr) + other_v
        else:
            children[k_obj] = other_v

    return children


cdef object _expr_add(ExprLike self, object other):
    if not _is_expr_compatible(other):
        if isinstance(other, GenExpr):
            return other + self
        return NotImplemented

    cdef Expr self_expr = self.as_expr()
    if _is_number(other):
        terms = self_expr.terms.copy()
        terms[CONST] = terms.get(CONST, 0.0) + <double>other
        return Expr(terms)

    return Expr(_to_dict(self_expr, other, copy=True))


cdef object _expr_mul(ExprLike self, object other):
    if not _is_expr_compatible(other):
        if isinstance(other, GenExpr):
            return other * self
        return NotImplemented

    cdef Expr self_expr = self.as_expr()
    cdef dict other_terms, res = {}
    cdef Py_ssize_t pos1 = <Py_ssize_t>0, pos2 = <Py_ssize_t>0
    cdef PyObject *k1_ptr = NULL
    cdef PyObject *v1_ptr = NULL
    cdef PyObject *k2_ptr = NULL
    cdef PyObject *v2_ptr = NULL
    cdef PyObject *old_v_ptr = NULL
    cdef Term child
    cdef double coef

    if _is_number(other):
        coef = <double>other
        while PyDict_Next(self_expr.terms, &pos1, &k1_ptr, &v1_ptr):
            res[<Term>k1_ptr] = <double>(<object>v1_ptr) * coef

    elif isinstance(other, (Variable, Expr)):
        other_terms = (<ExprLike>other).as_expr().terms
        while PyDict_Next(self_expr.terms, &pos1, &k1_ptr, &v1_ptr):
            pos2 = <Py_ssize_t>0
            while PyDict_Next(other_terms, &pos2, &k2_ptr, &v2_ptr):
                child = (<Term>k1_ptr) * (<Term>k2_ptr)
                coef = (<double>(<object>v1_ptr)) * (<double>(<object>v2_ptr))
                if (old_v_ptr := PyDict_GetItem(res, child)) != NULL:
                    res[child] = <double>(<object>old_v_ptr) + coef
                else:
                    res[child] = coef
    return Expr(res)


cdef object _expr_truediv(ExprLike self, object other):
    if not _is_expr_compatible(other):
        return NotImplemented

    cdef Expr self_expr = self.as_expr()
    if _is_number(other):
        return 1.0 / other * self_expr
    return buildGenExprObj(self_expr) / other


cdef object _expr_richcmp(
    ExprLike self,
    other: Union[int, float, np.number, ExprLike],
    int op,
):
    if isinstance(other, np.ndarray):
        return NotImplemented
    if not _is_genexpr_compatible(other):
        raise TypeError(f"unsupported type {type(other).__name__!s}")

    cdef ExprCons cons
    if op == Py_LE:
        if _is_number(other):
            return ExprCons(self, rhs=<double>other)
        cons = ExprCons(self - other, rhs=0.0)
    elif op == Py_GE:
        if _is_number(other):
            return ExprCons(self, lhs=<double>other)
        cons = ExprCons(self - other, lhs=0.0)
    elif op == Py_EQ:
        if _is_number(other):
            return ExprCons(self, lhs=<double>other, rhs=<double>other)
        return ExprCons(self - other, lhs=0.0, rhs=0.0)
    else:
        raise NotImplementedError("can only support with '<=', '>=', or '=='")

    if isinstance(other, Expr):
        # the constant of other belongs to its own side
        cons._constant += other[CONST]
    return cons


cdef inline bint _is_number(object x):
    if PyLong_Check(x) or PyFloat_Check(x):
        return True
    if cnp.PyArray_Check(x) or isinstance(x, (ExprLike, list, tuple)):
        return False
    return PyNumber_Check(x)


cdef inline bint _is_expr_compatible(object x):
    return _is_number(x) or isinstance(x, (Variable, Expr))


cdef inline bint _is_genexpr_compatible(object x):
    return _is_expr_compatible(x) or isinstance(x, GenExpr)
