from typing import Literal

from pyscipopt import Model

def set_nonlinear_objective(model: Model, expr, sense: Literal["minimize", "maximize"] = "minimize"):
    """
    Takes a nonlinear expression and performs an epigraph reformulation.
    As with setObjective, a previously set objective is replaced.
    """

    assert expr.degree() > 1, "For linear objectives, please use the setObjective method."
    new_obj = model.addVar(lb=-float("inf"))
    if sense == "minimize":
        model.addCons(expr <= new_obj)
    elif sense == "maximize":
        model.addCons(expr >= new_obj)
    else:
        raise Warning("unrecognized optimization sense: %s" % sense)

    # also clears the old objective coefficients and offset
    model.setObjective(new_obj, sense)
