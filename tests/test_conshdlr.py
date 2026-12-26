import os
import runpy
import weakref

import pytest

from pyscipopt import Model, Conshdlr, SCIP_RESULT, SCIP_PRESOLTIMING, SCIP_PROPTIMING, SCIP_LOCKTYPE
from sys import version_info

if version_info >= (3, 3):
    from types import SimpleNamespace
else:
    class SimpleNamespace:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

        def __repr__(self):
            keys = sorted(self.__dict__)
            items = ("{}={!r}".format(k, self.__dict__[k]) for k in keys)
            return "{}({})".format(type(self).__name__, ", ".join(items))

        def __eq__(self, other):
            return self.__dict__ == other.__dict__

## callbacks which are not implemented yet:
# PyConsGetdivebdchgs
# PyConsGetvars
# PyConsCopy

## callbacks which are not tested here are:
# consenfops
# consresprop
# conscopy
# consparse
# consgetvars
# consgetdivebdchgs

## callbacks which are not called are:
# conssepasol
# consdelvars
# consprint

ids = []
calls = set([])

class MyConshdlr(Conshdlr):

    def __init__(self, shouldtrans, shouldcopy):
        self.shouldtrans = shouldtrans
        self.shouldcopy = shouldcopy

    def createData(self, constraint, nvars, othername):
        print("Creating data for my constraint: %s"%constraint.name)
        constraint.data = SimpleNamespace()
        constraint.data.nvars = nvars
        constraint.data.myothername = othername

    ## fundamental callbacks ##
    def consenfolp(self, constraints, nusefulconss, solinfeasible):
        calls.add("consenfolp")
        for constraint in constraints:
            assert id(constraint) in ids
        return {"result": SCIP_RESULT.FEASIBLE}

    # consenfops

    def conscheck(self, constraints, solution, checkintegrality, checklprows, printreason, completely):
        calls.add("conscheck")
        for constraint in constraints:
            assert id(constraint) in ids
        return {"result": SCIP_RESULT.FEASIBLE}

    def conslock(self, constraint, locktype, nlockspos, nlocksneg):
        calls.add("conslock")
        assert id(constraint) in ids

        var = self.model.data["x"]
        n_locks_down = var.getNLocksDown()
        n_locks_up = var.getNLocksUp()
        n_locks_down_model = var.getNLocksDownType(SCIP_LOCKTYPE.MODEL)
        n_locks_down_conflict = var.getNLocksDownType(SCIP_LOCKTYPE.CONFLICT)
        n_locks_up_model = var.getNLocksUpType(SCIP_LOCKTYPE.MODEL)
        n_locks_up_conflict = var.getNLocksUpType(SCIP_LOCKTYPE.CONFLICT)

        self.model.addVarLocksType(var, locktype, nlockspos, nlocksneg)
        if locktype == SCIP_LOCKTYPE.MODEL:
            assert var.getNLocksDownType(SCIP_LOCKTYPE.MODEL) != n_locks_down_model or var.getNLocksUpType(SCIP_LOCKTYPE.MODEL) != n_locks_up_model
            assert var.getNLocksDownType(SCIP_LOCKTYPE.CONFLICT) == n_locks_down_conflict and var.getNLocksUpType(SCIP_LOCKTYPE.CONFLICT) == n_locks_up_conflict
        elif locktype == SCIP_LOCKTYPE.CONFLICT:
            assert var.getNLocksDownType(SCIP_LOCKTYPE.MODEL) == n_locks_down_model and var.getNLocksUpType(SCIP_LOCKTYPE.MODEL) == n_locks_up_model
            assert var.getNLocksDownType(SCIP_LOCKTYPE.CONFLICT) != n_locks_down_conflict or var.getNLocksUpType(SCIP_LOCKTYPE.CONFLICT) != n_locks_up_conflict
        else:
            raise ValueError("Unknown locktype")

        assert var.getNLocksDown() != n_locks_down or var.getNLocksUp() != n_locks_up

    ## callbacks ##
    def consfree(self):
        calls.add("consfree")

    def consinit(self, constraints):
        calls.add("consinit")
        for constraint in constraints:
            assert id(constraint) in ids

    def consexit(self, constraints):
        calls.add("consexit")
        for constraint in constraints:
            assert id(constraint) in ids

    def consinitpre(self, constraints):
        calls.add("consinitpre")
        for constraint in constraints:
            assert id(constraint) in ids

    def consexitpre(self, constraints):
        calls.add("consexitpre")
        for constraint in constraints:
            assert id(constraint) in ids

    def consinitsol(self, constraints):
        calls.add("consinitsol")
        for constraint in constraints:
            assert id(constraint) in ids

    def consexitsol(self, constraints, restart):
        calls.add("consexitsol")
        for constraint in constraints:
            assert id(constraint) in ids

    def consdelete(self, constraint):
        calls.add("consdelete")
        assert id(constraint) in ids

    def constrans(self, sourceconstraint):
        calls.add("constrans")
        assert id(sourceconstraint) in ids
        if self.shouldtrans:
            transcons = self.model.createCons(self, "transformed_" + sourceconstraint.name)
            ids.append(id(transcons))
            return {"targetcons" : transcons}
        return {}

    def consinitlp(self, constraints):
        calls.add("consinitlp")
        for constraint in constraints:
            assert id(constraint) in ids
        return {}

    def conssepalp(self, constraints, nusefulconss):
        calls.add("conssepalp")
        for constraint in constraints:
            assert id(constraint) in ids
        return {}

    def conssepasol(self, constraints, nusefulconss, solution):
        calls.add("conssepasol")
        for constraint in constraints:
            assert id(constraint) in ids
        return {}

    def consprop(self, constraints, nusefulconss, nmarkedconss, proptiming):
        calls.add("consprop")
        for constraint in constraints:
            assert id(constraint) in ids
        return {}

    def conspresol(self, constraints, nrounds, presoltiming,
                   nnewfixedvars, nnewaggrvars, nnewchgvartypes, nnewchgbds, nnewholes,
                   nnewdelconss, nnewaddconss, nnewupgdconss, nnewchgcoefs, nnewchgsides, result_dict):
        calls.add("conspresol")
        return result_dict

    # consresprop

    def consactive(self, constraint):
        calls.add("consactive")
        assert id(constraint) in ids

    def consdeactive(self, constraint):
        calls.add("consdeactive")
        assert id(constraint) in ids

    def consenable(self, constraint):
        calls.add("consenable")
        assert id(constraint) in ids

    def consdisable(self, constraint):
        calls.add("consdisable")
        assert id(constraint) in ids

    def consdelvars(self, constraints):
        calls.add("consdelvars")
        for constraint in constraints:
            assert id(constraint) in ids

    def consprint(self, constraint):
        calls.add("consprint")
        assert id(constraint) in ids

    # conscopy
    # consparse
    # consgetvars

    def consgetnvars(self, constraint):
        calls.add("consgetnvars")
        assert id(constraint) in ids
        return {"nvars": 1, "success": True}

    # consgetdivebdchgs


def test_conshdlr():
    def create_model():
        # create solver instance
        model = Model()

        # add some variables
        x = model.addVar("x", obj = -1.0, vtype = "I", lb=-10)
        y = model.addVar("y", obj = 1.0, vtype = "I", lb=-1000)
        z = model.addVar("z", obj = 1.0, vtype = "I", lb=-1000)

        model.data = {}
        model.data["x"] = x

        # add some constraint
        model.addCons(314*x + 867*y + 860*z == 363)
        model.addCons(87*x + 875*y - 695*z == 423)

        # create conshdlr and include it to SCIP
        conshdlr = MyConshdlr(shouldtrans=True, shouldcopy=False)
        model.includeConshdlr(conshdlr, "PyCons", "custom constraint handler implemented in python",
                          sepapriority = 1, enfopriority = 1, chckpriority = 1, sepafreq = 10, propfreq = 50,
                          eagerfreq = 1, maxprerounds = -1, delaysepa = False, delayprop = False, needscons = True,
                          presoltiming = SCIP_PRESOLTIMING.FAST, proptiming = SCIP_PROPTIMING.BEFORELP)

        cons1 = model.createCons(conshdlr, "cons1name")
        ids.append(id(cons1))
        cons2 = model.createCons(conshdlr, "cons2name")
        ids.append(id(cons2))
        conshdlr.createData(cons1, 10, "cons1_anothername")
        conshdlr.createData(cons2, 12, "cons2_anothername")

        # add these constraints
        model.addPyCons(cons1)
        model.addPyCons(cons2)
        return model

    model = create_model()

    # solve problem
    model.optimize()

    # so that consfree gets called (GC collects the Model ↔ plugin cycle)
    del model
    import gc; gc.collect()

    # check callbacks got called
    assert "consenfolp" in calls
    assert "conscheck" in calls
    assert "conslock" in calls
    assert "consfree" in calls
    assert "consinit" in calls
    assert "consexit" in calls
    assert "consinitpre" in calls
    assert "consexitpre" in calls
    assert "consinitsol" in calls
    assert "consexitsol" in calls
    assert "consdelete" in calls
    assert "constrans" in calls
    assert "consinitlp" in calls
    assert "conssepalp" in calls
    #assert "conssepasol" in calls
    assert "consprop" in calls
    assert "conspresol" in calls
    assert "consactive" in calls
    assert "consdeactive" in calls
    assert "consenable" in calls
    assert "consdisable" in calls
    #assert "consdelvars" in calls
    #assert "consprint" in calls
    assert "consgetnvars" in calls


def test_lotsizing_lazy_example():
    example = os.path.join(os.path.dirname(__file__), "..", "examples", "finished", "lotsizing_lazy.py")
    ns = runpy.run_path(example, run_name="__main__")
    assert ns["sils_obj"] == pytest.approx(57)
    assert ns["sils_cut_obj"] == pytest.approx(57)


@pytest.mark.parametrize("nsolves", [0, 1, 3])
def test_conshdlr_cons_lifetime(nsolves):
    class DummyConshdlr(Conshdlr):
        def conscheck(self, constraints, solution, checkintegrality, checklprows, printreason, completely):
            return {"result": SCIP_RESULT.FEASIBLE}

        def consenfolp(self, constraints, nusefulconss, solinfeasible):
            return {"result": SCIP_RESULT.FEASIBLE}

        def conslock(self, constraint, locktype, nlockspos, nlocksneg):
            pass

    class Data:
        pass

    model = Model()
    model.addVar()
    conshdlr = DummyConshdlr()
    model.includeConshdlr(conshdlr, "dummy", "dummy")
    cons = model.createCons(conshdlr, "cons")
    cons.data = Data()
    data = weakref.ref(cons.data)
    model.addPyCons(cons)

    for _ in range(nsolves):
        model.optimize()
        model.freeTransform()
    assert cons.name == "cons"

    model.free()
    assert cons.name == ""
    del cons
    assert data() is None
