import pytest

from pyscipopt import (Model, Symhdlr, Eventhdlr, SCIP_RESULT, SCIP_SYMTYPE, SCIP_PROPTIMING, SCIP_PRESOLTIMING,
                       SCIP_PARAMSETTING, SCIP_EVENTTYPE, SCIP_BOUNDCHGTYPE)


class FirstMovedSymhdlr(Symhdlr):
    def __init__(self):
        self.calls = {"tryadd": 0, "presol": 0, "sepalp": 0, "prop": 0}
        self.exit_names = []
        self.exit_npairs = []
        self.exit_symcomps = []

    def symtryadd(self, symtype, perms, permvars, permvardomcenter, compid, allowbdchgs):
        self.calls["tryadd"] += 1
        assert symtype == SCIP_SYMTYPE.PERM and permvardomcenter is None
        assert all(len(perm) == len(permvars) for perm in perms)
        self.permvars = permvars
        pairs = []
        for perm in perms:
            i = next(k for k, image in enumerate(perm) if k != image)
            pairs.append((permvars[i], permvars[perm[i]]))
        return {"success": True, "data": pairs}

    def sympresol(self, symcomps, nrounds, presoltiming, *args):
        assert isinstance(presoltiming, SCIP_PRESOLTIMING)
        assert isinstance(args[-1]["result"], SCIP_RESULT)
        self.calls["presol"] += 1

    def symsepalp(self, symcomps, allowlocal, depth):
        self.calls["sepalp"] += 1
        return {"result": SCIP_RESULT.DIDNOTFIND}

    def symprop(self, symcomps, proptiming):
        assert isinstance(proptiming, SCIP_PROPTIMING)
        self.calls["prop"] += 1
        result = SCIP_RESULT.DIDNOTFIND
        for symcomp in symcomps:
            for xi, xj in symcomp.data:
                infeasible, tightened = self.model.inferVarLbSym(xi, xj.getLbLocal(), symcomp, 0)
                if infeasible:
                    return {"result": SCIP_RESULT.CUTOFF}
                if tightened:
                    result = SCIP_RESULT.REDUCEDDOM
                infeasible, tightened = self.model.inferVarUbSym(xj, xi.getUbLocal(), symcomp, 1)
                if infeasible:
                    return {"result": SCIP_RESULT.CUTOFF}
                if tightened:
                    result = SCIP_RESULT.REDUCEDDOM
        return {"result": result}

    def symexit(self, symcomps):
        self.exit_names.append([c.name for c in symcomps])
        self.exit_npairs.append([len(c.data) for c in symcomps])
        self.exit_symcomps.extend(symcomps)


class NodeBoundChanges(Eventhdlr):
    def __init__(self):
        self.nsyminfer = 0
        self.nsymprop = 0

    def eventinit(self):
        self.model.catchEvent(SCIP_EVENTTYPE.NODESOLVED, self)

    def eventexec(self, event):
        node = self.model.getCurrentNode()
        domchg = node.getDomchg()
        if domchg is not None:
            self.nsyminfer += sum(bc.getBoundchgtype() == SCIP_BOUNDCHGTYPE.SYMINFER for bc in domchg.getBoundchgs())
        self.nsymprop += node.getNDomchg()[3]


def binpacking(presolve):
    m = Model()
    m.hideOutput()
    sizes = [34] * 9 + [30, 31, 35, 36]
    nbins = 8
    x = {(i, j): m.addVar(vtype="B") for i in range(len(sizes)) for j in range(nbins)}
    y = [m.addVar(vtype="B", obj=1) for j in range(nbins)]
    for i in range(len(sizes)):
        m.addCons(sum(x[i, j] for j in range(nbins)) == 1)
    for j in range(nbins):
        m.addCons(sum(sizes[i] * x[i, j] for i in range(len(sizes))) <= 100 * y[j])
    m.setHeuristics(SCIP_PARAMSETTING.OFF)
    if not presolve:
        m.setPresolve(SCIP_PARAMSETTING.OFF)
        m.setParam("limits/nodes", 100)
    return m


@pytest.mark.parametrize("presolve", [True, False])
def test_symhdlr(presolve):
    m = binpacking(presolve)
    symhdlr = FirstMovedSymhdlr()
    nodes = NodeBoundChanges()
    m.includeSymhdlr(symhdlr, "firstmoved", "propagates x_i >= x_perm[i]", propfreq=1, sepafreq=1)
    m.includeEventhdlr(nodes, "nodes", "counts symmetry bound changes")
    m.optimize()

    assert symhdlr.calls["tryadd"] == 1
    tvars = {v.ptr(): v for v in m.getVars(transformed=True)}
    assert all(tvars[v.ptr()] is v for v in symhdlr.permvars)
    if presolve:
        assert symhdlr.calls["presol"] > 0
        reference = binpacking(presolve)
        reference.setParam("symmetries/enabled", False)
        reference.optimize()
        assert m.getObjVal() == reference.getObjVal()
    else:
        assert symhdlr.calls["prop"] > 0 and symhdlr.calls["sepalp"] > 0
        assert nodes.nsyminfer > 0 and nodes.nsymprop == nodes.nsyminfer

    m.freeTransform()
    assert symhdlr.exit_names == [["symcomp0"]]
    assert all(c.name == "" and c.data is None for c in symhdlr.exit_symcomps)


def test_symhdlr_in_two_models():
    class Name(str):
        pass

    symhdlr = FirstMovedSymhdlr()
    models = [binpacking(presolve=True) for _ in range(2)]
    for m in models:
        m.includeSymhdlr(symhdlr, Name("firstmoved"), "")
        m.optimize()
    for m in models:
        m.freeTransform()

    assert symhdlr.calls["tryadd"] == 2
    assert symhdlr.exit_npairs[0] == symhdlr.exit_npairs[1] and symhdlr.exit_npairs[0][0] > 0
