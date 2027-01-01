import os
from pathlib import Path

import numpy as np
import pytest

from pyscipopt import LP
from pyscipopt import SCIP_LPPARAM
from pyscipopt import SCIP_BASESTAT

def test_lp():
    # create LP instance, minimizing by default
    myLP = LP()

    # get default int and real parameters, some solver-specific parameters are commented.
    defaultLPParFromScratch = myLP.getIntParam(SCIP_LPPARAM.FROMSCRATCH)
    defaultLPParScaling = myLP.getIntParam(SCIP_LPPARAM.SCALING)
    defaultLPParPricing = myLP.getIntParam(SCIP_LPPARAM.PRICING)
    defaultLPParLpinfo = myLP.getIntParam(SCIP_LPPARAM.LPINFO)
    defaultLPParLpitlim = myLP.getIntParam(SCIP_LPPARAM.LPITLIM)
    defaultLPParFeastol = myLP.getRealParam(SCIP_LPPARAM.FEASTOL)
    defaultLPParDualfeastol = myLP.getRealParam(SCIP_LPPARAM.DUALFEASTOL)
    defaultLPParObjlim = myLP.getRealParam(SCIP_LPPARAM.OBJLIM)
    defaultLPParLptilim = myLP.getRealParam(SCIP_LPPARAM.LPTILIM)

    # try the following nondefault parameters
    tryLPParFromScratch = 0 if defaultLPParFromScratch == 1 else 1
    tryLPParScaling = 0 if defaultLPParScaling == 1 else 1
    tryLPParPricing = 0 if defaultLPParPricing == 1 else 1
    tryLPParLpinfo = 0 if defaultLPParLpinfo == 1 else 1
    tryLPParLpitlim = max(defaultLPParLpitlim - 1, 0)
    tryLPParFeastol = defaultLPParFeastol + 0.1
    tryLPParDualfeastol = defaultLPParDualfeastol + 0.1
    tryLPParObjlim = defaultLPParObjlim + 1.0
    tryLPParLptilim = defaultLPParLptilim + 1.0

    myLP.setIntParam(SCIP_LPPARAM.FROMSCRATCH, tryLPParFromScratch)
    myLP.setIntParam(SCIP_LPPARAM.SCALING, tryLPParScaling)
    myLP.setIntParam(SCIP_LPPARAM.PRICING, tryLPParPricing)
    myLP.setIntParam(SCIP_LPPARAM.LPINFO, tryLPParLpinfo)
    myLP.setIntParam(SCIP_LPPARAM.LPITLIM, tryLPParLpitlim)
    myLP.setRealParam(SCIP_LPPARAM.FEASTOL, tryLPParFeastol)
    myLP.setRealParam(SCIP_LPPARAM.DUALFEASTOL, tryLPParDualfeastol)
    myLP.setRealParam(SCIP_LPPARAM.OBJLIM, tryLPParObjlim)
    myLP.setRealParam(SCIP_LPPARAM.LPTILIM, tryLPParLptilim)

    assert tryLPParFromScratch == myLP.getIntParam(SCIP_LPPARAM.FROMSCRATCH)
    assert tryLPParScaling == myLP.getIntParam(SCIP_LPPARAM.SCALING)
    assert tryLPParPricing == myLP.getIntParam(SCIP_LPPARAM.PRICING)
    assert tryLPParLpinfo == myLP.getIntParam(SCIP_LPPARAM.LPINFO)
    assert tryLPParLpitlim == myLP.getIntParam(SCIP_LPPARAM.LPITLIM)
    assert tryLPParFeastol == myLP.getRealParam(SCIP_LPPARAM.FEASTOL)
    assert tryLPParDualfeastol == myLP.getRealParam(SCIP_LPPARAM.DUALFEASTOL)
    assert tryLPParObjlim == myLP.getRealParam(SCIP_LPPARAM.OBJLIM)
    assert tryLPParLptilim == myLP.getRealParam(SCIP_LPPARAM.LPTILIM)

    # set back default parameters
    myLP.setIntParam(SCIP_LPPARAM.FROMSCRATCH, defaultLPParFromScratch)
    myLP.setIntParam(SCIP_LPPARAM.SCALING, defaultLPParScaling)
    myLP.setIntParam(SCIP_LPPARAM.PRICING, defaultLPParPricing)
    myLP.setIntParam(SCIP_LPPARAM.LPINFO, defaultLPParLpinfo)
    myLP.setIntParam(SCIP_LPPARAM.LPITLIM, defaultLPParLpitlim)
    myLP.setRealParam(SCIP_LPPARAM.FEASTOL, defaultLPParFeastol)
    myLP.setRealParam(SCIP_LPPARAM.DUALFEASTOL, defaultLPParDualfeastol)
    myLP.setRealParam(SCIP_LPPARAM.OBJLIM, defaultLPParObjlim)
    myLP.setRealParam(SCIP_LPPARAM.LPTILIM, defaultLPParLptilim)

    # create cols w/o coefficients, 0 objective coefficient and 0,\infty bounds
    myLP.addCols(2 * [[]])

    # create rows
    myLP.addRow(entries = [(0,1),(1,2)] ,lhs = 5)
    lhs, rhs = myLP.getSides()
    assert lhs[0] == 5.0
    assert rhs[0] == myLP.infinity()

    assert(myLP.ncols() == 2)
    myLP.chgObj(0, 1.0)
    myLP.chgObj(1, 4.0)

    solval = myLP.solve()

    assert(myLP.isOptimal())
    assert(myLP.getPrimal() is not None)
    assert(myLP.getDual() is not None)
    
    redcost = myLP.getRedcost()
    assert(redcost is not None)
    for i in redcost:
        assert(i is not None)

    activity = myLP.getActivity()
    assert(activity is not None)
    for i in activity:
        assert(i is not None)

    assert round(myLP.getObjVal() == solval)
    assert round(5.0 == solval)

    # test basis get/set
    binds = myLP.getBasisInds()
    assert len(binds) == myLP.nrows()

    cstat, rstat = myLP.getBase()
    assert len(cstat) == myLP.ncols()
    assert len(rstat) == myLP.nrows()
    assert all(isinstance(s, SCIP_BASESTAT) for s in cstat + rstat)
    assert all(s in (SCIP_BASESTAT.LOWER, SCIP_BASESTAT.BASIC,
                     SCIP_BASESTAT.UPPER, SCIP_BASESTAT.ZERO) for s in cstat)
    assert all(s in (SCIP_BASESTAT.LOWER, SCIP_BASESTAT.BASIC,
                     SCIP_BASESTAT.UPPER) for s in rstat)

    # set the same basis back and re-solve
    myLP.setBase(cstat, rstat)
    solval2 = myLP.solve()
    assert round(solval2, 10) == round(solval, 10)

    # verify basis is preserved after set
    cstat2, rstat2 = myLP.getBase()
    assert cstat2 == cstat
    assert rstat2 == rstat


def test_getSides_range():
    lp = LP()
    lp.addCols(4 * [[]])
    lp.addRows([[(i, 1.0)] for i in range(4)], lhss=[1.0, 2.0, 3.0, 4.0], rhss=[11.0, 12.0, 13.0, 14.0])

    assert lp.getSides() == ([1.0, 2.0, 3.0, 4.0], [11.0, 12.0, 13.0, 14.0])
    assert lp.getSides(2) == ([3.0, 4.0], [13.0, 14.0])
    assert lp.getSides(1, 2) == ([2.0, 3.0], [12.0, 13.0])
    assert lp.getSides(3, 3) == ([4.0], [14.0])


@pytest.mark.parametrize("convert", [str, os.fsencode, Path, lambda path: bytearray(os.fsencode(path))])
def test_write_and_read_file(tmp_path, convert):
    filename = tmp_path / "test.lp"
    lp = LP()
    lp.addCols([[], []], objs=[1.0, 2.0])
    lp.addRow([(0, 1.0), (1, 1.0)], lhs=3.0)
    lp.writeLP(convert(filename))

    lp2 = LP()
    lp2.readLP(convert(filename))
    assert lp2.ncols() == 2
    assert lp2.nrows() == 1
    assert lp2.solve() == pytest.approx(3.0)


def test_numpy_arrays():
    lp = LP()
    lp.addCols([[], []], np.array([1.0, 2.0]), np.array([0.0, 1.0]), np.array([1.0, 5.0]))
    assert lp.getBounds() == ([0.0, 1.0], [1.0, 5.0])
    lp.addRows([[(0, 1.0), (1, 1.0)], [(1, 1.0)]], np.array([3.0, 0.0]), np.array([9.0, 4.0]))
    assert lp.getSides() == ([3.0, 0.0], [9.0, 4.0])
    assert lp.solve() == pytest.approx(5.0)

    # columns with entries take another path
    lp.addCols([[(0, 1.0)], [(1, 1.0)]], np.ones(2), np.zeros(2), np.full(2, 7.0))
    assert lp.getBounds(2) == ([0.0, 0.0], [7.0, 7.0])
