from pathlib import Path

import pytest

from pyscipopt import Model


tolerance = 1e-5


def find_check_dir():
    # Prefer the documented tests/check link while supporting existing checkouts.
    tests_dir = Path(__file__).resolve().parent
    for directory in (tests_dir, tests_dir.parent, Path.cwd()):
        check = directory / "check"
        if all((check / "testset" / name).is_file() for name in ("short.test", "short.solu")):
            return check
    return None


check = find_check_dir()
primalsolutions = {}
dualsolutions = {}
infeasible = set()

if check is None:
    reason = "Link SCIP's check directory at tests/check to run the short test set"
    testset = [pytest.param(None, marks=pytest.mark.skip(reason=reason), id="missing-data")]
else:
    testsetpath = check / "testset" / "short.test"
    solufilepath = check / "testset" / "short.solu"
    testset = [line.strip() for line in testsetpath.read_text().splitlines() if line.strip()]

    for line in solufilepath.read_text().splitlines():
        if not line.strip():
            continue
        status, name, *values = line.replace("=best dual=", "=bestdual=").split()
        if status == "=opt=":
            primalsolutions[name] = dualsolutions[name] = float(values[0])
        elif status == "=inf=":
            infeasible.add(name)
        elif status == "=best=":
            primalsolutions[name] = float(values[0])
        elif status == "=bestdual=":
            dualsolutions[name] = float(values[0])


def relGE(v1, v2, tol = tolerance):
    if v1 is None or v2 is None:
        return True
    else:
        reltol = tol * max(abs(v1), abs(v2), 1.0)
        return (v1 - v2) >= -reltol

def relLE(v1, v2, tol = tolerance):
    if v1 is None or v2 is None:
        return True
    else:
        reltol = tol * max(abs(v1), abs(v2), 1.0)
        return (v1 - v2) <= reltol


@pytest.mark.parametrize('instance', testset)
def test_instance(instance):
    s = Model()
    s.hideOutput()
    s.readProblem(check / instance)
    s.optimize()
    path = Path(instance)
    if path.suffix.lower() == ".gz":
        path = path.with_suffix("")
    name = path.stem

    if name in infeasible:
        assert s.getStatus() == "infeasible"
        assert s.getNSols() == 0
        return

    primalbound = s.getObjVal()
    dualbound = s.getDualbound()

    # get solution data from solu file
    primalsolu = primalsolutions.get(name, None)
    dualsolu = dualsolutions.get(name, None)

    if s.getObjectiveSense() == 'minimize':
        assert relGE(primalbound, dualsolu)
        assert relLE(dualbound, primalsolu)
    else:
        assert relLE(primalbound, dualsolu)
        assert relGE(dualbound, primalsolu)
