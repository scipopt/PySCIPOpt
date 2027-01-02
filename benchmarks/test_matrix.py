import numpy as np
import pytest

from pyscipopt import Model


pytestmark = pytest.mark.timing


@pytest.fixture(params=["matrix", "ndarray"])
def operands(request):
    model = Model()
    x = model.addMatrixVar((100, 100))
    # Keep the owning model alive for every benchmark round.
    yield x if request.param == "matrix" else x.view(np.ndarray)


def test_matrix_sum(bench, operands):
    bench(lambda: operands.sum())


def test_matrix_sum_axis(bench, operands):
    bench(lambda: operands.sum(axis=0))


def test_matrix_mean_axis(bench, operands):
    bench(lambda: operands.mean(axis=0))


def test_matrix_dot(bench, operands):
    a = np.zeros(operands.shape)
    a[len(a) // 2:] = 1
    bench(lambda: a @ operands)


@pytest.mark.parametrize("api", ["matrix", "scalar"])
def test_matrix_add_conss(bench, api):
    rows, cols = 1000, 100

    def run(model):
        if api == "matrix":
            x = model.addMatrixVar((rows, cols), obj=1)
            model.addMatrixCons(x <= 1)
        else:
            x = {}
            for i in range(rows):
                for j in range(cols):
                    x[i, j] = model.addVar(obj=1)
            for i in range(rows):
                for j in range(cols):
                    model.addCons(x[i, j] <= 1)

    bench(run, setup=lambda: ((Model(),), {}), rounds=3)
