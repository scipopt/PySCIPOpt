import gc
import weakref

from pyscipopt.scip import Model, is_memory_freed, print_memory_in_use


def test_problem_memory():
    check_global = not is_optimized_mode()
    m = Model()
    before = m.getMemUsed()
    m.addVar()
    populated = m.getMemUsed()
    assert populated > before
    if check_global:
        assert not is_memory_freed()

    # Allocated blocks can be cached, so compare the bytes in use.
    m.freeProb()
    assert m.getMemUsed() < populated


def test_freed():
    check_global = not is_optimized_mode()
    m = Model()
    x = m.addVar()
    ref = weakref.ref(m)
    assert x.ptr() != 0
    del m
    gc.collect()
    assert ref() is None
    assert x.ptr() == 0
    if check_global:
        assert is_memory_freed()


def test_print_memory_in_use():
    print_memory_in_use()


def is_optimized_mode():
    # In optimized builds, the global counter reads zero even for a live model.
    model = Model()
    return is_memory_freed()
