#################
Symmetry Handlers
#################

For the following, let us assume that a Model object is available, which is created as follows:

.. code-block:: python

  from pyscipopt import Model, Symhdlr, SCIP_RESULT

  scip = Model()

.. contents:: Contents


What is a Symmetry?
===================

A symmetry of an optimization problem is a permutation of the variables that maps feasible
solutions to feasible solutions with the same objective value. In bin packing with identical bins,
for example, swapping the contents of two bins gives a different solution that describes the same
packing, and branch-and-bound wastes time exploring all such copies.

SCIP detects symmetries automatically by computing the automorphisms of a graph built from the problem,
using an external library such as nauty or bliss. It splits them into independent *components*, which act
on disjoint sets of variables. Each component is handled by one *symmetry handler*, such as SCIP's
`rowcol <https://www.scipopt.org/doc/html/sym__rowcol_8h.php>`__,
`sst <https://www.scipopt.org/doc/html/sym__sst_8h.php>`__ or
`lexorbred <https://www.scipopt.org/doc/html/sym__lexorbred_8h.php>`__,
by adding constraints, cutting planes or bound changes.
With a ``Symhdlr`` you can add your own. SCIP uses the symmetry handlers as follows:

1. SCIP computes the symmetries once, by default after presolving (parameter ``symmetries/tryaddtiming``).
2. For each component, SCIP calls ``symtryadd`` of the symmetry handlers in decreasing order of priority,
   until one of them accepts the component. Handlers with a negative priority are never asked.
3. The handler that accepted the component *owns* it, and its other callbacks receive the components it owns.

Symmetry handlers always work on the transformed problem; the original problem is never changed.
Symmetry handling is skipped if dual reductions are disabled, in exact solving mode, or if
``symmetries/enabled`` is ``False``.


The Symhdlr Plugin Interface
============================

A symmetry handler is a subclass of ``pyscipopt.Symhdlr`` that implements at least
``symtryadd(self, symtype, perms, permvars, permvardomcenter, compid, allowbdchgs)``, and is registered
with ``pyscipopt.Model.includeSymhdlr``. The arguments of ``symtryadd`` describe one component:

- ``symtype``: ``SCIP_SYMTYPE.PERM`` for permutation symmetries, ``SCIP_SYMTYPE.SIGNPERM`` for signed permutation symmetries
- ``permvars``: the variables affected by symmetries
- ``perms``: the generators of the component, as lists of indices into ``permvars``. ``perm[i] == j`` means
  that ``permvars[i]`` is mapped to ``permvars[j]``. For signed permutations the lists have length
  ``2 * len(permvars)``, and an index ``j >= len(permvars)`` stands for the reflection of ``permvars[j - len(permvars)]``.
- ``permvardomcenter``: the centers of the variable domains for signed permutations, ``None`` otherwise
- ``compid``: the number of the component
- ``allowbdchgs``: whether the handler may change variable bounds at this point

It returns a dictionary with ``"success"`` (whether the handler takes the component) and, optionally,
``"data"`` (any Python object to attach to the component) and the counts ``"naddedconss"``, ``"nchgbds"``
and ``"naggrvars"`` of the changes it made. In the later callbacks, each component is a ``SymComp`` with
the attributes ``name`` and ``data``.

Basic Structure
---------------

.. code-block:: python

   from pyscipopt import Symhdlr, SCIP_RESULT

   class MySymhdlr(Symhdlr):

       def symtryadd(self, symtype, perms, permvars, permvardomcenter, compid, allowbdchgs):
           # ... decide whether to handle this component ...
           return {"success": True, "data": ...}

       def symprop(self, symcomps, proptiming):
           # ... propagate the components in symcomps ...
           return {"result": SCIP_RESULT.DIDNOTFIND}  # or REDUCEDDOM, CUTOFF, DIDNOTRUN

   scip.includeSymhdlr(MySymhdlr(), "mysymhdlr", "my symmetry handler", propfreq=1)


Example: Inspecting the Detected Symmetries
===========================================

A handler that never accepts a component is a simple way to see which symmetries SCIP found,
without changing how the problem is solved. We print each generator in cycle notation, where
``(a b)`` means that ``a`` and ``b`` are swapped.

.. code-block:: python

   from pyscipopt import Model, Symhdlr

   def cycles(perm, permvars):
       seen = set()
       result = []
       for start, image in enumerate(perm):
           if start in seen or image == start:
               continue
           cycle = []
           k = start
           while k not in seen:
               seen.add(k)
               cycle.append(permvars[k].name)
               k = perm[k]
           result.append("(" + " ".join(cycle) + ")")
       return " ".join(result)

   class SymmetryPrinter(Symhdlr):

       def symtryadd(self, symtype, perms, permvars, permvardomcenter, compid, allowbdchgs):
           print(f"component {compid} has {len(perms)} generators")
           for perm in perms:
               print("  ", cycles(perm, permvars))
           return {"success": False}

Let us use it on a small bin packing problem with three items and three identical bins:

.. code-block:: python

   def binpacking(sizes, nbins, capacity):
       model = Model()
       x = {(i, j): model.addVar(vtype="B", name=f"x_{i}_{j}") for i in range(len(sizes)) for j in range(nbins)}
       y = [model.addVar(vtype="B", obj=1, name=f"y_{j}") for j in range(nbins)]
       for i in range(len(sizes)):
           model.addCons(sum(x[i, j] for j in range(nbins)) == 1)
       for j in range(nbins):
           model.addCons(sum(sizes[i] * x[i, j] for i in range(len(sizes))) <= capacity * y[j])
       return model

   model = binpacking([4, 4, 3], nbins=3, capacity=8)
   model.includeSymhdlr(SymmetryPrinter(), "printer", "prints detected symmetries")
   model.hideOutput()
   model.optimize()

This prints:

.. code-block:: text

   component 0 has 4 generators
      (t_x_0_1 t_x_0_2) (t_x_1_1 t_x_1_2) (t_x_2_1 t_x_2_2) (t_y_1 t_y_2)
      (t_x_1_0 t_x_2_0) (t_x_1_1 t_x_2_1) (t_x_1_2 t_x_2_2)
      (t_x_0_0 t_x_0_1) (t_x_1_0 t_x_1_1) (t_x_2_0 t_x_2_1) (t_y_0 t_y_1)
      (t_x_0_0 t_x_1_0) (t_x_0_1 t_x_1_1) (t_x_0_2 t_x_1_2)

The first and third generators swap two bins, the other two swap two items. Item 2 is smaller than
items 0 and 1, but symmetries are detected on the presolved problem, where any two items fit into a
bin and no three do.


Example: Handling Symmetries by Propagation
===========================================

Now let us handle the symmetries. Among all symmetric copies of a solution, we keep only the
lexicographically largest one with respect to the order of ``permvars``. If ``i`` is the first index
moved by a generator ``perm``, every such solution satisfies

.. math::

   x_i \geq x_{\text{perm}[i]},

and this holds for all generators at once. We store these pairs in the component's ``data`` and
enforce them in ``symprop``: :math:`x_i \geq x_j` lets us raise the lower bound of :math:`x_i` to that
of :math:`x_j`, and lower the upper bound of :math:`x_j` to that of :math:`x_i`. ``inferVarLbSym`` and
``inferVarUbSym`` record the component as the reason for the bound change.

.. code-block:: python

   from pyscipopt import Symhdlr, SCIP_RESULT, SCIP_SYMTYPE

   class FirstMovedSymhdlr(Symhdlr):

       def symtryadd(self, symtype, perms, permvars, permvardomcenter, compid, allowbdchgs):
           if symtype != SCIP_SYMTYPE.PERM:
               return {"success": False}

           pairs = []
           for perm in perms:
               i = next(k for k, image in enumerate(perm) if k != image)
               pairs.append((permvars[i], permvars[perm[i]]))
           return {"success": True, "data": pairs}

       def symprop(self, symcomps, proptiming):
           result = SCIP_RESULT.DIDNOTFIND
           for comp in symcomps:
               for xi, xj in comp.data:
                   infeasible, tightened = self.model.inferVarLbSym(xi, xj.getLbLocal(), comp, 0)
                   if infeasible:
                       return {"result": SCIP_RESULT.CUTOFF}
                   if tightened:
                       result = SCIP_RESULT.REDUCEDDOM

                   infeasible, tightened = self.model.inferVarUbSym(xj, xi.getUbLocal(), comp, 1)
                   if infeasible:
                       return {"result": SCIP_RESULT.CUTOFF}
                   if tightened:
                       result = SCIP_RESULT.REDUCEDDOM
           return {"result": result}

The inequalities are not valid for signed permutations, so the handler rejects those. The last
argument of ``inferVarLbSym`` and ``inferVarUbSym`` is passed to ``symresprop`` during conflict
analysis; without ``symresprop``, SCIP treats these bound changes as part of the conflict.

Registering the Symmetry Handler
--------------------------------

.. code-block:: python

   model = binpacking([4, 4, 3], nbins=3, capacity=8)
   symhdlr = FirstMovedSymhdlr()
   model.includeSymhdlr(
       symhdlr,
       "firstmoved",
       "x_i >= x_perm(i) for the first variable moved by each generator",
       propfreq=1,
   )
   model.optimize()

The default ``priority`` of ``1000000`` is above the ``100000`` to ``300000`` of SCIP's own handlers, so ours
is asked first; with a lower priority it only sees the components SCIP's handlers reject. ``propfreq`` must
be set, since its default of ``-1`` means that ``symprop`` is never called. The other
arguments of ``includeSymhdlr`` work as for propagators, separators and presolvers.

.. note::
   This handler only demonstrates the interface. SCIP's built-in handlers are much stronger.


Other Callbacks and Parameters
==============================

Besides ``symtryadd`` and ``symprop``, a symmetry handler can implement ``symsepalp`` and ``symsepasol``
for separation, ``sympresol`` for presolving, ``symresprop`` for conflict analysis, and ``syminit``,
``symexit``, ``syminitsol``, ``symexitsol`` and ``symfree`` to set up and free its data. The data of a
component lives until the transformed problem is freed.

Each symmetry handler, including your own, gets parameters ``symmetries/<name>/...``. For example,
to stop SCIP's ``rowcol`` handler from being asked to handle components at all:

.. code-block:: python

   scip.setParam("symmetries/rowcol/tryaddpriority", -1)

Other useful parameters are ``symmetries/enabled``, ``symmetries/symtype`` to choose between permutation
(``0``) and signed permutation (``1``) symmetries, and ``symmetries/tryaddtiming`` to compute symmetries
before (``0``) or after (``1``) presolving.

For more details, see SCIP's documentation on
`symmetry handlers <https://www.scipopt.org/doc/html/SYMHDLRS.php>`__.
