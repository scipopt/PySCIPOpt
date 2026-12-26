##@file symhdlr.pxi
#@brief Base class of the Symmetry Handler Plugin
cdef class SymComp:
    @staticmethod
    cdef create(SCIP_SYMCOMP* scip_symcomp):
        if scip_symcomp == NULL:
            raise Warning("cannot create SymComp with SCIP_SYMCOMP* == NULL")
        symcomp = SymComp()
        symcomp.scip_symcomp = scip_symcomp
        return symcomp

    @property
    def name(self):
        if self.scip_symcomp == NULL:
            return ""
        return bytes(SCIPsymcompGetName(self.scip_symcomp)).decode('utf-8')

    @property
    def data(self):
        if self.scip_symcomp == NULL:
            return None
        return <object>SCIPsymcompGetData(self.scip_symcomp)

    def ptr(self):
        return <size_t>self.scip_symcomp

cdef class Symhdlr:
    cdef public Model model
    cdef public str name
    cdef dict _symcomps
    cdef list _permvars

    def symfree(self):
        '''calls destructor and frees memory of symmetry handler'''
        pass

    def syminit(self, symcomps):
        '''initializes symmetry handler'''
        pass

    def symexit(self, symcomps):
        '''calls exit method of symmetry handler'''
        pass

    def syminitsol(self, symcomps):
        '''informs symmetry handler that the branch and bound process is being started'''
        pass

    def symexitsol(self, symcomps, restart):
        '''informs symmetry handler that the branch and bound process data is being freed'''
        pass

    def symtryadd(self, symtype, perms, permvars, permvardomcenter, compid, allowbdchgs):
        '''tries to add a symmetry handling method for the symmetry component compid

        Each permutation in perms is a list of indices into permvars, which is the same list for all components.
        For SCIP_SYMTYPE.PERM, perm[i] is the image of permvars[i]. For SCIP_SYMTYPE.SIGNPERM, a permutation has
        length 2 * len(permvars): index len(permvars) + i stands for permvars[i] reflected at permvardomcenter[i].
        Return a dictionary with "success" and, on success, "data" (available as SymComp.data), "naddedconss",
        "nchgbds" and "naggrvars".'''
        raise NotImplementedError("symtryadd() is a fundamental callback and should be implemented in the derived class")

    def symsepalp(self, symcomps, allowlocal, depth):
        '''separates the current LP solution'''
        return {"result": SCIP_DIDNOTRUN}

    def symsepasol(self, solution, symcomps, allowlocal, depth):
        '''separates the given primal solution'''
        return {"result": SCIP_DIDNOTRUN}

    def symprop(self, symcomps, proptiming):
        '''propagates domains'''
        return {"result": SCIP_DIDNOTRUN}

    def symresprop(self, symcomp, confvar, inferinfo, bdtype, relaxedbd):
        '''resolves the given conflicting bound, that was reduced by the given symmetry component

        The reason has to be reported with SCIPaddConflictLb() and friends, which PySCIPOpt does not wrap yet, so
        keep the default DIDNOTFIND: returning SUCCESS can make SCIP cut off optimal solutions.'''
        return {"result": SCIP_DIDNOTFIND}

    def sympresol(self, symcomps, nrounds, presoltiming,
                  nnewfixedvars, nnewaggrvars, nnewchgvartypes, nnewchgbds, nnewholes,
                  nnewdelconss, nnewaddconss, nnewupgdconss, nnewchgcoefs, nnewchgsides, result_dict):
        '''executes presolving method of symmetry handler'''
        pass


cdef Symhdlr getPySymhdlr(SCIP_SYMHDLR* symhdlr):
    return <Symhdlr>SCIPsymhdlrGetData(symhdlr)

cdef SymComp getPySymComp(Symhdlr PySymhdlr, SCIP_SYMCOMP* symcomp):
    cdef size_t ptr = <size_t>symcomp
    pysymcomp = PySymhdlr._symcomps.get(ptr)
    if pysymcomp is None:
        pysymcomp = SymComp.create(symcomp)
        PySymhdlr._symcomps[ptr] = pysymcomp
    return pysymcomp

cdef list getPySymComps(Symhdlr PySymhdlr, SCIP_SYMCOMP** symcomps, int nsymcomps):
    return [getPySymComp(PySymhdlr, symcomps[i]) for i in range(nsymcomps)]

cdef list getPyPermvars(Symhdlr PySymhdlr, SCIP_VAR** permvars, int npermvars):
    cdef int i
    cdef list cached = PySymhdlr._permvars
    if cached is not None and len(cached) == npermvars:
        for i in range(npermvars):
            if (<Variable>cached[i]).scip_var != permvars[i]:
                break
        else:
            return list(cached)
    cached = [PySymhdlr.model._getOrCreateVar(permvars[i]) for i in range(npermvars)]
    PySymhdlr._permvars = cached
    return list(cached)

cdef SCIP_RETCODE PySymhdlrTryAdd (SCIP* scip, SCIP_SYMHDLR* symhdlr, SYM_SYMTYPE symtype, int** perms, int nperms,
                                   SCIP_VAR** permvars, int npermvars, SCIP_Real* permvardomcenter, SCIP_HASHMAP* permvarmap,
                                   SYM_GRAPH* symgraph, int id, SCIP_SYMCOMPDATA** symcompdata, int* naddedconss,
                                   SCIP_Bool allowbdchgs, int* nchgbds, int* naggrvars, SCIP_Bool* success) noexcept with gil:
    cdef int permlen = npermvars if symtype == SYM_SYMTYPE_PERM else 2 * npermvars
    PySymhdlr = getPySymhdlr(symhdlr)
    pyperms = [[perms[p][i] for i in range(permlen)] for p in range(nperms)]
    if permvardomcenter == NULL:
        pydomcenter = None
    else:
        pydomcenter = [permvardomcenter[i] for i in range(npermvars)]

    result_dict = PySymhdlr.symtryadd(_ENUMS[PY_SCIP_SYMTYPE][symtype], pyperms,
                                      getPyPermvars(PySymhdlr, permvars, npermvars), pydomcenter, id, allowbdchgs)
    assert isinstance(result_dict, dict), "symtryadd() must return a dictionary."
    success[0] = result_dict.get("success", False)
    naddedconss[0] = result_dict.get("naddedconss", 0)
    nchgbds[0] = result_dict.get("nchgbds", 0)
    naggrvars[0] = result_dict.get("naggrvars", 0)
    if success[0]:
        data = result_dict.get("data")
        Py_INCREF(data)
        symcompdata[0] = <SCIP_SYMCOMPDATA*>data
    return SCIP_OKAY

cdef SCIP_RETCODE PySymhdlrFree (SCIP* scip, SCIP_SYMHDLR* symhdlr) noexcept with gil:
    PySymhdlr = getPySymhdlr(symhdlr)
    PySymhdlr.symfree()
    return SCIP_OKAY

cdef SCIP_RETCODE PySymhdlrInit (SCIP* scip, SCIP_SYMHDLR* symhdlr, SCIP_SYMCOMP** symcomps, int nsymcomps) noexcept with gil:
    PySymhdlr = getPySymhdlr(symhdlr)
    PySymhdlr.syminit(getPySymComps(PySymhdlr, symcomps, nsymcomps))
    return SCIP_OKAY

cdef SCIP_RETCODE PySymhdlrExit (SCIP* scip, SCIP_SYMHDLR* symhdlr, SCIP_SYMCOMP** symcomps, int nsymcomps) noexcept with gil:
    cdef int i
    cdef SymComp pysymcomp
    cdef void* data
    PySymhdlr = getPySymhdlr(symhdlr)
    try:
        PySymhdlr.symexit(getPySymComps(PySymhdlr, symcomps, nsymcomps))
    finally:
        for i in range(nsymcomps):
            data = SCIPsymcompGetData(symcomps[i])
            if data != NULL:
                Py_DECREF(<object>data)
            pysymcomp = PySymhdlr._symcomps.pop(<size_t>symcomps[i], None)
            if pysymcomp is not None:
                pysymcomp.scip_symcomp = NULL
        PySymhdlr._permvars = None
    return SCIP_OKAY

cdef SCIP_RETCODE PySymhdlrInitsol (SCIP* scip, SCIP_SYMHDLR* symhdlr, SCIP_SYMCOMP** symcomps, int nsymcomps) noexcept with gil:
    PySymhdlr = getPySymhdlr(symhdlr)
    PySymhdlr.syminitsol(getPySymComps(PySymhdlr, symcomps, nsymcomps))
    return SCIP_OKAY

cdef SCIP_RETCODE PySymhdlrExitsol (SCIP* scip, SCIP_SYMHDLR* symhdlr, SCIP_SYMCOMP** symcomps, int nsymcomps, SCIP_Bool restart) noexcept with gil:
    PySymhdlr = getPySymhdlr(symhdlr)
    PySymhdlr.symexitsol(getPySymComps(PySymhdlr, symcomps, nsymcomps), restart)
    return SCIP_OKAY

cdef SCIP_RETCODE PySymhdlrSepaLP (SCIP* scip, SCIP_SYMHDLR* symhdlr, SCIP_SYMCOMP** symcomps, int nsymcomps,
                                   SCIP_RESULT* result, SCIP_Bool allowlocal, int depth) noexcept with gil:
    PySymhdlr = getPySymhdlr(symhdlr)
    result_dict = PySymhdlr.symsepalp(getPySymComps(PySymhdlr, symcomps, nsymcomps), allowlocal, depth)
    result[0] = result_dict.get("result", <SCIP_RESULT>result[0])
    return SCIP_OKAY

cdef SCIP_RETCODE PySymhdlrSepaSol (SCIP* scip, SCIP_SYMHDLR* symhdlr, SCIP_SOL* sol, SCIP_SYMCOMP** symcomps, int nsymcomps,
                                    SCIP_RESULT* result, SCIP_Bool allowlocal, int depth) noexcept with gil:
    PySymhdlr = getPySymhdlr(symhdlr)
    solution = Solution.create(scip, sol)
    result_dict = PySymhdlr.symsepasol(solution, getPySymComps(PySymhdlr, symcomps, nsymcomps), allowlocal, depth)
    result[0] = result_dict.get("result", <SCIP_RESULT>result[0])
    return SCIP_OKAY

cdef SCIP_RETCODE PySymhdlrProp (SCIP* scip, SCIP_SYMHDLR* symhdlr, SCIP_SYMCOMP** symcomps, int nsymcomps,
                                 SCIP_PROPTIMING proptiming, SCIP_RESULT* result) noexcept with gil:
    PySymhdlr = getPySymhdlr(symhdlr)
    result_dict = PySymhdlr.symprop(getPySymComps(PySymhdlr, symcomps, nsymcomps), _ENUMS[PY_SCIP_PROPTIMING][proptiming])
    result[0] = result_dict.get("result", <SCIP_RESULT>result[0])
    return SCIP_OKAY

cdef SCIP_RETCODE PySymhdlrResProp (SCIP* scip, SCIP_SYMHDLR* symhdlr, SCIP_SYMCOMP* symcomp, SCIP_VAR* infervar, int inferinfo,
                                    SCIP_BOUNDTYPE boundtype, SCIP_BDCHGIDX* bdchgidx, SCIP_Real relaxedbd, SCIP_RESULT* result) noexcept with gil:
    PySymhdlr = getPySymhdlr(symhdlr)
    confvar = PySymhdlr.model._getOrCreateVar(infervar)
    result_dict = PySymhdlr.symresprop(getPySymComp(PySymhdlr, symcomp), confvar, inferinfo,
                                       _ENUMS[PY_SCIP_BOUNDTYPE][boundtype], relaxedbd)
    result[0] = result_dict.get("result", <SCIP_RESULT>result[0])
    return SCIP_OKAY

cdef SCIP_RETCODE PySymhdlrPresol (SCIP* scip, SCIP_SYMHDLR* symhdlr, SCIP_SYMCOMP** symcomps, int nsymcomps, int nrounds,
                                   SCIP_PRESOLTIMING presoltiming, int nnewfixedvars, int nnewaggrvars, int nnewchgvartypes,
                                   int nnewchgbds, int nnewholes, int nnewdelconss, int nnewaddconss, int nnewupgdconss,
                                   int nnewchgcoefs, int nnewchgsides, int* nfixedvars, int* naggrvars, int* nchgvartypes,
                                   int* nchgbds, int* naddholes, int* ndelconss, int* naddconss, int* nupgdconss,
                                   int* nchgcoefs, int* nchgsides, SCIP_RESULT* result) noexcept with gil:
    PySymhdlr = getPySymhdlr(symhdlr)
    result_dict = {}
    result_dict["nfixedvars"]   = nfixedvars[0]
    result_dict["naggrvars"]    = naggrvars[0]
    result_dict["nchgvartypes"] = nchgvartypes[0]
    result_dict["nchgbds"]      = nchgbds[0]
    result_dict["naddholes"]    = naddholes[0]
    result_dict["ndelconss"]    = ndelconss[0]
    result_dict["naddconss"]    = naddconss[0]
    result_dict["nupgdconss"]   = nupgdconss[0]
    result_dict["nchgcoefs"]    = nchgcoefs[0]
    result_dict["nchgsides"]    = nchgsides[0]
    result_dict["result"]       = _ENUMS[PY_SCIP_RESULT][result[0]]
    PySymhdlr.sympresol(getPySymComps(PySymhdlr, symcomps, nsymcomps), nrounds, _ENUMS[PY_SCIP_PRESOLTIMING][presoltiming],
                        nnewfixedvars, nnewaggrvars, nnewchgvartypes, nnewchgbds, nnewholes,
                        nnewdelconss, nnewaddconss, nnewupgdconss, nnewchgcoefs, nnewchgsides, result_dict)
    result[0]       = result_dict["result"]
    nfixedvars[0]   = result_dict["nfixedvars"]
    naggrvars[0]    = result_dict["naggrvars"]
    nchgvartypes[0] = result_dict["nchgvartypes"]
    nchgbds[0]      = result_dict["nchgbds"]
    naddholes[0]    = result_dict["naddholes"]
    ndelconss[0]    = result_dict["ndelconss"]
    naddconss[0]    = result_dict["naddconss"]
    nupgdconss[0]   = result_dict["nupgdconss"]
    nchgcoefs[0]    = result_dict["nchgcoefs"]
    nchgsides[0]    = result_dict["nchgsides"]
    return SCIP_OKAY
