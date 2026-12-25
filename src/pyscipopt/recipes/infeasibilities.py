from pyscipopt import Model, quicksum


def get_infeasible_constraints(orig_model: Model, verbose: bool = False):
    """
    Given a model, adds slack variables to all the constraints and minimizes a binary variable that indicates if they're positive.
    Positive slack variables correspond to infeasible constraints.

    Returns the number of infeasibilities and a dictionary from constraint names to the absolute values of the slacks.
    If several constraints have the same name, the later ones get the keys "name (2)", "name (3)", ...
    """
    
    model = Model(sourceModel=orig_model, origcopy=True) # to preserve the model

    slack      = {}
    aux        = {}
    binary     = {}
    aux_binary = {}

    for c in model.getConss():

        # constraint names are not necessarily unique
        key = c.name
        i = 2
        while key in slack:
            key = "%s (%d)" % (c.name, i)
            i += 1

        slack[key] = model.addVar(lb=-float("inf"), name="s_"+key) 
        model.addConsCoeff(c, slack[key], 1)
        binary[key] = model.addVar(vtype="B") # Binary variable to get minimum infeasible constraints. See PR #857.

        # getting the absolute value because of <= and >= constraints 
        aux[key] = model.addVar()
        model.addCons(aux[key] >= slack[key])
        model.addCons(aux[key] >= -slack[key])
        
        # modeling aux > 0 => binary = 1 constraint. See https://or.stackexchange.com/q/12142/5352 for an explanation
        aux_binary[key] = model.addVar(vtype="B")
        model.addCons(binary[key]+aux_binary[key] == 1)
        model.addConsSOS1([aux[key], aux_binary[key]])

    model.setObjective(quicksum(binary.values()))
    model.hideOutput()
    model.optimize()

    n_infeasibilities_detected = 0
    for name in binary:
        if model.isInfinity(model.getVal(binary[name])) or model.isGT(model.getVal(binary[name]), 0):
            n_infeasibilities_detected += 1
            print("Constraint %s is causing an infeasibility." % name)

    if verbose:
        if n_infeasibilities_detected > 0:
            print("If the constraint names are unhelpful, consider giving them\
                a suitable name when creating the model with model.addCons(..., name=\"the_name_you_want\")")
        else:
            print("Model is feasible.")
    
    return n_infeasibilities_detected, aux
