"""Selection over already-evaluated designs; no simulation dependencies."""


def rank_feasible(results, *, constraints, objective):
    """Keep results passing every predicate, then minimize the objective.

    Equal scores retain input order. No feasible results yields an empty list.
    """
    checks = tuple(constraints)
    return sorted((row for row in results if all(check(row) for check in checks)),
                  key=objective)
