# Exact composite scales in solver rows

A frozen negative read need not have a start-independent fixed point. For example, let a parameter exponent be (p),
let a composite forward scale be (F(p)=\max(p,-1)), and let stability require both (p\le0) and (p\le F).
Freezing the latter row at a previous value (k) gives the update
(k\mapsto\max(\min(k,0),-1)), whose fixed points include both (0) and (-1). Only (0) is the
lexicographic maximum.

The solver therefore does not freeze a composite bound when reading it negatively. If (F) bounds terms
(t_1,\ldots,t_m), its ordinary rows give (t_i\le F). The added disjunction
(F\le t_1\lor\cdots\lor F\le t_m) is equivalent to (F=\max_i t_i). Every bound variable in a selected maximum's terms
recursively gets the same constraint; forward, trained, change, noise, and deviation maxima, including shared stream
bounds, are registered. Thus a composite term cannot satisfy the outer split while an inner maximum floats above its
terms. The feasible set is a finite union of rational polyhedra independent of an iteration start. The existing case
search enumerates that union, while each leaf's LP certificate proves its staged lexicographic optimum; the search
certificate proves the selected result maximal over the union. The current Lean checker proves those certificate
facts, but does not separately formalise graph-to-row construction.

The built-share jump at a cone boundary is different: a max-of-min `Envelope` is continuous, so it cannot represent a
genuinely discontinuous share. Exact support requires a regional value with separate negative, equality, and positive
branches before the coordinatewise fallback can be removed.
