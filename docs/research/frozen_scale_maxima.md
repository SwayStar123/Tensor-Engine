# Exact composite scales in solver rows

A frozen negative read need not have a start-independent fixed point. For example, let a parameter exponent be (p),
let a composite forward scale be (F(p)=\max(p,-1)), and let stability require both (p\le0) and (p\le F).
Freezing the latter row at a previous value (k) gives the update
(k\mapsto\max(\min(k,0),-1)), whose fixed points include both (0) and (-1). Only (0) is the
lexicographic maximum.

Negative composite reads add attainment splits recursively: for `F >= t_i`, require some `F <= t_i`. Certificates
verify the resulting finite case search; graph-to-row construction remains unformalized.

The built-share jump at a cone boundary is different: a max-of-min `Envelope` is continuous, so it cannot represent a
genuinely discontinuous share. Exact support requires a regional value with separate negative, equality, and positive
branches before the coordinatewise fallback can be removed.
