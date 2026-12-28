| file | cut | verdict | reason |
|---|---|---|---|
| test_frontend.py | delete wrong_executor_output | OK | plants/frontend.py::_doubled_executor in GRAPH_CHECK_FAULTS; output-comparison message still asserted by small_output_entries and second_output[value] |
| test_frontend.py | small_output_entries: 1e-10 only | OK | same test; smaller scale dominates for an absolute floor |
| test_frontend.py | gradient large outputs: drop (all,1e-4) | OK | (all,1e-10) same shape, harder |
| test_frontend.py | small gradient columns: 1e-10 only | OK | same dominance |
| test_frontend.py | scalar gain gradient: 1e-10 only | OK | same dominance |
| test_frontend.py | delete scalar_lerp corrupt gradient | OK | _bent_gradient plant and scalar_gain test cover the generic comparison; lerp gradients checked by test_scalar_lerp_executes_... |
| test_frontend.py | flatten/vit/table/cls/golden reduce: cached vit_rules | OK | identical trace call, deepcopy per call |
| test_frontend.py | delete token_mixing refusal | OK | frontend_cases_misc linear/functional/conv1d/matmul hit every TOKEN_MIXING raise |
| test_frontend.py | sqrt_d attention: n_layer=1 | OK (fix line length) | second block identical; new line is 122 chars, over line-length 120 |
| test_frontend.py | sdpa gqa: widths 32,64 | OK | fused vs explicit rule equality, both head pairs kept |
| test_frontend.py | delete gqa head validation | OK | refusals_0 guard (6,4) plus end-to-end regex with message |
| test_frontend.py | depth stacks: drop (2,3) refusal | OK | cases_stacks second assert, same raise and message |
| test_frontend.py | setup/orthogonal/stack-depth/encoding caching | OK | same trace; encodings independent of objective |
| test_frontend.py | softmax mask: HDiT -> Unmasked | OK | default sdpa gives mask none, as HDiT's sdpa did |
| test_frontend.py | score bias: drop (2,None) | OK | (4,None) kept |
| test_frontend.py | T5: keep (True,8),(False,2) | OK | both directions, read and unread rows; lint generic |
| test_frontend.py | conv2d hard uses: widths (4,8) only | MUST-FIX (comment) | assertion independent of base width; comment above still says 'below (4) or above (32)' |
| test_frontend.py | delete conv padding modes / string padding | OK | module conformance (check=True, planted by worker) and same_padded test (default check) |
| test_frontend.py | nanogpt: depth 3 only; torchvision: (16,3) only | OK | off base on the axes; base checked by trace |
| test_frontend.py | delete trace_declares_positions_as_fixed | OK | hard_parameter_uses asserts positions == Mono() on a BTF linear |
| test_generality_audit_frontend.py | delete softmax module traces like function + _Body branches | OK (fix doc ref) | test_an_nn_softmax_module_traces_as_... compares ops, attrs, rules; docs/research/generality_audit_detail.md:211 still cites the deleted test |

No plants run by the reviewer (survivors confirmed by reading). pyflakes clean.
