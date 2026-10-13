/- The part of `Rules/Examples.lean` with the lemmas that use neither the proven claims nor the rule model. -/
import TensorEngine.Rules.Exp

namespace TensorEngine.Rules

namespace Mlp2

def width (q : Rat) : Exp := [("width", q)]

end Mlp2

/- The behaviour dump's `attn_plain` (`tests/models.py`, `attention_block()`: one pre-norm attention block over a
    growing number of positions, width scaling d_model and the heads) with the parameterization `solve.derive_for`
    finds for Adam under the default assumptions; checked equal to solve's evaluation by the differential test
    (`sweep_builtin name=attn_plain_adam`). -/
namespace Attn

def width (q : Rat) : Exp := [("width", q)]
def seq (q : Rat) : Exp := [("seq", q)]

end Attn

/- The behaviour dump's `deep` (`tests/models.py`, `deep_transformer()`: a width- and depth-scaled pre-norm transformer,
   one representative layer standing for L = N^depth layers on the residual stream, QK-norm, GELU MLP, the branch
   multiplier derived) with the parameterization `solve.derive_for` finds for Adam under the default assumptions;
   checked equal to solve's evaluation by the differential test (`sweep_builtin name=deep_adam`). The stream needs
   two sweeps (its accumulated change found in the first, confirmed in the second). -/
namespace Deep

def width (q : Rat) : Exp := [("width", q)]
def depth (q : Rat) : Exp := [("depth", q)]

end Deep

end TensorEngine.Rules
