/- Side markers of a claim statement: the identity on `Prop`. A conjunct serving one side of the claim only (a lower
   bound's own conditions, say) is wrapped in `Side.upper` / `Side.lower`; `tools/formalization_map.py` reads them. -/
namespace TensorEngine.Side

abbrev upper (p : Prop) : Prop := p

abbrev lower (p : Prop) : Prop := p

end TensorEngine.Side
