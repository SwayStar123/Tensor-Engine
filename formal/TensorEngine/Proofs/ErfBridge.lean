/- Proofs of the generated claim statements of area ErfBridge (`TensorEngine/Generated/ErfBridge.lean`, generated
   from `tensor_engine/claims/erf_bridge.py`). One `<claim>_identity_holds` per claim. Lemmas under `Proofs/ErfBridge/`:
   `Alg` (the generic algorithm, Float by `rfl`, loops as folds), `Series` (Maclaurin branch), `Moments` + `Erfc`
   (Laplace's representation), `Chain` + `Numeric` (continued-fraction truncation bound), `Total` (assembly),
   `GeluBridge` (GELU and its backward). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Generated.ErfBridge
import TensorEngine.Proofs.Common

open MeasureTheory ProbabilityTheory

namespace TensorEngine

theorem erf_bridge_float_is_generic_identity_holds : erf_bridge_float_is_generic_identity :=
  ⟨ErfBridge.taylorLoop_float, ErfBridge.cfLoop_float, ErfBridge.floatErf_eq, fun _ => rfl⟩

theorem erf_bridge_series_identity_holds : erf_bridge_series_identity :=
  ⟨ErfBridge.taylorLoop_real, fun t m h => ErfBridge.erf_taylor_bounds t h m,
    fun t h0 h1 => ErfBridge.erfPos_small t h0 h1⟩

theorem erf_bridge_continued_fraction_identity_holds : erf_bridge_continued_fraction_identity :=
  ⟨fun t ht => ⟨ErfBridge.mom_rec0 t ht, fun n => ⟨ErfBridge.mom_pos t ht n, ErfBridge.mom_rec_succ t ht n⟩⟩,
    fun t ht => ErfBridge.one_sub_erf_eq t ht, fun _ h => ErfBridge.cf_final h,
    fun t h1 h6 => ErfBridge.erfPos_mid t h1 h6⟩

theorem erf_bridge_tail_identity_holds : erf_bridge_tail_identity :=
  fun t h6 => ⟨ErfBridge.erfPos_eq_one t h6, (ErfBridge.one_sub_erf_bounds t (by linarith)).1,
    ErfBridge.erfPos_large t h6⟩

theorem erf_bridge_total_identity_holds : erf_bridge_total_identity :=
  ⟨ErfBridge.erf_neg, fun x => (ErfBridge.realErf_sub_erf x).1, fun x => (ErfBridge.realErf_sub_erf x).2⟩

theorem erf_bridge_gelu_identity_holds : erf_bridge_gelu_identity :=
  ⟨ErfBridge.geluWith_eq, ErfBridge.geluVjpWith_eq, ErfBridge.geluWith_erf, ErfBridge.geluVjpWith_erf,
    fun x => (ErfBridge.gelu_alg_bound x).1, fun x => (ErfBridge.gelu_alg_bound x).2,
    fun dy x => by
      have := ErfBridge.geluVjp_alg_bound dy x
      rw [Ops.normPdf_eq_gaussianPDFReal] at this
      exact this⟩

end TensorEngine
