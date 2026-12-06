/- The T-step SGD MLP program has PolySmooth input maps (task 41): `h1F`, `h2F`, `vF`, `d2F` and `tPhi` are PolySmooth
   in the G-vars of the program whenever `act` and `act'` are, for any readout derivative `dl` and any step size,
   because `dl` and the moments only enter as constants. -/
import TensorEngine.Proofs.Programs.General.X.MlpTDefs
import TensorEngine.Proofs.Programs.Univ.PolyComp

open scoped ContDiff

noncomputable section

namespace TensorEngine.Programs.Univ

open GenX

/-- Reading a row by natural index is a coordinate (or the constant 0 past the end). -/
theorem polySmooth_coord_eg {k : ℕ} (s : ℕ) : PolySmooth fun u : Fin k → ℝ => eg u s := by
  by_cases hs : s < k
  · simpa [eg, hs] using polySmooth_coord (⟨s, hs⟩ : Fin k)
  · simpa [eg, hs] using polySmooth_const (k := k) 0

section

variable {k : ℕ} {act dact : ℝ → ℝ} (dl : ℝ → ℝ) (η : ℝ) (T : ℕ)
  (ha : PolySmooth fun u : Fin 1 → ℝ => act (u 0)) (hd : PolySmooth fun u : Fin 1 → ℝ => dact (u 0))
  {ug : (Fin k → ℝ) → ℕ → ℝ} (hu : ∀ s, PolySmooth fun x => ug x s) (mo : ℕ → ℝ)

include ha hd hu

theorem polySmooth_h1F (t : ℕ) : PolySmooth fun x => h1F act dact η T (ug x) mo t := by
  induction t using Nat.strong_induction_on with
  | _ t ih =>
    cases t with
    | zero => simpa [h1F_zero, h1F_succ] using hu 0
    | succ t =>
      have hsum : PolySmooth fun x => ∑ r : Fin t, mo (qIdx T r t) * act (h1F act dact η T (ug x) mo r) :=
        PolySmooth.sum _ fun r _ => (polySmooth_const _).mul (ha.comp_real (ih r (by omega)))
      have hrec : (fun x => h1F act dact η T (ug x) mo (t + 1)) = fun x => h1F act dact η T (ug x) mo t
          - η * (ug x (bIdx T t) - η * ∑ r : Fin t, mo (qIdx T r t) * act (h1F act dact η T (ug x) mo r))
            * dact (h1F act dact η T (ug x) mo t) := funext fun x => by rw [h1F_succ]
      rw [hrec]
      exact (ih t t.lt_succ_self).sub ((((hu _).sub (hsum.const_mul η)).const_mul η).mul
        (hd.comp_real (ih t t.lt_succ_self)))

theorem polySmooth_h2F (t : ℕ) : PolySmooth fun x => h2F act dact dl η T (ug x) mo t := by
  induction t using Nat.strong_induction_on with
  | _ t ih =>
    have hinner : ∀ r : Fin t, PolySmooth fun x => ug x 1 - η * ∑ s : Fin r, dl (mo (outIdx T s))
        * act (h2F act dact dl η T (ug x) mo s) := fun r =>
      (hu 1).sub ((PolySmooth.sum _ fun (s : Fin r) _ => (polySmooth_const _).mul
        (ha.comp_real (ih s (s.isLt.trans r.isLt)))).const_mul η)
    have hrec : (fun x => h2F act dact dl η T (ug x) mo t) = fun x => ug x (fIdx T t) - η * ∑ r : Fin t,
        mo (pIdx T r t) * (dl (mo (outIdx T r)) * (ug x 1 - η * ∑ s : Fin r, dl (mo (outIdx T s))
          * act (h2F act dact dl η T (ug x) mo s)) * dact (h2F act dact dl η T (ug x) mo r)) :=
      funext fun x => by rw [h2F_unroll]
    rw [hrec]
    exact (hu _).sub ((PolySmooth.sum _ fun r _ => (polySmooth_const _).mul
      (((hinner r).const_mul _).mul (hd.comp_real (ih r r.isLt)))).const_mul η)

theorem polySmooth_vF (t : ℕ) : PolySmooth fun x => vF act dact dl η T (ug x) mo t := by
  simp_rw [vF_eq]
  exact (hu 1).sub ((PolySmooth.sum _ fun (s : Fin t) _ => (polySmooth_const _).mul
    (ha.comp_real (polySmooth_h2F dl η T ha hd hu mo s))).const_mul η)

theorem polySmooth_d2F (t : ℕ) : PolySmooth fun x => d2F act dact dl η T (ug x) mo t :=
  (((polySmooth_vF dl η T ha hd hu mo t).const_mul _).mul
    (hd.comp_real (polySmooth_h2F dl η T ha hd hu mo t)))

end

/-- The input maps of the T-step program, for every stage and every frozen moment row. -/
theorem polySmooth_tPhi {act dact : ℝ → ℝ} (dl : ℝ → ℝ) (η : ℝ) (T : ℕ)
    (ha : PolySmooth fun u : Fin 1 → ℝ => act (u 0)) (hd : PolySmooth fun u : Fin 1 → ℝ => dact (u 0))
    (k : ℕ) (m : Fin k → ℝ) : PolySmooth (tPhi act dact dl η T k m) := by
  have hu : ∀ s, PolySmooth fun u : Fin k → ℝ => eg u s := polySmooth_coord_eg
  unfold tPhi filterPhi
  split_ifs
  · exact ha.comp_real (polySmooth_h1F η T ha hd hu (eg m) _)
  · exact polySmooth_d2F dl η T ha hd hu (eg m) _
  · exact polySmooth_const 1

end TensorEngine.Programs.Univ
