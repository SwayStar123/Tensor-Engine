/- Limit row map coordinates with vanishing coefficients: if instruction k has no earlier use in its own class and every
   opposite-class coefficient c*_kt and every h*_kt is 0, its G-var coordinate of the row map is its pivot times its own
   Gaussian coordinate (`zG_coord_free`; `zG_first_use` is the case of a first use). The limit parameters have h* = 0
   (`pgStar_one`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.General.RowBasic
import TensorEngine.Proofs.Programs.Resampling.Arrays

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.NormNet

open TensorEngine.Programs TensorEngine.Programs.GenX

section Free

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

lemma zG_coord_free {k : ℕ} (h1 : ∀ s < k, cls mat tr s ≠ cls mat tr k) :
    ∀ m (hm : k + 1 ≤ m) (θ : GenX.ParG m) (e : Fin m → ℝ), (∀ t < k, GenX.pg θ 1 k t = 0) →
      (∀ t < k, cls mat tr t = oppClass mat tr k → GenX.pg θ 2 k t = 0) →
      GenX.zG mat tr σ φ m θ e ⟨k, hm⟩ = GenX.pg θ 0 k k * e ⟨k, hm⟩ := by
  intro m hm
  induction m, hm using Nat.le_induction with
  | base =>
      intro θ e hθ1 hθ2
      have hl : (⟨k, Nat.lt_succ_self k⟩ : Fin (k + 1)) = Fin.last k := rfl
      rw [hl]
      show (Fin.snoc (α := fun _ => Fin 2 → ℝ) (GenX.stG mat tr σ φ k (GenX.restP θ) (Fin.init e))
        ![GenX.newG mat tr θ (GenX.stG mat tr σ φ k (GenX.restP θ) (Fin.init e)) (eg e),
          GenX.newD mat tr σ φ θ (GenX.stG mat tr σ φ k (GenX.restP θ) (Fin.init e))] (Fin.last k)) 0 = _
      rw [Fin.snoc_last]
      show GenX.newG mat tr θ (GenX.stG mat tr σ φ k (GenX.restP θ) (Fin.init e)) (eg e) = _
      have hs : ∀ s : Fin k, ¬ cls mat tr s = cls mat tr k := fun s => h1 s s.isLt
      unfold GenX.newG GenX.aRow
      have e1 : ∀ t : Fin k, (if cls mat tr t = oppClass mat tr k then GenX.pg θ 1 k t
          * sg (GenX.stG mat tr σ φ k (GenX.restP θ) (Fin.init e)) 1 t else 0) = 0 := by
        intro t
        split_ifs
        · rw [hθ1 t t.isLt, zero_mul]
        · rfl
      have e2 : ∀ t : Fin k, (if cls mat tr t = oppClass mat tr k then GenX.pg θ 2 k t
          * sg (GenX.stG mat tr σ φ k (GenX.restP θ) (Fin.init e)) 1 t else 0) = 0 := by
        intro t
        split_ifs with h
        · rw [hθ2 t t.isLt h, zero_mul]
        · rfl
      simp only [hs, if_false, Finset.sum_const_zero, zero_add, e1, e2, sub_zero, add_zero, eg_last]
  | succ m hm ih =>
      intro θ e hθ1 hθ2
      have hc : (⟨k, Nat.lt_of_lt_of_le (Nat.lt_succ_self k) (hm.trans (Nat.le_succ m))⟩ : Fin (m + 1))
          = Fin.castSucc ⟨k, hm⟩ := rfl
      rw [hc]
      have := congrFun (GenX.init_zGM mat tr σ φ θ e) ⟨k, hm⟩
      simp only [Fin.init] at this
      rw [this, ih (GenX.restP θ) (Fin.init e)
        (fun t ht => by rw [GenX.pg_restP θ 1 hm (ht.trans hm)]; exact hθ1 t ht)
        (fun t ht hc => by rw [GenX.pg_restP θ 2 hm (ht.trans hm)]; exact hθ2 t ht hc), GenX.pg_restP θ 0 hm hm]
      rfl

end Free

end TensorEngine.Programs.NormNet
