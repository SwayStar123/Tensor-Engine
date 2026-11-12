/- The special cases of general NETSOR⊤ without nondegeneracy hypotheses (round 3).
   * Limit parameters without h- and c-entries (no Ż terms, `CFree`): the general limit row map is the linear map
     `mv (limStage (cls mat tr))` with zero pivots allowed (`zG_cfree`: a zero pivot s gives λ_s L_ss = 0, but then
     every later Cholesky coefficient L_ks of its class is (…)/0 = 0 too, so the term L_ks γ_s vanishes on both
     sides). Programs without transposes are such (`zG_false_free`), so the reuse master theorem holds without
     `NonDegenerate` (`netsor_master_reuse_free`); so are BP-like programs (`Degenerate/BPLike.lean`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.Degenerate.Bridge
import TensorEngine.Proofs.Programs.General.Special

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)

/-! ### Parameters without h- and c-entries -/

/-- No h- and c-entries (slots 1 and 2): the limit has no Ż terms. -/
def CFree {k : ℕ} (θ : ParG k) : Prop := ∀ s t, pg θ 1 s t = 0 ∧ pg θ 2 s t = 0

lemma cfree_restP {k : ℕ} {θ : ParG (k + 1)} (hθ : CFree θ) : CFree (restP θ) := by
  intro s t
  by_cases h : s < k ∧ t < k
  · rw [pg_restP θ 1 h.1 h.2, pg_restP θ 2 h.1 h.2]
    exact hθ s t
  · unfold pg
    constructor <;> split_ifs with h1 h2 <;> first | rfl | exact absurd ⟨h1, h2⟩ h

lemma cfree_growP {k : ℕ} {θ : ParG k} {r : Fin (k + 1) → Fin 4 → ℝ} (hθ : CFree θ)
    (hr : ∀ t, r t 1 = 0 ∧ r t 2 = 0) : CFree (growP θ r) := by
  have hq : ∀ q : Fin 4, (q = 1 ∨ q = 2) → ∀ s t, pg (growP θ r) q s t = 0 := by
    intro q hq s t
    have hθq : pg θ q s t = 0 := by rcases hq with rfl | rfl <;> simp [hθ s t]
    rcases lt_trichotomy s k with hs | rfl | hs
    · rcases lt_trichotomy t k with ht | rfl | ht
      · rw [pg_growP_old θ r q hs ht, hθq]
      · exact pg_growP_pad θ r q hs
      · unfold pg
        rw [dif_pos (hs.trans (Nat.lt_succ_self k)), dif_neg (by omega)]
    · by_cases ht : t < s + 1
      · rw [pg_growP_new θ r q ht]
        rcases hq with rfl | rfl <;> simp [hr]
      · unfold pg
        rw [dif_pos (Nat.lt_succ_self s), dif_neg ht]
    · unfold pg
      rw [dif_neg (by omega)]
  exact fun s t => ⟨hq 1 (Or.inl rfl) s t, hq 2 (Or.inr rfl) s t⟩

variable {mat tr} in
lemma aRow_cfree {k m : ℕ} {θ : ParG m} (hθ : CFree θ) (S : Fin k → Fin 2 → ℝ) (e : ℕ → ℝ) (s : ℕ) :
    aRow mat tr θ S e s = e s := by
  simp [aRow, (hθ _ _).1]

variable {mat tr} in
lemma gamRow_cfree {k m : ℕ} {θ : ParG m} (hθ : CFree θ) (S : Fin k → Fin 2 → ℝ) (e : ℕ → ℝ) (s : ℕ) :
    gamRow mat tr θ S e s = pg θ 3 s s * (pg θ 0 s s * e s) := by
  simp [gamRow, aRow_cfree hθ, (hθ _ _).2]

variable {mat tr} in
lemma newG_cfree {k : ℕ} {θ : ParG (k + 1)} (hθ : CFree θ) (S : Fin k → Fin 2 → ℝ) (e : ℕ → ℝ) :
    newG mat tr θ S e = (∑ s : Fin k, if cls mat tr s = cls mat tr k then
      pg θ 0 k s * (pg θ 3 s s * (pg θ 0 s s * e s)) else 0) + pg θ 0 k k * e k := by
  simp [newG, aRow_cfree hθ, gamRow_cfree hθ, (hθ _ _).2]

/-- Without transposes the limit parameters have no h- and c-entries. -/
lemma cfree_false {K : ℕ} : ∀ k, CFree (thetaStarG mat (fun _ => false) σ φ K k)
  | 0 => fun s t => by simp [pg]
  | k + 1 => cfree_growP (cfree_false k) fun t => ⟨by simp [newRowStar], by simp [newRowStar, not_opp_false]⟩

variable (hφ : ∀ m, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ m) L p)
include hφ

/-- **Without c-entries the limit row is linear**: `zG` is `mv (limStage (cls mat tr))`, zero pivots allowed. -/
theorem zG_cfree {K : ℕ}
    (hC : ∀ k ≤ K, CFree (thetaStarG mat tr σ φ K k)) :
    ∀ k, k ≤ K → ∀ ξ, zG mat tr σ φ k (thetaStarG mat tr σ φ K k) ξ = mv (limStage (cls mat tr) σ φ k) ξ := by
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ih =>
  intro hk ξ
  cases k with
  | zero => exact funext fun c => c.elim0
  | succ k =>
      have hφc : ∀ m, Continuous (φ m) := fun m => by
        obtain ⟨L', p', h'⟩ := hφ m
        exact h'.continuous
      have hkK : k < K := Nat.lt_of_succ_le hk
      set θ := thetaStarG mat tr σ φ K (k + 1)
      have hθ : CFree θ := hC (k + 1) hk
      have hgram : ∀ u ≤ k, gramG mat tr σ φ u (thetaStarG mat tr σ φ K u)
          = limGram σ φ (limStage (cls mat tr) σ φ u) := by
        intro u hu
        funext a b
        unfold gramG limGram
        simp_rw [ih u (Nat.lt_succ_of_le hu) (hu.trans (Nat.le_of_succ_le hk))]
      have hrow : ∀ t (ht : t ≤ k), pg θ 0 k t = cholRec (cls mat tr) (limGram σ φ (limStage (cls mat tr) σ φ k)) k t := by
        intro t ht
        rw [pg_thetaStarG mat tr σ φ K (k + 1) k (Nat.lt_succ_self k) t ht]
        show cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ K k)) k t = _
        rw [hgram k le_rfl]
      -- a stored pivot times its inverse is 1, or the pivot is 0 and so is the coefficient of row k
      have hpiv : ∀ s < k, cls mat tr s = cls mat tr k →
          pg θ 3 s s * pg θ 0 s s = 1 ∨ cholRec (cls mat tr) (limGram σ φ (limStage (cls mat tr) σ φ k)) k s = 0 := by
        intro s hs hm
        rw [pg_thetaStarG mat tr σ φ K (k + 1) s (hs.trans (Nat.lt_succ_self k)) s le_rfl,
          pg_thetaStarG mat tr σ φ K (k + 1) s (hs.trans (Nat.lt_succ_self k)) s le_rfl]
        have hU : usedLater mat K s := usedLater_of mat hs hkK ((cls_eq_iff mat tr).1 hm).1.symm
        show (if (s : ℕ) = s ∧ usedLater mat K s then
            (cholRec (cls mat tr) (gramG mat tr σ φ s (thetaStarG mat tr σ φ K s)) s s)⁻¹ else 0)
          * cholRec (cls mat tr) (gramG mat tr σ φ s (thetaStarG mat tr σ φ K s)) s s = 1 ∨ _
        rw [if_pos ⟨rfl, hU⟩, hgram s hs.le]
        by_cases hne : cholRec (cls mat tr) (limGram σ φ (limStage (cls mat tr) σ φ s)) s s = 0
        · right
          rw [cholRec_lt_same (cls mat tr) _ hs hm, cholRec_congr (cls mat tr) s
            (fun c d hc hd => limGram_stage (cls mat tr) σ φ hφc hs.le hc hd) s, hne, div_zero]
        · exact Or.inl (inv_mul_cancel₀ hne)
      have hrest : restP θ = thetaStarG mat tr σ φ K k := restP_growP _ _
      funext c
      refine Fin.lastCases ?_ (fun c' => ?_) c
      · show stG mat tr σ φ (k + 1) θ ξ (Fin.last k) 0 = mv (limStage (cls mat tr) σ φ (k + 1)) ξ (Fin.last k)
        simp only [stG, Fin.snoc_last, Matrix.cons_val_zero]
        rw [newG_cfree hθ]
        simp only [mv, limStage, Fin.lastCases_last]
        rw [Fin.sum_univ_castSucc, eg_last, hrow k le_rfl]
        congr 1
        refine sum_congr rfl fun s _ => ?_
        simp only [Fin.val_castSucc]
        by_cases hm : cls mat tr s = cls mat tr k
        · rw [if_pos hm, hrow s s.isLt.le]
          rcases hpiv s s.isLt hm with h1 | h0
          · rw [← mul_assoc (pg θ 3 s s), h1, one_mul,
              show eg ξ (s : ℕ) = ξ (Fin.castSucc s) from eg_of_lt ξ (Fin.castSucc s)]
          · rw [h0, zero_mul, zero_mul]
        · rw [if_neg hm, cholRec_lt_ne (cls mat tr) _ s.isLt hm, zero_mul]
      · show stG mat tr σ φ (k + 1) θ ξ (Fin.castSucc c') 0 = _
        simp only [stG, Fin.snoc_castSucc]
        rw [mv_limStage_castSucc (cls mat tr) σ φ k ξ c', hrest]
        exact congrFun (ih k (Nat.lt_succ_self k) (Nat.le_of_succ_le hk) (Fin.init ξ)) c'

/-- **Without transposes the general limit is the stage-2 limit, zero pivots allowed.** -/
theorem zG_false_free {K : ℕ} :
    ∀ k, k ≤ K → ∀ ξ, zG mat (fun _ => false) σ φ k (thetaStarG mat (fun _ => false) σ φ K k) ξ
      = mv (limStage mat σ φ k) ξ := by
  intro k hk ξ
  rw [zG_cfree mat _ σ φ hφ (fun k _ => cfree_false mat σ φ k) k hk ξ,
    limStage_classmap σ φ _ _ (fun _ _ => cls_false_iff mat)]

lemma gramG_false {K u : ℕ} (hu : u ≤ K) :
    gramG mat (fun _ => false) σ φ u (thetaStarG mat (fun _ => false) σ φ K u) = limGram σ φ (limStage mat σ φ u) := by
  funext a b
  unfold gramG limGram
  simp_rw [zG_false_free mat σ φ hφ u hu]

/-- **Stage 2 is a special case of the general theorem.** Without transposes: stage 2's nondegeneracy implies
    `NonDegenerateG`, the executed programs coincide, and the general limit is the stage-2 limit (for every test
    function), so `netsorGen_master` restricted to `tr ≡ false` is `netsor_master_reuse`. -/
theorem netsorGen_reduces_to_reuse {K : ℕ} (hND : NonDegenerate mat σ φ K) :
    NonDegenerateG mat (fun _ => false) σ φ K ∧
    (∀ n, gvarsT mat (fun _ => false) σ φ n K = gvarsR mat σ φ n K) ∧
    ∀ ψ : (Fin K → ℝ) → ℝ, ∫ ξ, ψ (zG mat (fun _ => false) σ φ K (thetaStarG mat (fun _ => false) σ φ K K) ξ)
        ∂(stdPi K) = ∫ ξ, ψ (mv (limStage mat σ φ K) ξ) ∂(stdPi K) := by
  have hφc : ∀ m, Continuous (φ m) := fun m => by
    obtain ⟨L', p', h'⟩ := hφ m
    exact h'.continuous
  refine ⟨fun u j huj hjK hm => ?_, fun n => gvarsT_false mat σ φ n K, fun ψ => ?_⟩
  · rw [gramG_false mat σ φ hφ (huj.trans hjK).le, cholRec_false,
      cholRec_congr mat u (fun c d hc hd => (limGram_stage mat σ φ hφc huj.le hc hd).symm) u]
    exact hND j u huj hjK hm
  · simp_rw [zG_false_free mat σ φ hφ K le_rfl]

/-- **Master theorem for NETSOR programs with matrix reuse, no nondegeneracy hypothesis.** -/
theorem netsor_master_reuse_free (k : ℕ) :
    ∀ (ψ : (Fin k → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz ψ L p → ∀ ε > 0,
      Tendsto (fun n => matsLaw M n {Ws | ε ≤ |(∑ i, ψ (gvarsR mat σ φ n k Ws i)) / n
          - ∫ ξ, ψ (mv (limStage mat σ φ k) ξ) ∂(stdPi k)|}) atTop (𝓝 0) := by
  intro ψ L p hψ ε hε
  have h := netsorGen_master_free mat (fun _ => false) σ φ hφ k ψ L p hψ ε hε
  simp_rw [gvarsT_false mat σ φ, zG_false_free mat σ φ hφ k le_rfl] at h
  exact h

end TensorEngine.Programs
