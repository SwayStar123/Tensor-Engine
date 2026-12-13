/- TP2's BP-like NETSOR⊤ programs (`BPLike`): every Ż coefficient c* of the general limit vanishes
   (`thetaStarG_cfree`). Negating the odd coordinates of ξ (readouts and transposed uses) negates the odd G-vars and
   the transposed uses' directions and fixes the rest (`stG_flip`); a c*_tk pairs the answer of a forward use with
   the residual of a transposed use of one matrix (or the reverse), one odd and one even, so its integrand is odd.
   With c* = 0 the limit row is the linear map `mv (limStage (cls mat tr))` (`zG_cfree`, `zG_bplike`), whose
   covariance is TP2's `eqn:extendedMuSigma` by `limit_kernel_free` with the class map `cls mat tr`. -/
import TensorEngine.Proofs.Programs.Degenerate.Special
import TensorEngine.Proofs.Programs.General.BPLikeDefs

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs

open Limits (PseudoLipschitz)
open GenX (restP newD aRow)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)
  (rd : Fin M → Bool)

/-! ### Signs -/

/-- ±1 by a parity. -/
def pm (b : Bool) : ℝ := if b then -1 else 1

/-- A scalar register can itself be odd under the joint readout flip. -/
def SignedMomentFeedback {width : ℕ → ℕ} (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin (width k) → ℝ) → ℝ)
    (rowOdd scalarOdd tr : ℕ → Bool) (T : ℕ) : Prop :=
  (∀ k < T, ∀ m u, φ k (flipB scalarOdd m) (flipB rowOdd u) = pm (tr k) * φ k m u) ∧
  (∀ b < T, ∀ m u, ψ b (flipB scalarOdd m) (flipB rowOdd u) = pm (scalarOdd b) * ψ b m u)

lemma flipB_apply {k : ℕ} (b : ℕ → Bool) (u : Fin k → ℝ) (s : Fin k) : flipB b u s = pm (b s) * u s := by
  unfold flipB pm
  cases b s <;> simp

lemma flipB_eq_flipA {k : ℕ} (b : ℕ → Bool) (u : Fin k → ℝ) :
    flipB b u = flipA (univ.filter fun s : Fin k => b s = true) u := by
  funext s
  simp [flipB, flipA]

lemma eg_flipB {k : ℕ} (b : ℕ → Bool) (u : Fin k → ℝ) (s : ℕ) : eg (flipB b u) s = pm (b s) * eg u s := by
  unfold eg
  split_ifs with h
  · exact flipB_apply b u ⟨s, h⟩
  · ring

/-- Under BP-like, a use t opposite to k (same matrix, other orientation) has output parity ≠ k's input parity. -/
lemma pm_opp {K : ℕ} (hBP : BPLike mat tr φ rd K) {t k : ℕ} (htk : t < k) (hk : k < K)
    (hopp : cls mat tr t = oppClass mat tr k) : pm (oddG mat tr rd t) * pm (tr k) = -1 := by
  obtain ⟨hm, hne⟩ := (cls_eq_opp_iff mat tr).1 hopp
  have hrd : rd (mat k) = false := by
    by_contra h
    have h' : rd (mat k) = true := by simpa using h
    have h1 := (hBP k hk).1 h'
    have h2 := (hBP t (htk.trans hk)).1 (hm ▸ h')
    exact hne (h2.trans h1.symm)
  have hodd : oddG mat tr rd t = tr t := by simp [oddG, hm, hrd]
  rw [hodd]
  cases h1 : tr t <;> cases h2 : tr k <;> simp_all [pm]

/-! ### The sign symmetry of the row map -/

/-- The input of k as a function of the odd-flipped G-vars: negated iff k is a transposed use. -/
lemma inp_flipB {K k : ℕ} (hBP : BPLike mat tr φ rd K) (hk : k < K) (v : Fin k → ℝ) :
    inp σ φ k k (flipB (oddG mat tr rd) v) = pm (tr k) * inp σ φ k k v := by
  unfold inp
  rw [dif_pos le_rfl, dif_pos le_rfl]
  have e : (fun i => flipB (oddG mat tr rd) v (Fin.castLE le_rfl i))
      = flipB (oddG mat tr rd) (fun i => v (Fin.castLE le_rfl i)) := by
    funext i
    simp [flipB]
  rw [e, (hBP k hk).2]
  cases tr k <;> simp [pm]

/-- **Sign symmetry.** Negating the odd coordinates of the row negates the odd G-vars and the directions of the
    transposed uses, for parameters without c-entries. -/
theorem stG_flip {K : ℕ} (hBP : BPLike mat tr φ rd K) : ∀ k ≤ K, ∀ (θ : ParG k), CFree θ → ∀ ξ (s : Fin k),
    stG mat tr σ φ k θ (flipB (oddG mat tr rd) ξ) s 0 = pm (oddG mat tr rd s) * stG mat tr σ φ k θ ξ s 0 ∧
    stG mat tr σ φ k θ (flipB (oddG mat tr rd) ξ) s 1 = pm (tr s) * stG mat tr σ φ k θ ξ s 1
  | 0, _, _, _, _, s => s.elim0
  | k + 1, hk, θ, hθ, ξ, s => by
      have ih := stG_flip hBP k (Nat.le_of_succ_le hk) (restP θ) (cfree_restP hθ) (Fin.init ξ)
      have hinit : Fin.init (flipB (oddG mat tr rd) ξ) = flipB (oddG mat tr rd) (Fin.init ξ) := rfl
      set S := stG mat tr σ φ k (restP θ) (Fin.init ξ)
      have hS1 : ∀ u : ℕ, sg (stG mat tr σ φ k (restP θ) (flipB (oddG mat tr rd) (Fin.init ξ))) 1 u
          = pm (tr u) * sg S 1 u := by
        intro u
        unfold sg
        split_ifs with h
        · exact (ih ⟨u, h⟩).2
        · ring
      have hS0 : (fun s => stG mat tr σ φ k (restP θ) (flipB (oddG mat tr rd) (Fin.init ξ)) s 0)
          = flipB (oddG mat tr rd) (fun s => S s 0) := by
        funext s
        rw [flipB_apply, (ih s).1]
      refine Fin.lastCases ?_ (fun s' => ?_) s
      · simp only [stG, GenX.stG, Fin.snoc_last, Fin.val_last, hinit, Matrix.cons_val_zero, Matrix.cons_val_one]
        constructor
        · rw [newG_cfree hθ, newG_cfree hθ, eg_flipB, mul_add, mul_sum]
          congr 1
          · refine sum_congr rfl fun u _ => ?_
            split_ifs with hc
            · obtain ⟨hm, ht⟩ := (cls_eq_iff mat tr).1 hc
              rw [eg_flipB, show oddG mat tr rd u = oddG mat tr rd k by simp [oddG, hm, ht]]
              ring
            · ring
          · ring
        · unfold newD
          have hsum : (∑ u : Fin k, if cls mat tr u = cls mat tr k then pg θ 0 k u
              * sg (stG mat tr σ φ k (restP θ) (flipB (oddG mat tr rd) (Fin.init ξ))) 1 u else 0)
              = pm (tr k) * ∑ u : Fin k, if cls mat tr u = cls mat tr k then pg θ 0 k u * sg S 1 u else 0 := by
            rw [mul_sum]
            refine sum_congr rfl fun u _ => ?_
            split_ifs with hc
            · rw [hS1, ((cls_eq_iff mat tr).1 hc).2]
              ring
            · ring
          simp only [← inp_eq_inpM σ φ θ]
          rw [hS0, inp_flipB mat tr σ φ rd hBP (Nat.lt_of_succ_le hk), hsum]
          ring
      · simp only [stG, GenX.stG, Fin.snoc_castSucc, Fin.val_castSucc, hinit]
        exact ih s'

variable {mat tr σ φ rd} in
/-- A c*-integrand: the answer of t (odd or even) times an even or odd quantity of opposite parity integrates to 0. -/
lemma integral_opp_zero {K k : ℕ}
    (hBP : BPLike mat tr φ rd K) (hk : k < K) {θ : ParG k} (hθ : CFree θ) {t : ℕ} (htk : t < k)
    (hopp : cls mat tr t = oppClass mat tr k) {F : (Fin k → ℝ) → ℝ} (hF : Continuous F)
    (hFodd : ∀ ξ, F (flipB (oddG mat tr rd) ξ) = pm (tr k) * F ξ) :
    ∫ ξ, aRow mat tr θ (GenX.stG mat tr σ (phiMF φ) k θ ξ) (eg ξ) t * F ξ ∂(stdPi k) = 0 := by
  simp only [aRow_cfree hθ, eg_of_lt _ ⟨t, htk⟩]
  refine integral_odd_zero (univ.filter fun s : Fin k => oddG mat tr rd s = true)
    ((continuous_apply _).mul hF) fun ξ => ?_
  rw [← flipB_eq_flipA, hFodd, flipB_apply]
  have h := pm_opp mat tr φ rd hBP htk hk hopp
  beta_reduce at h ⊢
  linear_combination (ξ ⟨t, htk⟩ * F ξ) * h

/-- **Every c* of a BP-like program vanishes**: the limit parameters have no h- and c-entries. -/
theorem thetaStarG_cfree (hφ : ∀ m, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ m) L p) {K : ℕ}
    (hBP : BPLike mat tr φ rd K) : ∀ k ≤ K, CFree (thetaStarG mat tr σ φ K k)
  | 0, _ => fun s t => by simp [GenX.pg]
  | k + 1, hk => by
      have hkK : k < K := Nat.lt_of_succ_le hk
      have ih := thetaStarG_cfree hφ hBP k hkK.le
      have hφc : ∀ m, Continuous (φ m) := fun m => by
        obtain ⟨L', p', h'⟩ := hφ m
        exact h'.continuous
      set θ := thetaStarG mat tr σ φ K k
      have hzc : Continuous (zG mat tr σ φ k θ) :=
        GenX.continuous_zGM mat tr σ (jointPL_phiMF φ hφ) θ
      have hz : ∀ ξ, zG mat tr σ φ k θ (flipB (oddG mat tr rd) ξ) = flipB (oddG mat tr rd) (zG mat tr σ φ k θ ξ) :=
        fun ξ => funext fun s => by rw [flipB_apply]; exact (stG_flip mat tr σ φ rd hBP k hkK.le θ ih ξ s).1
      refine cfree_growP ih fun t => ⟨by simp [GenX.newRowStar], ?_⟩
      simp only [GenX.newRowStar, Matrix.cons_val_two, Matrix.tail_cons, Matrix.head_cons]
      split_ifs with hopp
      · have htk : (t : ℕ) < k := by
          rcases Nat.lt_succ_iff_lt_or_eq.1 t.isLt with h | h
          · exact h
          · exfalso
            have := (cls_eq_opp_iff mat tr).1 (h ▸ hopp)
            exact this.2 rfl
        rw [integral_opp_zero (σ := σ) hBP hkK ih htk hopp
          (F := fun ξ => GenX.inpM σ (phiMF φ) θ k k (GenX.zG mat tr σ (phiMF φ) k θ ξ))
          ((continuous_inp σ φ hφc k k).comp hzc) fun ξ => by
            change inp σ φ k k (zG mat tr σ φ k θ _) = _
            rw [hz, inp_flipB mat tr σ φ rd hBP hkK]
            rfl,
          zero_sub, neg_eq_zero]
        refine sum_eq_zero fun u _ => ?_
        split_ifs with hc
        · rw [integral_opp_zero (σ := σ) hBP hkK ih htk hopp (F := fun ξ => sg (stG mat tr σ φ k θ ξ) 1 u)
            ((GenX.locPL_stGM mat tr σ (phiMF φ) (jointPL_phiMF φ hφ) k θ u 1).continuous_at₀.congr fun ξ => (sg_of_lt _ 1 u).symm)
            fun ξ => by
              rw [sg_of_lt, sg_of_lt, (stG_flip mat tr σ φ rd hBP k hkK.le θ ih ξ u).2,
                ((cls_eq_iff mat tr).1 hc).2], mul_zero]
        · rfl
      · rfl

/-- **The limit of a BP-like program is TP2's Gaussian**: the linear map `mv (limStage (cls mat tr))` of ξ. -/
theorem zG_bplike (hφ : ∀ m, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ m) L p) {K : ℕ} (hBP : BPLike mat tr φ rd K)
    (ξ : Fin K → ℝ) :
    zG mat tr σ φ K (thetaStarG mat tr σ φ K K) ξ = mv (limStage (cls mat tr) σ φ K) ξ :=
  zG_cfree mat tr σ φ hφ (thetaStarG_cfree mat tr σ φ rd hφ hBP) K le_rfl ξ

end TensorEngine.Programs
