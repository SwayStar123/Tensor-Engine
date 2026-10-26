/- Classes whose signed labels cancel kill a pivot. Without consistent labels a signed expanded tanh / logistic batch
   still deduplicates exactly (`dedup_tanh_agg`), to `aggTanhCfg`, whose class u has the loss derivative
   (B' / B) Σ_(σ b = u) ℓ'_(s_b y_b)(f); at f = 0 this is (B' / B) ℓ'_1(0) Σ_(σ b = u) s_b y_b, which vanishes exactly
   when the signed labels of the class cancel (e.g. (x, 1), (−x, 1) or (x, 1), (x, −1); `aggTanhCfg_dl_zero`). For ANY
   configuration whose loss derivative of class 0 vanishes at 0 (class 0 without loss of generality: reorder the
   classes), the limit output of slot (0, 0) is f*_(0,0) = E[ξ_d act(p ξ_(d+1) − η F_(0,0))] = 0 (odd in the readout
   coordinate ξ_d, `Programs.integral_odd_zero`), so the limit input δh2_(0,0) = ℓ'_0(f*) v_0 act'(h2) of the first
   transposed use is identically 0 and its pivot is 0 (`bI_zero_pivot_zero`): the pivot hypothesis of `adam_batch_limit`
   fails. Inconsistent classes whose labels do not cancel (e.g. (x, 1), (x, 1), (−x, 1)) are not covered: their
   derivative is nonzero at 0 but crosses 0 at some f. -/
import TensorEngine.Proofs.AdamBatch.DedupThm
import TensorEngine.Proofs.Programs.OddGauss

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open GenX

variable {d : ℕ} {c : Cfg d} {T : ℕ} {Fs Gs : OuterFns c.B}

/-- The forward outer event of slot (0, 0) reads an empty history: a constant. -/
lemma idealZ_eF00 (u m : ℕ → ℝ) : idealZ c Fs Gs u m (eF c.B 0 0) = Fs 0 0 (fun _ => 0) := by
  have h0 : eF c.B 0 0 = 0 := by simp [eF]
  rw [idealZ_eq, h0]
  unfold evIdeal
  simp only [Nat.zero_mod, if_true, Nat.zero_div, tOf, bOf]
  have : IsEmpty (Fin (0 * c.B)) := by rw [zero_mul]; infer_instance
  have key : ∀ t (f : Fin (t * c.B) → ℝ), t = 0 → Fs t 0 f = Fs 0 0 (fun _ => 0) := by
    rintro t f rfl
    congr 1
    funext i
    exact (IsEmpty.false i).elim
  exact key _ _ (by simp)

variable (hc : Reg c)
include hc

/-- **The limit output of slot (0, 0) is 0** (at every stage after it). -/
lemma mom_out00 {u : ℕ} (hu : oI c.B d 0 0 < u) : pMom c T Fs Gs u (oI c.B d 0 0) = 0 := by
  set k := oI c.B d 0 0 with hk
  have hkd : k = d + 2 := by simp [hk, oI]
  have hdk : d < k := by omega
  have hd1k : d + 1 < k := by omega
  simp only [eg, dif_pos hu]
  rw [show pTh c T Fs Gs u = GenX.thetaStarG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs)
    (idealPsi c Fs Gs) (K c.B d T) u from rfl,
    GenX.momStar_eq (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) hu]
  set p := GenX.pg (pTh c T Fs Gs k) 0 (d + 1) (d + 1) with hp
  set G : (Fin k → ℝ) → ℝ := fun ξ => ξ ⟨d, hdk⟩ * c.act (p * ξ ⟨d + 1, hd1k⟩ - c.η * Fs 0 0 (fun _ => 0)) with hG
  have hrow : ∀ ξ : Fin k → ℝ, idealPsi c Fs Gs k (fun b : Fin k => GenX.pg (pTh c T Fs Gs k) 4 b b)
      (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) k (pTh c T Fs Gs k) ξ) = G ξ := by
    intro ξ
    have hv : pRow c T Fs Gs k ξ d = ξ ⟨d, hdk⟩ := piv_row_first c T Fs Gs (by omega) hdk ξ
    have hfirst : ∀ s < d + 1, aMat c.B d T s ≠ aMat c.B d T (d + 1) := by
      intro s hs hm
      have h1 : aMat c.B d T (d + 1) = 0 := by unfold aMat; rw [if_pos (by unfold IsW; omega)]
      have h2 : (aMat c.B d T s : ℕ) = s + 1 := by
        unfold aMat
        rw [if_neg (by unfold IsW; omega)]
        simp only
        unfold K
        omega
      have := congrArg Fin.val (hm.trans h1)
      rw [h2, Fin.val_zero] at this
      omega
    have hw : pRow c T Fs Gs k ξ (d + 1) = p * ξ ⟨d + 1, hd1k⟩ := by
      simp only [eg, dif_pos hd1k]
      exact GenX.zG_first_use (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) hfirst k hd1k _ ξ
    unfold idealPsi psiRow
    have hcond : d + 1 ≤ k ∧ (k - (d + 1)) % 3 = 1 := ⟨by omega, by omega⟩
    rw [if_pos hcond]
    have ht : tOf c.B ((k - (d + 1)) / 3) = 0 := by simp [tOf, show (k - (d + 1)) / 3 = 0 by omega]
    have hb : bOf c.B ((k - (d + 1)) / 3) = 0 := by simp [bOf, show (k - (d + 1)) / 3 = 0 by omega]
    rw [ht, hb]
    unfold vv h2
    have hfI : fI c.B d 0 0 = d + 1 := by simp [fI]
    rw [hfI, idealZ_eF00]
    simp only [Finset.univ_eq_empty, Finset.sum_empty, mul_zero, sub_zero]
    change pRow c T Fs Gs k ξ d * c.act (pRow c T Fs Gs k ξ (d + 1) - c.η * Fs 0 0 (fun _ => 0)) = G ξ
    rw [hv, hw]
  rw [show (fun ξ => idealPsi c Fs Gs k (fun b : Fin k => GenX.pg (pTh c T Fs Gs k) 4 b b)
      (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) k (pTh c T Fs Gs k) ξ)) = G from funext hrow]
  have hcont : Continuous c.act := hc.act.continuous
  refine Programs.integral_odd_zero {⟨d, hdk⟩} (by fun_prop) fun ξ => ?_
  simp only [Programs.flipA, Finset.mem_singleton, if_true, show (⟨d + 1, hd1k⟩ : Fin k) ≠ ⟨d, hdk⟩ from
    fun h => by simpa using congrArg Fin.val h, if_false]
  ring

/-- **A loss derivative of class 0 vanishing at 0 makes the first transposed pivot 0**: the limit input of bI(0, 0)
    is ℓ'_0(f*_(0,0)) v_0 act'(h2) with f*_(0,0) = 0 (`mom_out00`), so it vanishes at every row. -/
theorem bI_zero_pivot_zero (hF : OuterPL Fs) (hG : OuterPL Gs) (h0 : c.dl 0 0 = 0) :
    ¬ pPiv c T Fs Gs (bI c.B d 0 0) := by
  set u := bI c.B d 0 0 with hu
  have hou : oI c.B d 0 0 < u := by simp [hu, oI, bI]
  intro hp
  apply hp
  refine GenX.pivot_zero_of_comb (aMat c.B d T) (aTr d) (fun _ => 1) (jointPL_idealPhi hc hF hG)
    (pTh c T Fs Gs u) Fin.elim0 (fun i => i.elim0) (fun i => i.elim0) Fin.elim0 fun ξ => ?_
  rw [Finset.univ_eq_empty, Finset.sum_empty, piv_inp]
  unfold phiRow
  have hcond : ¬ (d + 1 ≤ u ∧ (u - (d + 1)) % 3 = 0) := by simp [hu, bI]
  have hcond2 : d + 1 ≤ u ∧ (u - (d + 1)) % 3 = 2 := ⟨by simp [hu, bI], by simp [hu, bI]⟩
  rw [if_neg hcond, if_pos hcond2]
  have ht : tOf c.B ((u - (d + 1)) / 3) = 0 := by simp [tOf, hu, bI]
  have hb : bOf c.B ((u - (d + 1)) / 3) = 0 := by simp [bOf, hu, bI]
  rw [ht, hb]
  unfold dd
  have hz : idealZ c Fs Gs (pRow c T Fs Gs u ξ) (pMom c T Fs Gs u) (eO c.B 0 0) = pMom c T Fs Gs u (oI c.B d 0 0) := by
    rw [idealZ_eq]
    unfold evIdeal
    simp [eO, oI, tOf, bOf]
  rw [hz, mom_out00 hc hou, h0, zero_mul, zero_mul]

/-! ### Classes whose signed labels cancel -/

/-- The aggregated configuration of the signed expanded batch `expCfg`, without consistency: class u has the loss
    derivative (B' / B) Σ_(σ b = u) ℓ'_(s_b y_b)(f), the deduplicated s_b ℓ'_(y_b)(s_b f). -/
def aggTanhCfg (B : ℕ) {B' : ℕ} (hB' : 0 < B') (σ : ℕ → ℕ) (s ys : ℕ → ℝ) (xs : ℕ → Fin d → ℝ) (η β₁ β₂ ε : ℝ) :
    Cfg d :=
  ⟨B', hB', Real.tanh, fun y => 1 - Real.tanh y ^ 2,
    fun u f => (B' : ℝ) / B * ∑ b ∈ (range B).filter (fun b => σ b = u), GenX.ylogistic (s b * ys b) f, xs, η, β₁, β₂, ε⟩

omit hc in
/-- **Every signed expanded tanh / logistic batch trains exactly like `aggTanhCfg`**, consistent labels or not. -/
theorem dedup_tanh_agg {B B' : ℕ} (hB : 0 < B) (hB' : 0 < B') (σ : ℕ → ℕ) (s ys : ℕ → ℝ) (xs : ℕ → Fin d → ℝ)
    (η β₁ β₂ ε : ℝ) (hmap : ∀ b < B, σ b < B') (hsgn : ∀ b < B, s b = 1 ∨ s b = -1 ∨ s b = 0) :
    Dedup (expCfg hB σ s ys xs η β₁ β₂ ε) (aggTanhCfg B hB' σ s ys xs η β₁ β₂ ε) σ s where
  act := rfl
  dact := rfl
  η := rfl
  β₁ := rfl
  β₂ := rfl
  ε := rfl
  agg := ⟨hmap, fun u _ f => by
    simp only [aggTanhCfg, tanhCfg, GenX.ylogistic_smul]⟩
  act_s := fun b hb z => GenX.tanh_sign (hsgn b hb) z
  dact_s := fun b hb h0 z => GenX.dtanh_sign (hsgn b hb) h0 z
  xs := fun _ _ => rfl

omit hc in
lemma reg_aggTanhCfg {B B' : ℕ} (hB' : 0 < B') (σ : ℕ → ℕ) (s ys : ℕ → ℝ) (xs : ℕ → Fin d → ℝ) {η β₁ β₂ ε : ℝ}
    (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε) : Reg (aggTanhCfg B hB' σ s ys xs η β₁ β₂ ε) := by
  have h := reg_tanhCfg (B := B') (hB := hB') (ys := ys) (xs := xs) (η := η) (β₁ := β₁) hβ₂ hβ₂' hε
  exact ⟨h.act, h.dact, fun u _ => GenX.lip_const_mul_sum _ _ fun b => GenX.lip_ylogistic (s b * ys b), h.actB,
    h.dactB, hβ₂, hβ₂', hε⟩

omit hc in
/-- **A class whose signed labels cancel has an aggregated loss derivative vanishing at 0**: ℓ'_y(0) = y ℓ'_1(0), so
    the class's derivative at 0 is (B' / B) ℓ'_1(0) Σ_(σ b = u) s_b y_b. -/
lemma aggTanhCfg_dl_zero {B B' : ℕ} (hB' : 0 < B') (σ : ℕ → ℕ) (s ys : ℕ → ℝ) (xs : ℕ → Fin d → ℝ) (η β₁ β₂ ε : ℝ)
    {u : ℕ} (hcan : ∑ b ∈ (range B).filter (fun b => σ b = u), s b * ys b = 0) :
    (aggTanhCfg B hB' σ s ys xs η β₁ β₂ ε).dl u 0 = 0 := by
  simp only [aggTanhCfg, GenX.ylogistic, mul_zero, ← Finset.sum_mul, hcan, zero_mul]

end TensorEngine.Programs.AdamBatch
