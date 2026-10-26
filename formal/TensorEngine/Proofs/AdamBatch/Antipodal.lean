/- Inconsistent signed labels kill a pivot. If two samples of a class are antipodal (x, −x) with labels whose signed
   values disagree (e.g. both labelled +1, which an odd network cannot fit), the aggregated loss derivative of the class
   vanishes at f = 0: for the pair (x, 1), (−x, 1) it is (ℓ'_1(f) − ℓ'_1(−f))/2 = tanh(f/2)/2 (`antiCfg`, `dedup_anti`).
   For ANY configuration whose loss derivative of class 0 vanishes at 0, the limit output of slot (0, 0) is
   f*_(0,0) = E[ξ_d act(p ξ_(d+1) − η F_(0,0))] = 0 (odd in the readout coordinate ξ_d, `Blocks.integral_odd_zero`), so the
   limit input δh2_(0,0) = ℓ'_0(f*) v_0 act'(h2) of the first transposed use is identically 0 and its pivot is 0
   (`bI_zero_pivot_zero`): the pivot hypothesis of `adam_batch_limit` fails. -/
import TensorEngine.Proofs.AdamBatch.Dedup
import TensorEngine.Proofs.AdamBatch.TanhBatch
import TensorEngine.Proofs.Blocks.TrainWit2
import TensorEngine.Proofs.Programs.Degenerate.FrozenMlpLimit
import TensorEngine.Proofs.Programs.Signs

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
  refine Blocks.integral_odd_zero {⟨d, hdk⟩} (by fun_prop) fun ξ => ?_
  simp only [Blocks.flipA, Finset.mem_singleton, if_true, show (⟨d + 1, hd1k⟩ : Fin k) ≠ ⟨d, hdk⟩ from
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

/-! ### The antipodal pair with equal labels -/

/-- The deduplication of the pair (x, label 1), (−x, label 1): one sample x with the loss derivative
    (ℓ'_1(f) − ℓ'_1(−f))/2, tanh. -/
def antiCfg (x : Fin d → ℝ) (η β₁ β₂ ε : ℝ) : Cfg d :=
  ⟨1, one_pos, Real.tanh, fun y => 1 - Real.tanh y ^ 2,
    fun _ f => (GenX.ylogistic 1 f - GenX.ylogistic 1 (-f)) / 2, fun _ => x, η, β₁, β₂, ε⟩

omit hc in
/-- **The antipodal pair with equal labels trains exactly like `antiCfg`** (signs 1, −1). -/
theorem dedup_anti (x : Fin d → ℝ) (η β₁ β₂ ε : ℝ) :
    Dedup (tanhCfg 2 two_pos (fun _ => 1) (fun b j => (if b = 0 then 1 else -1) * x j) η β₁ β₂ ε)
      (antiCfg x η β₁ β₂ ε) (fun _ => 0) (fun b => if b = 0 then 1 else -1) where
  act := rfl
  dact := rfl
  η := rfl
  β₁ := rfl
  β₂ := rfl
  ε := rfl
  agg := ⟨fun _ _ => one_pos, fun u hu f => by
    have hu0 : u = 0 := by simpa [antiCfg] using hu
    subst hu0
    simp [antiCfg, tanhCfg, Finset.sum_range_succ]
    ring⟩
  act_s := fun b _ z => GenX.tanh_sign (by by_cases h : b = 0 <;> simp [h]) z
  dact_s := fun b _ h0 z => GenX.dtanh_sign (by by_cases h : b = 0 <;> simp [h]) h0 z
  xs := fun _ _ => rfl

omit hc in
lemma antiCfg_dl_zero (x : Fin d → ℝ) (η β₁ β₂ ε : ℝ) : (antiCfg x η β₁ β₂ ε).dl 0 0 = 0 := by
  simp [antiCfg]

omit hc in
lemma reg_antiCfg (x : Fin d → ℝ) {η β₁ β₂ ε : ℝ} (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε) :
    Reg (antiCfg x η β₁ β₂ ε) := by
  have h := reg_tanhCfg (B := 1) (hB := one_pos) (ys := fun _ => 1) (xs := fun _ => x) (η := η) (β₁ := β₁) hβ₂ hβ₂' hε
  obtain ⟨L, hL0, hL⟩ := GenX.lip_ylogistic 1
  refine ⟨h.act, h.dact, fun _ _ => ⟨L, hL0, fun f f' => ?_⟩, h.actB, h.dactB, hβ₂, hβ₂', hε⟩
  show |(GenX.ylogistic 1 f - GenX.ylogistic 1 (-f)) / 2 - (GenX.ylogistic 1 f' - GenX.ylogistic 1 (-f')) / 2|
    ≤ L * |f - f'|
  have h1 := hL f f'
  have h2 := hL (-f) (-f')
  rw [show -f - -f' = -(f - f') by ring, abs_neg] at h2
  rw [show (GenX.ylogistic 1 f - GenX.ylogistic 1 (-f)) / 2 - (GenX.ylogistic 1 f' - GenX.ylogistic 1 (-f')) / 2
    = ((GenX.ylogistic 1 f - GenX.ylogistic 1 f') - (GenX.ylogistic 1 (-f) - GenX.ylogistic 1 (-f'))) / 2 by ring,
    abs_div, abs_two]
  have := abs_sub (GenX.ylogistic 1 f - GenX.ylogistic 1 f') (GenX.ylogistic 1 (-f) - GenX.ylogistic 1 (-f'))
  linarith

end TensorEngine.Programs.AdamBatch
