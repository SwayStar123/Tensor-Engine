import TensorEngine.Proofs.Transformer.ExecFwd

open Finset

noncomputable section

namespace TensorEngine.Programs.Transformer

open AdamNet Ops

variable {c : Cfg} {n : ℕ}

namespace Weights

variable (V : Weights c n)

lemma gstream_castSucc (l : Fin c.L) : V.gstream l.castSucc = (V.bwd l).dx := by
  rw [gstream]
  simp only [Fin.val_castSucc, l.isLt, ↓reduceDIte]
  rfl

lemma gstream_last : V.gstream (Fin.last c.L) =
    fun p => rmsnormGainVjp c.εN V.gF (V.gz p) (V.x (Fin.last c.L) p) := by
  rw [gstream]
  simp only [Fin.val_last, lt_irrefl, ↓reduceDIte]

lemma bwd_dh (l : Fin c.L) (p : Fin c.S) : (V.bwd l).dh p =
    fun j => linearT (1 / Real.sqrt n) (V.W (.down l)) (fun i => c.res * V.gstream l.succ p i) j *
      c.dact ((V.fwd l).hid p j) := rfl

lemma bwd_db (l : Fin c.L) (p : Fin c.S) :
    (V.bwd l).db p = linearT (1 / Real.sqrt n) (V.W (.up l)) ((V.bwd l).dh p) := rfl

lemma bwd_dy (l : Fin c.L) (p : Fin c.S) (i : Fin n) : (V.bwd l).dy p i = V.gstream l.succ p i +
    rmsnormGainVjp c.εN (V.gM l) ((V.bwd l).db p) ((V.fwd l).y p) i := rfl

lemma bwd_dA (l : Fin c.L) (h : Fin c.H) (p : Fin c.S) :
    (V.bwd l).dA h p = linearT (1 / Real.sqrt n) (V.W (.o l h)) (fun i => c.res * (V.bwd l).dy p i) := rfl

lemma bwd_dv (l : Fin c.L) (h : Fin c.H) : (V.bwd l).dv h = attendBackV ((V.fwd l).P h) ((V.bwd l).dA h) := rfl

lemma bwd_dq (l : Fin c.L) (h : Fin c.H) : (V.bwd l).dq h = contractBackA (1 / (n : ℝ))
    (causalSoftmaxBack ((V.fwd l).sc h) (attendBackP ((V.bwd l).dA h) ((V.fwd l).v h))) ((V.fwd l).k h) := rfl

lemma bwd_dk (l : Fin c.L) (h : Fin c.H) : (V.bwd l).dk h = contractBackB (1 / (n : ℝ))
    (causalSoftmaxBack ((V.fwd l).sc h) (attendBackP ((V.bwd l).dA h) ((V.fwd l).v h))) ((V.fwd l).q h) := rfl

lemma bwd_da (l : Fin c.L) (p : Fin c.S) (i : Fin n) : (V.bwd l).da p i = ∑ h,
    (linearT (1 / Real.sqrt n) (V.W (.q l h)) ((V.bwd l).dq h p) i
      + linearT (1 / Real.sqrt n) (V.W (.k l h)) ((V.bwd l).dk h p) i
      + linearT (1 / Real.sqrt n) (V.W (.v l h)) ((V.bwd l).dv h p) i) := rfl

lemma bwd_dx (l : Fin c.L) (p : Fin c.S) (i : Fin n) : (V.bwd l).dx p i = (V.bwd l).dy p i +
    rmsnormGainVjp c.εN (V.gA l) ((V.bwd l).da p) (V.x l.castSucc p) i := rfl

end Weights


lemma linearT_scale {m : ℕ} (k : ℝ) (A : Fin m → Fin n → ℝ) {x y : Fin m → ℝ} (hxy : ∀ i, x i = n * y i)
    (j : Fin n) : linearT k A x j = n * linearT k A y j := by
  have : (∑ i, x i * A i j) = n * ∑ i, y i * A i j := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by rw [hxy]; ring
  simp only [linearT_apply, this, mul_assoc]

section Bwd

variable (W : Mat c.L c.H → Fin n → Fin n → ℝ) (w : Vec c.L c.d c.O → Fin n → ℝ) (V : Weights c n)

local notation "ℛ" => Net.reW (tfNet c) W w
local notation "ℳ" => Net.momW (tfNet c) W w

/-- The RMS norm backward row is n times the executed `rmsnormGainVjp`. -/
lemma normBack_eq {ms τ : Tag c.L c.H c.S c.O} {γ : Vec c.L c.d c.O}
    {g e : RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)} {gv x : Fin n → ℝ} (hg : ∀ i, ℛ g i = n * gv i)
    (hx : ∀ i, ℛ e i = x i) (hm : ℳ ms = meanSquare n x)
    (hτ : ℳ τ = (∑ i, ℛ (.vmul γ g) i * ℛ e i) / n) (i : Fin n) :
    ℛ (normBack c.εN ms τ γ g e) i = n * rmsnormGainVjp c.εN (w γ) gv x i := by
  have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Fin.pos i).ne'
  have hτ' : ℳ τ = ∑ j, gv j * w γ j * x j := by
    rw [hτ, div_eq_iff hn, Finset.sum_mul]
    exact Finset.sum_congr rfl fun j _ => by rw [Net.reW_vmul, hg, hx]; ring
  have hs := NormNet.sN_of_nonneg c.εN (meanSquare_nonneg n x)
  simp only [normBack, Net.reW_sum2, nrm, Net.reW_scl, Net.reW_vmul, hg, hx, hm, hτ', nbScale, Matrix.cons_val_zero,
    Matrix.cons_val_one, rmsnormGainVjp, rmsnormVjp_apply, hs]
  by_cases hs0 : Real.sqrt (meanSquare n x + c.εN) = 0
  · simp [hs0]
  · field_simp
    ring

end Bwd

end TensorEngine.Programs.Transformer
