/- The pre-norm MLP sublayer on T tokens, built from the shipped ops (`rmsnormGain`, `linear`, an activation φ applied
   entrywise with |φ a| ≤ |a| and Lipschitz constant Lφ: `Ops.relu` with 1, `Ops.gelu` with 5/4), as an EXACT sublayer
   from θ to θ' (`mlpSub`): output f(x; θ) per token, its whole own change f(x; θ') − f(x; θ) in the shared channel, the
   prop channel f(x + s; θ') − f(x; θ'). Its four bounds hold for every stream and change (`mlpSub_bound`):
   F = aB² aA² G², U0 = 2 G² δB² aA² + 2 aB² Lφ² (2 G² δA² + 2 aA² δg²), U1 = 0, Λ = aB² Lφ² aA² G²/ε. -/
import TensorEngine.Proofs.TrainedStack.AttnSub
import TensorEngine.Proofs.Gelu.Pointwise

open Finset

namespace TensorEngine.Rules.TrainedDeep

open Ops

/-- The MLP's multipliers and its norm's ε. -/
structure MlpCfg where
  eps : ℝ
  ka : ℝ
  kb : ℝ

/-- One parameter point: the norm gain, W_up (m × n) and W_down (n × m). -/
structure MlpPar (n m : ℕ) where
  g : Fin n → ℝ
  a : Fin m → Fin n → ℝ
  b : Fin n → Fin m → ℝ

variable {T n m : ℕ}

/-- The MLP on one token: W_down φ(W_up rmsnormGain(x)). -/
noncomputable def mlp (c : MlpCfg) (φ : ℝ → ℝ) (θ : MlpPar n m) (x : Fin n → ℝ) : Fin n → ℝ :=
  linear c.kb θ.b fun r => φ (linear c.ka θ.a (rmsnormGain c.eps θ.g x) r)

/-- **The MLP sublayer from θ to θ'** on every token. -/
noncomputable def mlpSub (c : MlpCfg) (φ : ℝ → ℝ) (θ θ' : MlpPar n m) : Sub T n where
  b X i := mlp c φ θ (X i)
  db X V
    | 0 => fun i a => mlp c φ θ' (X i) a - mlp c φ θ (X i) a
    | 1 => fun _ _ => 0
    | 2 => fun i a => mlp c φ θ' (fun b => X i b + V i b) a - mlp c φ θ' (X i) a

theorem mlpSub_sum (c : MlpCfg) (φ : ℝ → ℝ) (θ θ' : MlpPar n m) (X V : Fin T → Fin n → ℝ) (i : Fin T) (a : Fin n) :
    (mlpSub c φ θ θ').db X V 0 i a + (mlpSub c φ θ θ').db X V 1 i a + (mlpSub c φ θ θ').db X V 2 i a
      = mlp c φ θ' (fun b => X i b + V i b) a - mlp c φ θ (X i) a := by
  simp only [mlpSub]; ring

/-- An activation with |φ a| ≤ |a| and Lipschitz constant Lφ. -/
def ActOK (φ : ℝ → ℝ) (Lφ : ℝ) : Prop := (∀ a, |φ a| ≤ |a|) ∧ ∀ a b, |φ a - φ b| ≤ Lφ * |a - b|

theorem actOK_relu : ActOK Ops.relu 1 :=
  ⟨fun a => sq_le_sq.1 (relu_sq_le a), fun a b => by
    have h := relu_diff_sq_le b (a - b)
    rw [add_sub_cancel] at h
    rw [one_mul]
    exact sq_le_sq.1 h⟩

theorem actOK_gelu : ActOK Ops.gelu (5 / 4) := ⟨Gelu.abs_gelu_le, Gelu.gelu_lipschitz⟩

/-- The constants: gain bound G, the matrices' gain envelopes, the steps' gains, the activation's Lipschitz constant. -/
structure MlpConst where
  G : ℝ
  aA : ℝ
  aB : ℝ
  δg : ℝ
  δA : ℝ
  δB : ℝ
  Lφ : ℝ

/-- The base point θ and the trained point θ' within the envelopes. -/
structure MlpEnv (c : MlpCfg) (φ : ℝ → ℝ) (θ θ' : MlpPar n m) (K : MlpConst) : Prop where
  eps : 0 < c.eps
  g : ∀ a, |θ.g a| ≤ K.G
  g' : ∀ a, |θ'.g a| ≤ K.G
  δg : ∀ a, |θ'.g a - θ.g a| ≤ K.δg
  a : OpG c.ka θ.a K.aA
  a' : OpG c.ka θ'.a K.aA
  b : OpG c.kb θ.b K.aB
  b' : OpG c.kb θ'.b K.aB
  δa : OpG c.ka (fun r a => θ'.a r a - θ.a r a) K.δA
  δb : OpG c.kb (fun a r => θ'.b a r - θ.b a r) K.δB
  act : ActOK φ K.Lφ

namespace MlpConst

variable (K : MlpConst) (c : MlpCfg)

noncomputable def F : ℝ := K.aB ^ 2 * K.aA ^ 2 * K.G ^ 2
noncomputable def U0 : ℝ :=
  2 * (K.G ^ 2 * K.δB ^ 2 * K.aA ^ 2) + 2 * (K.aB ^ 2 * (K.Lφ ^ 2 * (2 * (K.G ^ 2 * K.δA ^ 2) + 2 * (K.aA ^ 2 * K.δg ^ 2))))
noncomputable def Λ : ℝ := K.aB ^ 2 * K.Lφ ^ 2 * K.aA ^ 2 * (K.G ^ 2 / c.eps)

theorem F_nonneg : 0 ≤ K.F := by unfold F; positivity
theorem U0_nonneg : 0 ≤ K.U0 := by unfold U0; positivity
theorem Λ_nonneg (heps : 0 < c.eps) : 0 ≤ K.Λ c := by unfold Λ; positivity

end MlpConst

/-! ### the activation entrywise -/

theorem ms_act_le {φ : ℝ → ℝ} {Lφ : ℝ} (h : ActOK φ Lφ) (v : Fin m → ℝ) : ms m (fun r => φ (v r)) ≤ ms m v := by
  have := ms_le_of_coord (fun r => φ (v r)) ![1] ![v] fun r => by
    simpa using sq_le_sq' (abs_le.1 (h.1 (v r))).1 (abs_le.1 (h.1 (v r))).2
  simpa using this

theorem ms_act_lip {φ : ℝ → ℝ} {Lφ : ℝ} (h : ActOK φ Lφ) (v w : Fin m → ℝ) :
    ms m (fun r => φ (v r) - φ (w r)) ≤ Lφ ^ 2 * ms m (fun r => v r - w r) := by
  have := ms_le_of_coord (fun r => φ (v r) - φ (w r)) ![Lφ ^ 2] ![fun r => v r - w r] fun r => by
    have h1 := h.2 (v r) (w r)
    have h0 : 0 ≤ Lφ * |v r - w r| := (abs_nonneg _).trans h1
    have h2 := pow_le_pow_left₀ (abs_nonneg _) h1 2
    simp only [Fin.sum_univ_one, Matrix.cons_val_zero]
    calc (φ (v r) - φ (w r)) ^ 2 = |φ (v r) - φ (w r)| ^ 2 := (sq_abs _).symm
      _ ≤ (Lφ * |v r - w r|) ^ 2 := h2
      _ = Lφ ^ 2 * (v r - w r) ^ 2 := by rw [mul_pow, sq_abs]
  simpa using this

/-! ### the four bounds -/

variable {c : MlpCfg} {φ : ℝ → ℝ} {θ θ' : MlpPar n m} {K : MlpConst}

/-- The hidden layer on the G-ball: ms φ(k A u) ≤ aA² G². -/
theorem hid_le (hE : MlpEnv c φ θ θ' K) {A : Fin m → Fin n → ℝ} (hA : OpG c.ka A K.aA) {u : Fin n → ℝ}
    (hu : ms n u ≤ K.G ^ 2) : ms m (fun r => φ (linear c.ka A u r)) ≤ K.aA ^ 2 * K.G ^ 2 :=
  (ms_act_le hE.act _).trans ((hA u).trans (mul_le_mul_of_nonneg_left hu (sq_nonneg _)))

theorem mlp_out (hE : MlpEnv c φ θ θ' K) (x : Fin n → ℝ) : ms n (mlp c φ θ x) ≤ K.F :=
  (hE.b _).trans ((mul_le_mul_of_nonneg_left (hid_le hE hE.a
    (TrainedAttn.ms_rmsnormGain_le n c.eps hE.eps.le θ.g x K.G hE.g)) (sq_nonneg _)).trans
    (le_of_eq (by unfold MlpConst.F; ring)))

/-- The own change: (B' − B) h' + B (h' − h), with h' − h through (A' − A) u' + A (u' − u). -/
theorem mlp_own (hE : MlpEnv c φ θ θ' K) (x : Fin n → ℝ) :
    ms n (fun a => mlp c φ θ' x a - mlp c φ θ x a) ≤ K.U0 := by
  set u := rmsnormGain c.eps θ.g x
  set u' := rmsnormGain c.eps θ'.g x
  have hu' : ms n u' ≤ K.G ^ 2 := TrainedAttn.ms_rmsnormGain_le n c.eps hE.eps.le θ'.g x K.G hE.g'
  have hdu : ms n (fun b => u' b - u b) ≤ K.δg ^ 2 := ms_rmsnormGain_gain n c.eps hE.eps.le θ.g θ'.g x K.δg hE.δg
  set h' := fun r => φ (linear c.ka θ'.a u' r)
  set h := fun r => φ (linear c.ka θ.a u r)
  have e1 : (fun a => mlp c φ θ' x a - mlp c φ θ x a)
      = fun a => linear c.kb (fun a r => θ'.b a r - θ.b a r) h' a + linear c.kb θ.b (fun r => h' r - h r) a := by
    funext a
    have p1 := congrFun (linear_subW c.kb θ.b θ'.b h') a
    have p2 := congrFun (linear_sub c.kb θ.b h' h) a
    show linear c.kb θ'.b h' a - linear c.kb θ.b h a = _
    rw [← p1, ← p2]
    ring
  have e2 : (fun r => linear c.ka θ'.a u' r - linear c.ka θ.a u r)
      = fun r => linear c.ka (fun r a => θ'.a r a - θ.a r a) u' r + linear c.ka θ.a (fun b => u' b - u b) r := by
    funext r
    have p1 := congrFun (linear_subW c.ka θ.a θ'.a u') r
    have p2 := congrFun (linear_sub c.ka θ.a u' u) r
    rw [← p1, ← p2]
    ring
  have hh' := hid_le hE hE.a' hu'
  have hdh : ms m (fun r => h' r - h r) ≤ K.Lφ ^ 2 * (2 * (K.G ^ 2 * K.δA ^ 2) + 2 * (K.aA ^ 2 * K.δg ^ 2)) := by
    refine (ms_act_lip hE.act _ _).trans (mul_le_mul_of_nonneg_left ?_ (sq_nonneg _))
    rw [e2]
    have a1 := (hE.δa u').trans (mul_le_mul_of_nonneg_left hu' (sq_nonneg K.δA))
    have a2 := (hE.a (fun b => u' b - u b)).trans (mul_le_mul_of_nonneg_left hdu (sq_nonneg K.aA))
    refine (ms_add2 m _ _).trans ?_
    nlinarith
  rw [e1]
  refine (ms_add2 n _ _).trans ?_
  have b1 := (hE.δb h').trans (mul_le_mul_of_nonneg_left hh' (sq_nonneg K.δB))
  have b2 := (hE.b (fun r => h' r - h r)).trans (mul_le_mul_of_nonneg_left hdh (sq_nonneg K.aB))
  unfold MlpConst.U0
  nlinarith

/-- The prop channel: ms(f(x + v; θ') − f(x; θ')) ≤ Λ ms v. -/
theorem mlp_prop (hE : MlpEnv c φ θ θ' K) (x v : Fin n → ℝ) :
    ms n (fun a => mlp c φ θ' (fun b => x b + v b) a - mlp c φ θ' x a) ≤ K.Λ c * ms n v := by
  have hn := ms_rmsnormGain_lip n c.eps hE.eps θ'.g (fun b => x b + v b) x K.G hE.g'
  have e0 : (fun b => x b + v b - x b) = v := by funext b; ring
  rw [e0] at hn
  have h1 := hE.b'.sub (fun r => φ (linear c.ka θ'.a (rmsnormGain c.eps θ'.g (fun b => x b + v b)) r))
    (fun r => φ (linear c.ka θ'.a (rmsnormGain c.eps θ'.g x) r))
  have h2 := ms_act_lip hE.act (linear c.ka θ'.a (rmsnormGain c.eps θ'.g (fun b => x b + v b)))
    (linear c.ka θ'.a (rmsnormGain c.eps θ'.g x))
  have h3 := hE.a'.sub (rmsnormGain c.eps θ'.g (fun b => x b + v b)) (rmsnormGain c.eps θ'.g x)
  have hv := ms_nonneg n v
  calc _ ≤ _ := h1
    _ ≤ K.aB ^ 2 * (K.Lφ ^ 2 * (K.aA ^ 2 * (K.G ^ 2 / c.eps * ms n v))) := by
        gcongr
        exact h2.trans (mul_le_mul_of_nonneg_left (h3.trans (mul_le_mul_of_nonneg_left hn (sq_nonneg _)))
          (sq_nonneg _))
    _ = _ := by unfold MlpConst.Λ; ring

/-- **The MLP sublayer's four bounds for every stream and change.** -/
theorem mlpSub_bound (hE : MlpEnv c φ θ θ' K) : SubBound (T := T) (mlpSub c φ θ θ') K.F K.U0 0 (K.Λ c) := fun X V =>
  ⟨mxs_le (fun i => mlp_out hE (X i)) K.F_nonneg, mxs_le (fun i => mlp_own hE (X i)) K.U0_nonneg,
    mxs_le (fun i => by simp [mlpSub, ms_zero']) le_rfl,
    mxs_le (fun i => (mlp_prop hE (X i) (V i)).trans (mul_le_mul_of_nonneg_left (ms_le_mxs V i)
      (K.Λ_nonneg c hE.eps))) (mul_nonneg (K.Λ_nonneg c hE.eps) (mxs_nonneg _))⟩

end TensorEngine.Rules.TrainedDeep
