/- Non-vacuity witness for `rule_model_mlp2_real` (`mlp2_relu_adam_bounds_real`): a concrete 2-hidden-layer ReLU MLP
   on a GROWING ray (hidden widths ⌈N⌉ + 1, so the hidden fan-ins grow like N) satisfying every hypothesis of
   `Mlp2Net.Claims` with the engine's scales for Adam.

   The law: one fair coin per weight; layer ℓ has weights s_ℓ(N) · (±1) with s_1 = 1, s_2 = N^(-1/2), s_3 = N^(-1)
   (the scales the claims ask for: sd² ~ σ), multipliers 1, input the constant vector 1 (d0 = 1), output size 1,
   biases at grown value 0. Zero training history: the steps and the grown parts of the weights and the steps of the
   biases are 0, so every change is 0 and the update actions hold with the zero quantities. The init rows are
   Rademacher: orthogonal entries of second moment s², independent of the hidden activation they read (which is a
   function of the earlier layers' coins only, `indep_of_dep`). So the claims' hypotheses, in particular the size law
   `SizeTheta` for the hidden fan-ins, are satisfiable on a growing ray; this witness shows only that (training
   history 0), not that a trained network meets the independence hypotheses. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.RuleCheck.LinkMlp2Basic
import TensorEngine.Proofs.RuleCheck.Witness

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules

open Exp

/-- The ray: one scaling axis, width, growing as N. -/
abbrev wA : Finset String := {"width"}
def wr : String → ℝ := fun _ => 1

theorem val_width (q : ℚ) : val wA wr (Mlp2.width q) = (q : ℝ) := by
  simp [val, wA, wr, Mlp2.width, Exp.get]

theorem wr_nonneg : ∀ a, 0 ≤ wr a := fun _ => zero_le_one

theorem val_one' : val wA wr Exp.one = 0 := by simp

/-- Input size 1, hidden sizes ⌈N⌉ + 1 (twice), output size 1. -/
def wd0 : ℝ → ℕ := fun _ => 1
noncomputable def wn1 : ℝ → ℕ := fun N => ⌈N⌉₊ + 1
noncomputable def wn2 : ℝ → ℕ := wn1
def wn3 : ℝ → ℕ := fun _ => 1

theorem sizeTheta_wn1 : SizeTheta wA wr wn1 (Mlp2.width 1) := by
  refine ⟨1, 3, one_pos, by norm_num, fun N hN => ?_⟩
  rw [val_width]
  simp only [wn1]
  have h1 := Nat.le_ceil N
  have h2 := Nat.ceil_lt_add_one (by linarith : (0 : ℝ) ≤ N)
  push_cast
  simp
  constructor <;> linarith

theorem sizeTheta_wd0 : SizeTheta wA wr wd0 Exp.one := by
  refine ⟨1, 1, one_pos, one_pos, fun N hN => ?_⟩
  simp [wd0]

theorem wn1_pos (N : ℝ) : 0 < wn1 N := Nat.succ_pos _
theorem wn3_pos (N : ℝ) : 0 < wn3 N := Nat.one_pos
theorem wd0_pos (N : ℝ) : 0 < wd0 N := Nat.one_pos

/-- The coins: one per weight of each layer. -/
abbrev WI (N : ℝ) :=
  (Fin (wn1 N) × Fin (wd0 N)) ⊕ (Fin (wn2 N) × Fin (wn1 N)) ⊕ (Fin (wn3 N) × Fin (wn2 N))

/-- The probability space of the witness at size N: the product of fair coins. -/
abbrev WΩ (N : ℝ) : Type := WI N → Bool

noncomputable instance (N : ℝ) : MeasureSpace (WΩ N) := ⟨coins (WI N)⟩
instance (N : ℝ) : IsProbabilityMeasure (volume : Measure (WΩ N)) :=
  inferInstanceAs (IsProbabilityMeasure (coins (WI N)))

theorem volume_WΩ (N : ℝ) : (volume : Measure (WΩ N)) = coins (WI N) := rfl

/-- A layer with Rademacher weights: entry (i, j) is s(N) times the coin `idx N i j`; multiplier 1; no steps. -/
noncomputable def radLayer {m nn : ℝ → ℕ} (idx : ∀ N, Fin (m N) → Fin (nn N) → WI N) (s : ℝ → ℝ) :
    LinLayer WΩ m nn where
  kf := fun _ => 1
  sd := s
  W0 := fun N i j ω => s N * coin (idx N i j) ω
  G := fun _ _ _ _ => 0
  ΔW := fun _ _ _ _ => 0

theorem EQ_linRV_zero {m nn : ℝ → ℕ} (V : ∀ N, WΩ N → Fin (nn N) → ℝ) (N : ℝ) :
    EQ WΩ m (linRV m nn (fun _ => 1) (fun _ _ _ _ => (0 : ℝ)) V) N = 0 := by
  unfold EQ linRV
  simp [Ops.meanSquare_eq, Ops.linear_apply]

theorem msInt_finite {n : ℝ → ℕ} (X : ∀ N, WΩ N → Fin (n N) → ℝ) : MsInt WΩ n X :=
  fun N => Integrable.of_finite

theorem memLp_finite (N : ℝ) (f : WΩ N → ℝ) : MemLp f 2 := MemLp.of_discrete

/-- The hypotheses of `LinLayer.Claims` for a Rademacher layer with no training history, given its input's and its
    inputs' changes' independence of the layer's init rows. -/
theorem radLayer_claims {m nn : ℝ → ℕ} (idx : ∀ N, Fin (m N) → Fin (nn N) → WI N)
    (hidx : ∀ N i j j', idx N i j = idx N i j' → j = j') (s : ℝ → ℝ)
    (X : ∀ N, WΩ N → Fin (nn N) → ℝ) (DX : Fin 4 → ∀ N, WΩ N → Fin (nn N) → ℝ)
    (σ μ gr k fi pg : Exp) (gs : List Exp)
    (hm : ∀ N, 0 < m N) (hnn : ∀ N, 0 < nn N) (hn : SizeTheta wA wr nn fi)
    (hs : Upper wA wr (fun N => s N ^ 2) σ) (hk : Upper wA wr (fun _ => (1 : ℝ) ^ 2) k)
    (hind : ∀ N i, IndepFun (fun ω j => (radLayer idx s).W0 N i j ω) (fun ω j => X N ω j) volume)
    (hindD : ∀ c N i, IndepFun (fun ω j => (radLayer idx s).W0 N i j ω) (fun ω j => DX c N ω j) volume) :
    (radLayer idx s).Claims wA wr X DX σ μ gr k fi pg gs := by
  have up0 : ∀ e : Exp, Upper wA wr (fun _ => (0 : ℝ)) e := fun e => ⟨0, fun N hN => by simp⟩
  refine ⟨hm, hnn, hn, fun N i j => memLp_finite N _, fun N j => memLp_finite N _, fun c N j => memLp_finite N _,
    fun N i j j' hjj => ?_, fun N i j => ?_, hind, hindD, hs, hk, ?_⟩
  · show ∫ ω, (s N * coin (idx N i j) ω) * (s N * coin (idx N i j') ω) ∂(coins (WI N)) = 0
    have hne : idx N i j ≠ idx N i j' := fun h => hjj (hidx N i j j' h)
    have e : ∀ ω : WI N → Bool, (s N * coin (idx N i j) ω) * (s N * coin (idx N i j') ω)
        = s N ^ 2 * (coin (idx N i j) ω * coin (idx N i j') ω) := fun ω => by ring
    simp only [e]
    rw [integral_const_mul, integral_coin_mul hne, mul_zero]
  · show ∫ ω, (s N * coin (idx N i j) ω) ^ 2 ∂(coins (WI N)) = s N ^ 2
    simp only [mul_pow, coin_sq, mul_one]
    simp
  · refine ⟨fun _ => 0, fun _ => 0, fun _ => 0, 1, up0 _, up0 _, ⟨0, fun N hN => by simp⟩, le_rfl,
      ⟨fun _ _ => le_rfl, fun _ _ => le_rfl, fun _ _ => le_rfl⟩, msInt_finite _, msInt_finite _,
      fun c => msInt_finite _, fun c => msInt_finite _, fun N hN => ?_, fun N hN => ?_, fun c N hN => ?_⟩
    · show EQ WΩ m (linRV m nn (fun _ => 1) (fun _ _ _ _ => (0 : ℝ)) X) N ≤ _
      rw [EQ_linRV_zero]; simp
    · show EQ WΩ m (linRV m nn (fun _ => 1) (fun _ _ _ _ => (0 : ℝ)) (DX 0)) N ≤ _
      rw [EQ_linRV_zero]; simp
    · show EQ WΩ m (linRV m nn (fun _ => 1) (fun _ _ _ _ => (0 : ℝ)) (DX c)) N ≤ _
      rw [EQ_linRV_zero]; simp

/-! ### The network -/

/-- The weights' scales: sd² ~ σ of each layer (1, N^(-1/2), N^(-1) as entries' magnitudes). -/
noncomputable def sd1 : ℝ → ℝ := fun _ => 1
noncomputable def sd2 : ℝ → ℝ := fun N => N ^ (-(1 / 2) : ℝ)
noncomputable def sd3 : ℝ → ℝ := fun N => N ^ (-1 : ℝ)

/-- Each weight's coin: layer 1 (n1 × d0), layer 2 (n2 × n1), layer 3 (n3 × n2). -/
def idx1 : ∀ N, Fin (wn1 N) → Fin (wd0 N) → WI N := fun _ i j => Sum.inl (i, j)
def idx2 : ∀ N, Fin (wn2 N) → Fin (wn1 N) → WI N := fun _ i j => Sum.inr (Sum.inl (i, j))
def idx3 : ∀ N, Fin (wn3 N) → Fin (wn2 N) → WI N := fun _ i j => Sum.inr (Sum.inr (i, j))

/-- The witness: input 1, Rademacher layers, biases at grown value 0 with step 0. -/
noncomputable def witnessNet : Mlp2Net WΩ wd0 wn1 wn2 wn3 where
  X0 := fun _ _ _ => 1
  L1 := radLayer idx1 sd1
  B1 := fun _ _ _ => 0
  ΔB1 := fun _ _ _ => 0
  L2 := radLayer idx2 sd2
  B2 := fun _ _ _ => 0
  ΔB2 := fun _ _ _ => 0
  L3 := radLayer idx3 sd3
  B3 := fun _ _ _ => 0
  ΔB3 := fun _ _ _ => 0

/-- A Rademacher layer with no steps or grown part maps a zero change to a zero change. -/
theorem radLayer_chg_zero {m nn : ℝ → ℕ} (idx : ∀ N, Fin (m N) → Fin (nn N) → WI N) (s : ℝ → ℝ)
    (X : ∀ N, WΩ N → Fin (nn N) → ℝ) (DX : Fin 4 → ∀ N, WΩ N → Fin (nn N) → ℝ)
    (hD : ∀ c N ω i, DX c N ω i = 0) (c : Fin 4) (N : ℝ) (ω : WΩ N) (i : Fin (m N)) :
    (radLayer idx s).chg X DX c N ω i = 0 := by
  unfold LinLayer.chg
  match c with
  | 0 => simp [linearChange, linRV, radLayer, hD, Ops.linear_apply]
  | 1 => simp [linearChange, linRV, radLayer, hD, Ops.linear_apply]
  | 2 => simp [linearChange, linRV, radLayer, hD, Ops.linear_apply]
  | 3 => simp [linearChange, linRV, radLayer, hD, Ops.linear_apply]

theorem biasChg_zero {n : ℝ → ℕ} (X : ∀ N, WΩ N → Fin (n N) → ℝ) (DX : Fin 4 → ∀ N, WΩ N → Fin (n N) → ℝ)
    (hD : ∀ c N ω i, DX c N ω i = 0) (c : Fin 4) (N : ℝ) (ω : WΩ N) (i : Fin (n N)) :
    Mlp2Net.biasChg X (fun _ _ _ => 0) (fun _ _ _ => 0) DX c N ω i = 0 := by
  unfold Mlp2Net.biasChg
  match c with
  | 0 => simp [stepIn, hD, Ops.biasAdd]
  | 1 => simp [stepIn, hD, Ops.biasAdd]
  | 2 => simp [stepIn, hD, Ops.biasAdd]
  | 3 => simp [stepIn, hD, Ops.biasAdd]

theorem reluChg_zero {n : ℝ → ℕ} (X : ∀ N, WΩ N → Fin (n N) → ℝ) (DX : Fin 4 → ∀ N, WΩ N → Fin (n N) → ℝ)
    (hD : ∀ c N ω i, DX c N ω i = 0) (c : Fin 4) (N : ℝ) (ω : WΩ N) (i : Fin (n N)) :
    Mlp2Net.reluChg X DX c N ω i = 0 := by
  unfold Mlp2Net.reluChg
  simp [hD]

theorem noChange_zero (c : Fin 4) (N : ℝ) (ω : WΩ N) (i : Fin (wd0 N)) : (noChange c N ω i : ℝ) = 0 := rfl

section zeros

theorem dy1_zero (c N ω i) : witnessNet.dy1 c N ω i = 0 :=
  radLayer_chg_zero idx1 sd1 _ _ (fun c N ω i => noChange_zero c N ω i) c N ω i

theorem dz1_zero (c N ω i) : witnessNet.dz1 c N ω i = 0 := biasChg_zero _ _ dy1_zero c N ω i

theorem dh1_zero (c N ω i) : witnessNet.dh1 c N ω i = 0 := reluChg_zero _ _ dz1_zero c N ω i

theorem dy2_zero (c N ω i) : witnessNet.dy2 c N ω i = 0 := radLayer_chg_zero idx2 sd2 _ _ dh1_zero c N ω i

theorem dz2_zero (c N ω i) : witnessNet.dz2 c N ω i = 0 := biasChg_zero _ _ dy2_zero c N ω i

theorem dh2_zero (c N ω i) : witnessNet.dh2 c N ω i = 0 := reluChg_zero _ _ dz2_zero c N ω i

end zeros

/-! ### Dependence on the earlier layers' coins only -/

theorem X0_one (N : ℝ) (ω : WΩ N) (j : Fin (wd0 N)) : witnessNet.X0 N ω j = 1 := rfl
theorem L1_W0 (N : ℝ) (i j ω) : witnessNet.L1.W0 N i j ω = sd1 N * coin (idx1 N i j) ω := rfl
theorem L2_W0 (N : ℝ) (i j ω) : witnessNet.L2.W0 N i j ω = sd2 N * coin (idx2 N i j) ω := rfl
theorem L3_W0 (N : ℝ) (i j ω) : witnessNet.L3.W0 N i j ω = sd3 N * coin (idx3 N i j) ω := rfl
theorem L1_kf (N : ℝ) : witnessNet.L1.kf N = 1 := rfl
theorem L2_kf (N : ℝ) : witnessNet.L2.kf N = 1 := rfl
theorem B1_zero (N : ℝ) (ω : WΩ N) (i : Fin (wn1 N)) : witnessNet.B1 N ω i = 0 := rfl
theorem B2_zero (N : ℝ) (ω : WΩ N) (i : Fin (wn2 N)) : witnessNet.B2 N ω i = 0 := rfl

theorem h1_dep (N : ℝ) (ω ω' : WΩ N) (h : ∀ i j, ω (Sum.inl (i, j)) = ω' (Sum.inl (i, j))) :
    witnessNet.h1 N ω = witnessNet.h1 N ω' := by
  funext i
  simp [Mlp2Net.h1, Mlp2Net.z1, Mlp2Net.y1, Mlp2Net.reluOut, Mlp2Net.biasOut, LinLayer.out, linRV, LinLayer.W0',
    L1_W0, L1_kf, B1_zero, X0_one, coin, idx1, Ops.linear_apply, Ops.biasAdd, h]

theorem h2_dep (N : ℝ) (ω ω' : WΩ N) (h1 : ∀ i j, ω (Sum.inl (i, j)) = ω' (Sum.inl (i, j)))
    (h2 : ∀ i j, ω (Sum.inr (Sum.inl (i, j))) = ω' (Sum.inr (Sum.inl (i, j)))) :
    witnessNet.h2 N ω = witnessNet.h2 N ω' := by
  funext i
  have e : ∀ a, witnessNet.h1 N ω a = witnessNet.h1 N ω' a := congrFun (h1_dep N ω ω' h1)
  simp [Mlp2Net.h2, Mlp2Net.z2, Mlp2Net.y2, Mlp2Net.reluOut, Mlp2Net.biasOut, LinLayer.out, linRV, LinLayer.W0',
    L2_W0, L2_kf, B2_zero, coin, idx2, Ops.linear_apply, Ops.biasAdd, h2, e]

/-! ### Independence of each init row from the activation it reads -/

theorem indep2 (N : ℝ) (i : Fin (wn2 N)) :
    IndepFun (fun ω j => witnessNet.L2.W0 N i j ω) (fun ω j => witnessNet.h1 N ω j) volume := by
  let S : Finset (WI N) := Finset.univ.image (fun j : Fin (wn1 N) => (Sum.inr (Sum.inl (i, j)) : WI N))
  let T : Finset (WI N) := Finset.univ.image (fun p : Fin (wn1 N) × Fin (wd0 N) => (Sum.inl p : WI N))
  have hST : Disjoint S T := by
    rw [Finset.disjoint_left]
    intro c hc hc'
    simp only [S, T, Finset.mem_image, Finset.mem_univ, true_and] at hc hc'
    obtain ⟨j, rfl⟩ := hc
    obtain ⟨p, hp⟩ := hc'
    exact Sum.inl_ne_inr hp
  have hF : ∀ ω ω' : WI N → Bool, (∀ c ∈ S, ω c = ω' c) →
      (fun j => witnessNet.L2.W0 N i j ω) = fun j => witnessNet.L2.W0 N i j ω' := by
    intro ω ω' h
    funext j
    simp only [L2_W0, coin, idx2]
    rw [h _ (Finset.mem_image_of_mem _ (Finset.mem_univ j))]
  have hG : ∀ ω ω' : WI N → Bool, (∀ c ∈ T, ω c = ω' c) →
      (fun j => witnessNet.h1 N ω j) = fun j => witnessNet.h1 N ω' j := by
    intro ω ω' h
    exact h1_dep N ω ω' (fun i j => h _ (Finset.mem_image_of_mem _ (Finset.mem_univ (i, j))))
  exact indep_of_dep S T hST _ _ hF hG

theorem indep3 (N : ℝ) (i : Fin (wn3 N)) :
    IndepFun (fun ω j => witnessNet.L3.W0 N i j ω) (fun ω j => witnessNet.h2 N ω j) volume := by
  let S : Finset (WI N) := Finset.univ.image (fun j : Fin (wn2 N) => (Sum.inr (Sum.inr (i, j)) : WI N))
  let T1 : Finset (WI N) := Finset.univ.image (fun p : Fin (wn1 N) × Fin (wd0 N) => (Sum.inl p : WI N))
  let T2 : Finset (WI N) :=
    Finset.univ.image (fun p : Fin (wn2 N) × Fin (wn1 N) => (Sum.inr (Sum.inl p) : WI N))
  have hST : Disjoint S (T1 ∪ T2) := by
    rw [Finset.disjoint_left]
    intro c hc hc'
    simp only [S, T1, T2, Finset.mem_union, Finset.mem_image, Finset.mem_univ, true_and] at hc hc'
    obtain ⟨j, rfl⟩ := hc
    rcases hc' with ⟨p, hp⟩ | ⟨p, hp⟩
    · exact Sum.inl_ne_inr hp
    · exact Sum.inl_ne_inr (Sum.inr_injective hp)
  have hF : ∀ ω ω' : WI N → Bool, (∀ c ∈ S, ω c = ω' c) →
      (fun j => witnessNet.L3.W0 N i j ω) = fun j => witnessNet.L3.W0 N i j ω' := by
    intro ω ω' h
    funext j
    simp only [L3_W0, coin, idx3]
    rw [h _ (Finset.mem_image_of_mem _ (Finset.mem_univ j))]
  have hG : ∀ ω ω' : WI N → Bool, (∀ c ∈ T1 ∪ T2, ω c = ω' c) →
      (fun j => witnessNet.h2 N ω j) = fun j => witnessNet.h2 N ω' j := by
    intro ω ω' h
    exact h2_dep N ω ω'
      (fun i j => h _ (Finset.mem_union_left _ (Finset.mem_image_of_mem _ (Finset.mem_univ (i, j)))))
      (fun i j => h _ (Finset.mem_union_right _ (Finset.mem_image_of_mem _ (Finset.mem_univ (i, j)))))
  exact indep_of_dep S (T1 ∪ T2) hST _ _ hF hG

/-! ### The claims -/

theorem up0 (e : Exp) : Upper wA wr (fun _ => (0 : ℝ)) e := ⟨0, fun N hN => by simp⟩

theorem upper_one_sq : Upper wA wr (fun _ => (1 : ℝ) ^ 2) Exp.one := ⟨1, fun N hN => by simp [val_one']⟩

theorem upper_sd1 : Upper wA wr (fun N => sd1 N ^ 2) Exp.one := ⟨1, fun N hN => by simp [sd1, val_one']⟩

theorem upper_sd2 : Upper wA wr (fun N => sd2 N ^ 2) (Mlp2.width (-1 / 2)) := by
  refine ⟨1, fun N hN => le_of_eq ?_⟩
  rw [val_width, one_mul]
  unfold sd2
  beta_reduce
  rw [rpow_sq_eq (by linarith)]
  norm_num

theorem upper_sd3 : Upper wA wr (fun N => sd3 N ^ 2) (Mlp2.width (-1)) := by
  refine ⟨1, fun N hN => le_of_eq ?_⟩
  rw [val_width, one_mul]
  unfold sd3
  beta_reduce
  rw [rpow_sq_eq (by linarith)]
  norm_num

theorem upper_X0 : Upper wA wr (EQ WΩ wd0 witnessNet.X0) Exp.one := by
  refine ⟨1, fun N hN => ?_⟩
  have := EQ_le_const (Ω := WΩ) (m := wd0) (fun N ω j => (1 : ℝ)) 1 N (fun ω => by
    simpa using meanSquare_const_le (wd0 N) 1)
  simp only [val_one', mul_zero, Real.rpow_zero, mul_one]
  exact this

theorem upper_zero_EQ {n : ℝ → ℕ} (X : ∀ N, WΩ N → Fin (n N) → ℝ) (hX : ∀ N ω i, X N ω i = 0) :
    Upper wA wr (EQ WΩ n X) Exp.one := by
  have : X = fun _ _ _ => 0 := by funext N ω i; exact hX N ω i
  rw [this, EQ_zero]
  exact up0 _

theorem witnessNet_claims : witnessNet.Claims wA wr := by
  have hidx1 : ∀ N i j j', idx1 N i j = idx1 N i j' → j = j' := fun N i j j' h => by
    simpa [idx1] using h
  have hidx2 : ∀ N i j j', idx2 N i j = idx2 N i j' → j = j' := fun N i j j' h => by
    simpa [idx2] using h
  have hidx3 : ∀ N i j j', idx3 N i j = idx3 N i j' → j = j' := fun N i j j' h => by
    simpa [idx3] using h
  have c0 : ∀ N (ω : WΩ N) (j : Fin (wd0 N)), witnessNet.X0 N ω j = 1 := fun _ _ _ => rfl
  refine ⟨upper_X0, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · exact radLayer_claims idx1 hidx1 sd1 witnessNet.X0 noChange Exp.one Exp.one Exp.one Exp.one Exp.one Exp.one
      [Exp.one] wn1_pos wd0_pos sizeTheta_wd0 upper_sd1 upper_one_sq
      (fun N i => indepFun_const_right _ (fun _ => (1 : ℝ)))
      (fun c N i => indepFun_const_right _ (fun _ => (0 : ℝ)))
  · exact radLayer_claims idx2 hidx2 sd2 witnessNet.h1 witnessNet.dh1 (Mlp2.width (-1 / 2)) (Mlp2.width (-1))
      (Mlp2.width (-1)) Exp.one (Mlp2.width 1) (Mlp2.width (1 / 2)) [Mlp2.width 1] wn1_pos wn1_pos sizeTheta_wn1
      upper_sd2 upper_one_sq indep2 (fun c N i => by
        have : (fun ω j => witnessNet.dh1 c N ω j) = fun _ _ => (0 : ℝ) := by
          funext ω j; exact dh1_zero c N ω j
        rw [this]; exact indepFun_const_right _ _)
  · exact radLayer_claims idx3 hidx3 sd3 witnessNet.h2 witnessNet.dh2 (Mlp2.width (-1)) (Mlp2.width (-1))
      (Mlp2.width (-1)) Exp.one (Mlp2.width 1) (Mlp2.width 1) [Mlp2.width 1] wn3_pos wn1_pos sizeTheta_wn1
      upper_sd3 upper_one_sq indep3 (fun c N i => by
        have : (fun ω j => witnessNet.dh2 c N ω j) = fun _ _ => (0 : ℝ) := by
          funext ω j; exact dh2_zero c N ω j
        rw [this]; exact indepFun_const_right _ _)
  · exact upper_zero_EQ _ (fun _ _ _ => rfl)
  · exact upper_zero_EQ _ (fun _ _ _ => rfl)
  · exact upper_zero_EQ _ (fun _ _ _ => rfl)
  · exact upper_zero_EQ _ (fun _ _ _ => rfl)
  · exact upper_zero_EQ _ (fun _ _ _ => rfl)
  · exact upper_zero_EQ _ (fun _ _ _ => rfl)
  · exact ⟨msInt_finite _, msInt_finite _, msInt_finite _, msInt_finite _, msInt_finite _, msInt_finite _⟩
  · exact ⟨msInt_finite _, msInt_finite _, msInt_finite _, msInt_finite _, msInt_finite _⟩
  · exact ⟨fun c => msInt_finite _, fun c => msInt_finite _, fun c => msInt_finite _, fun c => msInt_finite _,
      fun c => msInt_finite _⟩
  · exact ⟨msInt_finite _, msInt_finite _, msInt_finite _, fun c => msInt_finite _, fun c => msInt_finite _,
      fun c => msInt_finite _⟩

end TensorEngine.Rules
