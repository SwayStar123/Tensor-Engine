/- Non-vacuity witness of the trained attention theorems (formalization round 5, area TrainedAttention): a growing ray on
   which every hypothesis of `attnHd_adam_trained` (head_dim growing, bounded heads) holds.

   Ray: one axis `width` with rate 1 (the axis `seq` has rate 0: see below). Sizes: vocabulary V = 1, one head H = 1,
   head dimension D = ⌈N⌉ (so d_model = ⌈N⌉ = Θ(N)), T = 2 positions with the query row the last. Probability space: ONE
   point (`Measure.dirac`), the event E is everything. The network: embedding the all-ones column (init scale 1, the
   engine's scale of a one-hot lookup, ms(embed) = 1), RMS norms with gain 1, score multiplier κ = 1/D (the engine's
   width^-1), the attention / output / unembedding matrices ZERO. The training history is NONZERO for the embedding and
   the two norm gains: two Adam steps (β₁ = β₂ = 3/4, ε = 1, learning rate 1) of the constant gradient 1, so
   the step and the grown part are -1/2 on every entry. The schedule uses the loose learning-rate bound ηm = 2;
   since `adamCSMax` is 1, this preserves the model's preselected entry bounds 2 and 4. The other matrices have
   learning rate 0.

   What this shows: the sizes (`SizeTheta` with exponent width^1 and positive values), the scale hypotheses (`Scales`), the
   event hypotheses (`Cond`: operator-norm bounds, entry bounds, gains, lower bounds ms(embed), ms(res) ≥ 1/2, the query row),
   the Adam form (`AdamNet`, `Struct`) and the base-point forward claims (`fS`, `fZ`, `fU`), integrability and the constants
   are jointly satisfiable on a growing ray; the theorem's conclusion holds for it. It is WEAK by design (cf. `atWitness`):
   the embedding, the norms, the sizes and the embedding / gain history are non-degenerate, the attention weights are zero
   (so the attention part's quantities are 0), and the probability space is a point (no Gaussian law: the Gaussian
   operator-norm event is covered by `trained_attention_gaussian_event` and the earlier round-4 witness of `Mlp2`). The
   axis `seq` is not grown: the value-independence claim `fZ` (E[1_E ms(attn)] ≤ K_Z q_v / T) needs T distinct tokens, but
   the engine's vocabulary has size Θ(1) (`Scales.sV`), so with T → ∞ the tokens repeat and the attention output's init
   scale is Θ(ms v), not ms v / T
   (`tests/test_claims_trained_attention.py::test_repeated_tokens_break_value_independence`); a seq-growing witness would
   have to give up one of the two. -/
import Mathlib.Tactic.NormNum.RealSqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedAttention.Natural

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 8000000

open MeasureTheory

namespace TensorEngine.Rules.TrainedAttn.Witness

open Exp Claims TensorEngine.Rules Ops

/-- The ray: one scaling axis, width, growing as N. -/
abbrev A : Finset String := {"width"}
def r : String → ℝ := fun _ => 1

theorem r_nonneg : ∀ a, 0 ≤ r a := fun _ => zero_le_one

theorem val_w (q : ℚ) : val A r (Attn.width q) = (q : ℝ) := by
  simp [val, A, r, Attn.width, Exp.get]

theorem val_s (q : ℚ) : val A r (Attn.seq q) = 0 := by
  simp [val, A, r, Attn.seq, Exp.get]

def V : ℝ → ℕ := fun _ => 1
def H : ℝ → ℕ := fun _ => 1
noncomputable def D : ℝ → ℕ := fun N => ⌈N⌉₊
def T : ℝ → ℕ := fun _ => 2

/-- One point. -/
def Om (_N : ℝ) : Type := Unit

instance (N : ℝ) : MeasurableSpace (Om N) := (inferInstance : MeasurableSpace Unit)
noncomputable instance (N : ℝ) : MeasureSpace (Om N) := { volume := Measure.dirac (show Om N from ()) }
instance (N : ℝ) : IsProbabilityMeasure (volume : Measure (Om N)) := by
  show IsProbabilityMeasure (Measure.dirac (show Om N from ()))
  infer_instance

/-- The witness realisation at width N (the same at every draw). -/
noncomputable def inst (N : ℝ) : Inst (V N) (H N) (D N) (T N) where
  tok := fun _ => ⟨0, Nat.zero_lt_one⟩
  qr := ⟨1, show 1 < 2 from Nat.one_lt_two⟩
  ke := 1
  We := fun _ _ => 1
  Ge := fun _ _ => -1 / 2
  dWe := fun _ _ => -1 / 2
  eps := 1
  Γ := fun _ => 1
  dΓ := fun _ => -1 / 2
  kq := 1
  Wq := fun _ _ => 0
  Gq := fun _ _ => 0
  dWq := fun _ _ => 0
  kk := 1
  Wk := fun _ _ => 0
  Gk := fun _ _ => 0
  dWk := fun _ _ => 0
  kv := 1
  Wv := fun _ _ => 0
  Gv := fun _ _ => 0
  dWv := fun _ _ => 0
  κ := 1 / (D N : ℝ)
  ko := 1
  Wo := fun _ _ => 0
  Go := fun _ _ => 0
  dWo := fun _ _ => 0
  epsf := 1
  Γf := fun _ => 1
  dΓf := fun _ => -1 / 2
  ku := 1
  Wu := fun _ _ => 0
  Gu := fun _ _ => 0
  dWu := fun _ _ => 0

noncomputable def net : ∀ N, Om N → Inst (V N) (H N) (D N) (T N) := fun N _ => inst N

/-- The engine's scales for this graph (as upper bounds), all attention-block parameters but the embedding zero. -/
noncomputable def p : Par where
  ke := fun _ => 1
  kq := fun _ => 1
  kk := fun _ => 1
  kv := fun _ => 1
  ko := fun _ => 1
  ku := fun _ => 1
  κ := fun N => 1 / (D N : ℝ)
  sE := fun _ => 1
  sQ := fun _ => 0
  sK := fun _ => 0
  sV := fun _ => 0
  sO := fun _ => 0
  sU := fun _ => 0
  aE := fun _ => 2
  aQ := fun _ => 0
  aK := fun _ => 0
  aV := fun _ => 0
  aO := fun _ => 0
  aU := fun _ => 0
  gE := fun _ => 4
  gQ := fun _ => 0
  gK := fun _ => 0
  gV := fun _ => 0
  gO := fun _ => 0
  gU := fun _ => 0
  aG := fun _ => 2
  aGf := fun _ => 2
  γ := fun _ => 1
  γf := fun _ => 1
  xl := fun _ => 1 / 2
  xlf := fun _ => 1 / 2

theorem D_ge (N : ℝ) : N ≤ (D N : ℝ) := Nat.le_ceil N

theorem D_pos (N : ℝ) (hN : 1 ≤ N) : 0 < D N := Nat.ceil_pos.2 (by linarith)

theorem nd_eq (N : ℝ) : nd H D N = D N := by simp [nd, H]

theorem sizeTheta_D : SizeTheta A r D (Attn.width 1) := by
  refine ⟨1, 2, one_pos, two_pos, fun N hN => ?_⟩
  rw [val_w]
  simp only [Rat.cast_one, Real.rpow_one, one_mul]
  have h2 := Nat.ceil_lt_add_one (by linarith : (0 : ℝ) ≤ N)
  exact ⟨D_ge N, by simp only [D]; linarith⟩

theorem sizeTheta_nd : SizeTheta A r (nd H D) (Attn.width 1) := by
  refine ⟨1, 2, one_pos, two_pos, fun N hN => ?_⟩
  rw [val_w]
  simp only [Rat.cast_one, Real.rpow_one, one_mul]
  have h2 := Nat.ceil_lt_add_one (by linarith : (0 : ℝ) ≤ N)
  rw [nd_eq]
  exact ⟨D_ge N, by simp only [D]; linarith⟩

theorem sizeTheta_V : SizeTheta A r V one := by
  refine ⟨1, 1, one_pos, one_pos, fun N hN => ?_⟩
  simp [V]

theorem sizeTheta_T : SizeTheta A r T (Attn.seq 1) := by
  refine ⟨2, 2, two_pos, two_pos, fun N hN => ?_⟩
  rw [val_s]
  simp [T]

theorem upper_zero (e : Exp) : Upper A r (fun _ => (0 : ℝ)) e := ⟨0, fun N _ => by simp⟩

theorem upper_zero_sq (f : ℝ → ℝ) (hf : ∀ N, f N = 0) (e : Exp) : Upper A r (fun N => f N ^ 2) e :=
  ⟨0, fun N _ => by simp [hf N]⟩

theorem upper_const_sq (f : ℝ → ℝ) (c : ℝ) (hf : ∀ N, f N = c) : Upper A r (fun N => f N ^ 2) one :=
  upper_one_of_bound (c ^ 2) fun N _ => by simp [hf N]

theorem upper_one_sq (f : ℝ → ℝ) (hf : ∀ N, f N = 1) : Upper A r (fun N => f N ^ 2) one :=
  upper_one_of_bound 1 fun N _ => by simp [hf N]

theorem lower_one_sq (f : ℝ → ℝ) (hf : ∀ N, f N = 1) : Lower A r (fun N => f N ^ 2) one :=
  ⟨1, one_pos, fun N _ => by simp [hf N]⟩

theorem scales : Scales A r p V H D T (Attn.width 1) (Attn.width (-1)) where
  sV := sizeTheta_V
  sD := sizeTheta_D
  sn := sizeTheta_nd
  sT := sizeTheta_T
  ke := upper_one_sq _ fun _ => rfl
  keL := lower_one_sq _ fun _ => rfl
  sE := upper_one_sq _ fun _ => rfl
  sEL := lower_one_sq _ fun _ => rfl
  aE := upper_const_sq _ 2 (fun _ => rfl)
  gE := upper_const_sq _ 4 (fun _ => rfl)
  kq := upper_one_sq _ fun _ => rfl
  kk := upper_one_sq _ fun _ => rfl
  kv := upper_one_sq _ fun _ => rfl
  ko := upper_one_sq _ fun _ => rfl
  ku := upper_one_sq _ fun _ => rfl
  sQ := upper_zero_sq _ (fun _ => rfl) _
  sK := upper_zero_sq _ (fun _ => rfl) _
  sV' := upper_zero_sq _ (fun _ => rfl) _
  sO := upper_zero_sq _ (fun _ => rfl) _
  sU := upper_zero_sq _ (fun _ => rfl) _
  aQ := upper_zero_sq _ (fun _ => rfl) _
  aK := upper_zero_sq _ (fun _ => rfl) _
  aV := upper_zero_sq _ (fun _ => rfl) _
  aO := upper_zero_sq _ (fun _ => rfl) _
  aU := upper_zero_sq _ (fun _ => rfl) _
  gQ := upper_zero_sq _ (fun _ => rfl) _
  gK := upper_zero_sq _ (fun _ => rfl) _
  gV := upper_zero_sq _ (fun _ => rfl) _
  gO := upper_zero_sq _ (fun _ => rfl) _
  gU := upper_zero_sq _ (fun _ => rfl) _
  γ := upper_one_sq _ fun _ => rfl
  aG := upper_const_sq _ 2 (fun _ => rfl)
  γf := upper_one_sq _ fun _ => rfl
  aGf := upper_const_sq _ 2 (fun _ => rfl)
  κ := by
    refine ⟨1, fun N hN => ?_⟩
    have hN0 : 0 < N := by linarith
    have e : N ^ (2 * val A r (Attn.width (-1))) = (N ^ 2)⁻¹ := by
      rw [val_w]
      push_cast
      rw [show (2 : ℝ) * -1 = -((2 : ℕ) : ℝ) by norm_num, Real.rpow_neg hN0.le, Real.rpow_natCast]
    rw [e, one_mul]
    show (1 / (D N : ℝ)) ^ 2 ≤ (N ^ 2)⁻¹
    rw [one_div, inv_pow]
    exact inv_anti₀ (by positivity) (pow_le_pow_left₀ hN0.le (D_ge N) 2)
  xl := ⟨1 / 2, by norm_num, fun N _ => by simp [p]⟩
  xlf := ⟨1 / 2, by norm_num, fun N _ => by simp [p]⟩
  κD := by
    rw [val_w, val_w]
    norm_num

/-! ### the realisation's quantities -/

theorem h_eq (N : ℝ) (s : Fin (T N)) : (inst N).h s = fun _ => (1 : ℝ) := by
  funext i
  simp [Inst.h, Inst.x, inst, onehot, V]

theorem xh_eq (N : ℝ) (s : Fin (T N)) :
    (inst N).xh s = rmsnormGain 1 (fun _ => (1 : ℝ)) (fun _ : Fin (H N * D N) => (1 : ℝ)) := by
  simp only [Inst.xh, h_eq]
  rfl

theorem q_eq (N : ℝ) : (inst N).q = fun _ => (0 : ℝ) := by
  funext i
  simp [Inst.q, inst]

theorem k_eq (N : ℝ) (s : Fin (T N)) : (inst N).k s = fun _ => (0 : ℝ) := by
  funext i
  simp [Inst.k, inst]

theorem v_eq (N : ℝ) (s : Fin (T N)) : (inst N).v s = fun _ => (0 : ℝ) := by
  funext i
  simp [Inst.v, inst]

theorem S_eq (N : ℝ) (hd : Fin (H N)) (s : Fin (T N)) : (inst N).S hd s = 0 := by
  simp [Inst.S, q_eq, headDot]

theorem Z_eq (N : ℝ) : (inst N).Z = fun _ => (0 : ℝ) := by
  funext i
  simp [Inst.Z, v_eq]

theorem o_eq (N : ℝ) : (inst N).o = fun _ => (0 : ℝ) := by
  funext i
  simp [Inst.o, inst]

theorem res_eq (N : ℝ) : (inst N).res = fun _ => (1 : ℝ) := by
  funext i
  simp [Inst.res, h_eq, o_eq]

theorem lg_eq (N : ℝ) : (inst N).lg = fun _ => (0 : ℝ) := by
  funext i
  simp [Inst.lg, inst]

theorem ms_const_one (n : ℕ) (hn : 0 < n) : meanSquare n (fun _ : Fin n => (1 : ℝ)) = 1 := by
  rw [meanSquare_eq]
  have : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  simp [Finset.sum_const, this]

theorem opB_embed (N : ℝ) (hN : 1 ≤ N) : OpB (H N * D N) (V N) (64 * p.sE N ^ 2) (inst N).We := by
  have hn : 0 < H N * D N := by simp [H]; exact D_pos N hN
  intro w
  show ∑ i : Fin (H N * D N), (∑ j : Fin (V N), (1 : ℝ) * w j) ^ 2
    ≤ 64 * (1 : ℝ) ^ 2 * (((H N * D N : ℕ) : ℝ) + ((V N : ℕ) : ℝ)) * ∑ j, w j ^ 2
  have hV : V N = 1 := rfl
  have hsum : (∑ j : Fin (V N), w j) ^ 2 ≤ ∑ j : Fin (V N), w j ^ 2 := by
    have := sq_sum_le_card_mul_sum_sq (s := (Finset.univ : Finset (Fin (V N)))) (f := w)
    simpa [hV] using this
  have hw : 0 ≤ ∑ j : Fin (V N), w j ^ 2 := Finset.sum_nonneg fun j _ => sq_nonneg _
  have hnr : (0 : ℝ) < ((H N * D N : ℕ) : ℝ) := by exact_mod_cast hn
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, one_mul]
  have hV1 : ((V N : ℕ) : ℝ) = 1 := by simp [V]
  rw [hV1]
  nlinarith [mul_nonneg hnr.le hw]

theorem opB_zero {m nn : ℕ} (s : ℝ) (hs : s = 0) : OpB m nn (64 * s ^ 2) (fun (_ : Fin m) (_ : Fin nn) => (0 : ℝ)) := by
  intro w
  subst hs
  simp

theorem entries_zero {m nn : ℕ} (a : ℝ) (ha : 0 ≤ a) :
    (∀ (i : Fin m) (j : Fin nn), |(0 : ℝ)| ≤ a) ∧ ∀ (i : Fin m) (j : Fin nn), |(0 : ℝ)| ≤ a :=
  ⟨fun _ _ => by simpa using ha, fun _ _ => by simpa using ha⟩

theorem cond (N : ℝ) (hN : 1 ≤ N) : Cond p N (inst N) where
  pos := ⟨Nat.one_pos, Nat.one_pos, D_pos N hN⟩
  mult := ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
  opE := opB_embed N hN
  opQ := opB_zero 0 rfl
  opK := opB_zero 0 rfl
  opV := opB_zero 0 rfl
  opO := opB_zero 0 rfl
  opU := opB_zero 0 rfl
  eE := ⟨fun i j => by norm_num [inst, p], fun i j => by norm_num [inst, p]⟩
  eQ := entries_zero 0 le_rfl
  eK := entries_zero 0 le_rfl
  eV := entries_zero 0 le_rfl
  eO := entries_zero 0 le_rfl
  eU := entries_zero 0 le_rfl
  gain := ⟨fun i => by norm_num [inst, p], fun i => by norm_num [inst, p], fun i => by norm_num [inst, p],
    fun i => by norm_num [inst, p]⟩
  eps := ⟨zero_le_one, zero_le_one⟩
  low := ⟨fun s => by
      rw [h_eq, ms_const_one _ (by simp [H]; exact D_pos N hN)]
      norm_num [p],
    by
      rw [res_eq, ms_const_one _ (by simp [H]; exact D_pos N hN)]
      norm_num [p]⟩
  xpos := ⟨by norm_num [p], by norm_num [p]⟩
  last := fun k => by
    have hk := k.2
    show k.val ≤ 1
    simp only [T] at hk
    omega

/-! ### the event and the base point's claims -/

instance (N : ℝ) : MeasurableSingletonClass (Om N) := inferInstanceAs (MeasurableSingletonClass Unit)
instance (N : ℝ) : Finite (Om N) := inferInstanceAs (Finite Unit)

/-- The event: everything (one point). -/
def E : ∀ N, Set (Om N) := fun _ => Set.univ

theorem tE_eq_unit (f : ∀ N, Om N → ℝ) (N : ℝ) : tE E f N = f N (show Om N from ()) := by
  unfold tE
  have : (E N).indicator (f N) = f N := Set.indicator_univ _
  rw [this]
  exact integral_dirac (f N) (show Om N from ())

theorem msHT_zero {H T : ℕ} (A : Fin H → Fin T → ℝ) (h : ∀ hd s, A hd s = 0) : msHT A = 0 := by
  simp [msHT, h]

theorem randBase : RandBase A r p V H D T net E 1 1 1 1 where
  meas := fun _ => MeasurableSet.univ
  cond := fun N hN _ _ => cond N hN
  fS := fun N hN => by
    rw [tE_eq_unit]
    have h0 : msHT (net N (show Om N from ())).S = 0 := msHT_zero _ (fun hd s => S_eq N hd s)
    rw [h0]
    have h3 := (prefix_nonneg scales).1.1 N hN
    have h4 := (prefix_nonneg scales).2.1.1 N hN
    positivity
  fZ := fun N hN => by
    have h : Zf V H D T net E N = 0 := by
      unfold Zf
      rw [tE_eq_unit]
      show meanSquare (H N * D N) (inst N).Z = 0
      rw [Z_eq]
      simp [meanSquare_eq]
    rw [h]
    have h5 := (prefix_nonneg scales).2.2.1 N hN
    positivity
  fU := fun N hN => by
    rw [tE_eq_unit]
    show meanSquare (V N) (inst N).lg ≤ _
    rw [lg_eq]
    simp only [meanSquare_eq]
    simp only [zero_pow two_ne_zero, Finset.sum_const_zero, zero_div]
    positivity
  iZ := fun _ => Integrable.of_finite
  iO := fun _ _ => Integrable.of_finite
  iR := fun _ _ => Integrable.of_finite
  iY := fun _ _ => Integrable.of_finite
  hβ := zero_le_one
  hKS := one_pos
  hKZ := zero_le_one
  hKU := zero_le_one

theorem hH : ∀ N : ℝ, 1 ≤ N → (H N : ℝ) ≤ 1 := fun N _ => by simp [H]

/-- Adam with β₁ = β₂ = 3/4, ε = 1 on the constant gradient 1: every step entry is 1/2 (at counts 1 and 2). -/
theorem adamDir_one (t : ℕ) (ht : t = 1 ∨ t = 2) : Actions.adamDir (3 / 4) (3 / 4) 1 (fun _ => (1 : ℝ)) t = 1 / 2 := by
  rcases ht with rfl | rfl
  · norm_num [Actions.adamDir, Actions.mom1, Actions.mom2]
  · norm_num [Actions.adamDir, Actions.mom1, Actions.mom2]

theorem adamCSMax_val : Actions.adamCSMax (3 / 4) (3 / 4) 2 = 1 := by
  apply le_antisymm
  · rw [Actions.adamCSMax, Finset.max'_le_iff]
    rintro x hx
    obtain ⟨s, hs, rfl⟩ := Finset.mem_image.1 hx
    have hs' : s = 0 ∨ s = 1 ∨ s = 2 := by
      simp at hs
      omega
    rcases hs' with rfl | rfl | rfl
    · simp [Actions.adamCS]
    · rw [Actions.adamCS_self (by norm_num) (by norm_num) (by norm_num)]
    · rw [Actions.adamCS_self (by norm_num) (by norm_num) (by norm_num)]
  · rw [← Actions.adamCS_self (b := 3 / 4) (by norm_num) (by norm_num) (t := 1) (by norm_num)]
    exact Actions.adamCS_le_adamCSMax (by norm_num)

/-- The learning-rate schedule η ≡ 1 of the embedding, bounded by ηm = 2. -/
def embSched (a g : ℝ → ℝ) (ha : ∀ N, a N = 2) (hg : ∀ N, g N = 4) : Sched (3 / 4) (3 / 4) 2 a g :=
  ⟨fun _ _ => 1, fun _ => 2, fun s _ _ N => by simp, fun N => by simp [ha N, adamCSMax_val],
    fun N => by
      rw [hg N, adamCSMax_val]
      norm_num⟩

/-- The schedule 0 (entry bounds a = g = 0). -/
def zeroSched (a g : ℝ → ℝ) (ha : ∀ N, a N = 0) (hg : ∀ N, g N = 0) : Sched (3 / 4) (3 / 4) 2 a g :=
  ⟨fun _ _ => 0, fun _ => 0, fun s _ _ N => by simp, fun N => by simp [ha N], fun N => by simp [hg N]⟩

/-- **The training history is nontrivial for the embedding and the two gains**: two Adam steps (β₁ = β₂ = 3/4,
    ε = 1) of the constant gradient 1, learning rate 1: the step is -1/2 and the grown part -1/2 on every entry; every
    other matrix has learning rate 0 (the zero matrices stay zero). -/
theorem adamNet : AdamNet net p := by
  have mat0 : ∀ {m nn : ℕ} (dW G : Fin m → Fin nn → ℝ), (∀ i j, dW i j = 0) → (∀ i j, G i j = 0) →
      AdamMat dW G (3 / 4) (3 / 4) 1 2 (fun _ => 0) := by
    intro m nn dW G hΔ hG
    exact ⟨fun _ _ _ => 0, fun i j => by simp [hΔ], fun i j => by simp [hG]⟩
  have matE : ∀ {m nn : ℕ} (dW G : Fin m → Fin nn → ℝ), (∀ i j, dW i j = -1 / 2) → (∀ i j, G i j = -1 / 2) →
      AdamMat dW G (3 / 4) (3 / 4) 1 2 (fun _ => 1) := by
    intro m nn dW G hΔ hG
    refine ⟨fun _ _ _ => 1, fun i j => ?_, fun i j => ?_⟩
    · rw [hΔ, adamDir_one 2 (Or.inr rfl)]; norm_num
    · rw [hG]
      simp [Finset.sum_Ico_succ_top, adamDir_one 1 (Or.inl rfl)]
      norm_num
  have vec : ∀ {n : ℕ} (dΓ : Fin n → ℝ), (∀ i, dΓ i = -1 / 2) → AdamVec dΓ (3 / 4) (3 / 4) 1 2 (fun _ => 1) := by
    intro n dΓ h
    exact ⟨fun _ _ => 1, fun i => by rw [h, adamDir_one 2 (Or.inr rfl)]; norm_num⟩
  exact ⟨3 / 4, 3 / 4, 1, 2, by norm_num, by norm_num, by norm_num, by norm_num, zero_le_one, by norm_num,
    ⟨embSched _ _ (fun _ => rfl) (fun _ => rfl), fun N ω => matE _ _ (fun _ _ => rfl) (fun _ _ => rfl)⟩,
    ⟨zeroSched _ _ (fun _ => rfl) (fun _ => rfl), fun N ω => mat0 _ _ (fun _ _ => rfl) (fun _ _ => rfl)⟩,
    ⟨zeroSched _ _ (fun _ => rfl) (fun _ => rfl), fun N ω => mat0 _ _ (fun _ _ => rfl) (fun _ _ => rfl)⟩,
    ⟨zeroSched _ _ (fun _ => rfl) (fun _ => rfl), fun N ω => mat0 _ _ (fun _ _ => rfl) (fun _ _ => rfl)⟩,
    ⟨zeroSched _ _ (fun _ => rfl) (fun _ => rfl), fun N ω => mat0 _ _ (fun _ _ => rfl) (fun _ _ => rfl)⟩,
    ⟨zeroSched _ _ (fun _ => rfl) (fun _ => rfl), fun N ω => mat0 _ _ (fun _ _ => rfl) (fun _ _ => rfl)⟩,
    ⟨fun _ => 4, embSched _ _ (fun _ => rfl) (fun _ => rfl), fun N ω => vec _ (fun _ => rfl)⟩,
    ⟨fun _ => 4, embSched _ _ (fun _ => rfl) (fun _ => rfl), fun N ω => vec _ (fun _ => rfl)⟩⟩

theorem struct : Struct net p where
  pos := fun N hN => ⟨Nat.one_pos, Nat.one_pos, D_pos N hN⟩
  mult := fun _ _ _ => ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
  eps := fun _ _ _ => ⟨zero_le_one, zero_le_one⟩
  gains := fun N _ _ => ⟨fun i => by simp [net, inst, p], fun i => by simp [net, inst, p]⟩
  xpos := fun _ _ => ⟨by norm_num [p], by norm_num [p]⟩
  last := fun N _ _ k => by
    have hk := k.2
    show k.val ≤ 1
    simp only [T] at hk
    omega

/-- **The trained attention theorem has instances on a growing ray**: every hypothesis of `attnHd_adam_trained`
    holds for the witness (and `Struct`, `AdamNet` of its natural form), hence its conclusion. -/
theorem witness_conclusion :
    ∃ M0 M1 : ℝ, Realised A r p V H D T net E 1 1 M0 M1 ∧ BaseFwd A r p V H D T net E 1 1 1 M0 M1 ∧
      ∀ i (hi : i < AttnHd.vals.length),
        ChangeR A r (qAll A r p V H D T net E 1 1 1 M0 M1 i) AttnHd.vals[i] :=
  attnHd_adam_trained r_nonneg scales randBase hH

end TensorEngine.Rules.TrainedAttn.Witness
