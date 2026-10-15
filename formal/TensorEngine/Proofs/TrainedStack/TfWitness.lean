/- Non-vacuity witness for the trained transformer theorem (`tf_trained_one_natural`): on the growing width-and-depth ray
   of `TrainedDeep.Witness1` (axes width and depth, rate 1), for ANY fixed head count H ≥ 1: width n = m = H (ceil(N) + 1)
   (H heads of D = ceil(N) + 1 coordinates), L = ceil(N) + 1 blocks, one input feature; independent standard Gaussian
   init matrices at the engine's scales (W_e = Z, every block matrix N^(-1/2) Z), multipliers 1, score multiplier 1/n,
   branch multiplier N^-1, norm ε 1, plain or QK-norm attention, any activation of `ActOK`; and t AdamW steps on ANY
   gradient family (every entry's own sequence, any dependence on the draw: the real training gradients included) on
   every matrix (learning rate c N^-1 and decay w N, the embedding c and w) and every gain vector (c and w), for
   0 ≤ c w ≤ 2 and positive Adam epsilon. This establishes hypothesis satisfiability; without decay on the frozen
   gradient 1 the steps are nonzero. It does not establish positive stream displacement. -/
import TensorEngine.Proofs.TrainedStack.TfGauss
import TensorEngine.Proofs.TrainedStack.WitnessGain

set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep.TfWitness

open TensorEngine.Rules Exp
open TensorEngine.Rules.Trained.Witness (gaussPi hasLaw_coord iIndep_coord)
open TensorEngine.Rules.TrainedDeep.Witness (A r d0 Lb theta_d0 theta_L r_nonneg upper_rpow_sq upper_const_sq
  upper_abs_rpow_sq upper_kres_one ub_abs_rpow_sq gain_nonzero)

variable (H : ℕ)

/-! ### sizes and the probability spaces -/

/-- The head dimension and the width. -/
noncomputable def Dh : ℝ → ℕ := fun N => ⌈N⌉₊ + 1
noncomputable def nW : ℝ → ℕ := fun N => H * (⌈N⌉₊ + 1)

theorem theta_nW (hH : 0 < H) : SizeTheta A r (nW H) (PreNorm.width 1) := by
  have hH1 : (1 : ℝ) ≤ H := by exact_mod_cast hH
  refine ⟨H, 3 * H, by positivity, by positivity, fun N hN => ?_⟩
  rw [Witness.val_width]
  simp only [Rat.cast_one, Real.rpow_one, nW, Nat.cast_mul, Nat.cast_add, Nat.cast_one]
  have h1 := Nat.le_ceil N
  have h2 := Nat.ceil_lt_add_one (by linarith : (0 : ℝ) ≤ N)
  constructor <;> nlinarith

/-- One standard Gaussian per entry of the embedding and of the six matrices (kind k) of every block l < L(N). -/
abbrev Idx (N : ℝ) : Type :=
  (Fin (nW H N) × Fin (d0 N)) ⊕ (Fin (Lb N) × Fin 6 × Fin (nW H N) × Fin (nW H N))

def Om (N : ℝ) : Type := Idx H N → ℝ

instance (N : ℝ) : MeasurableSpace (Om H N) := inferInstanceAs (MeasurableSpace (Idx H N → ℝ))

noncomputable instance (N : ℝ) : MeasureSpace (Om H N) := ⟨gaussPi (Idx H N)⟩

instance (N : ℝ) : IsProbabilityMeasure (volume : Measure (Om H N)) :=
  inferInstanceAs (IsProbabilityMeasure (gaussPi (Idx H N)))

def Ze (N : ℝ) (i : Fin (nW H N)) (j : Fin (d0 N)) (ω : Om H N) : ℝ := ω (Sum.inl (i, j))

/-- Block l's matrix of kind k (zero for l ≥ L(N): unused). -/
noncomputable def Zb (k : Fin 6) (l : ℕ) (N : ℝ) (i j : Fin (nW H N)) (ω : Om H N) : ℝ :=
  if h : l < Lb N then ω (Sum.inr (⟨l, h⟩, k, i, j)) else 0

theorem Zb_eq {k : Fin 6} {l : ℕ} {N : ℝ} (h : l < Lb N) (i j : Fin (nW H N)) :
    Zb H k l N i j = fun ω : Om H N => ω (Sum.inr (⟨l, h⟩, k, i, j)) := by
  funext ω; simp [Zb, h]

theorem hasLaw_Ze (N : ℝ) (i j) : HasLaw (Ze H N i j) (gaussianReal 0 1) := hasLaw_coord (ι := Idx H N) (Sum.inl (i, j))

theorem hasLaw_Zb {k : Fin 6} {l : ℕ} {N : ℝ} (h : l < Lb N) (i j) : HasLaw (Zb H k l N i j) (gaussianReal 0 1) := by
  rw [Zb_eq H h]; exact hasLaw_coord (ι := Idx H N) _

theorem indep_Ze (N : ℝ) : iIndepFun (fun q : Fin (nW H N) × Fin (d0 N) => Ze H N q.1 q.2) :=
  iIndepFun.precomp (g := fun q : Fin (nW H N) × Fin (d0 N) => (Sum.inl q : Idx H N)) (fun _ _ h => Sum.inl.inj h)
    (iIndep_coord (ι := Idx H N))

theorem indep_Zb {k : Fin 6} {l : ℕ} {N : ℝ} (h : l < Lb N) :
    iIndepFun (fun q : Fin (nW H N) × Fin (nW H N) => Zb H k l N q.1 q.2) := by
  have e : (fun q : Fin (nW H N) × Fin (nW H N) => Zb H k l N q.1 q.2) =
      fun q ω => ω ((fun q : Fin (nW H N) × Fin (nW H N) => (Sum.inr (⟨l, h⟩, k, q) : Idx H N)) q) := by
    funext q ω; simp [Zb, h]
  rw [e]
  exact iIndepFun.precomp (g := fun q : Fin (nW H N) × Fin (nW H N) => (Sum.inr (⟨l, h⟩, k, q) : Idx H N))
    (fun a b hab => (Prod.ext_iff.1 (Prod.ext_iff.1 (Sum.inr.inj hab)).2).2) (iIndep_coord (ι := Idx H N))

/-- The Gaussian matrices: the embedding's, and the block matrices W_q, W_k, W_v, W_o, W_up, W_down (kinds 0 … 5). -/
noncomputable def zs : PTZ (Om H) d0 (nW H) (nW H) :=
  ⟨Ze H, Zb H 0, Zb H 1, Zb H 2, Zb H 3, Zb H 4, Zb H 5⟩

theorem zs_law : PTLaw Lb (zs H) :=
  ⟨fun N => ⟨indep_Ze H N, hasLaw_Ze H N⟩, fun _ _ hl =>
    ⟨⟨indep_Zb H hl, hasLaw_Zb H hl⟩, ⟨indep_Zb H hl, hasLaw_Zb H hl⟩, ⟨indep_Zb H hl, hasLaw_Zb H hl⟩,
      ⟨indep_Zb H hl, hasLaw_Zb H hl⟩, ⟨indep_Zb H hl, hasLaw_Zb H hl⟩, ⟨indep_Zb H hl, hasLaw_Zb H hl⟩⟩⟩

/-! ### the network -/

/-- A gradient family: the gradient sequence of every entry of every layer (kinds 0 … 5 the block matrices W_q, W_k, W_v,
    W_o, W_up, W_down, 6 the embedding, 7 … 10 the gain vectors of the attention norm, QK-norm's query and key and the MLP
    norm) of every block, at every draw. ANY sequences: in training, the gradients, which depend on the draw. -/
abbrev Grad : Type := Fin 11 → ℕ → ∀ N, Om H N → ℕ → ℕ → ℕ → ℝ

/-- The frozen gradient 1 of every entry. -/
def frozen : Grad H := fun _ _ _ _ _ _ _ => 1

variable (b1 b2 ε : ℝ) (t : ℕ) (c w : ℝ)

/-- AdamW's history of one entry from x0 with learning rate c N^a and decay rate w N^(-a) (the engine's pairing: their
    product c w is O(1)). -/
noncomputable def hist (a : ℝ) (N : ℝ) (gr : ℕ → ℝ) (x0 : ℝ) : ℕ → ℝ :=
  awSeq b1 b2 ε (fun _ => c * N ^ a) (fun _ => w * (N ^ a)⁻¹) gr x0

/-- A layer: multiplier 1, init sd Z, the grown part and step of t AdamW steps on the gradients g of its entries. -/
noncomputable def lay {m' nn : ℝ → ℕ} (sd : ℝ → ℝ) (Z : ∀ N, Fin (m' N) → Fin (nn N) → Om H N → ℝ) (a : ℝ)
    (g : ∀ N, Om H N → ℕ → ℕ → ℕ → ℝ) : LinLayer (Om H) m' nn :=
  { kf := fun _ => 1, sd := sd, W0 := fun N i j ω => sd N * Z N i j ω,
    G := fun N ω i j => hist b1 b2 ε c w a N (g N ω i.1 j.1) (sd N * Z N i j ω) (t - 1) - sd N * Z N i j ω,
    ΔW := fun N ω i j => hist b1 b2 ε c w a N (g N ω i.1 j.1) (sd N * Z N i j ω) t
      - hist b1 b2 ε c w a N (g N ω i.1 j.1) (sd N * Z N i j ω) (t - 1) }

/-- A gain vector (1 at init) after t AdamW steps on the gradients g of its entries. -/
noncomputable def gvec {m' : ℝ → ℕ} (g : ∀ N, Om H N → ℕ → ℕ → ℕ → ℝ) : GainVec (Om H) m' :=
  { G := fun N ω j => hist b1 b2 ε c w 0 N (g N ω j.1 0) 1 (t - 1) - 1,
    Δ := fun N ω j => hist b1 b2 ε c w 0 N (g N ω j.1 0) 1 t - hist b1 b2 ε c w 0 N (g N ω j.1 0) 1 (t - 1) }

/-- **The witness transformer** trained by AdamW on the gradient family g: plain (qk = none) or QK-norm attention,
    activation φ; every block matrix with learning rate c N^-1 and decay w N, the embedding and every gain c and w. -/
noncomputable def net (qk : Option ℝ) (φ : ℝ → ℝ) (g : Grad H) : PNTf (Om H) d0 (nW H) (nW H) H Dh :=
  { Wq := fun l => lay H b1 b2 ε t c w (fun N => N ^ (-(1 / 2 : ℝ))) (Zb H 0 l) (-1) (g 0 l),
    Wk := fun l => lay H b1 b2 ε t c w (fun N => N ^ (-(1 / 2 : ℝ))) (Zb H 1 l) (-1) (g 1 l),
    Wv := fun l => lay H b1 b2 ε t c w (fun N => N ^ (-(1 / 2 : ℝ))) (Zb H 2 l) (-1) (g 2 l),
    Wo := fun l => lay H b1 b2 ε t c w (fun N => N ^ (-(1 / 2 : ℝ))) (Zb H 3 l) (-1) (g 3 l),
    gn := fun l => gvec H b1 b2 ε t c w (g 7 l), gq := fun l => gvec H b1 b2 ε t c w (g 8 l),
    gk := fun l => gvec H b1 b2 ε t c w (g 9 l),
    qk := qk, κ := fun N => 1 / (nW H N : ℝ), e := fun _ => finProdFinEquiv.symm,
    We := lay H b1 b2 ε t c w (fun _ => 1) (Ze H) 0 (g 6 0),
    Wu := fun l => lay H b1 b2 ε t c w (fun N => N ^ (-(1 / 2 : ℝ))) (Zb H 4 l) (-1) (g 4 l),
    Wd := fun l => lay H b1 b2 ε t c w (fun N => N ^ (-(1 / 2 : ℝ))) (Zb H 5 l) (-1) (g 5 l),
    gm := fun l => gvec H b1 b2 ε t c w (g 10 l),
    φ := φ, kres := fun N => N ^ (-1 : ℝ), eps := 1 }

theorem net_gauss (qk : Option ℝ) (φ : ℝ → ℝ) (g : Grad H) : PTIsGauss (net H b1 b2 ε t c w qk φ g) Lb (zs H) :=
  ⟨fun _ _ _ _ => rfl, fun _ _ _ _ _ _ => ⟨rfl, rfl, rfl, rfl⟩, fun _ _ _ _ _ _ => rfl, fun _ _ _ _ _ _ => rfl⟩

variable {b1 b2 ε t}

/-- The learning rate c N^a times the decay rate w N^(-a) is c w or 0. -/
theorem lr_wd (a N : ℝ) : c * N ^ a * (w * (N ^ a)⁻¹) = c * w ∨ c * N ^ a * (w * (N ^ a)⁻¹) = 0 := by
  rcases eq_or_ne (N ^ a) 0 with h | h
  · right; simp [h]
  · left; field_simp

/-- **Every hypothesis of the transformer theorem holds** at alpha = 1, for 0 ≤ c w ≤ 2. -/
theorem net_adam (hH : 0 < H) (hb1 : 0 ≤ b1) (hb : b1 ^ 2 < b2) (hb2 : b2 < 1) (hε : 0 < ε) (ht : 1 ≤ t)
    (hcw : 0 ≤ c * w ∧ c * w ≤ 2) {qk : Option ℝ} (hqk : ∀ e, qk = some e → 0 < e) {φ : ℝ → ℝ} {Lφ : ℝ}
    (hφ : ActOK φ Lφ) (g : Grad H) :
    PTAdamW (net H b1 b2 ε t c w qk φ g) Lb A r (PreNorm.width (-1)) (PreNorm.depth (-1)) 0 := by
  have hb1' : b1 < 1 := by nlinarith [sq_nonneg b1]
  have hb2' : 0 < b2 := by nlinarith [sq_nonneg b1]
  have hsd : Upper A r (fun N => ((fun N : ℝ => N ^ (-(1 / 2 : ℝ))) N) ^ 2) (PreNorm.width (-1/2)) :=
    upper_rpow_sq (-(1 / 2)) _ (by rw [Witness.val_width]; push_cast; ring)
  have hW : Upper A r (fun N => (fun N : ℝ => |c * N ^ (-1 : ℝ)|) N ^ 2) (PreNorm.width (-1)) :=
    upper_abs_rpow_sq c (-1) _ (by rw [Witness.val_width]; push_cast; ring)
  have hE : Upper A r (fun N => (fun N : ℝ => |c * N ^ (0 : ℝ)|) N ^ 2) Exp.one :=
    upper_abs_rpow_sq c 0 _ (by simp [val_one])
  have hG : UB (fun N => (fun N : ℝ => |c * N ^ (0 : ℝ)|) N ^ 2) 0 := by simpa using ub_abs_rpow_sq c 0
  have hn := theta_nW H hH
  have hnpos : ∀ N, 0 < nW H N := fun N => Nat.mul_pos hH (Nat.succ_pos _)
  have hκ : Upper A r (fun N => ((net H b1 b2 ε t c w qk φ g).κ N * nW H N) ^ 2) Exp.one := by
    refine ⟨1, fun N _ => ?_⟩
    have : (0 : ℝ) < nW H N := by exact_mod_cast hnpos N
    show (1 / (nW H N : ℝ) * nW H N) ^ 2 ≤ 1 * N ^ (2 * val A r Exp.one)
    rw [one_div, inv_mul_cancel₀ this.ne', val_one]
    simp
  -- every layer's history is AdamW on its gradients
  have sched : ∀ a : ℝ, Sched (fun _ N => c * N ^ a) (fun _ N => w * (N ^ a)⁻¹) t fun N => |c * N ^ a| :=
    fun a s _ _ N => by
    refine ⟨le_rfl, ?_⟩
    rcases lr_wd c w a N with h | h <;> rw [h] <;> constructor <;> linarith [hcw.1, hcw.2]
  have st : ∀ {m' nn : ℝ → ℕ} (sd : ℝ → ℝ) (Z : ∀ N, Fin (m' N) → Fin (nn N) → Om H N → ℝ) (a : ℝ)
      (gg : ∀ N, Om H N → ℕ → ℕ → ℕ → ℝ),
      AWLay (lay H b1 b2 ε t c w sd Z a gg) b1 b2 t fun N => |c * N ^ a| :=
    fun sd Z a gg => ⟨fun _ N => c * N ^ a, fun _ N => w * (N ^ a)⁻¹, fun _ => ε, sched a, fun _ => hε,
      fun N ω i j => gg N ω i.1 j.1, fun N ω i j => ⟨rfl, rfl⟩⟩
  have gv : ∀ {m' : ℝ → ℕ} (gg : ∀ N, Om H N → ℕ → ℕ → ℕ → ℝ),
      AWVec (gvec H b1 b2 ε t c w (m' := m') gg) b1 b2 t fun N => |c * N ^ (0 : ℝ)| :=
    fun gg => ⟨fun _ N => c * N ^ (0 : ℝ), fun _ N => w * (N ^ (0 : ℝ))⁻¹, fun _ => ε, sched 0, fun _ => hε,
      fun N ω j => gg N ω j.1 0, fun N ω j => ⟨rfl, rfl⟩⟩
  exact
    { attn :=
        { pos := hnpos, hn := hn, blk := fun l => ⟨⟨rfl, rfl⟩, ⟨rfl, rfl⟩, ⟨rfl, rfl⟩, ⟨rfl, rfl⟩⟩
          kq := upper_const_sq 1, kk := upper_const_sq 1, kv := upper_const_sq 1, ko := upper_const_sq 1
          sq := hsd, sk := hsd, sv := hsd, so := hsd
          hκ := hκ
          hqk := hqk
          adam := ⟨b1, b2, t, fun N => |c * N ^ (-1 : ℝ)|, fun N => |c * N ^ (0 : ℝ)|, hb1, hb1', hb2', hb2, ht,
            fun l => ⟨st _ _ _ _, st _ _ _ _, st _ _ _ _, st _ _ _ _⟩, fun l => ⟨gv _, gv _, gv _⟩, hW, hG⟩ }
      mlp :=
        { pos := fun N => ⟨by simp [d0], hnpos N, hnpos N⟩, hd0 := theta_d0, hn := hn, hm := hn
          blk := fun l => ⟨⟨rfl, rfl⟩, ⟨rfl, rfl⟩⟩
          kE := upper_const_sq 1, ku := upper_const_sq 1, kd := upper_const_sq 1
          sE := upper_const_sq 1, su := hsd, sd := hsd
          adam := ⟨b1, b2, t, fun N => |c * N ^ (0 : ℝ)|, fun N => |c * N ^ (-1 : ℝ)|, fun N => |c * N ^ (0 : ℝ)|,
            hb1, hb1', hb2', hb2, ht, st _ _ _ _, fun l => ⟨st _ _ _ _, st _ _ _ _⟩, fun l => gv _, hE, hW, hG⟩ }
      pos := fun N => Nat.succ_pos _
      hL := theta_L
      kres := upper_kres_one
      heps := one_pos
      act := ⟨Lφ, hφ⟩ }

/-- Without decay, on the frozen gradient 1, a layer's step is Adam's: −c N^a adamDir_t. -/
theorem step_frozen (ht : 1 ≤ t) (a N x0 : ℝ) :
    hist b1 b2 ε c 0 a N (fun _ => 1) x0 t - hist b1 b2 ε c 0 a N (fun _ => 1) x0 (t - 1)
      = Witness.gstep b1 b2 ε t c a N := by
  obtain ⟨t', rfl⟩ : ∃ t', t = t' + 1 := ⟨t - 1, by omega⟩
  simp only [hist, awSeq, Nat.add_sub_cancel, zero_mul, mul_zero, sub_zero, one_mul, Witness.gstep, Witness.hd]
  ring

/-- **The hypotheses of `tf_trained_one_natural` are satisfiable for EVERY gradient family and decay 0 ≤ c w ≤ 2**,
    for every fixed head count H ≥ 1, plain or QK-norm attention and any activation of `ActOK` (relu, gelu). Without
    decay on the frozen gradient 1, each entry of Wq and the QK gain has a nonzero step (the gain is unused by plain
    attention); positive stream displacement is not established. -/
theorem tf_hypotheses_satisfiable (hH : 0 < H) (hb1 : 0 ≤ b1) (hb : b1 ^ 2 < b2) (hb2 : b2 < 1) (hε : 0 < ε) (ht : 1 ≤ t)
    {qk : Option ℝ} (hqk : ∀ e, qk = some e → 0 < e) {φ : ℝ → ℝ} {Lφ : ℝ} (hφ : ActOK φ Lφ) (Cx : ℝ) :
    (c ≠ 0 → ∀ N : ℝ, 0 < N → ∀ (ω : Om H N) (i j : Fin (nW H N)) (o : Fin (Dh N)),
      ((net H b1 b2 ε t c 0 qk φ (frozen H)).Wq 0).ΔW N ω i j ≠ 0 ∧
      ((net H b1 b2 ε t c 0 qk φ (frozen H)).gq 0).Δ N ω o ≠ 0) ∧
    ∀ g : Grad H, 0 ≤ c * w → c * w ≤ 2 →
    (∃ S Xs : ℝ, ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ PTEvent Lb (zs H) N, ∀ (T : ℕ) (X : Fin T → Fin (d0 N) → ℝ),
      (∀ i, ms (d0 N) (X i) ≤ Cx) → ∀ j ≤ 2 * Lb N,
        mxs T (nW H N) (fun i a => (net H b1 b2 ε t c w qk φ g).fwd true N ω X j i a
          - (net H b1 b2 ε t c w qk φ g).fwd false N ω X j i a) ≤ S ∧
        mxs T (nW H N) ((net H b1 b2 ε t c w qk φ g).fwd false N ω X j) ≤ Xs) ∧
    ∀ N : ℝ, volume (PTEvent Lb (zs H) N)ᶜ ≤ gtail (d0 N) (nW H N)
      + (Lb N : ENNReal) * (4 * gtail (nW H N) (nW H N) + 2 * gtail (nW H N) (nW H N)) :=
  ⟨fun hc _ hN _ _ _ _ => ⟨by
      show hist b1 b2 ε c 0 (-1) _ (fun _ => 1) _ t - hist b1 b2 ε c 0 (-1) _ (fun _ => 1) _ (t - 1) ≠ 0
      rw [step_frozen c ht]; exact (gain_nonzero hb1 hb hb2 hε.le ht hc (-1) hN).1, by
      show hist b1 b2 ε c 0 0 _ (fun _ => 1) 1 t - hist b1 b2 ε c 0 0 _ (fun _ => 1) 1 (t - 1) ≠ 0
      rw [step_frozen c ht]; exact (gain_nonzero hb1 hb hb2 hε.le ht hc 0 hN).1⟩,
    fun g h0 h2 => tf_trained_one_natural r_nonneg (net_adam H c w hH hb1 hb hb2 hε ht ⟨h0, h2⟩ hqk hφ g)
      (net_gauss H b1 b2 ε t c w qk φ g) (zs_law H) Cx⟩

end TensorEngine.Rules.TrainedDeep.TfWitness
