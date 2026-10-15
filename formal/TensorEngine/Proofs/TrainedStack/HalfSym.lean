/- The prefix bound of `HalfStack.lean` for SIGN-SYMMETRIC histories, in expectation: if a measure-preserving map τ_l
   negates sublayer l's last init matrix (W_o for attention, W_down for the MLP) and fixes the embedding and every
   earlier sublayer's init and trained parameters, the init map on the moved input Q_l is odd under τ_l and every earlier
   Q is even, so the depth sum's cross terms vanish (`orth_prefix`, `PNTf.sym_prefix`). Gradient histories depend on
   the init matrices through the backward pass and are not covered. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import TensorEngine.Proofs.TrainedStack.HalfStack
import TensorEngine.Proofs.TrainedDeep.Sym

open MeasureTheory Finset

namespace TensorEngine.Rules.TrainedDeep

open Ops

theorem measurable_ms {α : Type*} [MeasurableSpace α] {m : ℕ} {f : α → Fin m → ℝ} (hf : Measurable f) :
    Measurable fun ω => ms m (f ω) := by
  simp only [ms, Ops.meanSquare_eq]
  exact (Finset.measurable_sum _ fun c _ => ((measurable_pi_apply c).comp hf).pow_const 2).div_const _

theorem measurable_crossN {α : Type*} [MeasurableSpace α] {m : ℕ} {f g : α → Fin m → ℝ} (hf : Measurable f)
    (hg : Measurable g) : Measurable fun ω => crossN (f ω) (g ω) := by
  simp only [crossN]
  exact (Finset.measurable_sum _ fun c _ =>
    ((measurable_pi_apply c).comp hf).mul ((measurable_pi_apply c).comp hg)).div_const _

/-- **Orthogonal depth sums**: if each q_l is negated by a measure-preserving τ_l that fixes the event E and every
    earlier q, then E[1_E ms(Σ_{l<J} q_l)] = Σ_{l<J} E[1_E ms(q_l)]. -/
theorem orth_prefix {α : Type*} [MeasureSpace α] {m : ℕ} (E : Set α) (hE : MeasurableSet E) (q : ℕ → α → Fin m → ℝ)
    (τ : ℕ → α ≃ᵐ α) (J : ℕ) (hτ : ∀ l < J, MeasurePreserving (τ l) volume volume)
    (hτE : ∀ l < J, ∀ ω, τ l ω ∈ E ↔ ω ∈ E) (hodd : ∀ l < J, ∀ ω, q l (τ l ω) = fun c => -q l ω c)
    (heven : ∀ l < J, ∀ l' < l, ∀ ω, q l' (τ l ω) = q l' ω) (hm : ∀ l < J, Measurable (q l))
    (hi : ∀ l < J, Integrable (E.indicator fun ω => ms m (q l ω))) :
    ∫ ω, E.indicator (fun ω => ms m (fun c => ∑ l ∈ range J, q l ω c)) ω
      = ∑ l ∈ range J, ∫ ω, E.indicator (fun ω => ms m (q l ω)) ω := by
  induction J with
  | zero => simp [ms_zero']
  | succ J ih =>
    have hS : Measurable fun ω => fun c => ∑ l ∈ range J, q l ω c :=
      measurable_pi_iff.2 fun c => Finset.measurable_sum (range J) fun l hl =>
        (measurable_pi_apply c).comp (hm l (by have := Finset.mem_range.1 hl; omega))
    have hqJ := hm J (by omega)
    -- integrability of the three parts
    have iS : Integrable (E.indicator fun ω => ms m (fun c => ∑ l ∈ range J, q l ω c)) := by
      refine Integrable.mono' ((integrable_finsetSum (range J) fun l hl =>
          hi l (by have := Finset.mem_range.1 hl; omega)).const_mul J)
        ((measurable_ms hS).indicator hE).aestronglyMeasurable (Filter.Eventually.of_forall fun ω => ?_)
      rw [Real.norm_eq_abs, abs_of_nonneg (Set.indicator_nonneg (fun ω _ => ms_nonneg _ _) ω)]
      by_cases hω : ω ∈ E
      · simp only [Set.indicator_of_mem hω]
        exact ms_sum_range_le m J (fun l => q l ω)
      · simp only [Set.indicator_of_notMem hω, Finset.sum_const_zero, mul_zero, le_refl]
    have iQ := hi J (by omega)
    have iC : Integrable (E.indicator fun ω => crossN (fun c => ∑ l ∈ range J, q l ω c) (q J ω)) := by
      refine Integrable.mono' (iS.add iQ)
        ((measurable_crossN hS hqJ).indicator hE).aestronglyMeasurable (Filter.Eventually.of_forall fun ω => ?_)
      rw [Real.norm_eq_abs, Pi.add_apply]
      by_cases hω : ω ∈ E
      · simp only [Set.indicator_of_mem hω]
        exact abs_crossN_le _ _
      · simp only [Set.indicator_of_notMem hω, abs_zero, add_zero, le_refl]
    -- the cross term vanishes
    have hcross : ∫ ω, E.indicator (fun ω => crossN (fun c => ∑ l ∈ range J, q l ω c) (q J ω)) ω = 0 := by
      refine integral_ind_odd E (τ J) (hτ J (by omega)) (hτE J (by omega)) _ fun ω _ => ?_
      have e : (fun c => ∑ l ∈ range J, q l (τ J ω) c) = fun c => ∑ l ∈ range J, q l ω c := by
        funext c
        exact Finset.sum_congr rfl fun l hl => by rw [heven J (by omega) l (Finset.mem_range.1 hl) ω]
      simp only [e, hodd J (by omega) ω]
      exact crossN_neg_gen _ _
    have hsplit : ∀ ω, E.indicator (fun ω => ms m (fun c => ∑ l ∈ range (J + 1), q l ω c)) ω
        = E.indicator (fun ω => ms m (fun c => ∑ l ∈ range J, q l ω c)) ω
          + 2 * E.indicator (fun ω => crossN (fun c => ∑ l ∈ range J, q l ω c) (q J ω)) ω
          + E.indicator (fun ω => ms m (q J ω)) ω := fun ω => by
      by_cases hω : ω ∈ E
      · simp only [Set.indicator_of_mem hω, Finset.sum_range_succ]
        exact ms_add_eq _ _
      · simp only [Set.indicator_of_notMem hω, mul_zero, add_zero]
    have e1 : ∫ ω, E.indicator (fun ω => ms m (fun c => ∑ l ∈ range J, q l ω c)) ω
          + 2 * E.indicator (fun ω => crossN (fun c => ∑ l ∈ range J, q l ω c) (q J ω)) ω
          + E.indicator (fun ω => ms m (q J ω)) ω
        = (∫ ω, E.indicator (fun ω => ms m (fun c => ∑ l ∈ range J, q l ω c)) ω
          + 2 * E.indicator (fun ω => crossN (fun c => ∑ l ∈ range J, q l ω c) (q J ω)) ω)
          + ∫ ω, E.indicator (fun ω => ms m (q J ω)) ω := integral_add (iS.add (iC.const_mul 2)) iQ
    have e2 : ∫ ω, E.indicator (fun ω => ms m (fun c => ∑ l ∈ range J, q l ω c)) ω
          + 2 * E.indicator (fun ω => crossN (fun c => ∑ l ∈ range J, q l ω c) (q J ω)) ω
        = (∫ ω, E.indicator (fun ω => ms m (fun c => ∑ l ∈ range J, q l ω c)) ω)
          + ∫ ω, 2 * E.indicator (fun ω => crossN (fun c => ∑ l ∈ range J, q l ω c) (q J ω)) ω :=
      integral_add iS (iC.const_mul 2)
    rw [integral_congr_ae (Filter.Eventually.of_forall hsplit), e1, e2, integral_const_mul, hcross,
      ih (fun l hl => hτ l (by omega)) (fun l hl => hτE l (by omega)) (fun l hl => hodd l (by omega))
        (fun l hl => heven l (by omega)) (fun l hl => hm l (by omega)) (fun l hl => hi l (by omega)),
      Finset.sum_range_succ]
    ring

/-- Attention with W_o negated, and the MLP with W_down negated. -/
def flipO {n : ℕ} (θ : AttnPar n) : AttnPar n := { θ with o := fun a b => -θ.o a b }
def flipB {n m : ℕ} (θ : MlpPar n m) : MlpPar n m := { θ with b := fun a r => -θ.b a r }

theorem linear_neg {m nn : ℕ} (k : ℝ) (W : Fin m → Fin nn → ℝ) (x : Fin nn → ℝ) :
    linear k (fun a b => -W a b) x = fun a => -linear k W x a := by
  funext a
  simp only [linear_apply, neg_mul, Finset.sum_neg_distrib]

theorem attn_flipO {T n H D : ℕ} (c : AttnCfg) (e : Fin n ≃ Fin H × Fin D) (θ : AttnPar n) (X : Fin T → Fin n → ℝ) :
    attn c e (flipO θ) X = fun i a => -attn c e θ X i a := by
  funext i
  simp only [attn, attnCore, flipO]
  exact linear_neg c.ko θ.o _

theorem mlp_flipB {n m : ℕ} (c : MlpCfg) (φ : ℝ → ℝ) (θ : MlpPar n m) (x : Fin n → ℝ) :
    mlp c φ (flipB θ) x = fun a => -mlp c φ θ x a := by
  simp only [mlp, flipB]
  exact linear_neg _ _ _

namespace PNTf

variable {Ω : ℝ → Type} {d0 n m D : ℝ → ℕ} {H : ℕ} (Mt : PNTf Ω d0 n m H D)

/-- **The sign symmetry of sublayer l** (`τ` a map of the draws at width N): the embedding and every earlier sublayer's
    init and trained parameters are fixed, and sublayer l's init point has its last matrix negated (W_o of attention
    block l/2, or W_down of MLP block l/2). Its trained point and the later sublayers are free. -/
structure TfSym (N : ℝ) (τ : Ω N → Ω N) (l : ℕ) : Prop where
  emb : ∀ ω, Mt.We.W0' N (τ ω) = Mt.We.W0' N ω ∧ Mt.We.G N (τ ω) = Mt.We.G N ω ∧ Mt.We.ΔW N (τ ω) = Mt.We.ΔW N ω
  attn : ∀ p, 2 * p < l → ∀ ω, Mt.par0 N (τ ω) p = Mt.par0 N ω p ∧ Mt.par1 N (τ ω) p = Mt.par1 N ω p
  mlp : ∀ p, 2 * p + 1 < l → ∀ ω, Mt.mpar0 N (τ ω) p = Mt.mpar0 N ω p ∧ Mt.mpar1 N (τ ω) p = Mt.mpar1 N ω p
  flipA : l % 2 = 0 → ∀ ω, Mt.par0 N (τ ω) (l / 2) = flipO (Mt.par0 N ω (l / 2))
  flipM : l % 2 = 1 → ∀ ω, Mt.mpar0 N (τ ω) (l / 2) = flipB (Mt.mpar0 N ω (l / 2))

variable {Mt} {N : ℝ} {τ : Ω N → Ω N} {l : ℕ}

theorem TfSym.out (h : Mt.TfSym N τ l) {l' : ℕ} (hl : l' < l) (tr : Bool) (T : ℕ) (ω : Ω N) :
    Mt.out tr T N (τ ω) l' = Mt.out tr T N ω l' := by
  unfold PNTf.out
  split_ifs with hp
  · obtain ⟨h0, h1⟩ := h.attn (l' / 2) (by omega) ω
    rw [h0, h1]
  · obtain ⟨h0, h1⟩ := h.mlp (l' / 2) (by omega) ω
    simp only [mpar0, mpar1] at h0 h1 ⊢
    rw [h0, h1]

theorem TfSym.emb_eq (h : Mt.TfSym N τ l) (tr : Bool) (ω : Ω N) {T : ℕ} (X : Fin T → Fin (d0 N) → ℝ) :
    Mt.emb tr N (τ ω) X = Mt.emb tr N ω X := by
  obtain ⟨h0, h1, h2⟩ := h.emb ω
  unfold PNTf.emb trained
  rw [h0, h1, h2]

theorem TfSym.fwd (h : Mt.TfSym N τ l) (tr : Bool) (ω : Ω N) {T : ℕ} (X : Fin T → Fin (d0 N) → ℝ) :
    ∀ j ≤ l, Mt.fwd tr N (τ ω) X j = Mt.fwd tr N ω X j := by
  intro j
  induction j with
  | zero => intro _; exact h.emb_eq tr ω X
  | succ j ih =>
    intro hj
    show (fun i a => stream (Mt.out tr T N (τ ω)) (Mt.kres N) (Mt.emb tr N (τ ω) X) j i a
        + Mt.kres N * Mt.out tr T N (τ ω) j (stream (Mt.out tr T N (τ ω)) (Mt.kres N) (Mt.emb tr N (τ ω) X) j) i a)
      = fun i a => stream (Mt.out tr T N ω) (Mt.kres N) (Mt.emb tr N ω X) j i a
        + Mt.kres N * Mt.out tr T N ω j (stream (Mt.out tr T N ω) (Mt.kres N) (Mt.emb tr N ω X) j) i a
    have e : stream (Mt.out tr T N (τ ω)) (Mt.kres N) (Mt.emb tr N (τ ω) X) j
        = stream (Mt.out tr T N ω) (Mt.kres N) (Mt.emb tr N ω X) j := ih (by omega)
    rw [e, h.out (by omega) tr T ω]

theorem TfSym.out_flip (h : Mt.TfSym N τ l) (T : ℕ) (ω : Ω N) (Y : Fin T → Fin (n N) → ℝ) :
    Mt.out false T N (τ ω) l Y = fun i a => -Mt.out false T N ω l Y i a := by
  unfold PNTf.out
  split_ifs with hp
  · simp only [Bool.cond_false]
    rw [h.flipA hp ω]
    exact attn_flipO _ _ _ _
  · simp only [Bool.cond_false]
    have hm := h.flipM (by omega) ω
    simp only [mpar0] at hm ⊢
    funext i
    rw [hm]
    exact mlp_flipB _ _ _ _

/-- Sublayer l's init map on the moved stream at token i, with the branch multiplier: k Q_l. -/
noncomputable def kQ (N : ℝ) (ω : Ω N) {T : ℕ} (X : Fin T → Fin (d0 N) → ℝ) (i : Fin T) (l : ℕ) : Fin (n N) → ℝ :=
  fun c => Mt.kres N * (Mt.out false T N ω l (Mt.fwd true N ω X l) i c - Mt.out false T N ω l (Mt.fwd false N ω X l) i c)

variable [∀ N, MeasureSpace (Ω N)]

/-- **Symmetric histories: prefix bound in expectation.** If every sublayer l < J has a measure-preserving sign
    symmetry `TfSym` fixing the event E, the k Q_l are measurable and E[1_E ms(k Q_l)] finite at token i, and on E every
    k Q_l at token i obeys ms ≤ (a/L) mxs s_l (the init sublayers' Lipschitz bound), then
    E[1_E ms(Σ_{l<J} k Q_l)] = Σ_{l<J} E[1_E ms(k Q_l)] ≤ (a/L) Σ_{l<J} E[1_E mxs s_l]: the prefix bound with K = a. -/
theorem sym_prefix (Mt : PNTf Ω d0 n m H D) (N : ℝ) (E : Set (Ω N)) (hE : MeasurableSet E) {T : ℕ}
    (X : Fin T → Fin (d0 N) → ℝ) (i : Fin T) (J L : ℕ) (a : ℝ) (τ : ℕ → Ω N ≃ᵐ Ω N)
    (hτ : ∀ l < J, MeasurePreserving (τ l) volume volume) (hτE : ∀ l < J, ∀ ω, τ l ω ∈ E ↔ ω ∈ E)
    (hsym : ∀ l < J, Mt.TfSym N (τ l) l) (hm : ∀ l < J, Measurable fun ω => Mt.kQ N ω X i l)
    (hi : ∀ l < J, Integrable (E.indicator fun ω => ms (n N) (Mt.kQ N ω X i l)))
    (hs : ∀ l < J, Integrable (E.indicator fun ω => mxs T (n N) (fun j c => Mt.fwd true N ω X l j c
      - Mt.fwd false N ω X l j c)))
    (hdiag : ∀ l < J, ∀ ω ∈ E, ms (n N) (Mt.kQ N ω X i l)
      ≤ a / L * mxs T (n N) (fun j c => Mt.fwd true N ω X l j c - Mt.fwd false N ω X l j c)) :
    ∫ ω, E.indicator (fun ω => ms (n N) (fun c => ∑ l ∈ range J, Mt.kQ N ω X i l c)) ω
        = ∑ l ∈ range J, ∫ ω, E.indicator (fun ω => ms (n N) (Mt.kQ N ω X i l)) ω ∧
      ∫ ω, E.indicator (fun ω => ms (n N) (fun c => ∑ l ∈ range J, Mt.kQ N ω X i l c)) ω
        ≤ a / L * ∑ l ∈ range J, ∫ ω, E.indicator (fun ω => mxs T (n N) (fun j c => Mt.fwd true N ω X l j c
          - Mt.fwd false N ω X l j c)) ω := by
  have hodd : ∀ l < J, ∀ ω, Mt.kQ N (τ l ω) X i l = fun c => -Mt.kQ N ω X i l c := fun l hl ω => by
    funext c
    simp only [kQ, (hsym l hl).fwd true ω X l le_rfl, (hsym l hl).fwd false ω X l le_rfl, (hsym l hl).out_flip]
    ring
  have heven : ∀ l < J, ∀ l' < l, ∀ ω, Mt.kQ N (τ l ω) X i l' = Mt.kQ N ω X i l' := fun l hl l' hl' ω => by
    funext c
    simp only [kQ, (hsym l hl).fwd true ω X l' hl'.le, (hsym l hl).fwd false ω X l' hl'.le,
      (hsym l hl).out hl' false]
  have horth := orth_prefix E hE (fun l ω => Mt.kQ N ω X i l) τ J hτ hτE hodd heven hm hi
  refine ⟨horth, ?_⟩
  rw [horth, Finset.mul_sum]
  refine Finset.sum_le_sum fun l hl => ?_
  have hl' := Finset.mem_range.1 hl
  rw [← integral_const_mul]
  refine integral_mono (hi l hl') ((hs l hl').const_mul _) fun ω => ?_
  by_cases hω : ω ∈ E
  · simp only [Set.indicator_of_mem hω]
    exact hdiag l hl' ω hω
  · simp only [Set.indicator_of_notMem hω, mul_zero, le_refl]

end PNTf

end TensorEngine.Rules.TrainedDeep
