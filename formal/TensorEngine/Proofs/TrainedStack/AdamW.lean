/- Adam with decoupled weight decay (AdamW), as `torch_optim.EngineOptimizer` executes it: every entry decays, then
   steps, x_s = (1 − η_s λ_s) x_(s−1) − η_s adamDir_s(g) (`awSeq`; λ = 0 is Adam). Unrolled, x_s = P_s x_0 + E_s with the
   decay product P_s and the history E_s from 0 (`awSeq_decomp`); for 0 ≤ η λ ≤ 2 and |η| ≤ m, |P_s| ≤ 1 and
   |E_s| ≤ s m adamCSMax (`aw_bounds`). A layer's grown part and step are then a scalar times its init matrix plus a
   matrix of bounded entries, whose gains are the init matrix's operator-norm gain and the entries' gain (`lay_gains_aw`).
   Adam's ε may depend on the width (the engine's ε scales with width and depth); only ε ≥ 0 is used. -/
import TensorEngine.Proofs.TrainedStack.Gain
import TensorEngine.Proofs.TrainedDeep.GainsRay

set_option linter.unusedSectionVars false

open MeasureTheory Finset

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules Exp

/-- AdamW's executed history of one entry from x_0 = w0: decay by 1 − η_s λ_s, then the step −η_s adamDir_s(g). -/
noncomputable def awSeq (b1 b2 ε : ℝ) (η wd : ℕ → ℝ) (g : ℕ → ℝ) (w0 : ℝ) : ℕ → ℝ
  | 0 => w0
  | s + 1 => (1 - η (s + 1) * wd (s + 1)) * awSeq b1 b2 ε η wd g w0 s - η (s + 1) * Actions.adamDir b1 b2 ε g (s + 1)

/-- The decay product P_s = Π_{r ≤ s} (1 − η_r λ_r). -/
noncomputable def awP (η wd : ℕ → ℝ) : ℕ → ℝ
  | 0 => 1
  | s + 1 => (1 - η (s + 1) * wd (s + 1)) * awP η wd s

theorem awSeq_decomp (b1 b2 ε : ℝ) (η wd : ℕ → ℝ) (g : ℕ → ℝ) (w0 : ℝ) (s : ℕ) :
    awSeq b1 b2 ε η wd g w0 s = awP η wd s * w0 + awSeq b1 b2 ε η wd g 0 s := by
  induction s with
  | zero => simp [awSeq, awP]
  | succ s ih => simp only [awSeq, awP, ih]; ring

/-- A learning-rate and decay schedule on the steps 1 … t: |η| ≤ m and 0 ≤ η wd ≤ 2 at every width. -/
def Sched (η wd : ℕ → ℝ → ℝ) (t : ℕ) (mm : ℝ → ℝ) : Prop :=
  ∀ s, 1 ≤ s → s ≤ t → ∀ N, |η s N| ≤ mm N ∧ 0 ≤ η s N * wd s N ∧ η s N * wd s N ≤ 2

/-- For 0 ≤ η_s λ_s ≤ 2 and |η_s| ≤ m on the steps 1 … t: |P_s| ≤ 1 and |E_s| ≤ s m adamCSMax for s ≤ t. -/
theorem aw_bounds {b1 b2 ε : ℝ} (hb1 : 0 ≤ b1) (hb1' : b1 < 1) (hb2 : 0 < b2) (hb2' : b2 < 1) (hε : 0 ≤ ε) {η wd : ℕ → ℝ}
    (g : ℕ → ℝ) {t : ℕ} {m : ℝ} (hη : ∀ s, 1 ≤ s → s ≤ t → |η s| ≤ m ∧ 0 ≤ η s * wd s ∧ η s * wd s ≤ 2) :
    ∀ s ≤ t, |awP η wd s| ≤ 1 ∧ |awSeq b1 b2 ε η wd g 0 s| ≤ s * m * Actions.adamCSMax b1 b2 t := by
  have hB : 0 ≤ Actions.adamCSMax b1 b2 t :=
    (Real.sqrt_nonneg _).trans (Actions.adamCS_le_adamCSMax le_rfl)
  intro s
  induction s with
  | zero => intro _; simp [awP, awSeq]
  | succ s ih =>
    intro hs
    obtain ⟨h1, h2⟩ := ih (by omega)
    obtain ⟨hm, hl0, hl2⟩ := hη (s + 1) (by omega) hs
    have hd : |1 - η (s + 1) * wd (s + 1)| ≤ 1 := abs_le.2 ⟨by linarith, by linarith⟩
    have ha := (Actions.abs_adamDir_le_cs hb1 hb1' hb2 hb2' hε g (by omega)).trans
      (Actions.adamCS_le_adamCSMax hs)
    refine ⟨?_, ?_⟩
    · simp only [awP, abs_mul]
      nlinarith [abs_nonneg (awP η wd s), abs_nonneg (1 - η (s + 1) * wd (s + 1))]
    · simp only [awSeq]
      have e1 : |(1 - η (s + 1) * wd (s + 1)) * awSeq b1 b2 ε η wd g 0 s| ≤ s * m * Actions.adamCSMax b1 b2 t := by
        rw [abs_mul]
        nlinarith [abs_nonneg (awSeq b1 b2 ε η wd g 0 s), abs_nonneg (1 - η (s + 1) * wd (s + 1))]
      have e2 : |η (s + 1) * Actions.adamDir b1 b2 ε g (s + 1)| ≤ m * Actions.adamCSMax b1 b2 t := by
        rw [abs_mul]; exact mul_le_mul hm ha (abs_nonneg _) ((abs_nonneg _).trans hm)
      calc _ ≤ _ := abs_sub _ _
        _ ≤ s * m * Actions.adamCSMax b1 b2 t + m * Actions.adamCSMax b1 b2 t := add_le_add e1 e2
        _ = _ := by push_cast; ring

variable {Ω : ℝ → Type}

/-- A layer's step at count t ≥ 1 and grown part from AdamW's executed history of some gradient sequence of each entry
    (ANY sequences): the grown part is x_(t−1) − x_0, the step x_t − x_(t−1). -/
def AdamWStep {m nn : ℝ → ℕ} (L : LinLayer Ω m nn) (b1 b2 : ℝ) (ε : ℝ → ℝ) (t : ℕ) (η wd : ℕ → ℝ → ℝ) : Prop :=
  ∃ g : ∀ N, Ω N → Fin (m N) → Fin (nn N) → ℕ → ℝ, ∀ N ω i j,
    L.G N ω i j = awSeq b1 b2 (ε N) (η · N) (wd · N) (g N ω i j) (L.W0' N ω i j) (t - 1) - L.W0' N ω i j ∧
    L.ΔW N ω i j = awSeq b1 b2 (ε N) (η · N) (wd · N) (g N ω i j) (L.W0' N ω i j) t
      - awSeq b1 b2 (ε N) (η · N) (wd · N) (g N ω i j) (L.W0' N ω i j) (t - 1)

/-- A gain vector (1 at init) after t AdamW steps of some gradient sequence of each entry. -/
def AdamWVec {nn : ℝ → ℕ} (g : GainVec Ω nn) (b1 b2 : ℝ) (ε : ℝ → ℝ) (t : ℕ) (η wd : ℕ → ℝ → ℝ) : Prop :=
  ∃ gr : ∀ N, Ω N → Fin (nn N) → ℕ → ℝ, ∀ N ω j,
    g.G N ω j = awSeq b1 b2 (ε N) (η · N) (wd · N) (gr N ω j) 1 (t - 1) - 1 ∧
    g.Δ N ω j = awSeq b1 b2 (ε N) (η · N) (wd · N) (gr N ω j) 1 t - awSeq b1 b2 (ε N) (η · N) (wd · N) (gr N ω j) 1 (t - 1)

/-- A matrix c W0 + E with |c| ≤ 2 and entries of E at most B acts with squared gain 8 g + 2 k² B² n². -/
theorem ms_lin_aw {m nn : ℕ} (hm : 0 < m) {k : ℝ} {W0 X E : Fin m → Fin nn → ℝ} {c g B : ℝ}
    (h0 : ∀ v, ms m (Ops.linear k W0 v) ≤ g * ms nn v) (hX : ∀ i j, X i j = c * W0 i j + E i j)
    (hc : |c| ≤ 2) (hE : ∀ i j, |E i j| ≤ B) (v : Fin nn → ℝ) :
    ms m (Ops.linear k X v) ≤ (8 * g + 2 * (k ^ 2 * B ^ 2 * (nn : ℝ) ^ 2)) * ms nn v := by
  have e : Ops.linear k X v = fun i => c * Ops.linear k W0 v i + Ops.linear k E v i := by
    funext i
    simp only [Ops.linear_apply, hX, add_mul, Finset.sum_add_distrib]
    rw [show ∑ x, c * W0 i x * v x = c * ∑ x, W0 i x * v x by
      rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun _ _ => by ring]
    ring
  rw [e]
  have a := ms_add2 m (fun i => c * Ops.linear k W0 v i) (Ops.linear k E v)
  rw [ms_smul] at a
  have b := h0 v
  have d := ms_linear_le_of_entries hm k B E hE v
  have hc2 : c ^ 2 ≤ 4 := by nlinarith [abs_nonneg c, sq_abs c]
  have hv := ms_nonneg nn v
  have := ms_nonneg m (Ops.linear k W0 v)
  nlinarith [mul_le_mul_of_nonneg_right hc2 this]

variable [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

/-- **One layer trained by AdamW**, at a draw where its init matrix has its operator-norm bound: the gains gOp (init),
    8 gOp + 2 gEnt of the step's history bound 2 t m adamCSMax, and 8 gOp + 2 gEnt of the grown part's t m adamCSMax. -/
theorem lay_gains_aw {m' nn : ℝ → ℕ} {L : LinLayer Ω m' nn} {b1 b2 : ℝ} {ε : ℝ → ℝ} {t : ℕ} {η wd : ℕ → ℝ → ℝ}
    (ha : AdamWStep L b1 b2 ε t η wd) (hb1 : 0 ≤ b1) (hb1' : b1 < 1) (hb2 : 0 < b2) (hb2' : b2 < 1) (hε : ∀ N, 0 ≤ ε N)
    (ht : 1 ≤ t) (mm : ℝ → ℝ) (hη : Sched η wd t mm) {N : ℝ}
    (ω : Ω N) (hm : 0 < m' N) (hn : 0 < nn N) (hop : Trained.OpBound (m' N) (nn N) (64 * L.sd N ^ 2) (L.W0' N ω)) :
    Gains (L.kf N) (L.W0' N ω) (L.G N ω) (L.ΔW N ω) (gOp L N)
      (8 * gOp L N + 2 * gEnt L (fun N => 2 * t * mm N * Actions.adamCSMax b1 b2 t) N)
      (8 * gOp L N + 2 * gEnt L (fun N => t * mm N * Actions.adamCSMax b1 b2 t) N) := by
  obtain ⟨g, hg⟩ := ha
  have h0 : ∀ v, ms (m' N) (Ops.linear (L.kf N) (L.W0' N ω) v) ≤ gOp L N * ms (nn N) v :=
    fun v => Trained.ms_linear_le_of_opBound hm hn _ _ _ hop v
  have hB : 0 ≤ Actions.adamCSMax b1 b2 t :=
    (Real.sqrt_nonneg _).trans (Actions.adamCS_le_adamCSMax le_rfl)
  have bd := fun i j => aw_bounds hb1 hb1' hb2 hb2' (hε N) (g N ω i j) (t := t) (m := mm N) fun s h1 h2 => hη s h1 h2 N
  have bP := aw_bounds hb1 hb1' hb2 hb2' (hε N) (fun _ => 0) (t := t) (m := mm N) fun s h1 h2 => hη s h1 h2 N
  have hmm : 0 ≤ mm N := (abs_nonneg _).trans (hη t ht le_rfl N).1
  have hT : ((t - 1 : ℕ) : ℝ) ≤ t := by exact_mod_cast Nat.sub_le t 1
  set P := fun s => awP (η · N) (wd · N) s
  set E := fun i j s => awSeq b1 b2 (ε N) (η · N) (wd · N) (g N ω i j) 0 s
  have dec := fun i j s => awSeq_decomp b1 b2 (ε N) (η · N) (wd · N) (g N ω i j) (L.W0' N ω i j) s
  have pg := gOp_nonneg L N
  refine ⟨h0, fun v => ?_, fun v => ?_, pg, by unfold gEnt; positivity, by unfold gEnt; positivity⟩
  · refine ms_lin_aw hm h0 (c := P t - P (t - 1)) (E := fun i j => E i j t - E i j (t - 1)) (fun i j => ?_) ?_
      (fun i j => ?_) v
    · rw [(hg N ω i j).2, dec, dec]; ring
    · have a := (bP t le_rfl).1
      have b := (bP (t - 1) (Nat.sub_le t 1)).1
      exact (abs_sub _ _).trans (by linarith)
    · have a := (bd i j t le_rfl).2
      have b := (bd i j (t - 1) (Nat.sub_le t 1)).2
      have := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hT hmm) hB
      refine (abs_sub _ _).trans ?_
      show _ ≤ 2 * t * mm N * Actions.adamCSMax b1 b2 t
      nlinarith
  · refine ms_lin_aw hm h0 (c := P (t - 1) - 1) (E := fun i j => E i j (t - 1)) (fun i j => ?_) ?_
      (fun i j => ?_) v
    · rw [(hg N ω i j).1, dec]; ring
    · have b := (bP (t - 1) (Nat.sub_le t 1)).1
      exact (abs_sub _ _).trans (by rw [abs_one]; linarith)
    · have b := (bd i j (t - 1) (Nat.sub_le t 1)).2
      have := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hT hmm) hB
      show _ ≤ t * mm N * Actions.adamCSMax b1 b2 t
      linarith

/-- A gain vector trained by AdamW: its grown part and step have entries |G| + |Δ| ≤ 4 + 3 t m adamCSMax. -/
theorem awVec_entries {nn : ℝ → ℕ} {g : GainVec Ω nn} {b1 b2 : ℝ} {ε : ℝ → ℝ} {t : ℕ} {η wd : ℕ → ℝ → ℝ}
    (ha : AdamWVec g b1 b2 ε t η wd) (hb1 : 0 ≤ b1) (hb1' : b1 < 1) (hb2 : 0 < b2) (hb2' : b2 < 1) (hε : ∀ N, 0 ≤ ε N)
    (ht : 1 ≤ t) (mm : ℝ → ℝ) (hη : Sched η wd t mm) (N : ℝ)
    (ω : Ω N) (j : Fin (nn N)) : |g.G N ω j| + |g.Δ N ω j| ≤ 4 + 3 * t * mm N * Actions.adamCSMax b1 b2 t := by
  obtain ⟨gr, hg⟩ := ha
  have hB : 0 ≤ Actions.adamCSMax b1 b2 t :=
    (Real.sqrt_nonneg _).trans (Actions.adamCS_le_adamCSMax le_rfl)
  have hmm : 0 ≤ mm N := (abs_nonneg _).trans (hη t ht le_rfl N).1
  have hT : ((t - 1 : ℕ) : ℝ) ≤ t := by exact_mod_cast Nat.sub_le t 1
  have bd := aw_bounds hb1 hb1' hb2 hb2' (hε N) (gr N ω j) (t := t) (m := mm N) fun s h1 h2 => hη s h1 h2 N
  have dec := awSeq_decomp b1 b2 (ε N) (η · N) (wd · N) (gr N ω j) 1
  obtain ⟨p1, e1⟩ := bd t le_rfl
  obtain ⟨p0, e0⟩ := bd (t - 1) (Nat.sub_le t 1)
  have := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hT hmm) hB
  rw [(hg N ω j).1, (hg N ω j).2, dec, dec, mul_one, mul_one]
  have a1 := abs_add_le (awP (η · N) (wd · N) (t - 1) - 1) (awSeq b1 b2 (ε N) (η · N) (wd · N) (gr N ω j) 0 (t - 1))
  have a2 := abs_add_le (awP (η · N) (wd · N) t - awP (η · N) (wd · N) (t - 1))
    (awSeq b1 b2 (ε N) (η · N) (wd · N) (gr N ω j) 0 t - awSeq b1 b2 (ε N) (η · N) (wd · N) (gr N ω j) 0 (t - 1))
  have a3 := abs_sub (awP (η · N) (wd · N) (t - 1)) 1
  have a4 := abs_sub (awP (η · N) (wd · N) t) (awP (η · N) (wd · N) (t - 1))
  have a5 := abs_sub (awSeq b1 b2 (ε N) (η · N) (wd · N) (gr N ω j) 0 t) (awSeq b1 b2 (ε N) (η · N) (wd · N) (gr N ω j) 0 (t - 1))
  have e3 : awP (η · N) (wd · N) (t - 1) + awSeq b1 b2 (ε N) (η · N) (wd · N) (gr N ω j) 0 (t - 1) - 1
      = (awP (η · N) (wd · N) (t - 1) - 1) + awSeq b1 b2 (ε N) (η · N) (wd · N) (gr N ω j) 0 (t - 1) := by ring
  have e4 : awP (η · N) (wd · N) t + awSeq b1 b2 (ε N) (η · N) (wd · N) (gr N ω j) 0 t
      - (awP (η · N) (wd · N) (t - 1) + awSeq b1 b2 (ε N) (η · N) (wd · N) (gr N ω j) 0 (t - 1))
      = (awP (η · N) (wd · N) t - awP (η · N) (wd · N) (t - 1))
        + (awSeq b1 b2 (ε N) (η · N) (wd · N) (gr N ω j) 0 t - awSeq b1 b2 (ε N) (η · N) (wd · N) (gr N ω j) 0 (t - 1)) := by ring
  rw [e3, e4]
  rw [abs_one] at a3
  linarith

/-! ### layers trained by AdamW along the ray -/

/-- A layer trained by AdamW (betas, t steps) with learning rates |η| ≤ m and decays 0 ≤ η wd ≤ 2 (any schedules, any
    ε(N) > 0, any gradient sequences). Positivity matches the floating-point optimizer when a second moment is zero. -/
def AWLay {m' nn : ℝ → ℕ} (L : LinLayer Ω m' nn) (b1 b2 : ℝ) (t : ℕ) (mm : ℝ → ℝ) : Prop :=
  ∃ (η wd : ℕ → ℝ → ℝ) (ε : ℝ → ℝ), Sched η wd t mm ∧ (∀ N, 0 < ε N) ∧ AdamWStep L b1 b2 ε t η wd

/-- A gain vector trained by AdamW with learning rates |η| ≤ m and decays 0 ≤ η wd ≤ 2. -/
def AWVec {nn : ℝ → ℕ} (g : GainVec Ω nn) (b1 b2 : ℝ) (t : ℕ) (mm : ℝ → ℝ) : Prop :=
  ∃ (η wd : ℕ → ℝ → ℝ) (ε : ℝ → ℝ), Sched η wd t mm ∧ (∀ N, 0 < ε N) ∧ AdamWVec g b1 b2 ε t η wd

/-- The AdamW gains of a layer's step and grown part as functions of the width. -/
noncomputable def awS {m' nn : ℝ → ℕ} (L : LinLayer Ω m' nn) (β : ℝ) (t : ℕ) (mm : ℝ → ℝ) (N : ℝ) : ℝ :=
  8 * gOp L N + 2 * gEnt L (fun N => 2 * t * mm N * β) N
noncomputable def awT {m' nn : ℝ → ℕ} (L : LinLayer Ω m' nn) (β : ℝ) (t : ℕ) (mm : ℝ → ℝ) (N : ℝ) : ℝ :=
  8 * gOp L N + 2 * gEnt L (fun N => t * mm N * β) N

theorem awS_nonneg {m' nn : ℝ → ℕ} (L : LinLayer Ω m' nn) (β : ℝ) (t : ℕ) (mm : ℝ → ℝ) (N : ℝ) : 0 ≤ awS L β t mm N := by
  have := gOp_nonneg L N; have := gEnt_nonneg L (fun N => 2 * t * mm N * β) N; unfold awS; positivity
theorem awT_nonneg {m' nn : ℝ → ℕ} (L : LinLayer Ω m' nn) (β : ℝ) (t : ℕ) (mm : ℝ → ℝ) (N : ℝ) : 0 ≤ awT L β t mm N := by
  have := gOp_nonneg L N; have := gEnt_nonneg L (fun N => t * mm N * β) N; unfold awT; positivity

/-- **Block l's layer trained by AdamW**, its multiplier and init scale those of block 0: at a draw where its init
    matrix has its operator-norm bound, its gains are block 0's gOp, awS and awT. -/
theorem awLay_gains {m' nn : ℝ → ℕ} {Wx : ℕ → LinLayer Ω m' nn} {b1 b2 : ℝ} {t : ℕ} {mm : ℝ → ℝ} {l : ℕ}
    (ha : AWLay (Wx l) b1 b2 t mm) (hb1 : 0 ≤ b1) (hb1' : b1 < 1) (hb2 : 0 < b2) (hb2' : b2 < 1) (ht : 1 ≤ t)
    (hblk : (Wx l).kf = (Wx 0).kf ∧ (Wx l).sd = (Wx 0).sd) {N : ℝ} (ω : Ω N) (hm : 0 < m' N) (hn : 0 < nn N)
    (hop : Trained.OpBound (m' N) (nn N) (64 * (Wx l).sd N ^ 2) ((Wx l).W0' N ω)) :
    Gains ((Wx l).kf N) ((Wx l).W0' N ω) ((Wx l).G N ω) ((Wx l).ΔW N ω) (gOp (Wx 0) N)
      (awS (Wx 0) (Actions.adamCSMax b1 b2 t) t mm N) (awT (Wx 0) (Actions.adamCSMax b1 b2 t) t mm N) := by
  obtain ⟨η, wd, ε, hη, hε, hs⟩ := ha
  have h := lay_gains_aw hs hb1 hb1' hb2 hb2' (fun N => (hε N).le) ht mm hη ω hm hn hop
  unfold awS awT
  rwa [gOp_congr (Wx l) (Wx 0) hblk.1 hblk.2, gEnt_congr (Wx l) (Wx 0) _ hblk.1, gEnt_congr (Wx l) (Wx 0) _ hblk.1] at h

variable {A : Finset String} {r : String → ℝ}

/-- A gain vector trained by AdamW: its changes' entries |G| + |Δ| ≤ 4 + 3 t m adamCSMax, and m ≥ 0. -/
theorem awVec_bound {nn : ℝ → ℕ} {g : GainVec Ω nn} {b1 b2 : ℝ} {t : ℕ} {mm : ℝ → ℝ} (ha : AWVec g b1 b2 t mm)
    (hb1 : 0 ≤ b1) (hb1' : b1 < 1) (hb2 : 0 < b2) (hb2' : b2 < 1) (ht : 1 ≤ t) (N : ℝ) :
    (∀ ω j, |g.G N ω j| + |g.Δ N ω j| ≤ 4 + 3 * t * mm N * Actions.adamCSMax b1 b2 t) ∧ 0 ≤ mm N := by
  obtain ⟨η, wd, ε, hη, hε, hs⟩ := ha
  exact ⟨fun ω j => awVec_entries hs hb1 hb1' hb2 hb2' (fun N => (hε N).le) ht mm hη N ω j,
    (abs_nonneg _).trans (hη t ht le_rfl N).1⟩

/-- The AdamW gains' exponents: with gOp O(1) and the entries' gains O(N^u), awS and awT are O(N^max(0, u)). -/
theorem ub_aw {m' nn : ℝ → ℕ} {L : LinLayer Ω m' nn} {β : ℝ} {t : ℕ} {mm : ℝ → ℝ} {u : ℝ} (hg : UB (gOp L) 0)
    (he : ∀ c : ℝ, UB (gEnt L fun N => c * mm N * β) u) : UB (awS L β t mm) (max 0 u) ∧ UB (awT L β t mm) (max 0 u) :=
  ⟨((hg.const_mul 8 (by norm_num)).mono (le_max_left _ _)).add ((he (2 * t)).const_mul 2 (by norm_num) |>.mono
      (le_max_right _ _)),
    ((hg.const_mul 8 (by norm_num)).mono (le_max_left _ _)).add ((he t).const_mul 2 (by norm_num) |>.mono
      (le_max_right _ _))⟩

/-- A hidden layer (`ub_hidden`) trained by AdamW: gOp O(1), awS and awT O(N^max(0, 2 val mu + 2 val width)). -/
theorem ub_hidden_aw {m' nn : ℝ → ℕ} {L : LinLayer Ω m' nn} (hm : SizeTheta A r m' (PreNorm.width 1))
    (hn : SizeTheta A r nn (PreNorm.width 1)) (hk : Upper A r (fun N => L.kf N ^ 2) one)
    (hs : Upper A r (fun N => L.sd N ^ 2) (PreNorm.width (-1/2))) {mu : Exp} {mm : ℝ → ℝ}
    (hmm : Upper A r (fun N => mm N ^ 2) mu) (t : ℕ) (β : ℝ) :
    UB (gOp L) 0 ∧ UB (awS L β t mm) (max 0 (2 * val A r mu + 2 * val A r (PreNorm.width 1))) ∧
      UB (awT L β t mm) (max 0 (2 * val A r mu + 2 * val A r (PreNorm.width 1))) :=
  have h := ub_hidden hm hn hk hs hmm
  have u := ub_aw (t := t) (h 1 β).1 fun c => (h c β).2.2
  ⟨(h 1 β).1, u.1, u.2⟩

/-- A gain vector's change bound 4 + 3 t m adamCSMax squared: O(N^max(0, uG)) when m² is O(N^uG). -/
theorem ub_awVec {mm : ℝ → ℝ} {uG : ℝ} (h : UB (fun N => mm N ^ 2) uG) (t : ℕ) (β : ℝ) :
    UB (fun N => (4 + 3 * t * mm N * β) ^ 2) (max 0 uG) := by
  refine ((UB.const 32 (le_max_left 0 uG)).add (((h.const_mul (2 * (3 * t * β) ^ 2) (by positivity)).mono
    (le_max_right _ _)))).of_le fun N _ => ?_
  nlinarith [sq_nonneg (4 - 3 * t * mm N * β)]

end TensorEngine.Rules.TrainedDeep
