import TensorEngine.Proofs.NoRank.Initial.Encoding

open MeasureTheory Filter Topology Matrix
open scoped MatrixOrder

noncomputable section

namespace TensorEngine.Programs.NoRank.Initial

variable {M d r k K : ℕ}

/-- Discard the extra external scalar while retaining the original moment indices. -/
def ignoreExtra {u : ℕ} (f : (Fin (r + k) → ℝ) → (Fin u → ℝ) → ℝ) :
    (Fin ((r + 1) + k) → ℝ) → (Fin u → ℝ) → ℝ := fun a =>
  f (Fin.append (fun i : Fin r => a (Fin.castAdd k i.castSucc))
    fun j : Fin k => a (Fin.natAdd (r + 1) j))

/-- Replace moment b by a read of a fresh external scalar. -/
def Program.freeMoment (P : Program M d r) (b : ℕ) : Program M d (r + 1) where
  mat := P.mat
  tr := P.tr
  σ := P.σ
  φ := fun j => ignoreExtra (r := r) (k := j) (P.φ j)
  ψ := fun j => if j = b then fun a _ => a (Fin.castAdd j (Fin.last r))
    else ignoreExtra (r := r) (k := j) (P.ψ j)

def Readout.ignoreExtra : Readout r d K → Readout (r + 1) d K
  | .test h => .test (Initial.ignoreExtra (r := r) (k := K + 1) h)
  | .moment i => .moment i

/-- Only moments strictly before j may use TP4 A3(1). -/
def SmoothThrough (P : Program M d r) (K j : ℕ) : Prop :=
  (∀ a < K, Joint (P.input a)) ∧
    ∀ b ≤ K, Joint (P.ψ b) ∨ (b < j ∧ ParameterOnly (P.ψ b))

variable (P : Program M d r) (μ : Fin d → ℝ) (S : Matrix (Fin d) (Fin d) ℝ)

private theorem ignoreExtra_reindex {u : ℕ} (f : (Fin (r + k) → ℝ) → (Fin u → ℝ) → ℝ) :
    ∃ e : Fin (r + k) → Fin ((r + 1) + k), ∀ a, ignoreExtra (r := r) (k := k) f a = f (a ∘ e) := by
  -- The old parameters precede the fresh scalar, and the moments follow it.
  refine ⟨Fin.append (fun i : Fin r => Fin.castAdd k i.castSucc) (Fin.natAdd (r + 1)), ?_⟩
  intro a
  unfold ignoreExtra
  apply congrArg f
  funext i
  induction i using Fin.addCases with
  | left i => simp only [Function.comp_apply, Fin.append_left]
  | right j => simp only [Function.comp_apply, Fin.append_right]

private theorem joint_ignoreExtra {u : ℕ} {f : (Fin (r + k) → ℝ) → (Fin u → ℝ) → ℝ}
    (hf : Joint f) : Joint (ignoreExtra (r := r) (k := k) f) := by
  obtain ⟨L, p, hpl⟩ := hf
  obtain ⟨e, he⟩ := ignoreExtra_reindex (r := r) (k := k) f
  -- Extend the scalar index map to the stacked argument by copying every row coordinate.
  let idx : Fin ((r + k) + u) → Fin (((r + 1) + k) + u) :=
    Fin.append (fun i => Fin.castAdd u (e i)) (Fin.natAdd ((r + 1) + k))
  have hc : GenX.Plx (fun x => stacked f (fun i => x (idx i))) :=
    LocPL.comp_pl hpl (Θ := ℝ) (θ₀ := 0) (F := fun i _ x => x (idx i)) fun i => GenX.plx_coord (idx i)
  -- Apply the enlarged kernel to both blocks so he can rewrite its scalar argument.
  change ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (fun x : Fin (((r + 1) + k) + u) → ℝ =>
    ignoreExtra (r := r) (k := k) f (fun i => x (Fin.castAdd u i))
      (fun j => x (Fin.natAdd ((r + 1) + k) j))) L p
  simpa only [stacked, he, Function.comp_def, idx, Fin.append_left, Fin.append_right] using hc.pl

/-- Passing a scalar as a new parameter preserves all joint bounds and continuous scalar-only reads. -/
theorem freeMoment_smooth {b : ℕ} (hP : SmoothThrough P K (b + 1)) :
    SmoothThrough (P.freeMoment b) K b ∧
      ∀ o : Readout r d K, o.Regular → o.ignoreExtra.Regular := by
  refine ⟨⟨?_, ?_⟩, ?_⟩
  · intro j hj
    cases hm : P.mat j with
    | none =>
      -- A matrix-free slot uses the zero kernel on the enlarged domain.
      simp only [Program.input, Program.freeMoment, hm]
      exact (GenX.plx_const (m := ((r + 1) + j) + (d + j)) 0).pl
    | some w =>
      -- The active kernel drops the new scalar and keeps every row coordinate.
      simpa only [Program.input, Program.freeMoment, hm] using
        (joint_ignoreExtra (r := r) (k := j) (hP.1 j hj))
  · intro j hj
    by_cases heq : j = b
    · subst j
      left
      -- At the freed slot the kernel reads the last external scalar of the stacked argument.
      simp only [Program.freeMoment, if_pos (rfl : b = b)]
      exact ⟨1, 0, pseudoLipschitz_coord (Fin.castAdd (d + b) (Fin.castAdd b (Fin.last r)))⟩
    · simp only [Program.freeMoment, if_neg heq]
      rcases hP.2 j hj with h | ⟨hlt, F, hF, hψ⟩
      · exact Or.inl (joint_ignoreExtra (r := r) (k := j) h)
      · obtain ⟨e, he⟩ := ignoreExtra_reindex (r := r) (k := j) (P.ψ j)
        -- A scalar-only moment factors through the continuous scalar projection.
        refine Or.inr ⟨by omega, fun a => F (a ∘ e), hF.comp (Pi.continuous_precomp e), ?_⟩
        intro a v
        rw [he a]
        exact hψ (a ∘ e) v
  · intro o ho
    cases o with
    | test f => exact joint_ignoreExtra (r := r) (k := K + 1) ho
    | moment i => exact ho

private theorem ignoreExtra_append {u : ℕ} (f : (Fin (r + k) → ℝ) → (Fin u → ℝ) → ℝ)
    (c : Fin r → ℝ) (s : ℝ) (m : Fin k → ℝ) :
    ignoreExtra (r := r) (k := k) f (Fin.append (Fin.snoc c s) m) = f (Fin.append c m) := by
  simp only [ignoreExtra, Fin.append_left, Fin.append_right, Fin.snoc_castSucc]

private theorem fixed_freeMoment_input (b : ℕ) (c : Fin r → ℝ) (s : ℝ) :
    fixed (P.freeMoment b).input (Fin.snoc c s) = fixed P.input c := by
  funext j m u
  cases hj : P.mat j <;> simp only [fixed, Program.input, Program.freeMoment, hj, ignoreExtra_append]

private theorem fixed_freeMoment_psi (b j : ℕ) (c : Fin r → ℝ) (s : ℝ)
    (m : Fin j → ℝ) (u : Fin (d + j) → ℝ) :
    fixed (P.freeMoment b).ψ (Fin.snoc c s) j m u =
      if j = b then s else fixed P.ψ c j m u := by
  by_cases hj : j = b
  · simp only [fixed, Program.freeMoment, if_pos hj, Fin.append_left, Fin.snoc_last]
  · simp only [fixed, Program.freeMoment, if_neg hj, ignoreExtra_append]

/-- At an executed slot, the empirical moment averages the kernel over the row prefix. -/
private theorem momentAt_eq_avg {n k j : ℕ} (c : Fin r → ℝ) (q : Draw M d n) (hj : j ≤ k) :
    P.momentAt k c q j =
      (∑ i, fixed P.ψ c j (fun t : Fin j => P.momentAt k c q t)
        (Fin.append (q.1 i) fun t : Fin j => P.rows k c q i (Fin.castLE hj t))) / n :=
  (IV.momV_eq (ψ := fixed P.ψ c) q.1 (P.rows k c q) j).trans (dif_pos hj)

private theorem momentAt_prefix {n a K : ℕ} (c : Fin r → ℝ) (q : Draw M d n) (ha : a ≤ K) :
    ∀ j ≤ a, P.momentAt K c q j = P.momentAt a c q j := by
  -- Each new matrix instruction appends one coordinate to the existing row.
  have rows (i : Fin n) (t : Fin a) :
      P.rows K c q i (Fin.castLE ha t) = P.rows a c q i t := by
    induction K, ha using Nat.le_induction with
    | base => rfl
    | succ k hk ih =>
      change Fin.snoc (α := fun _ => ℝ) (P.rows k c q i) _ (Fin.castSucc (Fin.castLE hk t)) = _
      rw [Fin.snoc_castSucc]
      exact ih
  -- Every summand uses only this row prefix and strictly earlier moments.
  intro j
  induction j using Nat.strong_induction_on with
  | _ j ih =>
    intro hj
    have hm : (fun t : Fin j => P.momentAt K c q t) = fun t : Fin j => P.momentAt a c q t :=
      funext fun t => ih t t.isLt (t.isLt.le.trans hj)
    have hr (i : Fin n) (t : Fin j) :
        P.rows K c q i (Fin.castLE (hj.trans ha) t) = P.rows a c q i (Fin.castLE hj t) :=
      rows i (Fin.castLE hj t)
    -- Both averages use the same width, and their kernel arguments agree row by row.
    rw [momentAt_eq_avg P c q (hj.trans ha), momentAt_eq_avg P c q hj]
    apply congrArg (fun z : ℝ => z / n)
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [hm, funext (hr i)]

/-- Earlier scalars ignore the new input, and substituting the realized scalar recovers the entire execution. -/
theorem freeMoment_eval {b : ℕ} (hb : b ≤ K) (h : ParameterOnly (P.ψ b)) {n : ℕ} (hn : 0 < n)
    (q : Draw M d n) (c : Fin r → ℝ) :
    (∀ s : ℝ, ∀ j < b, (P.freeMoment b).momentAt K (Fin.snoc c s) q j = P.momentAt K c q j) ∧
    ∀ o : Readout r d K, (P.freeMoment b).eval o.ignoreExtra (Fin.snoc c (P.momentAt K c q b)) q =
      P.eval o c q := by
  let B := P.freeMoment b
  let v := P.momentAt K c q b
  -- On equal rows, the moment recursions agree until b, and beyond b when s is the realized value.
  have moments (s : ℝ) {k : ℕ} (hk : k ≤ K) (hs : b ≤ k → s = v)
      (hr : B.rows k (Fin.snoc c s) q = P.rows k c q) :
      ∀ j ≤ k, B.momentAt k (Fin.snoc c s) q j = P.momentAt k c q j := by
    intro j
    induction j using Nat.strong_induction_on with
    | _ j ih =>
      intro hj
      by_cases hjb : j = b
      · subst j
        calc
          B.momentAt k (Fin.snoc c s) q b = (∑ _i : Fin n, s) / (n : ℝ) := by
            -- At slot b every row contributes the fresh scalar s.
            rw [momentAt_eq_avg B (Fin.snoc c s) q hj]
            apply congrArg (fun z : ℝ => z / (n : ℝ))
            refine Finset.sum_congr rfl fun _ _ => ?_
            exact (fixed_freeMoment_psi P b b c s _ _).trans (ite_eq_left (rfl : b = b))
          _ = (n : ℝ) * s / (n : ℝ) := by
            -- The constant sum has exactly n terms.
            rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
          _ = s := mul_div_cancel_left₀ s (Nat.cast_ne_zero.mpr hn.ne' : (n : ℝ) ≠ 0)
          _ = v := hs hj
          _ = P.momentAt k c q b := momentAt_prefix P c q hk b hj
      · have hm : (fun t : Fin j => B.momentAt k (Fin.snoc c s) q t) =
            fun t : Fin j => P.momentAt k c q t :=
          funext fun t => ih t t.isLt (t.isLt.le.trans hj)
        -- Outside the freed slot each summand uses the original kernel at the common prefix.
        rw [momentAt_eq_avg B (Fin.snoc c s) q hj, momentAt_eq_avg P c q hj]
        apply congrArg (fun z : ℝ => z / n)
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [hm, hr]
        exact (fixed_freeMoment_psi P b j c s _ _).trans (if_neg hjb)
  have rows (s : ℝ) : ∀ k ≤ K, (b < k → s = v) →
      B.rows k (Fin.snoc c s) q = P.rows k c q := by
    intro k
    induction k with
    | zero =>
      intro _ _
      rfl
    | succ k ih =>
      intro hk hs
      have hk' : k ≤ K := (Nat.le_succ k).trans hk
      have hr := ih hk' (fun hbk => hs (Nat.lt_succ_of_lt hbk))
      have hm := moments s hk' (fun hbk => hs (Nat.lt_succ_of_le hbk)) hr
      have hms : (fun t : Fin k => B.momentAt k (Fin.snoc c s) q t) =
          fun t : Fin k => P.momentAt k c q t := funext fun t => hm t t.isLt.le
      -- Both orientations apply the same matrix to the same input vector.
      have hx : IV.inpV B.σ (fixed B.input (Fin.snoc c s)) (fixed B.ψ (Fin.snoc c s))
          q.1 (B.rows k (Fin.snoc c s) q) =
          IV.inpV P.σ (fixed P.input c) (fixed P.ψ c) q.1 (P.rows k c q) := by
        funext i
        unfold IV.inpV
        rw [hms, hr, fixed_freeMoment_input P b c s]
        -- The replacement copies σ, and momentAt unfolds to the same IV moment.
        rfl
      funext i
      simp only [Program.rows, IV.gvarsV] at hx hr ⊢
      rw [hx, hr]
      -- The replacement also copies the orientation and the matrix used by matIndex.
      rfl
  constructor
  · intro s j hj
    have hjK := hj.le.trans hb
    have hr := rows s j hjK (fun hbj => (Nat.lt_asymm hj hbj).elim)
    have hm := moments s hjK (fun hbj => (Nat.not_le_of_lt hj hbj).elim) hr
    exact (momentAt_prefix B (Fin.snoc c s) q hjK j le_rfl).trans
      ((hm j le_rfl).trans (momentAt_prefix P c q hjK j le_rfl).symm)
  · have hr := rows v K le_rfl (fun _ => rfl)
    have hm := moments v le_rfl (fun _ => rfl) hr
    intro o
    cases o with
    | moment j => exact hm j (Nat.le_of_lt_succ j.isLt)
    | test f =>
      have hms : (fun j : Fin (K + 1) => B.momentAt K (Fin.snoc c v) q j) =
          fun j : Fin (K + 1) => P.momentAt K c q j :=
        funext fun j => hm j (Nat.le_of_lt_succ j.isLt)
      change B.eval (.test (ignoreExtra (r := r) (k := K + 1) f)) (Fin.snoc c v) q = _
      unfold Program.eval
      rw [hms, hr]
      simp only [ignoreExtra_append]

/-- Substituting the scalar computed by ZMoment preserves the population readouts. -/
theorem freeMoment_limit {b : ℕ} (hb : b ≤ K)
    {F : (Fin (r + b) → ℝ) → ℝ} (hF : ∀ a u, P.ψ b a u = F a) (c : Fin r → ℝ) :
    P.starMoment μ S K c b = F (Fin.append c fun j : Fin b => P.starMoment μ S K c j) ∧
    ∀ o : Readout r d K, (P.freeMoment b).limit μ S o.ignoreExtra
      (Fin.snoc c (P.starMoment μ S K c b)) = P.limit μ S o c := by
  let A := CFC.sqrt S
  let mat := IV.encMat P.matIndex d
  let tr := IV.encTr P.tr d
  let σ := IV.encSig P.σ d
  let φ := IV.encPhi μ A (fixed P.input c)
  let ψ := IV.encPsi μ A (fixed P.ψ c)
  let θ := GenX.thetaStarG mat tr σ φ ψ (d + K)
  let m := P.starMoment μ S K c
  -- Slot 4 at encoded index d+j stores the population moment of original instruction j.
  have coeff : (fun j : Fin b => eg (fun t : Fin (d + b) => GenX.pg (θ (d + b)) 4 t t) (d + j)) =
      fun j : Fin b => m j := by
    funext j
    have hj : d + (j : ℕ) < d + b := Nat.add_lt_add_left j.isLt d
    rw [eg, dif_pos hj]
    exact GenX.pg_star4_eq mat tr σ φ ψ hj
  have atB (u : Fin (d + b) → ℝ) :
      ψ (d + b) (fun t => GenX.pg (θ (d + b)) 4 t t) u = F (Fin.append c fun j : Fin b => m j) := by
    dsimp only [ψ]
    rw [IV.encPsi_add, fixed, hF, coeff]
  -- ZMoment integrates the same scalar on every Gaussian row, including at the terminal slot.
  have value : m b = F (Fin.append c fun j : Fin b => m j) := by
    change (∫ ξ, ψ (d + b) (fun t => GenX.pg (θ (d + b)) 4 t t)
      (GenX.zG mat tr σ φ (d + b) (θ (d + b)) ξ) ∂(stdPi (d + b))) = _
    simp only [atB, integral_const, probReal_univ, one_smul]
  refine ⟨value, ?_⟩
  let B := P.freeMoment b
  let c' := Fin.snoc (α := fun _ => ℝ) c (m b)
  let ψ' := IV.encPsi μ A (fixed B.ψ c')
  have hφ : fixed B.input c' = fixed P.input c := fixed_freeMoment_input P b c (m b)
  -- Only encoded stage d+b changes kernel, and it agrees there at the original coefficients.
  have agree (a : ℕ) (u : Fin a → ℝ) :
      ψ a (fun t => GenX.pg (θ a) 4 t t) u = ψ' a (fun t => GenX.pg (θ a) 4 t t) u := by
    by_cases ha : d ≤ a
    · obtain ⟨j, rfl⟩ := Nat.exists_eq_add_of_le ha
      have lift (v w : Fin (d + j) → ℝ) :
          ψ' (d + j) v w = if j = b then m b else ψ (d + j) v w := by
        simp only [ψ', ψ, B, c', IV.encPsi_add, fixed_freeMoment_psi]
      rw [lift]
      by_cases hj : j = b
      · subst j
        rw [if_pos rfl]
        exact (atB u).trans value.symm
      · rw [if_neg hj]
    · simp only [ψ, ψ', IV.encPsi, if_neg ha]
  have hθ (a : ℕ) : GenX.thetaStarG mat tr σ φ ψ' (d + K) a = θ a :=
    GenX.thetaStarG_congr_at mat tr σ (φ := φ) (φ' := φ) (ψ := ψ) (ψ' := ψ')
      (d + K) a fun j _ u => ⟨rfl, agree j u⟩
  -- Read each moment from the next coefficient array, so this also covers j = K.
  have hm (j : ℕ) : B.starMoment μ S K c' j = m j := by
    change GenX.momStar mat tr σ (IV.encPhi μ A (fixed B.input c')) ψ' (d + K) (d + j) =
      GenX.momStar mat tr σ φ ψ (d + K) (d + j)
    rw [hφ]
    calc
      GenX.momStar mat tr σ φ ψ' (d + K) (d + j) =
          GenX.pg (GenX.thetaStarG mat tr σ φ ψ' (d + K) (d + j + 1)) 4 (d + j) (d + j) :=
        (GenX.pg_star4_eq mat tr σ φ ψ' (Nat.lt_succ_self (d + j))).symm
      _ = GenX.pg (θ (d + j + 1)) 4 (d + j) (d + j) := by rw [hθ]
      _ = _ := GenX.pg_star4_eq mat tr σ φ ψ (Nat.lt_succ_self (d + j))
  have hr (ξ : Fin (d + K) → ℝ) : B.limitRow μ S K c' ξ = P.limitRow μ S K c ξ := by
    let φ' := IV.encPhi μ A (fixed B.input c')
    have he : φ' = φ := congrArg (IV.encPhi μ A) hφ
    change IV.encRow μ A (GenX.zG mat tr σ φ' (d + K)
      (GenX.thetaStarG mat tr σ φ' ψ' (d + K) (d + K)) ξ) K =
      IV.encRow μ A (GenX.zG mat tr σ φ (d + K) (θ (d + K)) ξ) K
    rw [he, hθ]
  intro o
  cases o with
  | moment j => exact hm j
  | test f =>
    change B.limit μ S (.test (ignoreExtra (r := r) (k := K + 1) f)) c' = _
    unfold Program.limit
    simp only [hm, hr]
    simp only [c', ignoreExtra_append, m]

variable {Ω : Type*} [MeasurableSpace Ω] (ν : Measure Ω) (Q : ∀ n, Ω → Draw M d n)

private theorem momentAt_parameterOnly {b n : ℕ} (hb : b ≤ K) (hn : 0 < n)
    {F : (Fin (r + b) → ℝ) → ℝ} (hF : ∀ a u, P.ψ b a u = F a)
    (c : Fin r → ℝ) (q : Draw M d n) :
    P.momentAt K c q b = F (Fin.append c fun j : Fin b => P.momentAt K c q j) := by
  -- Every row contributes the same scalar, so the positive width cancels.
  change IV.momV (fixed P.ψ c) q.1 (P.rows K c q) b = _
  rw [IV.momV_eq (ψ := fixed P.ψ c) q.1 (P.rows K c q) b, dif_pos hb]
  simp only [fixed, hF, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  exact mul_div_cancel_left₀ _ (Nat.cast_ne_zero.mpr hn.ne')

/-- P67 R2(a) substitutes the continuous scalar after establishing convergence of its predecessors. -/
theorem pathLimits_substitute {b : ℕ} (hb : b ≤ K) (h : ParameterOnly (P.ψ b)) (c₀ : Fin r → ℝ)
    (ho : ∀ o : Readout r d K, o.Regular → o.ignoreExtra.Regular)
    (hfree : PathLimits (P.freeMoment b) μ S ν Q K (Fin.snoc c₀ (P.starMoment μ S K c₀ b))) :
    PathLimits P μ S ν Q K c₀ := by
  intro o hreg
  obtain ⟨F, hcont, hF⟩ := h
  have hpop := freeMoment_limit P μ S hb hF c₀
  let m₀ := P.starMoment μ S K c₀
  let prior (j : Fin b) : Readout r d K := .moment ⟨j, Nat.lt_succ_of_le (j.isLt.le.trans hb)⟩
  -- Choose one event for all predecessor moments and the requested readout.
  have hprior := fun j : Fin b => hfree (prior j).ignoreExtra (ho (prior j) trivial)
  filter_upwards [ae_all_iff.2 hprior, hfree o.ignoreExtra (ho o hreg)] with ω hprev hout
  intro c hc
  let m (n : ℕ) := P.momentAt K (c n) (Q n ω)
  have heval (n : ℕ) (hn : 0 < n) := freeMoment_eval P hb ⟨F, hcont, hF⟩ hn (Q n ω) (c n)
  -- Predecessors ignore the extra parameter, so it can be fixed at its population value.
  have hm : Tendsto (fun n (j : Fin b) => m n j) atTop (𝓝 (fun j : Fin b => m₀ j)) := by
    apply tendsto_pi_nhds.2
    intro j
    have hj := hprev j (fun n => Fin.snoc (c n) (m₀ b))
      (hc.finSnoc (A := fun _ => ℝ) tendsto_const_nhds)
    rw [hpop.2 (prior j)] at hj
    apply hj.congr'
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
    exact (heval n hn).1 (m₀ b) j j.isLt
  -- Continuity of F transfers convergence of the entire scalar prefix to moment b.
  have hargs : Tendsto (fun n => Fin.append (c n) (fun j : Fin b => m n j)) atTop
      (𝓝 (Fin.append c₀ (fun j : Fin b => m₀ j))) :=
    (Fin.continuous_append r b).continuousAt.tendsto.comp (hc.prodMk_nhds hm)
  have hbLim : Tendsto (fun n => m n b) atTop (𝓝 (P.starMoment μ S K c₀ b)) := by
    rw [hpop.1]
    apply (hcont.continuousAt.tendsto.comp hargs).congr'
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
    exact (momentAt_parameterOnly P hb hn hF (c n) (Q n ω)).symm
  -- Substitute the realized scalar on the same readout event.
  have hread := hout (fun n => Fin.snoc (c n) (m n b)) (hc.finSnoc (A := fun _ => ℝ) hbLim)
  rw [hpop.2 o] at hread
  apply hread.congr'
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
  exact (heval n hn).2 o

/-- Release the continuous parameter-only moments in instruction order, retaining the same horizon. -/
theorem pathLimits_of_smoothThrough (hQ : GaussianDraws (fun _ => ν) μ S Q) (j : ℕ) :
    ∀ {s : ℕ} (A : Program M d s) (c₀ : Fin s → ℝ), SmoothThrough A K j →
      PathLimits A μ S ν Q K c₀ := by
  induction j with
  | zero =>
    intro s A c₀ hA
    apply pathLimits_joint A μ S ν Q hQ c₀ hA.1
    intro b hb
    exact (hA.2 b hb).resolve_right fun h => (Nat.not_lt_zero b) h.1
  | succ j ih =>
    intro s A c₀ hA
    by_cases he : j ≤ K ∧ ParameterOnly (A.ψ j)
    · obtain ⟨hB, ho⟩ := freeMoment_smooth A hA
      exact pathLimits_substitute A μ S ν Q he.1 he.2 c₀ ho
        (ih (A.freeMoment j) (Fin.snoc c₀ (A.starMoment μ S K c₀ j)) hB)
    · apply ih A c₀
      refine ⟨hA.1, fun b hb => ?_⟩
      rcases hA.2 b hb with h | ⟨hlt, h⟩
      · exact Or.inl h
      · have hne : b ≠ j := by
          intro e
          subst b
          exact he ⟨hb, h⟩
        exact Or.inr ⟨by omega, h⟩

end TensorEngine.Programs.NoRank.Initial
