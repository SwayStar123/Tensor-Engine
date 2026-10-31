/- NETSOR⊤+ without rank stability: factoring a moment coefficient out of one use.

   If σ_u φ_u(m; v) = c(m_(<u)) ω(m; v), the program P′ with σ′_u = 1, φ′_u = ω, whose later φ and all ψ read the
   G-var u multiplied by c(m_(<u)) (`rewritePhi`, `rewritePsi`), has the same moments and the same executed G-vars
   off column u, while column u of P is c(m_(<u)) times that of P′, at every width (`gvarsT_rewrite`). The
   nonlinearities of P′ are jointly pseudo-Lipschitz when those of P are (`jointPL_rewritePsi`,
   `jointPL_rewritePhi`), and bounded moments of P′ give those of P (`momBdd_of_rewrite`): a use whose pivot is
   zero only through the factor c can have a factored input with a positive pivot. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.OpsReal
import TensorEngine.Proofs.Programs.General.X.MlpStep
import TensorEngine.Proofs.Programs.NoRank.Defs
import TensorEngine.Proofs.Programs.NoRank.PLMoments
import TensorEngine.Proofs.Programs.Transpose.LocPL

open MeasureTheory ProbabilityTheory Filter Finset

noncomputable section

namespace TensorEngine.Programs.NoRank

open GenX (momF xM JointPL Plx plx_coord)
open Limits (PseudoLipschitz)

variable {M : ℕ} {n : ℕ} (u : ℕ) (c : (Fin u → ℝ) → ℝ)

/-- A row with coordinate u multiplied by c of the moments below u (the row unchanged below u). -/
def scaleAt {k : ℕ} (m v : Fin k → ℝ) : Fin k → ℝ := fun j =>
  if h : (j : ℕ) = u then
    c (fun b : Fin u => m ⟨b, by omega⟩) * v j
  else v j

lemma scaleAt_of_le {k : ℕ} (hk : k ≤ u) (m v : Fin k → ℝ) : scaleAt u c m v = v := by
  funext j
  have := j.isLt
  simp [scaleAt, show (j : ℕ) ≠ u by omega]

variable (ω φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- ψ with every row read through `scaleAt`. -/
def rewritePsi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun k m v => ψ k m (scaleAt u c m v)

/-- φ with the rows read through `scaleAt`, except at u where it is ω. -/
def rewritePhi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ :=
  fun k m v => if k = u then ω k m v else rewritePsi u c φ k m v

section R1

variable {ω φ ψ}

/-- Moments of P′ and P agree on arrays related by `scaleAt` (with the moments of P′). -/
lemma momF_rewrite {K : ℕ} (G G' : Fin n → Fin K → ℝ)
    (hA : ∀ i, G i = scaleAt u c (fun b : Fin K => momF (rewritePsi u c ψ) G' b) (G' i)) :
    ∀ b ≤ K, momF (rewritePsi u c ψ) G' b = momF ψ G b := by
  intro b
  induction b using Nat.strong_induction_on with
  | _ b ih =>
  intro hb
  rw [GenX.momF_eq, GenX.momF_eq]
  simp only [hb, ↓reduceDIte]
  congr 1
  refine sum_congr rfl fun i _ => ?_
  have h1 : (fun d : Fin b => momF (rewritePsi u c ψ) G' d) = fun d : Fin b => momF ψ G d :=
    funext fun d => ih d d.isLt (d.isLt.le.trans hb)
  have h2 : (fun d : Fin b => G i (Fin.castLE hb d)) = scaleAt u c (fun d : Fin b => momF ψ G d)
      (fun d => G' i (Fin.castLE hb d)) := by
    rw [← h1]
    funext d
    rw [hA i]
    rfl
  rw [h2]
  simp only [rewritePsi, h1]

/-- A use (forward or transposed) is homogeneous in its input. -/
lemma use_smul {m : ℕ} (b : Bool) (f : ℝ) (w : Fin m → Fin m → ℝ) (a : ℝ) (x : Fin m → ℝ) :
    (if b then Ops.linearT f w (fun j => a * x j) else Ops.linear f w (fun j => a * x j))
      = fun i => a * (if b then Ops.linearT f w x else Ops.linear f w x) i := by
  funext i
  cases b
  · simp only [Bool.false_eq_true, ↓reduceIte, Ops.linear_apply]
    rw [show ∑ j, w i j * (a * x j) = a * ∑ j, w i j * x j by
      rw [mul_sum]
      exact sum_congr rfl fun j _ => by ring]
    ring
  · simp only [↓reduceIte, Ops.linearT_apply]
    rw [show ∑ j, (a * x j) * w j i = a * ∑ j, x j * w j i by
      rw [mul_sum]
      exact sum_congr rfl fun j _ => by ring]
    ring

variable (mat : ℕ → Fin M) (tr : ℕ → Bool) {σ : ℕ → ℝ}

/-- The executed G-vars of P are those of P′ with column u multiplied by c of the moments below u. -/
lemma gvarsT_scaled (hu : ∀ m v, σ u * φ u m v = c m * ω u m v) (Ws : Idx M n → ℝ) (K : ℕ) (i : Fin n) :
    GenX.gvarsT mat tr (xM σ φ ψ) n K Ws i = scaleAt u c (fun b : Fin K => momF (rewritePsi u c ψ)
      (GenX.gvarsT mat tr (xM (Function.update σ u 1) (rewritePhi u c ω φ) (rewritePsi u c ψ)) n K Ws) b)
      (GenX.gvarsT mat tr (xM (Function.update σ u 1) (rewritePhi u c ω φ) (rewritePsi u c ψ)) n K Ws i) := by
  induction K generalizing i with
  | zero =>
    funext j
    exact j.elim0
  | succ K ih =>
    set X' : GenX.InMap := xM (Function.update σ u 1) (rewritePhi u c ω φ) (rewritePsi u c ψ)
    set G := GenX.gvarsT mat tr (xM σ φ ψ) n K Ws with hG
    set G' := GenX.gvarsT mat tr X' n K Ws with hG'
    have hM := momF_rewrite u c G G' ih
    set Y : (Fin n → ℝ) → Fin n → ℝ := fun x => if tr K then
      Ops.linearT (1 / Real.sqrt n) (blk Ws (mat K)) x else Ops.linear (1 / Real.sqrt n) (blk Ws (mat K)) x
      with hY
    have e1 : GenX.gvarsT mat tr (xM σ φ ψ) n (K + 1) Ws i
        = Fin.snoc (α := fun _ => ℝ) (G i) (Y (GenX.xin (xM σ φ ψ) G K) i) := rfl
    have e2 : GenX.gvarsT mat tr X' n (K + 1) Ws i
        = Fin.snoc (α := fun _ => ℝ) (G' i) (Y (GenX.xin X' G' K) i) := rfl
    have hmom : ∀ b ≤ K, momF (rewritePsi u c ψ) (GenX.gvarsT mat tr X' n (K + 1) Ws) b
        = momF (rewritePsi u c ψ) G' b := fun b hb =>
      GenX.momF_snoc (rewritePsi u c ψ) G' (fun i => Y (GenX.xin X' G' K) i) b hb
    rw [e1, e2]
    funext j
    refine Fin.lastCases ?_ (fun j => ?_) j
    · simp only [Fin.snoc_last, scaleAt, Fin.val_last]
      by_cases hK : K = u
      · subst hK
        have hv : ∀ r (d : Fin K), G r d = G' r d := fun r d => by
          simpa only [scaleAt_of_le K c le_rfl] using congrFun (ih r) d
        have hm : (fun b : Fin K => momF (rewritePsi K c ψ) G' b) = fun b : Fin K => momF ψ G b :=
          funext fun b => hM b b.isLt.le
        have hx : GenX.xin (xM σ φ ψ) G K = fun j => c (fun b : Fin K => momF ψ G b)
            * GenX.xin X' G' K j := by
          funext j
          rw [GenX.xin_xM σ φ ψ G le_rfl j, GenX.xin_xM _ _ _ G' le_rfl j, hu]
          rw [Function.update_self, one_mul]
          simp only [rewritePhi, ↓reduceIte, hm]
          congr 2
          funext d
          exact hv j d
        have hc : (fun b : Fin K => momF (rewritePsi K c ψ) (GenX.gvarsT mat tr X' n (K + 1) Ws) b)
            = fun b : Fin K => momF ψ G b := funext fun b => (hmom b b.isLt.le).trans (hM b b.isLt.le)
        rw [hx, hc]
        simp only [hY, use_smul, ↓reduceDIte]
      · simp only [hK, ↓reduceDIte]
        have hm : (fun b : Fin K => momF (rewritePsi u c ψ) G' b) = fun b : Fin K => momF ψ G b :=
          funext fun b => hM b b.isLt.le
        have hx : GenX.xin (xM σ φ ψ) G K = GenX.xin X' G' K := by
          funext j
          rw [GenX.xin_xM σ φ ψ G le_rfl j, GenX.xin_xM _ _ _ G' le_rfl j]
          simp only [Function.update_of_ne hK, rewritePhi, hK, ↓reduceIte, rewritePsi]
          have hv : (fun d : Fin K => G j (Fin.castLE le_rfl d))
              = scaleAt u c (fun b : Fin K => momF (rewritePsi u c ψ) G' b)
                (fun d => G' j (Fin.castLE le_rfl d)) := ih j
          rw [hv, hm]
        rw [hx]
    · have h1 := congrFun (ih i) j
      simp only [Fin.snoc_castSucc, scaleAt, Fin.val_castSucc] at h1 ⊢
      by_cases h : (j : ℕ) = u
      · simp only [h, ↓reduceDIte] at h1 ⊢
        rw [h1]
        congr 2
        funext b
        exact (hmom b (by omega)).symm
      · simpa only [h, ↓reduceDIte] using h1

/-- **Factoring out the coefficient (R1).** Moments of P and P′ agree, the executed G-vars agree off column u, and
    column u of P is c(m_(<u)) times that of P′, for every width and every weights. -/
theorem gvarsT_rewrite (hu : ∀ m v, σ u * φ u m v = c m * ω u m v) (Ws : Idx M n → ℝ) (K : ℕ) :
    (∀ b ≤ K, momF (rewritePsi u c ψ)
      (GenX.gvarsT mat tr (xM (Function.update σ u 1) (rewritePhi u c ω φ) (rewritePsi u c ψ)) n K Ws) b
        = momF ψ (GenX.gvarsT mat tr (xM σ φ ψ) n K Ws) b) ∧
    (∀ (i : Fin n) (s : Fin K), (s : ℕ) ≠ u → GenX.gvarsT mat tr (xM σ φ ψ) n K Ws i s
      = GenX.gvarsT mat tr (xM (Function.update σ u 1) (rewritePhi u c ω φ) (rewritePsi u c ψ)) n K Ws i s) ∧
    ∀ (i : Fin n) (s : Fin K), (s : ℕ) = u → GenX.gvarsT mat tr (xM σ φ ψ) n K Ws i s
      = c (fun b : Fin u => momF ψ (GenX.gvarsT mat tr (xM σ φ ψ) n K Ws) b) *
        GenX.gvarsT mat tr (xM (Function.update σ u 1) (rewritePhi u c ω φ) (rewritePsi u c ψ)) n K Ws i s := by
  have hA := gvarsT_scaled (ψ := ψ) u c mat tr hu Ws K
  have hM := momF_rewrite u c _ _ hA
  refine ⟨hM, fun i s hs => ?_, fun i s hs => ?_⟩
  · rw [hA i]
    simp [scaleAt, hs]
  · rw [hA i]
    simp only [scaleAt, hs, ↓reduceDIte]
    congr 2
    funext b
    exact hM b (by omega)

end R1

section R2

variable {u c ω φ ψ}

/-- **Pseudo-Lipschitz regularity survives the rewrite (R2), for ψ.** -/
theorem jointPL_rewritePsi {L : ℝ} {p : ℕ} (hc : PseudoLipschitz c L p) (hψ : JointPL ψ) :
    JointPL (rewritePsi u c ψ) := by
  intro a
  obtain ⟨L1, p1, hF⟩ := hψ a
  by_cases h : a ≤ u
  · exact ⟨L1, p1, by simpa only [rewritePsi, scaleAt_of_le u c h] using hF⟩
  have hb : ∀ b : Fin u, (b : ℕ) < a := fun b => by omega
  have hcw : Plx fun w : Fin (a + a) → ℝ => c fun b : Fin u => w (Fin.castAdd a ⟨b, hb b⟩) :=
    LocPL.comp_pl hc (F := fun b _ w => w (Fin.castAdd a ⟨b, hb b⟩)) fun b => plx_coord _
  have hS : ∀ j : Fin (a + a), LocPL (Θ := ℝ) (fun _ (w : Fin (a + a) → ℝ) =>
      (Fin.append (fun b : Fin a => w (Fin.castAdd a b))
        (scaleAt u c (fun b : Fin a => w (Fin.castAdd a b)) (fun d : Fin a => w (Fin.natAdd a d)))
        : Fin (a + a) → ℝ) j) 0 := fun j => by
    refine Fin.addCases (fun b => ?_) (fun d => ?_) j
    · simp only [Fin.append_left]
      exact plx_coord _
    · simp only [Fin.append_right, scaleAt]
      by_cases hd : (d : ℕ) = u
      · simp only [hd, ↓reduceDIte]
        exact hcw.mul (plx_coord _)
      · simp only [hd, ↓reduceDIte]
        exact plx_coord _
  obtain ⟨L', p', h'⟩ := (LocPL.comp_pl hF (θ₀ := 0) hS).pl_at
  exact ⟨L', p', by simpa only [rewritePsi, Fin.append_left, Fin.append_right] using h'⟩

/-- **Pseudo-Lipschitz regularity survives the rewrite (R2), for φ.** ω is read only at index u. -/
theorem jointPL_rewritePhi {L : ℝ} {p : ℕ} (hc : PseudoLipschitz c L p) (hφ : JointPL φ)
    (hω : ∃ (L' : ℝ) (p' : ℕ), PseudoLipschitz (fun v : Fin (u + u) → ℝ =>
      ω u (fun b => v (Fin.castAdd u b)) (fun d => v (Fin.natAdd u d))) L' p') :
    JointPL (rewritePhi u c ω φ) := by
  intro a
  by_cases ha : a = u
  · subst ha
    simpa only [rewritePhi, ↓reduceIte] using hω
  · simpa only [rewritePhi, ha, ↓reduceIte] using jointPL_rewritePsi hc hφ a

end R2

lemma norm_scaleAt_le {k : ℕ} (f : ℕ → ℝ) (v : Fin k → ℝ) :
    ‖scaleAt u c (fun b : Fin k => f b) v‖ ≤ (1 + |c (fun b : Fin u => f b)|) * ‖v‖ := by
  refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun j => ?_
  have hj : ‖v j‖ ≤ ‖v‖ := norm_le_pi_norm v j
  simp only [scaleAt]
  split_ifs
  · change ‖c (fun b : Fin u => f b) * v j‖ ≤ _
    rw [norm_mul, Real.norm_eq_abs]
    nlinarith [abs_nonneg (c (fun b : Fin u => f b)), norm_nonneg (v j)]
  · nlinarith [mul_nonneg (abs_nonneg (c (fun b : Fin u => f b))) (norm_nonneg v)]

/-- **Bounded moments transfer from P′ to P (R3).** Row norms of P are at most (1 + |c(m_(<u))|) times those of
    P′, and c of the (tight) moments is polynomially bounded. -/
theorem momBdd_of_rewrite (mat : ℕ → Fin M) (tr : ℕ → Bool) {σ : ℕ → ℝ} {L : ℝ} {p : ℕ}
    (hu : ∀ m v, σ u * φ u m v = c m * ω u m v) (hc : PseudoLipschitz c L p)
    (hψ' : JointPL (rewritePsi u c ψ)) {K : ℕ}
    (h : MomBdd (fun n Ws => GenX.gvarsT mat tr
      (xM (Function.update σ u 1) (rewritePhi u c ω φ) (rewritePsi u c ψ)) n K Ws)) :
    MomBdd (fun n Ws => GenX.gvarsT mat tr (xM σ φ ψ) n K Ws) := by
  intro q
  set G' : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin K → ℝ := fun n Ws => GenX.gvarsT mat tr
    (xM (Function.update σ u 1) (rewritePhi u c ω φ) (rewritePsi u c ψ)) n K Ws with hG'
  set mm : (n : ℕ) → (Idx M n → ℝ) → Fin u → ℝ := fun n Ws b => momF (rewritePsi u c ψ) (G' n Ws) b with hmm
  have hm : ∀ b : ℕ, Stab.BddInProb fun n Ws => |momF (rewritePsi u c ψ) (G' n Ws) b| := fun b => by
    by_cases hb : b ≤ K
    · exact tight_momF hψ' h b hb
    · refine (tight_const 0).mono (Eventually.of_forall fun n Ws => le_of_eq ?_)
      simp [GenX.momF_eq, hb]
  have hE : Stab.BddInProb fun n Ws => 1 + ‖mm n Ws‖ :=
    ((tight_const (1 : ℝ)).add (Tight.sum (univ : Finset (Fin u))
      (Y := fun (b : Fin u) n Ws => |momF (rewritePsi u c ψ) (G' n Ws) b|) fun b _ => hm b)).mono (Eventually.of_forall fun n Ws => by
      have := Stab.norm_pow_le_sum (mm n Ws) (m := 1) one_ne_zero
      simp only [pow_one] at this
      linarith)
  set C : ℝ := |c 0| + |L| with hC
  have hC0 : 0 ≤ C := by positivity
  set N : ℕ := (p + 1) * q with hN
  have hT : Stab.BddInProb fun n Ws => (1 + C) ^ q * (1 + ‖mm n Ws‖) ^ N :=
    (hE.pow (fun n Ws => by positivity) N).const_mul (by positivity)
  refine ((hT.mul (h q) fun n Ws => by positivity).mono (Eventually.of_forall fun n Ws => ?_))
  have hE1 : 1 ≤ 1 + ‖mm n Ws‖ := by linarith [norm_nonneg (mm n Ws)]
  have hcb : 1 + |c (mm n Ws)| ≤ (1 + C) * (1 + ‖mm n Ws‖) ^ (p + 1) := by
    have := hc.growth (mm n Ws)
    nlinarith [one_le_pow₀ (n := p + 1) hE1]
  have hrow : ∀ i, ‖GenX.gvarsT mat tr (xM σ φ ψ) n K Ws i‖ ≤ (1 + |c (mm n Ws)|) * ‖G' n Ws i‖ := fun i => by
    rw [(gvarsT_scaled u c mat tr hu Ws K i)]
    exact norm_scaleAt_le u c (fun b => momF (rewritePsi u c ψ) (G' n Ws) b) _
  calc (∑ i, ‖GenX.gvarsT mat tr (xM σ φ ψ) n K Ws i‖ ^ q) / n
      ≤ (∑ i, ((1 + |c (mm n Ws)|) * ‖G' n Ws i‖) ^ q) / n :=
        div_le_div_of_nonneg_right (sum_le_sum fun i _ => pow_le_pow_left₀ (norm_nonneg _) (hrow i) q)
          (Nat.cast_nonneg n)
    _ = (1 + |c (mm n Ws)|) ^ q * ((∑ i, ‖G' n Ws i‖ ^ q) / n) := by
        simp only [mul_pow, ← mul_sum, mul_div_assoc]
    _ ≤ (1 + C) ^ q * (1 + ‖mm n Ws‖) ^ N * ((∑ i, ‖G' n Ws i‖ ^ q) / n) := by
        gcongr
        calc (1 + |c (mm n Ws)|) ^ q ≤ ((1 + C) * (1 + ‖mm n Ws‖) ^ (p + 1)) ^ q :=
              pow_le_pow_left₀ (by positivity) hcb q
          _ = (1 + C) ^ q * (1 + ‖mm n Ws‖) ^ N := by rw [mul_pow, ← pow_mul]

end TensorEngine.Programs.NoRank
