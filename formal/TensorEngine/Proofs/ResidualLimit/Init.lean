/- The residual stream at init as a NETSOR program, and its infinite-width limit.

   Network (width n, L blocks, branch multiplier c, pre-activation residual blocks, no norm):
     x_0 = g^0 = (s0/√n) W^0 1 (the embedding U x of a fixed input: iid N(0, s0²) coordinates, encoded as an initial
     G-var), x_(l+1) = `Ops.residualAdd` x_l (`Ops.linear` (σw/√n) W^(l+1) (act x_l)) c,   l < L,
     readout vector v = g^(L+1) = (σv/√n) W^(L+1) 1.
   This is the program of `Limits.gvars` (every matrix used once, no transposes): instruction k ∈ [1, L] has input
   act(x_(k-1)), x_(k-1) = u_0 + c Σ_(1 ≤ j < k) u_j a function of all earlier G-vars. Its master theorem gives
   independent N(0, v_k) limits, and the stream x_l ~ N(0, q_l) with q_0 = s0², q_(l+1) = q_l + c² σw² E act(√q_l Z)². -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.K4
import TensorEngine.Ops.Elementwise
import TensorEngine.Proofs.ResidualLimit.Depth
import TensorEngine.Proofs.ResidualLimit.Gauss

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.ResNet

open TensorEngine.Limits

/-! ### Pseudo-Lipschitz facts for scalar functions -/

lemma PL1.abs_growth {f : ℝ → ℝ} {L : ℝ} {p : ℕ} (hL : 0 ≤ L) (hf : PL1 f L p) (x : ℝ) :
    |f x| ≤ (|f 0| + L) * (1 + |x|) ^ (p + 1) := by
  have h := hf x 0
  simp only [abs_zero, add_zero, sub_zero] at h
  have h1 : (1 : ℝ) ≤ (1 + |x|) ^ (p + 1) := one_le_pow₀ (by linarith [abs_nonneg x])
  have h2 : (1 + |x|) ^ p * |x| ≤ (1 + |x|) ^ (p + 1) := by
    rw [pow_succ]; exact mul_le_mul_of_nonneg_left (by linarith) (by positivity)
  calc |f x| ≤ |f 0| + |f x - f 0| := by
        have := abs_add_le (f 0) (f x - f 0); simpa using this
    _ ≤ |f 0| * 1 + L * ((1 + |x|) ^ p * |x|) := by rw [mul_one, ← mul_assoc]; linarith
    _ ≤ |f 0| * (1 + |x|) ^ (p + 1) + L * (1 + |x|) ^ (p + 1) := by gcongr
    _ = _ := by ring

lemma PL1.sq {f : ℝ → ℝ} {L : ℝ} {p : ℕ} (hL : 0 ≤ L) (hf : PL1 f L p) :
    PL1 (fun x => f x ^ 2) (2 * L * (|f 0| + L)) (2 * p + 1) := by
  intro x y
  set s := 1 + |x| + |y| with hs
  have hs1 : 1 ≤ s := by have := abs_nonneg x; have := abs_nonneg y; linarith
  have hx := hf.abs_growth hL x
  have hy := hf.abs_growth hL y
  have hxs : (1 + |x|) ^ (p + 1) ≤ s ^ (p + 1) := pow_le_pow_left₀ (by positivity) (by linarith [abs_nonneg y]) _
  have hys : (1 + |y|) ^ (p + 1) ≤ s ^ (p + 1) := pow_le_pow_left₀ (by positivity) (by linarith [abs_nonneg x]) _
  have hC : 0 ≤ |f 0| + L := by positivity
  have hsum : |f x + f y| ≤ 2 * (|f 0| + L) * s ^ (p + 1) := by
    calc |f x + f y| ≤ |f x| + |f y| := abs_add_le _ _
      _ ≤ (|f 0| + L) * s ^ (p + 1) + (|f 0| + L) * s ^ (p + 1) :=
          add_le_add (hx.trans (mul_le_mul_of_nonneg_left hxs hC)) (hy.trans (mul_le_mul_of_nonneg_left hys hC))
      _ = _ := by ring
  have hd : |f x - f y| ≤ L * s ^ p * |x - y| := hf x y
  calc |f x ^ 2 - f y ^ 2| = |f x - f y| * |f x + f y| := by
        rw [← abs_mul]; ring_nf
    _ ≤ (L * s ^ p * |x - y|) * (2 * (|f 0| + L) * s ^ (p + 1)) :=
        mul_le_mul hd hsum (abs_nonneg _) (by positivity)
    _ = 2 * L * (|f 0| + L) * s ^ (2 * p + 1) * |x - y| := by
        have : s ^ (2 * p + 1) = s ^ p * s ^ (p + 1) := by rw [← pow_add]; congr 1; ring
        rw [this]; ring

/-! ### The program and the executed stream -/

section Defs

variable (act : ℝ → ℝ) (s0 σw σv c : ℝ) (L : ℕ)

/-- σ of instruction k: s0 (the embedding), σw (blocks 1..L), σv (readout vector). -/
def initσ (k : ℕ) : ℝ := if k = 0 then s0 else if k ≤ L then σw else σv

/-- The input of instruction k: act(x_(k-1)) for the blocks 1 ≤ k ≤ L, the constant 1 otherwise. -/
def initφ (k : ℕ) (u : Fin k → ℝ) : ℝ := if 1 ≤ k ∧ k ≤ L then act (strmL c u) else 1

/-- The Gaussian average of act²: F(q) = E act(√q Z)². -/
def Fsq (q : ℝ) : ℝ := gaussAvg (fun z => act z ^ 2) q.toNNReal

/-- The limit recursion of the stream's mean square: q_0 = s0², q_(l+1) = q_l + c² σw² F(q_l). -/
def resQ : ℕ → ℝ := qrec (s0 ^ 2) (c ^ 2 * σw ^ 2) (Fsq act)

variable {n : ℕ}

/-- The executed stream x_l (layers 0..l; weights ω: the first l + 1 matrices): the embedding G-var, then
    x_(l+1) = `Ops.residualAdd` x_l (`Ops.linear` (σw/√n) W_(l+1) (act x_l)) c. -/
def execX : (l : ℕ) → PSpace n (l + 1) → Fin n → ℝ
  | 0 => fun ω i => Ops.linear (s0 / Real.sqrt n) ω.2 (fun _ => (1 : ℝ)) i
  | l + 1 => fun ω i => Ops.residualAdd (execX l ω.1 i)
      (Ops.linear (σw / Real.sqrt n) ω.2 (fun j => act (execX l ω.1 j)) i) c


end Defs


section Lemmas

variable (act : ℝ → ℝ) (s0 σw σv c : ℝ) (L : ℕ)

lemma strmL_snoc_zero (c : ℝ) (z : ℝ) :
    strmL c (Fin.snoc (α := fun _ => ℝ) (Fin.elim0 : Fin 0 → ℝ) z : Fin 1 → ℝ) = z := by
  simp [strmL, cf, Fin.snoc]

lemma gvars_succ' (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) {n : ℕ} (k : ℕ) (ω : PSpace n (k + 1)) (i : Fin n) :
    gvars σ φ n (k + 1) ω i = Fin.snoc (α := fun _ => ℝ) (gvars σ φ n k ω.1 i)
      (Ops.linear (σ k / Real.sqrt n) ω.2 (fun j => φ k (gvars σ φ n k ω.1 j)) i) := rfl

/-- The executed stream is the weighted sum of the program's G-vars (every width, every weight value). -/
theorem execX_eq {n : ℕ} : ∀ (l : ℕ), l ≤ L → ∀ (ω : PSpace n (l + 1)) (i : Fin n),
    execX act s0 σw c l ω i = strmL c (gvars (initσ s0 σw σv L) (initφ act c L) n (l + 1) ω i)
  | 0 => by
      intro _ ω i
      rw [gvars_succ']
      show Ops.linear (s0 / Real.sqrt n) ω.2 (fun _ => (1 : ℝ)) i = _
      have : (gvars (initσ s0 σw σv L) (initφ act c L) n 0 ω.1 i) = (Fin.elim0 : Fin 0 → ℝ) := Subsingleton.elim _ _
      rw [this, strmL_snoc_zero]
      simp [initσ, initφ]
  | l + 1 => by
      intro hl ω i
      have ih := execX_eq l (Nat.le_of_succ_le hl) ω.1 i
      show Ops.residualAdd (execX act s0 σw c l ω.1 i)
        (Ops.linear (σw / Real.sqrt n) ω.2 (fun j => act (execX act s0 σw c l ω.1 j)) i) c
        = strmL c (gvars (initσ s0 σw σv L) (initφ act c L) n (l + 2) ω i)
      rw [gvars_succ', strmL_snoc, ← ih]
      have hσ : initσ s0 σw σv L (l + 1) = σw := by simp [initσ, hl]
      have hφ : ∀ j, initφ act c L (l + 1) (gvars (initσ s0 σw σv L) (initφ act c L) n (l + 1) ω.1 j)
          = act (execX act s0 σw c l ω.1 j) := by
        intro j
        rw [execX_eq l (Nat.le_of_succ_le hl) ω.1 j]
        simp [initφ, hl]
      rw [hσ]
      simp only [hφ]
      rfl

lemma Fsq_nonneg (q : ℝ) : 0 ≤ Fsq act q := integral_nonneg fun z => sq_nonneg _

lemma resQ_nonneg (l : ℕ) : 0 ≤ resQ act s0 σw c l :=
  qrec_nonneg (sq_nonneg s0) (mul_nonneg (sq_nonneg c) (sq_nonneg σw)) (fun q _ => Fsq_nonneg act q) l

/-- The program's variances are the stream's recursion: the stream coordinate after l blocks has variance resQ l. -/
theorem qvarN_progVar {La : ℝ} {pa : ℕ} (hLa : 0 ≤ La) (hact : PL1 act La pa) :
    ∀ l : ℕ, l ≤ L → (qvarN c (progVar (initσ s0 σw σv L) (initφ act c L) (l + 1)) : ℝ) = resQ act s0 σw c l
  | 0 => by
      intro _
      rw [coe_qvarN]
      simp [qvar, progVar, cf, gaussIter, initσ, initφ, resQ, qrec, Fin.snoc, Real.coe_toNNReal', sq_nonneg]
  | l + 1 => by
      intro hl
      have ih := qvarN_progVar hLa hact l (Nat.le_of_succ_le hl)
      have hpl := hact.sq hLa
      have hLq : 0 ≤ 2 * La * (|act 0| + La) := by
        have := abs_nonneg (act 0); positivity
      set P := progVar (initσ s0 σw σv L) (initφ act c L) (l + 1) with hP
      have hit := gaussIter_strmL c l (fun x => act x ^ 2) _ _ hLq hpl P
      have hqeq : qvarN c P = (resQ act s0 σw c l).toNNReal :=
        NNReal.eq (by rw [ih, Real.coe_toNNReal _ (resQ_nonneg act s0 σw c l)])
      have hlast : ((progVar (initσ s0 σw σv L) (initφ act c L) (l + 2)) (Fin.last (l + 1)) : ℝ)
          = σw ^ 2 * Fsq act (resQ act s0 σw c l) := by
        have hval : initσ s0 σw σv L (l + 1) ^ 2 * gaussIter (l + 1) P (fun u => initφ act c L (l + 1) u ^ 2)
            = σw ^ 2 * Fsq act (resQ act s0 σw c l) := by
          have hphi : (fun u : Fin (l + 1) → ℝ => initφ act c L (l + 1) u ^ 2)
              = fun u => (fun x => act x ^ 2) (strmL c u) := by
            funext u
            simp [initφ, hl]
          have hsig : initσ s0 σw σv L (l + 1) = σw := by simp [initσ, hl]
          rw [hphi, hsig, hit, hqeq]
          rfl
        have hnn : 0 ≤ σw ^ 2 * Fsq act (resQ act s0 σw c l) := mul_nonneg (sq_nonneg _) (Fsq_nonneg _ _)
        show ((Fin.snoc (α := fun _ => NNReal) P
          (initσ s0 σw σv L (l + 1) ^ 2 * gaussIter (l + 1) P (fun u => initφ act c L (l + 1) u ^ 2)).toNNReal :
          Fin (l + 2) → NNReal) (Fin.last (l + 1)) : ℝ) = _
        rw [Fin.snoc_last, hval, Real.coe_toNNReal _ hnn]
      have hq : qvarN c (progVar (initσ s0 σw σv L) (initφ act c L) (l + 2))
          = qvarN c P + NNReal.mk (c ^ 2) (sq_nonneg c) *
            (progVar (initσ s0 σw σv L) (initφ act c L) (l + 2)) (Fin.last (l + 1)) := by
        apply NNReal.eq
        rw [NNReal.coe_add, NNReal.coe_mul, coe_qvarN, coe_qvarN, NNReal.coe_mk]
        unfold qvar
        rw [Fin.sum_univ_castSucc]
        simp [cf, progVar, hP]
      have := congrArg (fun x : NNReal => (x : ℝ)) hq
      simp only [NNReal.coe_add, NNReal.coe_mul, NNReal.coe_mk] at this
      rw [this, ih, hlast]
      simp only [resQ, qrec]
      ring



/-- Every input of the program is pseudo-Lipschitz. -/
lemma initφ_pl {La : ℝ} {pa : ℕ} (hLa : 0 ≤ La) (hact : PL1 act La pa) (k : ℕ) :
    ∃ (L' : ℝ) (p : ℕ), PseudoLipschitz (initφ act c L k) L' p := by
  by_cases hk : 1 ≤ k ∧ k ≤ L
  · have h := pl_comp_wsum (cf c : Fin k → ℝ) hLa hact
    have : initφ act c L k = fun u : Fin k → ℝ => act (∑ j, cf c j * u j) := by
      funext u; simp [initφ, hk, strmL]
    exact ⟨_, pa, by rw [this]; exact h⟩
  · refine ⟨0, 0, ?_⟩
    intro u u'
    simp [initφ, hk]

/-- **The residual stream's infinite-width limit at init.** For every l ≤ L and every pseudo-Lipschitz f, the
    empirical average (1/n) Σ_i f(x_l,i) of the executed stream converges in probability to E f(√q_l Z), q_l = resQ l. -/
theorem resInit_limit (σv : ℝ) {La : ℝ} {pa : ℕ} (hLa : 0 ≤ La) (hact : PL1 act La pa) :
    ∀ l : ℕ, l ≤ L → ∀ (f : ℝ → ℝ) (Lf : ℝ) (pf : ℕ), 0 ≤ Lf → PL1 f Lf pf → ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n => progLaw n (l + 1) {ω | ε ≤ |(∑ i, f (execX act s0 σw c l ω i)) / n
          - gaussAvg f (resQ act s0 σw c l).toNNReal|}) atTop (𝓝 0) := by
  intro l hl f Lf pf hLf hf ε hε
  have hmaster := netsor_master (initσ s0 σw σv L) (initφ act c L) (initφ_pl act c L hLa hact) (l + 1)
    (fun u => f (strmL c u)) _ _ (pl_comp_wsum (cf c : Fin (l + 1) → ℝ) hLf hf) ε hε
  have hit := gaussIter_strmL c l f Lf pf hLf hf (progVar (initσ s0 σw σv L) (initφ act c L) (l + 1))
  have hqeq : qvarN c (progVar (initσ s0 σw σv L) (initφ act c L) (l + 1)) = (resQ act s0 σw c l).toNNReal :=
    NNReal.eq (by rw [qvarN_progVar act s0 σw σv c L hLa hact l hl, Real.coe_toNNReal _ (resQ_nonneg act s0 σw c l)])
  rw [hit, hqeq] at hmaster
  refine hmaster.congr' (Eventually.of_forall fun n => ?_)
  congr 1
  ext ω
  simp only [Set.mem_setOf_eq]
  have : ∀ i, f (execX act s0 σw c l ω i)
      = f (strmL c (gvars (initσ s0 σw σv L) (initφ act c L) n (l + 1) ω i)) := fun i => by
    rw [execX_eq act s0 σw σv c L l hl ω i]
  simp only [this]
  rfl

end Lemmas

end TensorEngine.Programs.ResNet
