/- TP4b Lemmas 4.9.2-3 [TP4b:5460-5498] for Def 2.6.1 programs with Avg feedback, initial scalars held fixed (9a#27),
   uniformly over a family of programs of one shape whose OuterNonlins share one smoothness profile (nongaussian_tp
   Def J.1(3b)). By induction over the program, every vector is row-regular and every scalar, fed-back ones included,
   is a `ScalarInputs` family of the initial scalars (`Nexort.SmoothFam.regular`), so its entry partials gain 1/n. -/
import TensorEngine.Proofs.Programs.OuterNG.Interleaved
import TensorEngine.Proofs.Programs.OuterNG.Partials

open MeasureTheory
open scoped ContDiff

noncomputable section

namespace TensorEngine.Programs.OuterNG

open OuterAS Univ

variable {M V d r a b : ℕ}

/-- Prepending a tame scalar with the gain keeps the scalar inputs. -/
private theorem ScalarInputs.cons {M d₀ d : ℕ} {τ : Type} {m : ℕ → ℝ} {S : Fin d → ScalarFamily M d₀ (fun _ => τ)}
    (hS : ScalarInputs m S) {y : ScalarFamily M d₀ (fun _ => τ)} (hy : ParamTame m y)
    (hg : ParamTame m (fun n (p : τ × Idx M n) c W => (n : ℝ) * dir p.2 (y n p.1 c) W)) :
    ScalarInputs m (fun a n t c W => Fin.cons (α := fun _ => ℝ) (y n t c W) (fun a => S a n t c W) a) := by
  refine ⟨fun j => ?_, fun j => ?_⟩ <;> cases j using Fin.cases <;> simp only [Fin.cons_zero, Fin.cons_succ]
  · exact hy
  · exact hS.values _
  · exact hg
  · exact hS.gain _

/-- OuterNonlin argument slots: row block `s` (the anchor, then the summed rows) of vector `j`, then the scalars. -/
private def outerSlot (a b r : ℕ) : Fin ((r + 1) * a + b) → Fin b ⊕ Option (Fin r) × Fin a :=
  Fin.append (fun q => .inr (Fin.cases (motive := fun _ => Option (Fin r)) none some (finProdFinEquiv.symm q).1,
    (finProdFinEquiv.symm q).2)) .inl

/-- A family beyond one program: an OuterNonlin dilated by every s ∈ [0, 1]. -/
theorem Nexort.SmoothFam.dilate {ψ : (Fin ((0 + 1) * V + d) → ℝ) → ℝ} (hψ : PolySmooth ψ) :
    Nexort.SmoothFam fun s : Set.Icc (0 : ℝ) 1 => (Nexort.init (M := M)).outer 0 fun u => ψ ((s : ℝ) • u) :=
  .outer 0 .init hψ.dilate

/-- Every vector of a program family is row-regular and every scalar a scalar input with the gain. -/
theorem Nexort.SmoothFam.regular {τ : Type} {N : τ → Nexort M V d a b} (hN : Nexort.SmoothFam N) (m : ℕ → ℝ) :
    (∀ j : Fin a, RowRegular m (fun n (p : τ × Fin n) c (W : Idx ((M + 1) + V) n → ℝ) =>
      ((N p.1).exec (readDraw W) c).1 p.2 j)) ∧
    ScalarInputs m (fun s n t c (W : Idx ((M + 1) + V) n → ℝ) => ((N t).exec (readDraw W) c).2 s) := by
  induction hN with
  | init =>
    refine ⟨fun j => ?_, scalarInputs_coord m⟩
    convert regular_matvec (Fin.natAdd (M + 1) j) false 1 _ (rowRegular_one (τ := τ) m) using 1
    funext n p c W
    simp only [Nexort.exec, readDraw, OuterRate.decodeVectorInput, IV.xiOf, Ops.linear_apply, blk,
      Bool.false_eq_true, ↓reduceIte, mul_one, one_mul]
    ring
  | avg x _ ih =>
    obtain ⟨hrows, hS⟩ := ih
    exact ⟨hrows, hS.cons (hrows x).average.1 (hrows x).average.2⟩
  | matMul w tr x _ ih =>
    obtain ⟨hrows, hS⟩ := ih
    refine ⟨fun j => ?_, hS⟩
    refine Fin.lastCases ?_ (fun j => ?_) j
    · convert regular_matvec (Fin.castAdd V w.castSucc) tr 1 _ (hrows x) using 1
      funext n p c W
      cases tr <;> simp [Nexort.exec, readDraw, OuterRate.decodeVectorInput]
    · simpa only [Nexort.exec, Fin.snoc_castSucc] using hrows j
  | @outer _ _ N r ψ _ hψ ih =>
    obtain ⟨hrows, hS⟩ := ih
    refine ⟨fun j => ?_, hS⟩
    refine Fin.lastCases ?_ (fun j => ?_) j
    · convert regular_outer hψ (outerSlot _ _ r) hS _ hrows using 1
      funext n p c W
      simp only [Nexort.exec, Fin.snoc_last]
      refine congrArg (· / (n : ℝ) ^ r) (Finset.sum_congr rfl fun β _ => congrArg (ψ p.1) (funext fun l => ?_))
      refine Fin.addCases (fun q => ?_) (fun i => ?_) l
      · simp only [outerArg, outerSlot, Fin.append_left, Sum.elim_inr]
        generalize finProdFinEquiv.symm q = sj
        obtain ⟨s, j⟩ := sj
        cases s using Fin.cases <;> rfl
      · simp only [outerArg, outerSlot, Fin.append_right, Sum.elim_inl]
    · simpa only [Nexort.exec, Fin.snoc_castSucc] using hrows j

/-- One nonempty entry jet is 1/n times a jet of the gain. -/
private theorem momLe_of_gain {n : ℕ} {ν : Idx M n → Measure ℝ} {G : (Idx M n → ℝ) → ℝ} {e : Idx M n}
    {es : List (Idx M n)} {q : ℕ} {B : ℝ} (hG : ContDiff ℝ ∞ (fun W => (n : ℝ) * dir e G W))
    (h : MomLe (prodLaw ν) (spd es (fun W => (n : ℝ) * dir e G W)) q B) :
    MomLe (prodLaw ν) (spd (e :: es) G) q (B / (n : ℝ) ^ q) := by
  have hn : (0 : ℝ) < n := Nat.cast_pos.2 (Nat.zero_lt_of_lt e.2.1.isLt)
  have he : spd (e :: es) G = fun W => (n : ℝ)⁻¹ * spd es (fun W => (n : ℝ) * dir e G W) W := by
    rw [← spd_const_mul _ hG es, spd]
    congr 1
    funext W
    rw [← mul_assoc, inv_mul_cancel₀ hn.ne', one_mul]
  rw [he]
  refine (MomLe.const_mul (c := (n : ℝ)⁻¹) (C := (n : ℝ)⁻¹) (abs_of_pos (inv_pos.2 hn)).le
    (hG.spd es).continuous h).mono (le_of_eq ?_)
  rw [inv_pow, inv_mul_eq_div]

-- [TP4b:5486,5490] "and any scalar $c$ of the program," and "\EV \left|\partial^\PP c \right|^p = O(n^{-p})".
/-- **Lemma 4.9.3** [TP4b:5484-5498] for every scalar of a polynomially smooth Def 2.6.1 program, Avg feedback
    included, initial scalars c held fixed (9a#27), uniformly over a program family of one shape whose OuterNonlins
    share one smoothness profile. Entries `Idx ((M + 1) + V) n` are the matrices and
    the blocks encoding the initial vectors (`readDraw`); `spd` takes √n ∂/∂W̃ (∂/∂W for variance-1/n entries); total
    derivatives through the fed-back scalars. Every moment of an order-≤ R jet is O(1), and O(n^-q) when nonempty,
    uniformly in the label, n, the entries, every class-m entry law, and polynomially in c. -/
theorem nexort_scalar_partials {τ : Type} {N : τ → Nexort M V d a b} (hN : Nexort.SmoothFam N) (m : ℕ → ℝ)
    (i : Fin b) (R q : ℕ) :
    ∃ (C : ℝ) (D : ℕ), ∀ (t : τ) n (ν : Idx ((M + 1) + V) n → Measure ℝ), (∀ e, InClass m (ν e)) →
      ∀ (c : Fin d → ℝ) (es : List (Idx ((M + 1) + V) n)), es.length ≤ R →
        MomLe (prodLaw ν) (spd es (fun W => ((N t).exec (readDraw W) c).2 i)) q (C * (1 + ‖c‖) ^ D) ∧
        ∀ e, MomLe (prodLaw ν) (spd (e :: es) (fun W => ((N t).exec (readDraw W) c).2 i)) q
          (C * (1 + ‖c‖) ^ D / (n : ℝ) ^ q) := by
  have hI := (hN.regular m).2
  obtain ⟨C₁, D₁, h₁⟩ := (hI.values i).moments [] R q
  obtain ⟨C₂, D₂, h₂⟩ := (hI.gain i).moments [] R q
  let C := max |C₁| |C₂|
  have hC : 0 ≤ C := (abs_nonneg C₁).trans (le_max_left _ _)
  refine ⟨C, max D₁ D₂, fun t n ν hν c es hes => ⟨(h₁ n t c ν hν es hes).mono
    (scalarEnvelope_mono c ((le_abs_self C₁).trans (le_max_left _ _)) hC (le_max_left _ _)), fun e => ?_⟩⟩
  have hG : ContDiff ℝ ∞ (fun W => (n : ℝ) * dir e (fun U => ((N t).exec (readDraw U) c).2 i) W) :=
    ((hI.gain i).smooth n (t, e)).comp (contDiff_const.prodMk contDiff_id)
  refine (momLe_of_gain hG (h₂ n (t, e) c ν hν es hes)).mono (div_le_div_of_nonneg_right ?_ (by positivity))
  exact scalarEnvelope_mono c ((le_abs_self C₂).trans (le_max_right _ _)) hC (le_max_right _ _)

/-- Tonelli for a moment bound polynomial in the initial scalars: integrating it against any measure ρ of θ. -/
private theorem lintegral_prod_momLe {n D q : ℕ} {ν : Idx ((M + 1) + V) n → Measure ℝ}
    [IsProbabilityMeasure (prodLaw ν)] (ρ : Measure (Fin d → ℝ)) {G : (Fin d → ℝ) → (Idx ((M + 1) + V) n → ℝ) → ℝ}
    {B : ℝ} (hB : 0 ≤ B) (hG : ∀ θ, MomLe (prodLaw ν) (G θ) q (B * (1 + ‖θ‖) ^ D)) :
    ∫⁻ z, ENNReal.ofReal (|G z.1 z.2| ^ q) ∂ρ.prod (prodLaw ν) ≤
      ENNReal.ofReal B * ∫⁻ θ, ENNReal.ofReal ((1 + ‖θ‖) ^ D) ∂ρ := by
  refine (lintegral_prod_le _).trans ?_
  rw [← lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
  refine lintegral_mono fun θ => ?_
  rw [← ofReal_integral_eq_lintegral_ofReal (hG θ).1 (ae_of_all _ fun W => by positivity),
    ← ENNReal.ofReal_mul hB]
  exact ENNReal.ofReal_le_ofReal (hG θ).2

/-- Lemma 4.9.3 with initial scalars θ independent of the draw (any law ρ): the bounds pass through E(1 + ‖θ‖)^D,
    the dependence on the initial scalars through finitely many moments of nongaussian_tp Def J.1, item 3c
    (TP4b: Defn I.1), uniformly over the program family. -/
theorem nexort_scalar_partials_random {τ : Type} {N : τ → Nexort M V d a b} (hN : Nexort.SmoothFam N)
    (m : ℕ → ℝ) (i : Fin b) (R q : ℕ) :
    ∃ (C : ℝ) (D : ℕ), ∀ (t : τ) n (ν : Idx ((M + 1) + V) n → Measure ℝ), (∀ e, InClass m (ν e)) →
      ∀ (ρ : Measure (Fin d → ℝ)) (es : List (Idx ((M + 1) + V) n)), es.length ≤ R →
        ∫⁻ z, ENNReal.ofReal (|spd es (fun W => ((N t).exec (readDraw W) z.1).2 i) z.2| ^ q) ∂ρ.prod (prodLaw ν) ≤
            ENNReal.ofReal C * ∫⁻ θ, ENNReal.ofReal ((1 + ‖θ‖) ^ D) ∂ρ ∧
        ∀ e, ∫⁻ z, ENNReal.ofReal (|spd (e :: es) (fun W => ((N t).exec (readDraw W) z.1).2 i) z.2| ^ q)
            ∂ρ.prod (prodLaw ν) ≤ ENNReal.ofReal (C / (n : ℝ) ^ q) * ∫⁻ θ, ENNReal.ofReal ((1 + ‖θ‖) ^ D) ∂ρ := by
  obtain ⟨C, D, h⟩ := nexort_scalar_partials hN m i R q
  refine ⟨max C 0, D, fun t n ν hν ρ es hes => ?_⟩
  have := isProbabilityMeasure_prodLaw hν
  have hp (θ : Fin d → ℝ) : (0 : ℝ) ≤ (1 + ‖θ‖) ^ D := by positivity
  let G (l : List (Idx ((M + 1) + V) n)) (θ : Fin d → ℝ) := spd l (fun W => ((N t).exec (readDraw W) θ).2 i)
  refine ⟨lintegral_prod_momLe ρ (G := G es) (le_max_right _ _) fun θ => (h t n ν hν θ es hes).1.mono
    (mul_le_mul_of_nonneg_right (le_max_left _ _) (hp θ)), fun e => ?_⟩
  refine lintegral_prod_momLe ρ (G := G (e :: es)) (div_nonneg (le_max_right _ _) (by positivity)) fun θ =>
    ((h t n ν hν θ es hes).2 e).mono ?_
  rw [div_mul_eq_mul_div]
  exact div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right (le_max_left _ _) (hp θ)) (by positivity)

/-- **Lemma 4.9.2** [TP4b:5460-5474] for a polynomially smooth Def 2.6.1 program with Avg feedback, initial scalars
    held fixed: a polynomially smooth ψ of r rows (any multi-index α, diagonals included) and all scalars has every
    moment of every order-≤ R jet O(1), uniformly in the label of a program family of one shape whose OuterNonlins
    and ψ share one smoothness profile, in n, α, the entries and every class-m entry law, polynomially in c. -/
theorem nexort_vector_partials {τ : Type} {N : τ → Nexort M V d a b} (hN : Nexort.SmoothFam N)
    {ψ : τ → (Fin (r * a + b) → ℝ) → ℝ} (hψ : PolySmoothFam ψ) (m : ℕ → ℝ) (R q : ℕ) :
    ∃ (C : ℝ) (D : ℕ), ∀ (t : τ) n (ν : Idx ((M + 1) + V) n → Measure ℝ), (∀ e, InClass m (ν e)) →
      ∀ (c : Fin d → ℝ) (α : Fin r → Fin n) (es : List (Idx ((M + 1) + V) n)), es.length ≤ R →
        MomLe (prodLaw ν) (spd es (fun W =>
          ψ t (outerArg (fun s => ((N t).exec (readDraw W) c).1 (α s)) ((N t).exec (readDraw W) c).2))) q
          (C * (1 + ‖c‖) ^ D) := by
  obtain ⟨hrows, hI⟩ := hN.regular m
  let Φ (k : Fin (r * a + b)) : ScalarFamily ((M + 1) + V) d (fun n => τ × (Fin r → Fin n)) := fun n p c W =>
    outerArg (fun s j => ((N p.1).exec (readDraw W) c).1 (p.2 s) j) ((N p.1).exec (readDraw W) c).2 k
  have hΦ (k : Fin (r * a + b)) : ParamTame m (Φ k) := by
    induction k using Fin.addCases with
    | left u =>
      let slot := finProdFinEquiv.symm u
      simpa only [Φ, outerArg, Fin.append_left] using
        (hrows slot.2).values.reindex fun n (p : τ × (Fin r → Fin n)) => (p.1, p.2 slot.1)
    | right s =>
      simpa only [Φ, outerArg, Fin.append_right] using
        (hI.values s).reindex fun n (p : τ × (Fin r → Fin n)) => p.1
  obtain ⟨C, D, hC⟩ := (paramTame_comp hψ (fun n (p : τ × (Fin r → Fin n)) => p.1) Φ hΦ).moments [] R q
  exact ⟨C, D, fun t n ν hν c α es hes => hC n (t, α) c ν hν es hes⟩

/-- Lemma 4.9.2 with initial scalars θ independent of the draw (any law ρ), as `nexort_scalar_partials_random`. -/
theorem nexort_vector_partials_random {τ : Type} {N : τ → Nexort M V d a b} (hN : Nexort.SmoothFam N)
    {ψ : τ → (Fin (r * a + b) → ℝ) → ℝ} (hψ : PolySmoothFam ψ) (m : ℕ → ℝ) (R q : ℕ) :
    ∃ (C : ℝ) (D : ℕ), ∀ (t : τ) n (ν : Idx ((M + 1) + V) n → Measure ℝ), (∀ e, InClass m (ν e)) →
      ∀ (ρ : Measure (Fin d → ℝ)) (α : Fin r → Fin n) (es : List (Idx ((M + 1) + V) n)), es.length ≤ R →
        ∫⁻ z, ENNReal.ofReal (|spd es (fun W => ψ t (outerArg (fun s => ((N t).exec (readDraw W) z.1).1 (α s))
          ((N t).exec (readDraw W) z.1).2)) z.2| ^ q) ∂ρ.prod (prodLaw ν) ≤
            ENNReal.ofReal C * ∫⁻ θ, ENNReal.ofReal ((1 + ‖θ‖) ^ D) ∂ρ := by
  obtain ⟨C, D, h⟩ := nexort_vector_partials hN hψ m R q
  refine ⟨max C 0, D, fun t n ν hν ρ α es hes => ?_⟩
  have := isProbabilityMeasure_prodLaw hν
  exact lintegral_prod_momLe ρ (le_max_right _ _) fun θ => (h t n ν hν θ α es hes).mono
    (mul_le_mul_of_nonneg_right (le_max_left _ _) (by positivity))

end TensorEngine.Programs.OuterNG
