/- TP4b Lemmas 4.9.2-3 [TP4b:5460-5498] for Def 2.6.1 programs with Avg feedback, initial scalars held fixed (9a#27):
   every fed-back scalar is a `ScalarInputs` family of the initial scalars (`history_scalarInputs`), so its entry
   partials gain 1/n and every smooth function of rows and scalars has width-uniform partial moments. -/
import TensorEngine.Proofs.Programs.OuterNG.Interleaved
import TensorEngine.Proofs.Programs.OuterNG.Partials

open MeasureTheory
open scoped ContDiff

noncomputable section

namespace TensorEngine.Programs.OuterNG

open OuterAS Univ

variable {M V d r a b : ℕ}

/-- Each Avg of a smooth history reads the earlier scalars on the same draw and keeps them tame with the gain. -/
theorem history_scalarInputs (H : ScalarHistory M V d r) (hH : H.Smooth) (m : ℕ → ℝ) :
    ScalarInputs m (fun a n (_ : Unit) c (W : Idx ((M + 1) + V) n → ℝ) => H.eval (readDraw W) c a) := by
  induction H with
  | inputs => exact scalarInputs_coord m
  | @avg r K H P i ih =>
    have hS := ih hH.1
    obtain ⟨hy, hg⟩ := readout_partials P.encoded hH.2 (polySmooth_coord i) hS
    simp only [avg_readDraw] at hy hg
    refine ⟨fun j => ?_, fun j => ?_⟩ <;> cases j using Fin.cases <;>
      simp only [ScalarHistory.eval, Fin.cons_zero, Fin.cons_succ]
    · exact hy
    · exact hS.values _
    · exact hg
    · exact hS.gain _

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
    included, initial scalars c held fixed (9a#27). Entries `Idx ((M + 1) + V) n` are the matrices and the blocks
    encoding the initial vectors (`readDraw`); `spd` takes √n ∂/∂W̃ (∂/∂W for variance-1/n entries); total derivatives
    through the fed-back scalars. Every moment of an order-≤ R jet is O(1), and O(n^-q) when nonempty, uniformly in
    n, the entries, every class-m entry law, and polynomially in c. -/
theorem nexort_scalar_partials (N : Nexort M V d a b) (hS : N.Smooth) (m : ℕ → ℝ) (i : Fin b) (R q : ℕ) :
    ∃ (C : ℝ) (D : ℕ), ∀ n (ν : Idx ((M + 1) + V) n → Measure ℝ), (∀ e, InClass m (ν e)) →
      ∀ (c : Fin d → ℝ) (es : List (Idx ((M + 1) + V) n)), es.length ≤ R →
        MomLe (prodLaw ν) (spd es (fun W => (N.exec (readDraw W) c).2 i)) q (C * (1 + ‖c‖) ^ D) ∧
        ∀ e, MomLe (prodLaw ν) (spd (e :: es) (fun W => (N.exec (readDraw W) c).2 i)) q
          (C * (1 + ‖c‖) ^ D / (n : ℝ) ^ q) := by
  have hI := history_scalarInputs (N.hist hS.pl) (N.hist_smooth hS hS.pl) m
  obtain ⟨C₁, D₁, h₁⟩ := (hI.values i).moments [] R q
  obtain ⟨C₂, D₂, h₂⟩ := (hI.gain i).moments [] R q
  let C := max |C₁| |C₂|
  have hC : 0 ≤ C := (abs_nonneg C₁).trans (le_max_left _ _)
  refine ⟨C, max D₁ D₂, fun n ν hν c es hes => ?_⟩
  have hx : (fun W : Idx ((M + 1) + V) n → ℝ => (N.exec (readDraw W) c).2 i) =
      fun W => (N.hist hS.pl).eval (readDraw W) c i :=
    funext fun W => congrFun (Nexort.compile_exec N hS.pl (readDraw W) c).1 i
  rw [hx]
  refine ⟨(h₁ n () c ν hν es hes).mono (scalarEnvelope_mono c ((le_abs_self C₁).trans (le_max_left _ _)) hC
    (le_max_left _ _)), fun e => ?_⟩
  have hG : ContDiff ℝ ∞ (fun W => (n : ℝ) * dir e (fun V => (N.hist hS.pl).eval (readDraw V) c i) W) :=
    ((hI.gain i).smooth n e).comp (contDiff_const.prodMk contDiff_id)
  refine (momLe_of_gain hG (h₂ n e c ν hν es hes)).mono (div_le_div_of_nonneg_right ?_ (by positivity))
  exact scalarEnvelope_mono c ((le_abs_self C₂).trans (le_max_right _ _)) hC (le_max_right _ _)

/-- Lemma 4.9.3 with initial scalars θ independent of the draw (any law ρ): the bounds pass through E(1 + ‖θ‖)^D,
    the dependence on the initial scalars through finitely many moments of nongaussian_tp Def J.1, item 3c
    (TP4b: Defn I.1). -/
theorem nexort_scalar_partials_random (N : Nexort M V d a b) (hS : N.Smooth) (m : ℕ → ℝ) (i : Fin b) (R q : ℕ) :
    ∃ (C : ℝ) (D : ℕ), ∀ n (ν : Idx ((M + 1) + V) n → Measure ℝ), (∀ e, InClass m (ν e)) →
      ∀ (ρ : Measure (Fin d → ℝ)) (es : List (Idx ((M + 1) + V) n)), es.length ≤ R →
        ∫⁻ z, ENNReal.ofReal (|spd es (fun W => (N.exec (readDraw W) z.1).2 i) z.2| ^ q) ∂ρ.prod (prodLaw ν) ≤
            ENNReal.ofReal C * ∫⁻ θ, ENNReal.ofReal ((1 + ‖θ‖) ^ D) ∂ρ ∧
        ∀ e, ∫⁻ z, ENNReal.ofReal (|spd (e :: es) (fun W => (N.exec (readDraw W) z.1).2 i) z.2| ^ q)
            ∂ρ.prod (prodLaw ν) ≤ ENNReal.ofReal (C / (n : ℝ) ^ q) * ∫⁻ θ, ENNReal.ofReal ((1 + ‖θ‖) ^ D) ∂ρ := by
  obtain ⟨C, D, h⟩ := nexort_scalar_partials N hS m i R q
  refine ⟨max C 0, D, fun n ν hν ρ es hes => ?_⟩
  have := isProbabilityMeasure_prodLaw hν
  have key {G : (Fin d → ℝ) → (Idx ((M + 1) + V) n → ℝ) → ℝ} {B : ℝ} (hB : 0 ≤ B)
      (hG : ∀ θ, MomLe (prodLaw ν) (G θ) q (B * (1 + ‖θ‖) ^ D)) :
      ∫⁻ z, ENNReal.ofReal (|G z.1 z.2| ^ q) ∂ρ.prod (prodLaw ν) ≤
        ENNReal.ofReal B * ∫⁻ θ, ENNReal.ofReal ((1 + ‖θ‖) ^ D) ∂ρ := by
    refine (lintegral_prod_le _).trans ?_
    rw [← lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
    refine lintegral_mono fun θ => ?_
    rw [← ofReal_integral_eq_lintegral_ofReal (hG θ).1 (ae_of_all _ fun W => by positivity),
      ← ENNReal.ofReal_mul hB]
    exact ENNReal.ofReal_le_ofReal (hG θ).2
  have hp (θ : Fin d → ℝ) : (0 : ℝ) ≤ (1 + ‖θ‖) ^ D := by positivity
  let G (l : List (Idx ((M + 1) + V) n)) (θ : Fin d → ℝ) := spd l (fun W => (N.exec (readDraw W) θ).2 i)
  refine ⟨key (G := G es) (le_max_right _ _) fun θ => (h n ν hν θ es hes).1.mono
    (mul_le_mul_of_nonneg_right (le_max_left _ _) (hp θ)), fun e => ?_⟩
  refine key (G := G (e :: es)) (div_nonneg (le_max_right _ _) (by positivity)) fun θ =>
    ((h n ν hν θ es hes).2 e).mono ?_
  rw [div_mul_eq_mul_div]
  exact div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right (le_max_left _ _) (hp θ)) (by positivity)

/-- **Lemma 4.9.2** [TP4b:5460-5474] for a polynomially smooth Def 2.6.1 program with Avg feedback, initial scalars
    held fixed: a polynomially smooth ψ of r rows (any multi-index α, diagonals included) and all scalars has every
    moment of every order-≤ R jet O(1), uniformly in n, α, the entries and every class-m entry law, polynomially
    in c. -/
theorem nexort_vector_partials (N : Nexort M V d a b) (hS : N.Smooth) {ψ : (Fin (r * a + b) → ℝ) → ℝ}
    (hψ : PolySmooth ψ) (m : ℕ → ℝ) (R q : ℕ) :
    ∃ (C : ℝ) (D : ℕ), ∀ n (ν : Idx ((M + 1) + V) n → Measure ℝ), (∀ e, InClass m (ν e)) →
      ∀ (c : Fin d → ℝ) (α : Fin r → Fin n) (es : List (Idx ((M + 1) + V) n)), es.length ≤ R →
        MomLe (prodLaw ν) (spd es (fun W =>
          ψ (outerArg (fun t => (N.exec (readDraw W) c).1 (α t)) (N.exec (readDraw W) c).2))) q
          (C * (1 + ‖c‖) ^ D) := by
  let h := hS.pl
  let S := fun (s : Fin b) n (_ : Unit) c (W : Idx ((M + 1) + V) n → ℝ) => (N.hist h).eval (readDraw W) c s
  have hI : ScalarInputs m S := history_scalarInputs (N.hist h) (N.hist_smooth hS h) m
  let row (j : Fin (a + a)) : ScalarFamily ((M + 1) + V) d Fin := fun n i c W =>
    (N.prog h).encoded.rows a (fun s => S s n () c W) n W i j
  have hrow (j : Fin (a + a)) : RowRegular m (row j) := regular_prefix _ a (N.prog_smooth hS h) hI j
  let Φ (k : Fin (r * a + b)) : ScalarFamily ((M + 1) + V) d (fun n => Fin r → Fin n) := fun n α c W =>
    outerArg (fun t j => row (N.col j) n (α t) c W) (fun s => S s n () c W) k
  have hΦ (k : Fin (r * a + b)) : ParamTame m (Φ k) := by
    induction k using Fin.addCases with
    | left t =>
      let slot := finProdFinEquiv.symm t
      simpa only [Φ, outerArg, Fin.append_left] using
        (hrow (N.col slot.2)).values.reindex fun n (α : Fin r → Fin n) => α slot.1
    | right s => simpa only [Φ, outerArg, Fin.append_right] using (hI.values s).reindex fun _ _ => ()
  obtain ⟨C, D, hC⟩ := (paramTame_comp hψ Φ hΦ).moments [] R q
  refine ⟨C, D, fun n ν hν c α es hes => ?_⟩
  have hx : (fun W : Idx ((M + 1) + V) n → ℝ =>
      ψ (outerArg (fun t => (N.exec (readDraw W) c).1 (α t)) (N.exec (readDraw W) c).2)) =
      fun W => ψ (fun k => Φ k n α c W) := by
    funext W
    obtain ⟨hs, hv⟩ := Nexort.compile_exec N h (readDraw W) c
    rw [hs, hv]
    congr 2
    funext t j
    exact congrFun (congrFun (rows_of_completion (N.prog h) ⟨fun _ => rfl, rfl⟩ a _).symm (α t)) (N.col j)
  rw [hx]
  exact hC n α c ν hν es hes

end TensorEngine.Programs.OuterNG
