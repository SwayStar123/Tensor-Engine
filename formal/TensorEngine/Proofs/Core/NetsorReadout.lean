/- The limit readout moments of a compiled program are zero: a readout row is an initial vector, free of the forward
   chain, so E[u_r x̃] = 0 (`Prog.mstar_y`); and with them the loss gradient the backward pass is seeded with is ℓ'(0)
   (`Prog.seed_row`), a linear form of the readout rows. The positivity of a backward G-var reads this. -/
import TensorEngine.Proofs.Core.NetsorPivots
import TensorEngine.Proofs.Core.NetsorRowGrowth
import TensorEngine.Proofs.Programs.NonSmooth.Dir

open MeasureTheory

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Programs TensorEngine.Programs.GenX TensorEngine.Programs.GenX.NonSmooth
  TensorEngine.Programs.GenX.ParamControlled

variable {p : Prog} {μ : Model}

/-- The input maps of a tape, read at its limit moments, have polynomial growth (no kink premise: growth and
    measurability hold for every term). -/
theorem Tape.phiPB {t : Tape} (hℓ : Continuous fun q : Fin μ.dOut → ℝ => μ.loss q) :
    PhiPB (t.denote μ).mat (t.denote μ).tr (t.denote μ).σ (t.denote μ).φ (t.denote μ).ψ (t.denote μ).K := by
  intro a _
  rcases h : t.stages[a]? with _ | s
  · simpa [Tape.denote, h] using PB.const (m := a) 0
  · cases s with
    | gvar m tr sc e =>
      obtain ⟨hm, ⟨δ, hδ, C, q, hC, hb⟩, -⟩ :=
        e.regular μ hℓ (fun b : Fin a => momStar (t.denote μ).mat (t.denote μ).tr (t.denote μ).σ (t.denote μ).φ
          (t.denote μ).ψ (t.denote μ).K b) 0 (k := a)
      have key : ∀ m u, (t.denote μ).φ a m u = e.eval μ (coord u) (coord m) 0 := fun m u => by
        simp only [Tape.denote, h]
      simp only [key]
      exact ⟨hm.comp (measurable_const.prodMk measurable_id), C, q, hC, fun u => hb _ u (by simp [hδ.le])⟩
    | vec m => simpa [Tape.denote, h] using PB.const (m := a) 1
    | mom m e => simpa [Tape.denote, h] using PB.const (m := a) 0

/-- An initial vector's coordinate of the limit row at any later horizon is its own Gaussian coordinate. -/
theorem Prog.coord_zG_vec (hU : p.unshared = true) {a i : ℕ} (hi : i < p.vectors μ) (hz : p.zeroVec i = false)
    (hia : i < a) (ξ : Fin a → ℝ) :
    coord (zG (p.denote p.zeroVec μ).mat (p.denote p.zeroVec μ).tr (p.denote p.zeroVec μ).σ (p.denote p.zeroVec μ).φ a ((p.denote p.zeroVec μ).star a) ξ) i =
      ξ ⟨i, hia⟩ := by
  have hf := Prog.fresh (μ := μ) hU (s := i) (by omega) (Or.inl hi)
  simp only [coord, hia, dite_true]
  refine zG_first_unit _ _ _ _ _ (K := (p.denote p.zeroVec μ).K) (fun s hs => hf s hs)
    (fun t ht h => hf t ht ((cls_eq_iff _ _).1 h).1) (fun m v => ?_) hia ξ
  obtain ⟨h1, h2⟩ := Prog.vec_stage (μ := μ) hi hz
  rw [h1, h2, one_mul]

theorem PB.comp_bdd {m : ℕ} {f : (Fin m → ℝ) → ℝ} (hf : PB f) {F : ℝ → ℝ} (hF : Continuous F) {C : ℝ}
    (hb : ∀ y, |F y| ≤ C) : PB fun ξ => F (f ξ) :=
  ⟨hF.measurable.comp hf.1, |C| + 1, 0, by positivity, fun ξ => by
    simpa using (hb (f ξ)).trans ((le_abs_self C).trans (by linarith))⟩

/-- A readout-free, VJP-free row has polynomial growth and does not read a coordinate its leaves do not. -/
theorem Prog.eval_rd (p : Prog) (μ : Model) {a : ℕ} (U : (Fin a → ℝ) → ℕ → ℝ) (m : ℕ → ℝ) (r : ℕ) (j : Fin a)
    (gb nv : ℕ)
    (hU : ∀ i, (i < nv ∨ ∃ j' < gb, p.gStage μ.dOut j' = i) → PB fun ξ => U ξ i)
    (hI : ∀ i, (i < nv ∨ ∃ j' < gb, p.gStage μ.dOut j' = i) → ∀ ξ x, U (Function.update ξ j x) i = U ξ i) :
    ∀ e : Expr, e.Below gb nv false → e.vjpFree = true →
      PB (fun ξ => (p.lower μ.dOut e).eval μ (U ξ) m r) ∧
        ∀ ξ x, (p.lower μ.dOut e).eval μ (U (Function.update ξ j x)) m r = (p.lower μ.dOut e).eval μ (U ξ) m r
  | .g j', h, _ => by
    have h' : j' < gb := h
    simpa [Prog.lower, Term.eval] using ⟨hU _ (Or.inr ⟨j', h', rfl⟩), hI _ (Or.inr ⟨j', h', rfl⟩)⟩
  | .v i, h, _ => by
    have h' : i < nv := h
    simpa [Prog.lower, Term.eval] using ⟨hU _ (Or.inl h'), hI _ (Or.inl h')⟩
  | .c q, _, _ => by simpa [Prog.lower, Term.eval] using PB.const (m := a) (μ.κ q)
  | .lit q, _, _ => by simpa [Prog.lower, Term.eval] using PB.const (m := a) (q : ℝ)
  | .mom b, _, _ => by simpa [Prog.lower, Term.eval] using PB.const (m := a) (m (p.gStage μ.dOut b))
  | .map f e, h, hv => by
    obtain ⟨h1, h2⟩ := Prog.eval_rd p μ U m r j gb nv hU hI e h (by simpa [Expr.vjpFree, Expr.fold] using hv)
    refine ⟨?_, fun ξ x => ?_⟩
    · obtain ⟨C, hC⟩ := f.fn_abs
      simpa only [Prog.lower, Term.eval] using PB.comp_bdd h1 f.fn_continuous hC
    · simp only [Prog.lower, Term.eval, h2]
  | .act k e, h, hv => by
    obtain ⟨h1, h2⟩ := Prog.eval_rd p μ U m r j gb nv hU hI e h (by simpa [Expr.vjpFree, Expr.fold] using hv)
    refine ⟨?_, fun ξ x => ?_⟩
    · simpa only [Prog.lower, Term.eval] using h1.comp_fn k.fn_continuous k.fn_abs
    · simp only [Prog.lower, Term.eval, h2]
  | .add x y, h, hv => by
    simp only [Expr.vjpFree, Expr.fold, Bool.and_eq_true] at hv
    obtain ⟨h1, h2⟩ := Prog.eval_rd p μ U m r j gb nv hU hI x h.1 hv.1
    obtain ⟨h3, h4⟩ := Prog.eval_rd p μ U m r j gb nv hU hI y h.2 hv.2
    refine ⟨?_, fun ξ x' => ?_⟩
    · simpa only [Prog.lower, Term.eval] using h1.add h3
    · simp only [Prog.lower, Term.eval, h2, h4]
  | .mul x y, h, hv => by
    simp only [Expr.vjpFree, Expr.fold, Bool.and_eq_true] at hv
    obtain ⟨h1, h2⟩ := Prog.eval_rd p μ U m r j gb nv hU hI x h.1 hv.1
    obtain ⟨h3, h4⟩ := Prog.eval_rd p μ U m r j gb nv hU hI y h.2 hv.2
    refine ⟨?_, fun ξ x' => ?_⟩
    · simpa only [Prog.lower, Term.eval] using h1.mul h3
    · simp only [Prog.lower, Term.eval, h2, h4]
  | .vjp .., _, hv => by simp [Expr.vjpFree, Expr.fold] at hv
  | .seed, h, _ => by simp [Expr.Below] at h

/-- A readout moment is zero: the readout row is a free initial vector and the readout reads only the forward chain. -/
theorem Prog.mstar_y (hU : p.unshared = true) (hg : p.Good)
    (hv : p.readout.vjpFree = true) {r : ℕ} (hr : r < μ.dOut) :
    (p.denote p.zeroVec μ).mstar (p.yStage μ.dOut r) = 0 := by
  set b := p.yStage μ.dOut r with hb
  have hF := Prog.unshared_forward hU
  have h1 : p.vectors μ + p.forward ≤ b := by simp only [hb, Prog.yStage, Prog.vectors]; omega
  have h2 : b < p.vectors μ + p.forward + μ.dOut := by simp only [hb, Prog.yStage, Prog.vectors]; omega
  have hvr : p.vecs.length + r < b := by simp only [hb, Prog.yStage]; omega
  have hmom := Prog.mom_stage_eq (μ := μ) hF h1 h2
  have hψ : ∀ (m u : Fin b → ℝ), (p.denote p.zeroVec μ).ψ b m u =
      coord u (p.vecs.length + r) * (p.lower μ.dOut p.readout).eval μ (coord u) (coord m) 0 := by
    intro m u
    simp only [Prog.denote, Tape.denote]
    rw [hmom]
    have : b - p.vectors μ - p.forward = r := by simp only [hb, Prog.yStage, Prog.vectors]; omega
    simp only [this, Term.eval, Prog.lower]
  set θ := thetaStarG (p.denote p.zeroVec μ).mat (p.denote p.zeroVec μ).tr (p.denote p.zeroVec μ).σ (p.denote p.zeroVec μ).φ (p.denote p.zeroVec μ).ψ
    (p.denote p.zeroVec μ).K b with hθ
  set j : Fin b := ⟨p.vecs.length + r, hvr⟩
  have hread : ∀ i, (i < p.vecs.length ∨ ∃ j' < p.forward, p.gStage μ.dOut j' = i) →
      i < p.vectors μ + p.forward ∧ i < b ∧ i ≠ p.vecs.length + r := by
    intro i hi
    rcases hi with hi | ⟨j', hj', rfl⟩
    · simp only [hb, Prog.yStage, Prog.vectors]
      omega
    · simp only [hb, Prog.yStage, Prog.vectors, Prog.gStage, if_pos hj']
      omega
  have hco : ∀ i (h : i < p.vecs.length ∨ ∃ j' < p.forward, p.gStage μ.dOut j' = i) (ξ : Fin b → ℝ),
      coord (zG (p.denote p.zeroVec μ).mat (p.denote p.zeroVec μ).tr (p.denote p.zeroVec μ).σ (p.denote p.zeroVec μ).φ b θ ξ) i =
        pg θ 0 i i * ξ ⟨i, (hread i h).2.1⟩ := fun i h ξ =>
    by
      rw [Spec.coord_zG _ (Prog.fresh hU (hread i h).1 (Prog.plain_isG hg (hread i h).1)) b θ ξ]
      simp only [coord, (hread i h).2.1, dite_true]
  obtain ⟨hpb, hind⟩ := Prog.eval_rd p μ
    (fun ξ => coord (zG (p.denote p.zeroVec μ).mat (p.denote p.zeroVec μ).tr (p.denote p.zeroVec μ).σ (p.denote p.zeroVec μ).φ b θ ξ))
    (coord fun c : Fin b => pg θ 4 c c) 0 j p.forward p.vecs.length
    (fun i h => by
      simp only [hco i h]
      exact (PB.const _).mul (PB.coord _))
    (fun i h ξ x => by
      simp only [hco i h]
      rw [Function.update_of_ne (fun e => (hread i h).2.2 (congrArg Fin.val e))])
    p.readout hg.readout hv
  show ∫ ξ, (p.denote p.zeroVec μ).ψ b (fun c : Fin b => pg θ 4 c c) (zG (p.denote p.zeroVec μ).mat (p.denote p.zeroVec μ).tr (p.denote p.zeroVec μ).σ
    (p.denote p.zeroVec μ).φ b θ ξ) ∂(stdPi b) = 0
  have hint : ∀ ξ : Fin b → ℝ, (p.denote p.zeroVec μ).ψ b (fun c : Fin b => pg θ 4 c c)
      (zG (p.denote p.zeroVec μ).mat (p.denote p.zeroVec μ).tr (p.denote p.zeroVec μ).σ (p.denote p.zeroVec μ).φ b θ ξ) = ξ j *
      (p.lower μ.dOut p.readout).eval μ (coord (zG (p.denote p.zeroVec μ).mat (p.denote p.zeroVec μ).tr (p.denote p.zeroVec μ).σ
        (p.denote p.zeroVec μ).φ b θ ξ)) (coord fun c : Fin b => pg θ 4 c c) 0 := by
    intro ξ
    rw [hψ]
    congr 1
    exact Prog.coord_zG_vec hU (by simp only [Prog.vectors]; omega) (p.zeroVec_ge (by omega)) hvr ξ
  simp_rw [hint]
  exact integral_coord_mul_eq_zero_pb j hpb fun ξ x => hind ξ x

end TensorEngine.Core.Netsor
