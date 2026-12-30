/- Nondegeneracy: the same 2n × 3n matrix maps a trained vector and
   pulls back the output signal. Both groups move on the first step. -/
import TensorEngine.Proofs.AdamTile.Exec

noncomputable section

namespace TensorEngine.Programs.AdamTile.Witness

open AdamNet AttentionAdam

abbrev Tag := Fin 2 ⊕ Fin 3

def net : Rect (fun _ : Unit => 2) (fun _ => 3) Tag (Fin 3) where
  rk := Sum.elim (fun _ => 0) (fun _ => 1)
  ins := Sum.elim (fun a => .fwd () a .vpar) (fun b => .bwd () b fun a => .row (.inl a))
  gain := fun _ => 1
  mgrad := fun _ => ⟨1, fun _ a => .row (.inl a), fun _ => .vpar⟩
  vgrad := fun b => ⟨1, fun _ => .row (.inr b), fun _ => .cst 1⟩
  vinit := fun _ => some 1
  β₁ := 9/10
  β₂ := 19/20
  mlr := fun _ => 1
  meps := fun _ => 3
  vlr := fun _ => 1
  veps := fun _ => 15

theorem admissible : net.WF ∧ net.RegPW ∧ net.Poly := by
  refine ⟨?_, ?_, by norm_num [net], by norm_num [net], ?_⟩
  · rintro (a | b) <;> simp [net, Instr.All, RE.Reads]
  all_goals
    refine ⟨by norm_num [net], by norm_num [net], fun _ => by norm_num [net],
      fun _ => by norm_num [net], ?_, ?_, ?_⟩
    · rintro (a | b) <;> exact fun _ => trivial
    · exact fun _ _ => ⟨fun _ => trivial, fun _ => trivial⟩
    · exact fun _ _ => ⟨trivial, trivial⟩

private abbrev S := Snapshot (fun _ : Unit => 2) (fun _ => 3) (Fin 3) 1

private def y (s : S) (a : Fin 2) := net.reW s.W s.w (.row (.inl a)) 0

private lemma fwd (s : S) (a : Fin 2) :
    y s a = ∑ b : Fin 3, s.W () a b * s.w b 0 := by
  change (net.pass s.W s.w (.inl a)).1 0 = _
  rw [Rect.pass]
  change Ops.linear _ _ _ _ = _
  rw [forward]
  simp only [Ops.linear_apply, Fintype.sum_unique, Nat.cast_one, Real.sqrt_one, div_one, mul_one]
  rw [show net.gain () = 1 from rfl, one_mul]
  refine Finset.sum_congr rfl fun b _ => ?_
  fin_cases a <;> fin_cases b <;> rfl

private lemma bwd (s : S) (b : Fin 3) :
    net.vgradW s b 0 = y s 0 * s.W () 0 b + y s 1 * s.W () 1 b := by
  change (∑ _ : Fin 1, (net.pass s.W s.w (.inr b)).1 0 * 1) / (1 : ℕ) = _
  rw [Fintype.sum_unique, mul_one, Nat.cast_one, div_one, Rect.pass]
  change Ops.linearT _ _ _ _ = _
  rw [transpose]
  simp only [Fin.sum_univ_two, Ops.linearT_apply, Fintype.sum_unique, Nat.cast_one, Real.sqrt_one,
    div_one, mul_one]
  rw [show net.gain () = 1 from rfl, one_mul]
  fin_cases b <;> rfl

private lemma grad (s : S) (a : Fin 2) (b : Fin 3) :
    net.grad s () a b = y s a * s.w b 0 := by
  rw [Rect.grad, Ops.linearWeightVjp_apply]
  rw [show net.gain () = 1 from rfl, Nat.cast_one, Real.sqrt_one, mul_one, div_one, one_mul]
  change (∑ _ : Fin 1, Blocks.flatIn 1 2 (fun i a => net.reW s.W s.w (.row (.inl a)) i) a *
    Blocks.flatIn 1 3 (fun i b => s.w b i) b) = _
  rw [Fintype.sum_unique]
  fin_cases a <;> fin_cases b <;> rfl

def path := net.run (n := 1) (fun _ => ![fun _ => 1, fun _ => 2]) 0

private lemma initial (a : Fin 2) :
    y (path 0) a = ![3, 6] a := by
  rw [fwd, Fin.sum_univ_three]
  fin_cases a <;> norm_num [path, Rect.run, Snapshot.W, Snapshot.w, Rect.init, matrixInit, net]

private lemma moved (b : Fin 3) :
    (path 1).W () 0 b = 1/2 ∧ (path 1).w b 0 = 1/2 := by
  have hm : net.grad (path 0) () 0 b = 3 := by
    rw [grad, initial]
    change (3 : ℝ) * 1 = 3
    ring
  have hv : net.vgradW (path 0) b 0 = 15 := by
    rw [bwd, initial, initial]
    change (3 : ℝ) * 1 + 6 * 2 = 15
    ring
  change (net.step 0 (path 0)).W () 0 b = _ ∧ (net.step 0 (path 0)).w b 0 = _
  simp only [Snapshot.W, Snapshot.w, Rect.step, matrixStep, hm, hv]
  have h9 : Real.sqrt 9 = 3 := (Real.sqrt_eq_iff_eq_sq (by norm_num) (by norm_num)).2 (by norm_num)
  have h225 : Real.sqrt 225 = 15 := (Real.sqrt_eq_iff_eq_sq (by norm_num) (by norm_num)).2 (by norm_num)
  norm_num [path, Rect.run, Rect.init, matrixInit, Training.adamUpd, Rect.cfg, net, h9, h225]

/-- At square width 1 the true dense VJP changes from 3 to 3/8.
    Its second step accumulates *both* gradients in both EMAs. -/
theorem history :
    net.grad (path 0) () 0 0 = 3 ∧ net.grad (path 1) () 0 0 = 3/8 ∧
    ((path 2).mat ()).first 0 0 = 123/400 ∧ ((path 2).mat ()).second 0 0 = 2781/6400 := by
  have h₀ : net.grad (path 0) () 0 0 = 3 := by
    rw [grad, initial]
    change (3 : ℝ) * 1 = 3
    ring
  have h₁ : net.grad (path 1) () 0 0 = 3/8 := by
    rw [grad, fwd, Fin.sum_univ_three]
    norm_num [(moved _).1, (moved _).2]
  refine ⟨h₀, h₁, ?_⟩
  change ((net.step 1 (path 1)).mat ()).first 0 0 = _ ∧ ((net.step 1 (path 1)).mat ()).second 0 0 = _
  simp only [Rect.step, matrixStep, h₁]
  rw [show path 1 = net.step 0 (path 0) from rfl]
  simp only [Rect.step, matrixStep, h₀]
  norm_num [Rect.cfg, path, Rect.run, Rect.init, matrixInit, net]

end TensorEngine.Programs.AdamTile.Witness
