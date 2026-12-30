/- The schedule changes only deterministic linear combinations in the
   all-degree row calculus. No bound, sign or monotonicity on the schedule. -/
import TensorEngine.Proofs.AdamNet.GaugeExec
import TensorEngine.Proofs.AdamNet.ProductRows

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet

open GenX

private lemma offset_pl {d t : ℕ} (a : AdamMlp.Cfg) (s : Clock) (η : ℝ)
    (h₂ : 0 < a.β₂) (h₂' : a.β₂ < 1) (hε : 0 < a.ε)
    {g : (Fin d → ℝ) → ℕ → ℝ} (hg : ∀ r < t, Plx fun x => g x r) :
    Plx fun x => s.offset η a (g x) t := by
  induction t with
  | zero => exact plx_const 0
  | succ t ih =>
    simp only [Clock.offset]
    obtain ⟨_, hl⟩ := AdamMlp.adS_plip h₂ h₂' hε (t+1)
    exact ((plx_const _).mul (ih fun r hr => hg r (by omega))).add
      ((plx_const _).mul (AdamMlp.Plx.comp_vec hl (P := fun x j => g x j) fun j => hg j j.isLt))

open private RE.poly_eval from TensorEngine.Proofs.AdamNet.ProductRows

namespace Net

open private plx_cols plx_events pln_pair from TensorEngine.Proofs.AdamNet.ProductRows

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec]
  {net : Net Tag Mat Vec} (hp : net.Poly) (s : Schedule Mat Vec)

include hp

private lemma poly_pass (t : ℕ) (hw : ∀ v, GenPL fun u z => net.vecW s (u,z) v t)
    {e : RE Tag Vec} (he : e.Poly) : GenPL fun u z => net.readW s (u,z) t e := by
  have hm := mom_c (net := net) genPLClass genPL_ev t
  unfold readW ev
  refine RE.poly_eval ?_ hm hw e he
  intro b
  induction h : net.N.rk b using Nat.strong_induction_on generalizing b with
  | _ k ih =>
  have hr := hp.ins b
  rcases hi : net.ins b with ⟨m,e⟩ | ⟨m,e⟩ | e | ⟨e,f⟩
  · simp only [rowVal_of_fwd hi, outputW, hi]
    exact (genPL_mul (genPL_const _) (genPL_col _)).sub (genPL_mul (genPL_const _) (genPL_ev _))
  · simp only [rowVal_of_bwd hi, outputW, hi]
    exact (genPL_mul (genPL_const _) (genPL_col _)).sub (genPL_mul (genPL_const _) (genPL_ev _))
  · simp only [rowVal_of_row hi]
    rw [hi] at hr
    refine RE.poly_eval (fun a => ?_) hm hw e hr
    by_cases ha : net.N.rk a < net.N.rk b
    · simp only [ha, ↓reduceDIte]
      exact ih _ (h ▸ ha) a rfl
    · simp only [ha, ↓reduceDIte]
      exact genPL_const _
  · simp only [rowVal_of_mom hi]
    exact genPL_const _

lemma Poly.readW (t : ℕ) {e : RE Tag Vec} (he : e.Poly) : GenPL fun u z => net.readW s (u,z) t e := by
  refine poly_pass hp s t ?_ he
  clear he e
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro v d u z hu hz
  simp only [vecW_eq]
  refine ((plx_const _).mul (init_c (net := net) genPLClass v d u z hu hz)).sub ((plx_const _).mul ?_)
  refine offset_pl (net.acfg (net.veps v)) _ _ hp.β₂pos hp.β₂lt (hp.veps v)
    (g := fun x => net.gradW s (u x,z x) (u x,z x) (net.vgrad v)) ?_
  intro r hr
  exact AdamMlp.Plx.sum univ (f := fun p x => net.readW s (u x,z x) r ((net.vgrad v).l p) *
    net.readW s (u x,z x) r ((net.vgrad v).r p)) fun p _ =>
      (poly_pass hp s r (ih r hr) (hp.vgrad v p).1 d u z hu hz).mul
        (poly_pass hp s r (ih r hr) (hp.vgrad v p).2 d u z hu hz)

variable {d : ℕ} {u z v w : (Fin d → ℝ) → ℕ → ℝ}

lemma shift_pl (hu : ∀ i, Plx fun x => u x i) (hz : ∀ i, Plx fun x => z x i)
    (hv : ∀ i, Plx fun x => v x i) (hw : ∀ i, Plx fun x => w x i) (k : Mat) (t : ℕ) :
    Plx fun x => net.shiftW s k t (u x,z x) (v x,w x) := by
  refine offset_pl (net.acfg (net.meps k)) (s.mat k) (net.mlr k) hp.β₂pos hp.β₂lt (hp.meps k)
    (g := fun x => net.gradW s (u x,z x) (v x,w x) (net.mgrad k)) ?_
  intro r _
  exact AdamMlp.Plx.sum univ (f := fun p x => net.readW s (u x,z x) r ((net.mgrad k).l p) *
    net.readW s (v x,w x) r ((net.mgrad k).r p)) fun p _ =>
      (hp.readW s r (hp.mgrad k p).1 _ u z hu hz).mul (hp.readW s r (hp.mgrad k p).2 _ v w hv hw)

private lemma pair_pl (hu : ∀ i, Plx fun x => u x i) (hz : ∀ i, Plx fun x => z x i)
    (hv : ∀ i, Plx fun x => v x i) (hw : ∀ i, Plx fun x => w x i) (j : ℕ) :
    Plx fun x => net.pairW s j (u x,z x) (v x,w x) := by
  rcases hl : net.lab j with _ | ⟨a,t⟩
  · simp only [pairW, hl]
    exact plx_const 0
  have h := hp.ins a
  rcases hi : net.ins a with ⟨k,e⟩ | ⟨k,e⟩ | e | ⟨e,f⟩ <;> rw [hi] at h <;> simp only [pairW, hl, hi]
  · exact (shift_pl hp s hu hz hv hw k t).mul (hp.readW s t h _ v w hv hw)
  · exact (shift_pl hp s hv hw hu hz k t).mul (hp.readW s t h _ v w hv hw)
  · exact plx_const _
  · exact (hp.readW s t h.1 _ v w hv hw).mul (hp.readW s t h.2 _ v w hv hw)

private lemma input_pl (j : ℕ) : GenPL fun u z => net.inputW s j (u,z) := by
  rcases hl : net.lab j with _ | ⟨a,t⟩
  · simp only [inputW, hl]
    exact genPL_const _
  have h := hp.ins a
  cases hi : net.ins a <;> rw [hi] at h <;> simp only [inputW, hl, hi]
  · exact hp.readW s t h
  · exact hp.readW s t h
  all_goals exact genPL_const _

lemma Poly.decodeW (T t : ℕ) {e : RE Tag Vec} (he : e.Poly) : Plx (net.decodeW s T t e) :=
  hp.readW s t he _ _ _ (plx_cols plx_coord) (plx_events plx_coord)

theorem Poly.kernelW : Programs.Outer.KernPL Programs.Outer.ordM (net.kernelW s) := by
  intro b
  by_cases h : 0 < Programs.Outer.ordM b
  · simp only [Net.kernelW, dite_eq_left h]
    refine pln_pair ⟨0,h⟩ (fun x y => net.pairW s (b/2) (tape b x) (tape b y)) ?_
    exact pair_pl hp s (plx_cols fun _ => plx_coord _) (plx_events fun _ => plx_coord _)
      (plx_cols fun _ => plx_coord _) (plx_events fun _ => plx_coord _) _
  · obtain ⟨L, p, hl⟩ := (input_pl hp s (b/2) (b+b) (cols b) (events b)
      (plx_cols plx_coord) (plx_events plx_coord)).pl
    simp only [Net.kernelW, dite_eq_right h]
    let R := Fin (b+b) → ℝ
    exact ⟨|L|, p, Limits.PLn.comp_hom (E := R) (f := fun x => net.inputW s (b/2) (tape b x))
      hl (AddMonoidHom.fst R (Fin (Programs.Outer.ordM b) → R)) norm_fst_le⟩

end Net

end TensorEngine.Programs.AdamNet
