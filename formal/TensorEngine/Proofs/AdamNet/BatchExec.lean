/- The multiplexed program has exactly the trainer's parameters and
   histories after projection. The statement is pathwise, not an LLN. -/
import TensorEngine.Proofs.AdamNet.Batch
import TensorEngine.Proofs.AdamNet.GaugeTransport

noncomputable section

namespace TensorEngine.Programs.AdamNet.Batch
open AttentionAdam

variable {T n : ℕ} {Tag Mat Vec : Type} [Fintype Tag] (B : Batch T Tag Mat Vec)

def project (S : State Mat (Vec ⊕ Time T) n) : State Mat Vec n :=
  ⟨S.mat, fun v => S.vec (.inl v)⟩

section Pass

variable (S : State Mat (Vec ⊕ Time T) n) (d : Time T)

/-- Inactive panels make no contribution to the active one. They may
    also be observed on the current weights, e.g. as held-out probes. -/
theorem pass_copy (a : Tag) :
    B.union.reW S.W S.w (.row (d,a)) = (B.panel d).reW S.W (project S).w (.row a) ∧
    B.union.momW S.W S.w (d,a) = (B.panel d).momW S.W (project S).w a := by
  induction ha : (B.panel d).N.rk a using Nat.strong_induction_on generalizing a with
  | h k ih =>
    have he (e : RE Tag Vec) (hr : e.Reads (fun b => (B.panel d).N.rk b < (B.panel d).N.rk a)) :
        B.union.reW S.W S.w (copy d e) = (B.panel d).reW S.W (project S).w e := by
      funext i
      unfold Net.reW Net.ev
      rw [copy_eval]
      exact RE.eval_congr _ (fun b hb => congrFun (ih _ (ha ▸ hb) b rfl).1 i)
        (fun b hb => (ih _ (ha ▸ hb) b rfl).2) _ hr
    have hr := B.wf d a
    have hu : B.union.ins (d,a) = line d ((B.panel d).ins a) := rfl
    cases h : (B.panel d).ins a <;> rw [h] at hr hu <;> simp only [line] at hu
    · rw [Net.reW_row_fwd _ _ B.union_wf hu, Net.reW_row_fwd _ _ (B.wf d) h, he _ hr]
      simp only [Net.momW, Net.pass_fwd B.union_wf _ _ hu, Net.pass_fwd (B.wf d) _ _ h, and_self]
    · rw [Net.reW_row_bwd _ _ B.union_wf hu, Net.reW_row_bwd _ _ (B.wf d) h, he _ hr]
      simp only [Net.momW, Net.pass_bwd B.union_wf _ _ hu, Net.pass_bwd (B.wf d) _ _ h, and_self]
    · constructor
      · funext i
        rw [Net.reW_row_row _ _ B.union_wf hu, Net.reW_row_row _ _ (B.wf d) h, he _ hr]
      · simp only [Net.momW, Net.pass_row _ _ hu, Net.pass_row _ _ h]
    · constructor
      · funext i
        simp only [Net.reW, Net.ev, RE.eval, Net.rowVal_of_mom hu, Net.rowVal_of_mom h]
      · rw [Net.momW_mom _ _ B.union_wf hu, Net.momW_mom _ _ (B.wf d) h, he _ hr.1, he _ hr.2]

theorem read_copy (e : RE Tag Vec) :
    B.union.reW S.W S.w (copy d e) = (B.panel d).reW S.W (project S).w e := by
  funext i
  simp only [Net.reW, Net.ev, copy_eval]
  exact RE.eval_congr (P := fun _ => True) _ (fun a _ => congrFun (B.pass_copy S d a).1 i)
    (fun a _ => (B.pass_copy S d a).2) e (RE.reads_true e)

theorem gather_eq (g : Time T → Outer Tag Vec) (i j : Fin n)
    (h : ∀ a, S.w (.inr a) i = if d.val ≤ a.val then 1 else 0) :
    (∑ p, B.union.reW S.W S.w ((gather g).l p) i * B.union.reW S.W S.w ((gather g).r p) j) =
    ∑ p, (B.panel d).reW S.W (project S).w ((g d).l p) i *
      (B.panel d).reW S.W (project S).w ((g d).r p) j := by
  let f (z : Σ a, Fin (g a).P) :=
    B.union.reW S.W S.w ((mask z.1).prod (copy z.1 ((g z.1).l z.2))) i *
    B.union.reW S.W S.w (copy z.1 ((g z.1).r z.2)) j
  change (∑ p, f (slots g p)) = _
  rw [(slots g).sum_comp f, Fintype.sum_sigma, Finset.sum_eq_single d]
  · refine Finset.sum_congr rfl fun p _ => ?_
    dsimp only [f]
    rw [B.read_copy, ← B.read_copy S d ((g d).l p)]
    simp only [Net.reW, Net.ev, RE.eval_prod, mask_eval (Tag := Tag) _ d.val _ _ (fun v => S.w v i) h, ↓reduceIte, one_mul]
  · intro a _ hne
    refine Finset.sum_eq_zero fun p _ => ?_
    have hn : a.val ≠ d.val := fun e => hne (Fin.ext e)
    simp only [f, Net.reW, Net.ev, RE.eval_prod, mask_eval (Tag := Tag) _ d.val _ _ (fun v => S.w v i) h, hn, ↓reduceIte, zero_mul]
  · simp

end Pass

variable (s : Schedule Mat Vec)

def clocks (T : ℕ) : Schedule Mat (Vec ⊕ Time T) :=
  ⟨s.mat, Sum.elim s.vec (fun d => ⟨fun _ => 1, fun t => if d.val = t then 1 else 0⟩)⟩

variable (W : Mat → Fin n → Fin n → ℝ) (v : Vec → Fin n → ℝ)

def runW : ℕ → State Mat Vec n
  | 0 => (B.panel 0).init W v
  | t+1 => (B.panel (index T t)).stepW s t (runW t)

variable (P : Gauge Mat Vec)

def rawRun : ℕ → State Mat Vec n
  | 0 => (B.panel 0).rawRun P s W v 0
  | t+1 => (B.panel (index T t)).rawStep P s t (rawRun t)

variable (z : Vec ⊕ Time T → Fin n → ℝ)

theorem register (a : Time T) (t : ℕ) :
    (B.union.runW (clocks s T) W z t).vec (.inr a) =
      matrixInit (fun _ _ => if t ≤ a.val then 1 else 0) := by
  induction t with
  | zero => simp [Net.runW, Net.init, Net.initVec, union]
  | succ t ih =>
    rw [Net.runW]
    have hz (i : Fin n) : ∀ (S : State Mat (Vec ⊕ Time T) n),
        B.union.vOuterW S.W S.w (.inr a) i = 0 := by
      intro S
      exact Finset.sum_eq_zero fun p _ => Fin.elim0 p
    simp only [Net.stepW, ih, hz]
    simp only [adamW, matrixInit, matrixStep, Training.adamUpd, Pi.zero_apply,
      zero_div, mul_zero, add_zero, sub_zero, Clock.keep, union, clocks, Sum.elim_inr, one_mul]
    congr 1
    funext i j
    split_ifs <;> first | omega | norm_num

/-- Exact execution, including both EMAs. Auxiliary init draws are ignored. -/
theorem run_eq {t : ℕ} (ht : t ≤ T) :
    project (B.union.runW (clocks s T) W z t) = B.runW s W (fun v => z (.inl v)) t := by
  induction t with
  | zero => rfl
  | succ t ih =>
    let S := B.union.runW (clocks s T) W z t
    let d := index T t
    have hd : d.val = t := min_eq_left (by omega)
    have h (i : Fin n) (a : Time T) : S.w (.inr a) i = if d.val ≤ a.val then 1 else 0 := by
      rw [hd, State.w, show S.vec _ = _ from B.register s W z a t]
      rfl
    have hm (k : Mat) (i j : Fin n) :
        B.union.mOuterW S.W S.w k i j = (B.panel d).mOuterW S.W (project S).w k i j :=
      B.gather_eq S d (fun a => (B.panel a).mgrad k) i j (h i)
    have hv (k : Vec) (i : Fin n) :
        B.union.vOuterW S.W S.w (.inl k) i = (B.panel d).vOuterW S.W (project S).w k i :=
      B.gather_eq S d (fun a => (B.panel a).vgrad k) i i (h i)
    obtain ⟨h₁,h₂,hl,hv',he,hf,_⟩ := B.shared d
    rw [Net.runW, runW, ← ih (by omega)]
    change project (B.union.stepW _ t S) = (B.panel d).stepW _ t (project S)
    refine congrArg₂ State.mk (funext fun k => ?_) (funext fun k => ?_)
    · simp only [Net.stepW, Net.acfg, hm, h₁, h₂, hl, he]
      rfl
    · simp only [Net.stepW, Net.acfg, hv, h₁, h₂, hv', hf]
      rfl

open private Gauge.scaled_step from TensorEngine.Proofs.AdamNet.GaugeTransport

theorem gauge_transport (hn : 0 < n) (hf : P.Fits) (t : ℕ) :
    B.rawRun s W v P t = P.stored (B.runW s W v t) := by
  induction t with
  | zero => exact Net.gauge_transport _ _ _ _ _ hn hf 0
  | succ t ih =>
    rw [rawRun, ih, runW]
    let S := B.runW s W v t
    let N := B.panel (index T t)
    obtain ⟨hW, hw⟩ := P.views hn hf S
    unfold Net.rawStep Net.rawMatGrad Net.rawVecGrad
    rw [hW, hw]
    refine congrArg₂ State.mk (funext fun k => ?_) (funext fun u => ?_)
    · have h := Gauge.scaled_step (N.acfg (N.meps k)) (s.mat k) (N.mlr k) (1/2) (1/2)
        (P.mat k) hn (hf.mat k) t (N.mOuterW S.W S.w k) (S.mat k)
      rw [← Real.sqrt_eq_rpow] at h
      exact h
    · have h := Gauge.scaled_step (N.acfg (N.veps u)) (s.vec u) (N.vlr u) 0 (P.divisor u)
        (P.vec u) hn (hf.vec u) t (fun i _ => N.vOuterW S.W S.w u i) (S.vec u)
      simp only [Real.rpow_zero, mul_one, div_one] at h
      exact h

def units (T : ℕ) : Gauge Mat (Vec ⊕ Time T) :=
  ⟨P.mat, Sum.elim P.vec (fun _ => ⟨⟨0,0,0,-1,0⟩,1,one_pos⟩), Sum.elim P.divisor (fun _ => 0)⟩

theorem units_fit (hf : P.Fits) : (units P T).Fits := by
  refine ⟨hf.mat, ?_⟩
  rintro (v|d)
  · exact hf.vec v
  simp [units, Powers.Fits]

theorem raw_eq (hn : 0 < n) (hf : P.Fits) {t : ℕ} (ht : t ≤ T) :
    project (B.union.rawRun (units P T) (clocks s T) W z t) =
      B.rawRun s W (fun v => z (.inl v)) P t := by
  rw [Net.gauge_transport _ _ _ _ _ hn (units_fit P hf), B.gauge_transport _ _ _ _ hn hf,
    ← B.run_eq s W z ht]
  rfl

end TensorEngine.Programs.AdamNet.Batch
