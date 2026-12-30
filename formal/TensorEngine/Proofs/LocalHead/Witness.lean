/- Nondegenerate trained example: train Q,K,V themselves with Adam, two
   positions and two queries per KV. Linear objective, not CE. Probe the
   last value gradient (its weights depend on the trained scores). -/
import TensorEngine.Proofs.LocalHead.Limit

open Finset MeasureTheory

noncomputable section

namespace TensorEngine.Programs.AdamNet.LocalHead.Witness

abbrev T := Fin 4 × Fin 2
abbrev V := (Fin 2 ⊕ Bool) × Fin 2 × Fin 2
abbrev C := Code (fun _ : T => True) V

def b : Config 1 := ⟨fun _ => 1, 1, 1, 1, one_pos⟩

def x : Group 2 2 1 C
  | .q r => fun p c => vec (.inl r,p,c)
  | .k => fun p c => vec (.inr false,p,c)
  | .v => fun p c => vec (.inr true,p,c)
  | .out _ => fun _ _ => const 1

def signal : (Fin 2 ⊕ Bool) → Port 2
  | .inl r => .q r
  | .inr false => .k
  | .inr true => .v

def grad (v : V) : C := compile b x (signal v.1) v.2.1 v.2.2

-- Side probes on the learned channels witness stream and readout hypotheses.
def probe : Fin 4 → Fin 2 → C :=
  ![x .v 1, fun c => x (.q 0) 1 c * x .k 1 c, x (.q 0) 1, x (.q 1) 1]

def net : Net T Empty V where
  N := ⟨fun i => (finProdFinEquiv i).val, fun _ => 0,
    fun _ _ h => finProdFinEquiv.injective (Fin.ext h), fun i => by
      simp [T], fun _ _ h => (lt_irrefl _ h).elim⟩
  ins := fun a => .mom (probe a.1 a.2).expr (x .v 1 a.2).expr
  mgrad := Empty.elim
  vgrad := fun v => ⟨1, fun _ => (grad v).expr, fun _ => .cst 1⟩
  vinit := fun _ => none
  β₁ := 9/10
  β₂ := 19/20
  mlr := Empty.elim
  meps := Empty.elim
  vlr := fun _ => 1/10
  veps := fun _ => 1

theorem admissible : net.WF ∧ net.Poly ∧
    Probes net (fun c => (0,c)) (x .v 1) (x .v 1) ∧
    Probes net (fun c => (1,c)) (fun c => x (.q 0) 1 c * x .k 1 c) (x .v 1) ∧
    ∀ o : Fin 2, Probes net (fun c => (⟨o.val+2, by omega⟩, c)) (x (.q o) 1) (x .v 1) := by
  refine ⟨?_, ?_, fun _ => rfl, fun _ => rfl, ?_⟩
  · rintro ⟨a,c⟩
    fin_cases a <;> first | exact ⟨trivial, trivial⟩ | exact ⟨⟨trivial, trivial⟩, trivial⟩
  · exact ⟨by norm_num [net], by norm_num [net], by norm_num [net], by norm_num [net],
      fun k => k.elim, fun _ => one_pos, fun a => ⟨(probe a.1 a.2).poly, (x .v 1 a.2).poly⟩,
      fun k => k.elim, fun v _ => ⟨(grad v).poly, trivial⟩⟩
  · intro o c
    fin_cases o <;> rfl

/-- Example use of the vector accumulator for a gain: two positions,
    each supplying its own incoming signal at a shared normalized vector. -/
example {n : ℕ} (g : V → Fin n → ℝ) (i : Fin n) (c : Fin 2) :
    let a := fun k : Fin 2 => mom (P := fun _ : T => True) (0,k) trivial (Vec := V)
    let r := normalize b.floor (mean a) (x .v 1 c)
    let m := { net with vgrad := fun _ => ⟨2, fun p => (x (.q 0) p c).expr, fun _ => r.expr⟩ }
    let ρ := atRow m Empty.elim g
    m.vOuterW Empty.elim g (.inr false,1,c) i =
      Ops.gainVjpW (fun p => flat ρ (x (.q 0) p)) (fun _ => Ops.rmsnorm b.ε (flat ρ (x .v 1)))
        (finProdFinEquiv (i,c)) := by
  intro a r m ρ
  exact gain_gradient (net := m) Empty.elim g admissible.1 i c b.floor
    (a := fun (_ : Fin 2) j => (0,j)) (fun _ _ => trivial)
    (x := fun _ => x .v 1) (fun _ => admissible.2.2.1) (x (.q 0)) _ rfl

def last : V := (.inr true,1,0)

private lemma last_pos (ρ : Env T V) : 0 < val ρ (grad last) := by
  change 0 < read ρ (compile b x) .v 1 0
  rw [val_compile]
  simp only [execute, Ops.expandVjp_eq, Blocks.headDV, Ops.attendBackV_apply, Ops.causalSoftmax]
  refine sum_pos (fun r _ => ?_) univ_nonempty
  rw [Fin.sum_univ_two]
  simp only [read, x, val_const, one_mul]
  exact add_pos_of_nonneg_of_pos (causalSoftmaxRow_nonneg _ _ _) (softmax_diag_pos _ _)

private lemma last_grad {n : ℕ} (s : State Empty V n) (i : Fin n) :
    net.vOuterW s.W s.w last i = net.reW s.W s.w (grad last).expr i := by
  change (∑ _ : Fin 1, net.reW s.W s.w (grad last).expr i * (1 : ℝ)) = _
  rw [Fin.sum_univ_one, mul_one]

private lemma acc_strict {a : AdamMlp.Cfg} (hb : 0 < a.β₁) (hb' : a.β₁ < 1)
    (he : 0 < a.ε) {g : ℕ → ℝ} (hg : ∀ r, 0 < g r) (t : ℕ) :
    accUpd a t g < accUpd a (t+1) g := by
  have hd := sub_pos.mpr (pow_lt_one₀ hb.le hb' t.succ_ne_zero)
  have hm : 0 < AdamMlp.ema a.β₁ (fun r : Fin (t+1) => g r) :=
    sum_pos (fun r _ => mul_pos (mul_pos (sub_pos.mpr hb') (pow_pos hb _)) (hg r)) univ_nonempty
  have hu : 0 < AdamMlp.adS a (fun r : Fin (t+1) => g r) :=
    div_pos (div_pos hm hd) (add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) he)
  unfold accUpd
  rw [Fin.sum_univ_castSucc]
  exact lt_add_of_pos_right _ hu

/-- Not a frozen example: every update moves this trained V coordinate. -/
theorem moves {n : ℕ} (g : V → Fin n → ℝ) (i : Fin n) (t : ℕ) :
    (net.run Empty.elim g (t+1)).w last i < (net.run Empty.elim g t).w last i := by
  rw [net.run_w _ _ (Fin.pos i), net.run_w _ _ (Fin.pos i)]
  refine sub_lt_sub_left (mul_lt_mul_of_pos_left (acc_strict ?_ ?_ ?_ ?_ t) ?_) _
  · norm_num [Net.acfg, net]
  · norm_num [Net.acfg, net]
  · exact one_pos
  · intro r
    rw [last_grad]
    exact last_pos (atRow net _ _ i)
  · norm_num [net]

/-- Positive limiting energy on the executed trajectory at every fixed horizon. -/
theorem trained_positive (t : ℕ) :
    ∃ c > 0, RowStats (M := net.nMat t)
      (fun _ W i =>
        let s := net.exRun t W t
        net.vOuterW s.W s.w last i ^ 2) c := by
  have hw := admissible.1
  have hp := admissible.2.1
  let e := (grad last).expr
  let F := net.productRow t t e
  have hpos (ξ) : 0 < F ξ := by
    unfold F Net.productRow Net.decode Net.reR Net.ev
    exact last_pos ⟨_, _, _⟩
  have hf := hp.productRow t t (grad last).poly
  have hsg : GenX.Plx (fun ξ => F ξ ^ 2) := by simpa only [sq] using hf.mul hf
  refine ⟨_, GenX.integral_plx_pos hsg (fun _ => sq_nonneg _) (ξ₀ := 0)
    (pow_ne_zero _ (hpos _).ne'), ?_⟩
  have hs := Net.poly_avg_limit hp hw (T := t) (D := 1) (fun _ => (e, t))
    (fun _ => ⟨(grad last).poly, le_rfl⟩) (f := fun z => z 0 ^ 2) (pseudoLipschitz_coord _).sq
  simpa only [last_grad, Net.trained] using hs

end TensorEngine.Programs.AdamNet.LocalHead.Witness
