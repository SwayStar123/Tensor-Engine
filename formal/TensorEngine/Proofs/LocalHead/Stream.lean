/- Population reads from AdamNet.pass. Fixed channels are interleaved as
   in Blocks and the norm is over ALL n*d coordinates, not one head. -/
import TensorEngine.Proofs.LocalHead.Norm
import TensorEngine.Proofs.LocalHead.Softmax
import TensorEngine.Proofs.Blocks.Embed

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet.LocalHead

variable {Tag Mat Vec : Type} {P : Tag → Prop} {d n O : ℕ}

def flat (ρ : Fin n → Env Tag Vec) (x : Fin d → Code P Vec) (j : Fin (n*d)) : ℝ :=
  val (ρ (finProdFinEquiv.symm j).1) (x (finProdFinEquiv.symm j).2)

@[simp] lemma flat_pair (ρ : Fin n → Env Tag Vec) (x : Fin d → Code P Vec) (i : Fin n) (c : Fin d) :
    flat ρ x (finProdFinEquiv (i,c)) = val (ρ i) (x c) := by simp [flat]

variable [Fintype Tag] (net : Net Tag Mat Vec) (W : Mat → Fin n → Fin n → ℝ) (w : Vec → Fin n → ℝ)

/-- The environment at a coordinate of the finite-width pass. -/
def atRow (i : Fin n) : Env Tag Vec :=
  ⟨net.rowVal (fun b => net.fbW W w b i) (net.momW W w) (fun v => w v i),
    net.momW W w, fun v => w v i⟩

/-- Only a check on the instructions at the indicated tags. -/
def Probes (a : Fin d → Tag) (x y : Fin d → Code P Vec) : Prop :=
  ∀ c, net.ins (a c) = .mom (x c).expr (y c).expr

variable {net} (hw : net.WF)
include hw

/-- Sum of channel moments = full dot / n (not / (n*d)). -/
theorem probe_sum (i : Fin n) {a : Fin d → Tag} (ha : ∀ c, P (a c))
    {x y : Fin d → Code P Vec} (hp : Probes net a x y) :
    let ρ := atRow net W w
    val (ρ i) (total fun c => mom (a c) (ha c)) =
      (∑ j, flat ρ x j * flat ρ y j) / n := by
  intro ρ
  rw [val_total, Blocks.sum_flat, sum_comm, Finset.sum_div]
  refine sum_congr rfl fun c _ => ?_
  simp only [flat_pair, val_mom]
  exact Net.momW_mom W w hw (hp c)

theorem probe_mean (i : Fin n) {a : Fin d → Tag} (ha : ∀ c, P (a c))
    {x y : Fin d → Code P Vec} (hp : Probes net a x y) :
    let ρ := atRow net W w
    val (ρ i) (mean fun c => mom (a c) (ha c)) =
      (∑ j, flat ρ x j * flat ρ y j) / (n*d : ℕ) := by
  intro ρ
  rw [val_mean, ← val_total, probe_sum W w hw i ha hp, Nat.cast_mul, div_div]

/-- At every width and for every parameter state, the compiled stream RMS,
    signal VJP and contribution to the gain VJP agree with the dense pass. -/
theorem stream (i : Fin n) (c : Fin d) {ε : ℝ} (he : 0 < ε)
    {a b : Fin d → Tag} (ha : ∀ j, P (a j)) (hb : ∀ j, P (b j))
    {x g u : Fin d → Code P Vec} (hs : Probes net a x x)
    (ht : Probes net b (fun j => u j * g j) x) :
    let ρ := atRow net W w
    let j := finProdFinEquiv (i,c)
    let ms := mean fun k => mom (a k) (ha k)
    let ux := mean fun k => mom (b k) (hb k)
    let z := normalize he ms (x c)
    val (ρ i) (z * g c) = Ops.rmsnormGain ε (flat ρ g) (flat ρ x) j ∧
    val (ρ i) (normBack he ms ux (u c * g c) (x c)) =
      Ops.rmsnormGainVjp ε (flat ρ g) (flat ρ u) (flat ρ x) j ∧
    val (ρ i) (u c * z) = flat ρ u j * Ops.rmsnorm ε (flat ρ x) j := by
  intro ρ j ms ux z
  have hm : val (ρ i) ms = Ops.meanSquare (n*d) (flat ρ x) := by
    simpa only [Ops.meanSquare_eq, sq] using probe_mean W w hw i ha hs
  have hx : val (ρ i) (x c) = flat ρ x j := (flat_pair ρ x i c).symm
  have hz : val (ρ i) z = Ops.rmsnorm ε (flat ρ x) j := val_normalize _ he hm hx
  refine ⟨by rw [val_mul, hz, Ops.rmsnormGain, flat_pair], ?_, by rw [val_mul, hz, flat_pair]⟩
  apply val_normBack _ he hm _ _ hx
  · have h := probe_mean W w hw i hb ht
    simpa only [flat, val_mul] using h
  · rw [val_mul, flat_pair, flat_pair]

/-- The learned gain accumulates all uses in the actual vector gradient.
    u is the scaled incoming cotangent as in Net.vOuterW. -/
theorem gain_gradient {S : ℕ} (i : Fin n) (c : Fin d) {ε : ℝ} (he : 0 < ε)
    {a : Fin S → Fin d → Tag} (ha : ∀ p j, P (a p j))
    {x : Fin S → Fin d → Code P Vec} (hs : ∀ p, Probes net (a p) (x p) (x p))
    (u : Fin S → Fin d → Code P Vec) (v : Vec)
    (hg : net.vgrad v = ⟨S, fun p => (u p c).expr, fun p =>
      (normalize he (mean fun j => mom (a p j) (ha p j)) (x p c)).expr⟩) :
    let ρ := atRow net W w
    net.vOuterW W w v i = Ops.gainVjpW (fun p => flat ρ (u p))
      (fun p => Ops.rmsnorm ε (flat ρ (x p))) (finProdFinEquiv (i,c)) := by
  intro ρ
  rw [Net.vOuterW, hg, Ops.gainVjpW_eq]
  refine sum_congr rfl fun p _ => ?_
  rw [flat_pair]
  have hm : val (ρ i) (mean fun j => mom (a p j) (ha p j)) =
      Ops.meanSquare (n*d) (flat ρ (x p)) := by
    simpa only [Ops.meanSquare_eq, sq] using probe_mean W w hw i (ha p) (hs p)
  exact congrArg (val (ρ i) (u p c) * ·)
    (val_normalize _ he hm (flat_pair ρ (x p) i c).symm)

/-- The output groups are vectors. In raw coordinates their logit factor
    is r/n. r may include the fixed number of channels and loss constants. -/
theorem readout (i : Fin n) (r : ℝ) (y : Fin O → ℝ) {a : Fin O → Fin d → Tag}
    (ha : ∀ o c, P (a o c)) {A : Fin O → Fin d → Code P Vec} {x : Fin d → Code P Vec}
    (hp : ∀ o, Probes net (a o) (A o) x) :
    let ρ := atRow net W w
    let B := fun o => flat ρ (A o)
    let X := flat ρ x
    let F := Ops.linear (r/n) B X
    let δ := Transformer.ceDeriv y F
    let f := fun o => const r * total fun c => mom (a o c) (ha o c)
    (∀ o, val (ρ i) (f o) = F o) ∧ (∀ o, val (ρ i) (ce y f o) = δ o) ∧
    (∀ c, val (ρ i) (const r * total fun o => ce y f o * A o c) =
      n * Ops.linearT (r/n) B δ (finProdFinEquiv (i,c))) ∧
    (∀ o c, val (ρ i) (const r * ce y f o * x c) =
      n * Ops.linearWeightVjp (P := 1) (r/n) (fun _ => δ) (fun _ => X) o (finProdFinEquiv (i,c))) := by
  intro ρ B X F δ f
  have hf : (fun o => val (ρ i) (f o)) = F := by
    funext o
    dsimp only [f, F]
    rw [val_mul, val_const, probe_sum W w hw i (ha o) (hp o), Ops.linear_apply]
    ring
  have hd : ∀ o, val (ρ i) (ce y f o) = δ o := fun o => by rw [val_ce, hf]
  have hn : (n : ℝ) ≠ 0 := (Nat.cast_pos.mpr (Fin.pos i)).ne'
  refine ⟨congrFun hf, hd, fun c => ?_, fun o c => ?_⟩
  · simp only [val_mul, val_const, val_total, hd, Ops.linearT_apply, B, flat_pair]
    field_simp
  · simp only [val_mul, val_const, hd, Ops.linearWeightVjp_apply, Fin.sum_univ_one, X, flat_pair]
    field_simp

end TensorEngine.Programs.AdamNet.LocalHead
