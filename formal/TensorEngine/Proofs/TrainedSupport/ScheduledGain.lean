/- Along opposite leading gradient histories the two scheduled AdamW
   offsets cancel. The surviving sum is twice the *retained* gain. -/
import TensorEngine.Proofs.TrainedSupport.ScheduledRays

open Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet.Net

open AdamMlp
open private adS_at_infty from TensorEngine.Proofs.TrainedSupport.Gain

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec] [Fintype Mat]
  {net : Net Tag Mat Vec} {T t : ℕ} {σ : Schedule Mat Vec}

private lemma offset_pair (c : Clock) (η : ℝ) (a : Cfg) (hb : 0 < a.β₂) (hb' : a.β₂ < 1)
    {g h : ℝ → ℕ → ℝ} {u : ℕ → ℝ} (hu : u 0 ≠ 0)
    (hg : ∀ s < t, Tendsto (fun r => g r s / r^2) atTop (𝓝 (u s)))
    (hh : ∀ s < t, Tendsto (fun r => h r s / r^2) atTop (𝓝 (-u s))) :
    ∃ b, Tendsto (fun r => c.offset η a (g r) t) atTop (𝓝 b) ∧
      Tendsto (fun r => c.offset η a (h r) t) atTop (𝓝 (-b)) := by
  induction t with
  | zero =>
    simp [Clock.offset]
  | succ t ih =>
    obtain ⟨b,hb₁,hb₂⟩ := ih (fun s hs => hg s (by omega)) (fun s hs => hh s (by omega))
    have hg' := adS_at_infty (c := a) hb hb' (s := t) (u := fun i => u i)
      hu (g := fun r i => g r i) (fun i => hg i i.isLt)
    have hh' := adS_at_infty (c := a) hb hb' (s := t) (u := fun i => -u i)
      (neg_ne_zero.mpr hu) (g := fun r i => h r i) (fun i => hh i i.isLt)
    simp only [Clock.offset]
    refine ⟨_, (hb₁.const_mul _).add (hg'.const_mul _), ?_⟩
    simpa only [adS_neg, mul_neg, ← neg_add] using
      (hb₂.const_mul (c.keep η t)).add (hh'.const_mul (c.rate t))

def vgradW (net : Net Tag Mat Vec) (σ : Schedule Mat Vec) (T : ℕ)
    (v : Vec) (t : ℕ) (ξ : net.Noise T) :=
  let z := net.limitTape σ T ξ
  net.gradW σ z z (net.vgrad v) t

theorem gain_pairW (hp : net.Poly) {c : ℝ} {v : Vec} (hv : net.vinit v = some c)
    {p q : ℝ → net.Noise T} {u : ℕ → ℝ} (hu : u 0 ≠ 0)
    (hg : ∀ s < t, Tendsto (fun r => net.vgradW σ T v s (p r) / r^2) atTop (𝓝 (u s)))
    (hh : ∀ s < t, Tendsto (fun r => net.vgradW σ T v s (q r) / r^2) atTop (𝓝 (-u s))) :
    ∃ b d, b + d = 2 * (net.retainV σ t v * c) ∧
      Tendsto (fun r => net.limitW σ T t (.vpar v) (p r)) atTop (𝓝 b) ∧
      Tendsto (fun r => net.limitW σ T t (.vpar v) (q r)) atTop (𝓝 d) := by
  let G := fun (f : ℝ → net.Noise T) r s => net.vgradW σ T v s (f r)
  obtain ⟨b,hb,hd⟩ := offset_pair (σ.vec v) (net.vlr v) (net.acfg (net.veps v))
    hp.β₂pos hp.β₂lt (g := G p) (h := G q) hu hg hh
  have he (f : ℝ → net.Noise T) (r : ℝ) :
      net.limitW σ T t (.vpar v) (f r) = net.retainV σ t v * c -
        net.vlr v * (σ.vec v).offset (net.vlr v) (net.acfg (net.veps v)) (G f r) t := by
    change net.vecW σ (net.limitTape σ T (f r)) v t = _
    rw [vecW_eq, initR, hv]
    rfl
  simp_rw [he]
  refine ⟨_, _, ?_, tendsto_const_nhds.sub (hb.const_mul _), tendsto_const_nhds.sub (hd.const_mul _)⟩
  ring

lemma Slope.gainW (hp : net.Poly) {c : ℝ} {v : Vec} (hv : net.vinit v = some c)
    {p : ℝ → net.Noise T} {f : ℝ → ℝ} (hf : Slope f 0) (σ : Schedule Mat Vec) (t : ℕ) :
    Slope (fun r => net.limitW σ T t (.vpar v) (p r) * f r) 0 := by
  obtain ⟨B, hb⟩ := vec_moveW σ hp T t v
  let d := net.retainV σ t v * c
  have h : Tendsto (fun r => (B + |d|) * ‖f r / r‖) atTop (𝓝 0) := by
    simpa using (Tendsto.norm hf).const_mul (B + |d|)
  refine squeeze_zero_norm' (Eventually.of_forall fun r => ?_) h
  rw [mul_div_assoc, norm_mul, Real.norm_eq_abs]
  refine mul_le_mul_of_nonneg_right ?_ (norm_nonneg _)
  have := hb (p r)
  rw [initR, hv] at this
  exact sub_le_iff_le_add.mp ((abs_sub_abs_le_abs_sub _ _).trans this)

def Stream.valW (S : net.Stream) (σ : Schedule Mat Vec) (T t : ℕ) (ξ : net.Noise T) :=
  net.limitW σ T t (.vpar S.emb) ξ + S.writes.outW σ T t ξ

lemma Stream.slopeW (S : net.Stream) {w : Vec → ℝ} {a : Mat → Bool → ℝ} {x : Mat → Bool → net.Noise T}
    (R : net.RayW σ T w a x) (hp : net.Poly) (ht : t ≤ T) (hz : ∀ k, a k false = 0) :
    Slope (fun r => S.valW σ T t (R.pt r)) (net.retainV σ t S.emb * w S.emb) := by
  simpa only [valW, add_zero] using (R.vec hp t S.free).add (S.writes.zeroW R hp ht hz)

namespace Sites

variable (A : net.Sites T)

def normW (σ : Schedule Mat Vec) (s : ℕ) (i : Fin A.n) (ξ : net.Noise T) :=
  A.scale s i * (net.limitW σ T s (.vpar A.gain) ξ * (A.S i).valW σ T s ξ)

/-- The selected panel's gain gradient. The sites and their embeddings
    can change at each step; the optimizer state is still shared. -/
def GradientAt (σ : Schedule Mat Vec) (s : ℕ) (D : Fin A.n → net.Noise T → ℝ) : Prop :=
  ∀ ξ, net.vgradW σ T A.gain s ξ =
    ∑ i, (A.scale s i * (A.S i).valW σ T s ξ) * D i ξ

variable {F : ℕ → net.Sites T}
  {D : ∀ s, Fin (F s).n → net.Noise T → ℝ} {u : ∀ s, Fin (F s).n → ℝ}

private lemma scaled_gradW {s : ℕ} (hg : (F s).GradientAt σ s (D s)) {p : ℝ → net.Noise T}
    (hS : ∀ i, Slope (fun r => ((F s).S i).valW σ T s (p r)) (net.retainV σ s ((F s).S i).emb))
    (hD : ∀ i, Slope (fun r => D s i (p r)) (u s i)) :
    Tendsto (fun r => net.vgradW σ T (F s).gain s (p r) / r^2) atTop
      (𝓝 ((F s).signal (net.retainV σ s) (fun _ => u s) s)) := by
  unfold GradientAt at hg
  simp only [hg, sum_div, signal, sq]
  refine tendsto_finsetSum _ fun i _ => ?_
  simpa only [div_mul_div_comm] using Tendsto.mul ((hS i).mul ((F s).scale s i)) (hD i)

/-- Only the gain at t needs to retain its initialization for pairing. -/
lemma pairedW (hp : net.Poly) (ht : t ≤ T)
    (key : ∀ s, (F s).gain = (F t).gain)
    (hg : ∀ s < T, (F s).GradientAt σ s (D s))
    {p q : ℝ → net.Noise T} (hu : (∑ i, (F 0).scale 0 i * u 0 i) ≠ 0)
    (hS : ∀ s < t, ∀ i, Slope (fun r => ((F s).S i).valW σ T s (p r)) (net.retainV σ s ((F s).S i).emb))
    (hS' : ∀ s < t, ∀ i, Slope (fun r => ((F s).S i).valW σ T s (q r)) (net.retainV σ s ((F s).S i).emb))
    (hD : ∀ s < t, ∀ i, Slope (fun r => D s i (p r)) (u s i))
    (hD' : ∀ s < t, ∀ i, Slope (fun r => D s i (q r)) (-u s i)) :
    ∃ b d, b + d = 2 * (net.retainV σ t (F t).gain * (F t).base) ∧
      Tendsto (fun r => net.limitW σ T t (.vpar (F t).gain) (p r)) atTop (𝓝 b) ∧
      Tendsto (fun r => net.limitW σ T t (.vpar (F t).gain) (q r)) atTop (𝓝 d) := by
  refine gain_pairW hp (F t).init (u := fun s => (F s).signal (net.retainV σ s) (fun _ => u s) s)
    (by simpa only [signal, retainV, Clock.retain, mul_one] using hu) ?_ ?_
  · intro s hs
    rw [← key s]
    exact scaled_gradW (F := F) (D := D) (u := u) (hg s (hs.trans_le ht)) (hS s hs) (hD s hs)
  intro s hs
  rw [← key s]
  simpa only [signal, mul_neg, sum_neg_distrib] using
    scaled_gradW (F := F) (D := D) (u := fun s i => -u s i) (hg s (hs.trans_le ht)) (hS' s hs) (hD' s hs)

end Sites
end TensorEngine.Programs.AdamNet.Net
