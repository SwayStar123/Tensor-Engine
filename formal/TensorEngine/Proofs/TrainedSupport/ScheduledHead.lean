/- A residual cotangent through final RMSNorm and any fixed suffix of pre-norm
   blocks. Flip one readout column. All RMS projection terms have the *same*
   leading coefficient on the two rays; so they cancel in the difference. -/
import TensorEngine.Proofs.TrainedSupport.ScheduledGain

open Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet.Net

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec] [Fintype Mat]
  {net : Net Tag Mat Vec} {T t : ℕ} {σ : Schedule Mat Vec}

/-- The non-readout part of a residual cotangent. RMS projection terms
    are scalar multiples of streams; reverse dense writes are multiplied
    by bounded trained gains. -/
inductive SkipW (net : Net Tag Mat Vec) (σ : Schedule Mat Vec) (T t : ℕ) (v : Vec) : (net.Noise T → ℝ) → Prop
  | zero : SkipW net σ T t v (fun _ => 0)
  | stream (S : net.Stream) (h : S.emb ≠ v) : SkipW net σ T t v (S.valW σ T t)
  | back (m : net.Mix true) (g : Vec) (c : ℝ) (hg : net.vinit g = some c) :
      SkipW net σ T t v (fun ξ => net.limitW σ T t (.vpar g) ξ * m.outW σ T t ξ)
  | add {f g} : SkipW net σ T t v f → SkipW net σ T t v g → SkipW net σ T t v (fun ξ => f ξ + g ξ)
  | mul {f} (c : ℝ) : SkipW net σ T t v f → SkipW net σ T t v (fun ξ => c * f ξ)

private lemma SkipW.same {v : Vec} {f : net.Noise T → ℝ} (h : net.SkipW σ T t v f)
    {w z : Vec → ℝ} (e : ∀ i, i ≠ v → z i = w i)
    (R : net.RayW σ T w 0 0) (Q : net.RayW σ T z 0 0) (hp : net.Poly) (ht : t ≤ T) :
    ∃ c, Slope (fun r => f (R.pt r)) c ∧ Slope (fun r => f (Q.pt r)) c := by
  induction h with
  | zero =>
    exact ⟨0, by simp [Slope], by simp [Slope]⟩
  | stream S h =>
    exact ⟨_, S.slopeW R hp ht (fun _ => rfl), by
      rw [← e _ h]
      exact S.slopeW Q hp ht (fun _ => rfl)⟩
  | back m g c hg =>
    exact ⟨0, Slope.gainW hp hg (p := R.pt) (m.zeroW R hp ht (fun _ => rfl)) σ t,
      Slope.gainW hp hg (p := Q.pt) (m.zeroW Q hp ht (fun _ => rfl)) σ t⟩
  | add _ _ h₁ h₂ =>
    obtain ⟨_, ha, hb⟩ := h₁
    obtain ⟨_, hc, hd⟩ := h₂
    exact ⟨_, ha.add hc, hb.add hd⟩
  | mul c _ h =>
    obtain ⟨_, ha, hb⟩ := h
    exact ⟨_, ha.mul c, hb.mul c⟩

namespace Sites

variable {A : net.Sites T}

namespace Head

variable (H : A.Head)

def pullW (σ : Schedule Mat Vec) (s : ℕ) (i : Fin A.n) (ξ : net.Noise T) :=
  ∑ j, H.coeff s i j * net.limitW σ T s (.vpar (H.col j)) ξ

private lemma pull_slope (hp : net.Poly) (s : ℕ) (i : Fin A.n) {v : Fin H.k} {d : ℝ}
    (R : net.RayW σ T (H.seed v d) 0 0) :
    Slope (fun r => H.pullW σ s i (R.pt r)) (H.coeff s i v * (net.retainV σ s (H.col v) * d)) := by
  have he : ∑ j, H.coeff s i j * (net.retainV σ s (H.col j) * H.seed v d (H.col j)) = H.coeff s i v * (net.retainV σ s (H.col v) * d) := by
    rw [sum_eq_single v]
    · simp [seed]
    · intro j _ hj
      simp [seed, H.inj.ne hj]
    · simp
  rw [← he]
  exact Slope.sum (F := fun j r => H.coeff s i j * net.limitW σ T s (.vpar (H.col j)) (R.pt r))
    (fun j => (R.vec hp s (H.free j)).mul _)

/-- Reverse stream at token i, including the final RMS principal term.
    The scalar α can include loss reduction and residual multipliers. -/
def cotW (σ : Schedule Mat Vec) (i : Fin A.n) (t : ℕ) (α : ℝ) (f : net.Noise T → ℝ) (ξ : net.Noise T) :=
  α * (net.limitW σ T t (.vpar A.gain) ξ * H.pullW σ t i ξ) + f ξ

/-- All base rates. A column with a non-cancelling step-zero score and
    nonzero current score suffices, not independence from the residual. -/
theorem liveW (hp : net.Poly) (hw : net.WF) (ht : t ≤ T) (hg : A.GradientW σ (H.pullW σ))
    (i : Fin A.n) (v : Fin H.k) (h0 : (∑ j, A.scale 0 j * H.coeff 0 j v) ≠ 0)
    (hk : net.retainV σ t A.gain ≠ 0) (hr : net.retainV σ t (H.col v) ≠ 0)
    (hv : H.coeff t i v ≠ 0) {α : ℝ} (ha : α ≠ 0) {f} (hf : net.SkipW σ T t (H.col v) f) :
    ∃ ξ, H.cotW σ i t α f ξ ≠ 0 := by
  let R := rayW σ hp hw (H.seed v 1) (T := T) 0 0
  let Q := rayW σ hp hw (H.seed v (-1)) (T := T) 0 0
  obtain ⟨b, d, he, hb, hd⟩ := pairedW hp ht hg (p := R.pt) (q := Q.pt)
    (u := fun s j => H.coeff s j v * net.retainV σ s (H.col v))
    (by simpa only [retainV, Clock.retain, mul_one] using h0)
    (fun s hs j => by simpa only [H.emb, mul_one] using (A.S j).slopeW R hp (hs.le.trans ht) (fun _ => rfl))
    (fun s hs j => by simpa only [H.emb, mul_one] using (A.S j).slopeW Q hp (hs.le.trans ht) (fun _ => rfl))
    (fun s _ j => by simpa using H.pull_slope hp s j R)
    (fun s _ j => by simpa using H.pull_slope hp s j Q)
  obtain ⟨c, hc, hc'⟩ := hf.same (w := H.seed v 1) (z := H.seed v (-1))
    (fun j hj => by simp [seed, hj]) R Q hp ht
  have h (p : ℝ → net.Noise T) {b e : ℝ}
      (hG : Tendsto (fun r => net.limitW σ T t (.vpar A.gain) (p r)) atTop (𝓝 b))
      (hD : Slope (fun r => H.pullW σ t i (p r)) e) (hf' : Slope (fun r => f (p r)) c) :
      Slope (fun r => H.cotW σ i t α f (p r)) (α * (b * e) + c) := by
    refine Slope.add (Slope.mul ?_ _) hf'
    simpa only [Slope, mul_div_assoc] using hG.mul hD
  have hR := h R.pt hb (H.pull_slope hp t i R) hc
  have hq := h Q.pt hd (H.pull_slope hp t i Q) hc'
  let e := net.retainV σ t (H.col v)
  have hn : α * (b * (H.coeff t i v * (e * 1))) + c ≠
      α * (d * (H.coeff t i v * (e * -1))) + c := by
    have hbd : b + d ≠ 0 := he.symm ▸ mul_ne_zero two_ne_zero (mul_ne_zero hk A.ne)
    intro heq
    apply mul_ne_zero (mul_ne_zero ha hbd) (mul_ne_zero hv (show e ≠ 0 from hr))
    linear_combination heq
  by_cases hh : α * (b * (H.coeff t i v * (e * 1))) + c = 0
  · obtain ⟨r, hr⟩ := (hq.eventually_ne (hn.symm.trans_eq hh)).exists
    exact ⟨_, hr⟩
  · obtain ⟨r, hr⟩ := (hR.eventually_ne hh).exists
    exact ⟨_, hr⟩

end Head
end Sites

variable {w : Vec → ℝ} {x : Mat → Bool → net.Noise T} {ξ : net.Noise T}

lemma Stream.initialW (S : net.Stream) (h : net.ProbeW σ T w 0 x ξ) : S.valW σ T 0 ξ = w S.emb := by
  simp only [valW, vec_initialW, initR, S.free, h.seed, S.writes.offW h, add_zero]

lemma SkipW.offW {v : Vec} {f} (hs : net.SkipW σ T 0 v f)
    (h : net.ProbeW σ T w 0 x ξ) (hw : ∀ i, i ≠ v → w i = 0) : f ξ = 0 := by
  induction hs with
  | zero => rfl
  | stream S e => exact (S.initialW h).trans (hw _ e)
  | back m _ _ _ => simp only [m.offW h, mul_zero]
  | add _ _ h₁ h₂ => simp only [h₁, h₂, add_zero]
  | mul _ _ h₁ => simp only [h₁, mul_zero]

namespace Sites

variable {A : net.Sites T}

lemma norm_firstW (i : Fin A.n) (h : net.ProbeW σ T w 0 x ξ) :
    A.normW σ 0 i ξ = A.scale 0 i * (A.base * w (A.S i).emb) := by
  simp only [normW, vec_initialW, initR, A.init, Stream.initialW _ h]

lemma Head.cot_firstW (H : A.Head) (i : Fin A.n) (v : Fin H.k)
    {f} {α : ℝ} (hs : net.SkipW σ T 0 (H.col v) f)
    (h : net.ProbeW σ T w 0 x ξ) (hw : ∀ j, j ≠ H.col v → w j = 0) :
    H.cotW σ i 0 α f ξ = α * (A.base * (H.coeff 0 i v * w (H.col v))) := by
  simp only [cotW, pullW, hs.offW h hw, add_zero, vec_initialW, initR, A.init, H.free, h.seed]
  rw [sum_eq_single v]
  · intro j _ hj
    rw [hw _ (H.inj.ne hj), mul_zero]
  · simp

end Sites

end TensorEngine.Programs.AdamNet.Net
