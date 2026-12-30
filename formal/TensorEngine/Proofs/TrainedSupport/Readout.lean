/- A residual cotangent through final RMSNorm and any fixed suffix of pre-norm
   blocks. Flip one readout column. All RMS projection terms have the *same*
   leading coefficient on the two rays; so they cancel in the difference. -/
import TensorEngine.Proofs.TrainedSupport.Stream

open Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet.Net

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec] [Fintype Mat]
  {net : Net Tag Mat Vec} {T t : ℕ}

/-- The non-readout part of a residual cotangent. RMS projection terms
    are scalar multiples of streams; reverse dense writes are multiplied
    by bounded trained gains. -/
inductive Skip (net : Net Tag Mat Vec) (T t : ℕ) (v : Vec) : (net.Noise T → ℝ) → Prop
  | zero : Skip net T t v (fun _ => 0)
  | stream (S : net.Stream) (h : S.emb ≠ v) : Skip net T t v (S.val T t)
  | back (m : net.Mix true) (g : Vec) (c : ℝ) (hg : net.vinit g = some c) :
      Skip net T t v (fun ξ => net.productRow T t (.vpar g) ξ * m.out T t ξ)
  | add {f g} : Skip net T t v f → Skip net T t v g → Skip net T t v (fun ξ => f ξ + g ξ)
  | mul {f} (c : ℝ) : Skip net T t v f → Skip net T t v (fun ξ => c * f ξ)

private lemma Skip.same {v : Vec} {f : net.Noise T → ℝ} (h : net.Skip T t v f)
    {w z : Vec → ℝ} (e : ∀ i, i ≠ v → z i = w i)
    (R : net.Ray T w 0 0) (Q : net.Ray T z 0 0) (hp : net.Poly) (ht : t ≤ T) :
    ∃ c, Slope (fun r => f (R.pt r)) c ∧ Slope (fun r => f (Q.pt r)) c := by
  induction h with
  | zero =>
    exact ⟨0, by simp [Slope], by simp [Slope]⟩
  | stream S h =>
    exact ⟨_, S.slope R hp ht (fun _ => rfl), by
      rw [← e _ h]
      exact S.slope Q hp ht (fun _ => rfl)⟩
  | back m g c hg =>
    exact ⟨0, Slope.gain hp hg (p := R.pt) (m.zero R hp ht (fun _ => rfl)) t,
      Slope.gain hp hg (p := Q.pt) (m.zero Q hp ht (fun _ => rfl)) t⟩
  | add _ _ h₁ h₂ =>
    obtain ⟨_, ha, hb⟩ := h₁
    obtain ⟨_, hc, hd⟩ := h₂
    exact ⟨_, ha.add hc, hb.add hd⟩
  | mul c _ h =>
    obtain ⟨_, ha, hb⟩ := h
    exact ⟨_, ha.mul c, hb.mul c⟩

namespace Sites

variable {A : net.Sites T}

/-- A finite readout with trained columns. Coefficients are population
    scalars, e.g. softmax minus one-hot times loss and readout factors. -/
structure Head (A : net.Sites T) where
  k : ℕ
  col : Fin k → Vec
  free : ∀ j, net.vinit (col j) = none
  inj : Function.Injective col
  fresh : ∀ i j, (A.S i).emb ≠ col j
  coeff : ℕ → Fin A.n → Fin k → ℝ

namespace Head

variable (H : A.Head)

def pull (s : ℕ) (i : Fin A.n) (ξ : net.Noise T) :=
  ∑ j, H.coeff s i j * net.productRow T s (.vpar (H.col j)) ξ

def seed (v : Fin H.k) (d : ℝ) (i : Vec) : ℝ := by
  classical
  exact if i = H.col v then d else if i ∈ Set.range H.col then 0 else 1

omit [Fintype Vec] [Fintype Mat] in
lemma emb (v : Fin H.k) (d : ℝ) (i : Fin A.n) : H.seed v d (A.S i).emb = 1 := by
  have hn : (A.S i).emb ∉ Set.range H.col := by
    rintro ⟨j, h⟩
    exact H.fresh i j h.symm
  simp [seed, H.fresh, hn]

private lemma slope (hp : net.Poly) (s : ℕ) (i : Fin A.n) {v : Fin H.k} {d : ℝ}
    (R : net.Ray T (H.seed v d) 0 0) :
    Slope (fun r => H.pull s i (R.pt r)) (H.coeff s i v * d) := by
  have he : ∑ j, H.coeff s i j * H.seed v d (H.col j) = H.coeff s i v * d := by
    rw [sum_eq_single v]
    · simp [seed]
    · intro j _ hj
      simp [seed, H.inj.ne hj]
    · simp
  rw [← he]
  exact Slope.sum (F := fun j r => H.coeff s i j * net.productRow T s (.vpar (H.col j)) (R.pt r))
    (fun j => (R.vec hp s (H.free j)).mul _)

/-- Reverse stream at token i, including the final RMS principal term.
    The scalar α can include loss reduction and residual multipliers. -/
def cot (i : Fin A.n) (t : ℕ) (α : ℝ) (f : net.Noise T → ℝ) (ξ : net.Noise T) :=
  α * (net.productRow T t (.vpar A.gain) ξ * H.pull t i ξ) + f ξ

/-- All base rates. A column with a non-cancelling step-zero score and
    nonzero current score suffices, not independence from the residual. -/
theorem live (hp : net.Poly) (hw : net.WF) (ht : t ≤ T) (hg : A.Gradient H.pull)
    (i : Fin A.n) (v : Fin H.k) (h0 : (∑ j, A.scale 0 j * H.coeff 0 j v) ≠ 0)
    (hv : H.coeff t i v ≠ 0) {α : ℝ} (ha : α ≠ 0) {f} (hf : net.Skip T t (H.col v) f) :
    ∃ ξ, H.cot i t α f ξ ≠ 0 := by
  let R := ray hp hw (H.seed v 1) (T := T) 0 0
  let Q := ray hp hw (H.seed v (-1)) (T := T) 0 0
  obtain ⟨b, d, he, hb, hd⟩ := paired hp ht hg (p := R.pt) (q := Q.pt) (w := fun _ => 1)
    (u := fun s j => H.coeff s j v) (by simpa only [signal, mul_one] using h0)
    (fun s hs j => by simpa only [H.emb] using (A.S j).slope R hp (hs.le.trans ht) (fun _ => rfl))
    (fun s hs j => by simpa only [H.emb] using (A.S j).slope Q hp (hs.le.trans ht) (fun _ => rfl))
    (fun s _ j => by simpa using H.slope hp s j R)
    (fun s _ j => by simpa using H.slope hp s j Q)
  obtain ⟨c, hc, hc'⟩ := hf.same (w := H.seed v 1) (z := H.seed v (-1))
    (fun j hj => by simp [seed, hj]) R Q hp ht
  have h (p : ℝ → net.Noise T) {b e : ℝ}
      (hG : Tendsto (fun r => net.productRow T t (.vpar A.gain) (p r)) atTop (𝓝 b))
      (hD : Slope (fun r => H.pull t i (p r)) e) (hf' : Slope (fun r => f (p r)) c) :
      Slope (fun r => H.cot i t α f (p r)) (α * (b * e) + c) := by
    refine Slope.add (Slope.mul ?_ _) hf'
    simpa only [Slope, mul_div_assoc] using hG.mul hD
  have hr := h R.pt hb (H.slope hp t i R) hc
  have hq := h Q.pt hd (H.slope hp t i Q) hc'
  have hn : α * (b * (H.coeff t i v * 1)) + c ≠ α * (d * (H.coeff t i v * -1)) + c := by
    have := mul_ne_zero (mul_ne_zero ha (he.symm ▸ mul_ne_zero two_ne_zero A.ne : b + d ≠ 0)) hv
    intro heq
    apply this
    linear_combination heq
  by_cases hh : α * (b * (H.coeff t i v * 1)) + c = 0
  · obtain ⟨r, hr⟩ := (hq.eventually_ne (hn.symm.trans_eq hh)).exists
    exact ⟨_, hr⟩
  · obtain ⟨r, hr⟩ := (hr.eventually_ne hh).exists
    exact ⟨_, hr⟩

end Head
end Sites

end TensorEngine.Programs.AdamNet.Net
