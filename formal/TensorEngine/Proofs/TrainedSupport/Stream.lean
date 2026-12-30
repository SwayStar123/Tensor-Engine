/- Residual stream and trained RMS gain. In the limit row, RMS and its
   moment correction are scalars. Writes can read the entire previous network. -/
import TensorEngine.Proofs.TrainedSupport.Gain

open Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet.Net

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec] [Fintype Mat]
  {net : Net Tag Mat Vec} {T t : ℕ}

/-- A stream at a single position: a trained lookup plus finitely many
    dense writes. Absorb nonzero lookup scale in the downstream scalar. -/
structure Stream (net : Net Tag Mat Vec) where
  emb : Vec
  free : net.vinit emb = none
  writes : net.Mix false

def Stream.val (S : net.Stream) (T t : ℕ) (ξ : net.Noise T) :=
  net.productRow T t (.vpar S.emb) ξ + S.writes.out T t ξ

lemma Stream.slope (S : net.Stream) {w : Vec → ℝ} {a : Mat → Bool → ℝ} {x : Mat → Bool → net.Noise T}
    (R : net.Ray T w a x) (hp : net.Poly) (ht : t ≤ T) (hz : ∀ k, a k false = 0) :
    Slope (fun r => S.val T t (R.pt r)) (w S.emb) := by
  simpa only [Stream.val, add_zero] using (R.vec hp t S.free).add (S.writes.zero R hp ht hz)

/-- Gain-gradient sites (batch and token combined). The scale includes
    normalization; the cotangent is *before* multiplying by the gain. -/
structure Sites (net : Net Tag Mat Vec) (T : ℕ) where
  n : ℕ
  S : Fin n → net.Stream
  scale : ℕ → Fin n → ℝ
  gain : Vec
  base : ℝ
  init : net.vinit gain = some base
  ne : base ≠ 0

namespace Sites

variable (A : net.Sites T)

def norm (s : ℕ) (i : Fin A.n) (ξ : net.Noise T) :=
  A.scale s i * (net.productRow T s (.vpar A.gain) ξ * (A.S i).val T s ξ)

/-- Algebraic VJP at the sites, not a limit or a nonvanishing hypothesis. -/
def Gradient (D : ℕ → Fin A.n → net.Noise T → ℝ) : Prop :=
  ∀ s < T, ∀ ξ, net.gradR T A.gain s ξ =
    ∑ i, (A.scale s i * (A.S i).val T s ξ) * D s i ξ

def signal (w : Vec → ℝ) (u : ℕ → Fin A.n → ℝ) (s : ℕ) : ℝ :=
  ∑ i, (A.scale s i * w (A.S i).emb) * u s i

variable {A} {D : ℕ → Fin A.n → net.Noise T → ℝ} {w : Vec → ℝ} {u : ℕ → Fin A.n → ℝ}

private lemma scaled_grad (hg : A.Gradient D) {s : ℕ} (hs : s < T) {p : ℝ → net.Noise T}
    (hS : ∀ i, Slope (fun r => (A.S i).val T s (p r)) (w (A.S i).emb))
    (hD : ∀ i, Slope (fun r => D s i (p r)) (u s i)) :
    Tendsto (fun r => net.gradR T A.gain s (p r) / r^2) atTop (𝓝 (A.signal w u s)) := by
  simp only [hg s hs, sum_div, signal, sq]
  refine tendsto_finsetSum _ fun i _ => ?_
  simpa only [div_mul_div_comm] using Tendsto.mul ((hS i).mul (A.scale s i)) (hD i)

/-- The cotangent slopes on the two rays are opposite, the stream slopes equal. -/
lemma paired (hp : net.Poly) (ht : t ≤ T) (hg : A.Gradient D)
    {p q : ℝ → net.Noise T} (hu : A.signal w u 0 ≠ 0)
    (hS : ∀ s < t, ∀ i, Slope (fun r => (A.S i).val T s (p r)) (w (A.S i).emb))
    (hS' : ∀ s < t, ∀ i, Slope (fun r => (A.S i).val T s (q r)) (w (A.S i).emb))
    (hD : ∀ s < t, ∀ i, Slope (fun r => D s i (p r)) (u s i))
    (hD' : ∀ s < t, ∀ i, Slope (fun r => D s i (q r)) (-u s i)) :
    ∃ b d, b + d = 2 * A.base ∧
      Tendsto (fun r => net.productRow T t (.vpar A.gain) (p r)) atTop (𝓝 b) ∧
      Tendsto (fun r => net.productRow T t (.vpar A.gain) (q r)) atTop (𝓝 d) := by
  refine gain_pair hp A.init hu (fun s hs =>
    scaled_grad hg (hs.trans_le ht) (hS s hs) (hD s hs)) ?_
  intro s hs
  simpa only [signal, mul_neg, sum_neg_distrib] using
    scaled_grad (u := fun s i => -u s i) hg (hs.trans_le ht) (hS' s hs) (hD' s hs)

private lemma norm_live {p : ℝ → net.Noise T} {c b : ℝ} (i : Fin A.n)
    (hc : c ≠ 0) (hs : A.scale t i ≠ 0)
    (hS : Slope (fun r => (A.S i).val T t (p r)) c)
    (hG : Tendsto (fun r => net.productRow T t (.vpar A.gain) (p r)) atTop (𝓝 b))
    (hb : b ≠ 0) : ∃ ξ, A.norm t i ξ ≠ 0 := by
  obtain ⟨r, hr, hg⟩ := ((hS.eventually_ne hc).and (hG.eventually_ne hb)).exists
  exact ⟨p r, mul_ne_zero hs (mul_ne_zero hg hr)⟩

/-- Trained pre-norm input to a dense branch. The first signal is evaluated
    with a step-zero cotangent input to a transpose. Subsequent leading
    cotangents may vanish, change sign, or cancel between tokens. -/
theorem branch (hp : net.Poly) (hw : net.WF) (ht : t ≤ T) (i : Fin A.n)
    (hs : A.scale t i ≠ 0) (d : Fin A.n → net.Mix true)
    (hg : A.Gradient fun s j => (d j).out T s)
    (hw' : w (A.S i).emb ≠ 0) {a : Mat → ℝ} {x : Mat → net.Noise T}
    (hu : A.signal w (fun s j => (d j).lead s a x) 0 ≠ 0) :
    ∃ ξ, A.norm t i ξ ≠ 0 := by
  let R := ray hp hw w (fun k b => if b then a k else 0) (fun k _ => x k)
  let Q := ray hp hw w (fun k b => if b then -a k else 0) (fun k _ => x k)
  have hq (s : ℕ) (h : s ≤ T) (j : Fin A.n) :
      Slope (fun r => (d j).out T s (Q.pt r)) (-(d j).lead s a x) := by
    simpa only [Mix.lead, Q, ite_true, neg_mul, mul_neg, sum_neg_distrib] using (d j).slope Q hp h
  have hS (s : ℕ) (h : s ≤ T) (j : Fin A.n) := (A.S j).slope R hp h (fun _ => rfl)
  have hS' (s : ℕ) (h : s ≤ T) (j : Fin A.n) := (A.S j).slope Q hp h (fun _ => rfl)
  obtain ⟨b, c, e, hb, hc⟩ := paired hp ht hg (p := R.pt) (q := Q.pt) hu
    (fun s h => hS s (h.le.trans ht)) (fun s h => hS' s (h.le.trans ht))
    (fun s h j => (d j).slope R hp (h.le.trans ht)) (fun s h => hq s (h.le.trans ht))
  by_cases h : b = 0
  · exact norm_live i hw' hs (hS' t ht i) hc (fun h' => A.ne (by linarith))
  · exact norm_live i hw' hs (hS t ht i) hb h

end Sites

end TensorEngine.Programs.AdamNet.Net
