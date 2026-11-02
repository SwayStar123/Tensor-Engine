import TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Check.Integrands

/-! Midpoint-rule enclosures of Gaussian expectations (p4b §4.2–§4.3): a leaf check per dyadic cell of [0, 8], chunks
of consecutive cells with claimed partial sums, channels composing chunks over [0, 8] with the Gaussian tail, and the
certificate format (`Cert`) whose `Cert.Ok` the generated files `Window/Cert/*` prove by `decide +kernel`. -/

open MeasureTheory ProbabilityTheory Set

namespace TensorEngine.LearningRateTransfer.Instance.Window.Check

/-- Grid exponent: cell endpoints are n·2^−G. -/
def G : ℕ := 20

/-- The grid point n·2^−G at precision P. -/
def gridPt (n : ℕ) : ℤ := n * Ival.pow2 (P - G)

/-- The largest endpoint magnitude. -/
def Ival.mag (I : Ival) : ℤ := max I.lo.natAbs I.hi.natAbs

/-- Enclosure of ∫ over the cell [a, b]·2^−G: h·f(m) ± (h³/24)·2·sup|J2|, J2 the jet's half second derivative. -/
def cellBound (box : List Ival) (p : List Instr) (a b : ℕ) : Option Ival :=
  if a < b then
    ((ivalOps box ⟨((a + b : ℕ) : ℤ) * Ival.pow2 (P - G - 1), ((a + b : ℕ) : ℤ) * Ival.pow2 (P - G - 1)⟩).eval
      p).bind fun V => ((jetIOps box ⟨gridPt a, gridPt b⟩).eval p).map fun A =>
        let w : ℤ := (b : ℤ) - a
        let e := Ival.cdiv (A.d2.mag * (w * w * w)) (12 * Ival.pow2 (3 * G))
        ⟨(V.lo * w) >>> G - e, Ival.ce G (V.hi * w) + e⟩
  else none

/-- The sum of the cell enclosures over the consecutive grid points a, pts. -/
def chunkSum (box : List Ival) (p : List Instr) : ℕ → List ℕ → Option Ival
  | _, [] => some Ival.zero
  | a, b :: pts => (cellBound box p a b).bind fun I => (chunkSum box p b pts).map (Ival.add I)

/-- The last of a, pts. -/
def lastPt : ℕ → List ℕ → ℕ
  | a, [] => a
  | _, b :: pts => lastPt b pts

/-- Consecutive cells from `start` through `pts` with a claimed enclosure of their integral. -/
structure Chunk where
  start : ℕ
  pts : List ℕ
  claim : Ival

/-- The leaf check of a chunk. -/
def Chunk.check (box : List Ival) (p : List Instr) (c : Chunk) : Bool :=
  match chunkSum box p c.start c.pts with
  | some I => I.subset c.claim
  | none => false

/-- The sum of the claims of contiguous chunks from a to 8. -/
def chainSum : ℕ → List Chunk → Option Ival
  | a, [] => if a = 8 * Nat.pow 2 G then some Ival.zero else none
  | a, c :: cs => if c.start = a then (chainSum (lastPt c.start c.pts) cs).map (Ival.add c.claim) else none

/-- 2·I ± 2^−40: the Gaussian expectation from ∫_0^8 g φ (`GaussianTail`). -/
def gaussIval (I : Ival) : Ival := ⟨2 * I.lo - Ival.pow2 (P - 40), 2 * I.hi + Ival.pow2 (P - 40)⟩

/-- Chunks covering [0, 8] and an enclosure of the Gaussian expectation. -/
structure Channel where
  chunks : List Chunk
  total : Ival

/-- The chunks are contiguous over [0, 8] and their claims give `total`. -/
def Channel.chainOk (ch : Channel) : Bool :=
  match chainSum 0 ch.chunks with
  | some I => (gaussIval I).subset ch.total
  | none => false

/-- A channel is certified for a program and parameter box. -/
def Channel.Ok (box : List Ival) (p : List Instr) (ch : Channel) : Prop :=
  ch.chainOk = true ∧ ∀ c ∈ ch.chunks, c.check box p = true

/-! ### Soundness -/

namespace Ival

lemma abs_le_mag {I : Ival} {x : ℝ} (h : I.Mem x) : |x| ≤ (I.mag : ℝ) / 2 ^ P := by
  have hp : (0 : ℝ) < 2 ^ P := two_pow_pos P
  have hm : (I.mag : ℝ) = max |(I.lo : ℝ)| |(I.hi : ℝ)| := by
    simp [mag, Int.cast_max, Nat.cast_natAbs]
  have hx := abs_le_max_abs_abs ((div_le_iff₀ hp).mp h.1) ((le_div_iff₀ hp).mp h.2)
  rw [abs_mul, abs_of_pos hp, ← hm] at hx
  exact (le_div_iff₀ hp).mpr hx

end Ival

lemma grid_div (n : ℕ) : (gridPt n : ℝ) / 2 ^ P = n / 2 ^ G := by
  simp only [gridPt, Ival.pow2_eq, P, G]
  push_cast
  ring

lemma mid_div (a b : ℕ) :
    ((((a + b : ℕ) : ℤ) * Ival.pow2 (P - G - 1) : ℤ) : ℝ) / 2 ^ P = ((a : ℝ) / 2 ^ G + b / 2 ^ G) / 2 := by
  simp only [Ival.pow2_eq, P, G]
  push_cast
  ring

/-- A cell enclosure contains the integral over the cell, on which the program's function is continuous. -/
theorem cellBound_mem (hM : MidpointRule) {box : List Ival} {ρ : ℕ → ℝ} {p : List Instr} {a b : ℕ} {I : Ival}
    (hρ : InBox box ρ) (h : cellBound box p a b = some I) :
    a < b ∧ I.Mem (∫ x in (a : ℝ) / 2 ^ G..(b : ℝ) / 2 ^ G, denote p ρ x) ∧
      ContinuousOn (denote p ρ) (Icc ((a : ℝ) / 2 ^ G) ((b : ℝ) / 2 ^ G)) := by
  unfold cellBound at h
  split_ifs at h with hab
  obtain ⟨V, hV, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨A, hA, rfl⟩ := Option.map_eq_some_iff.mp h
  set l : ℝ := (a : ℝ) / 2 ^ G
  set r : ℝ := (b : ℝ) / 2 ^ G
  have hp : (0 : ℝ) < 2 ^ P := Ival.two_pow_pos P
  have hg : (0 : ℝ) < 2 ^ G := Ival.two_pow_pos G
  have hlr : l < r := div_lt_div_of_pos_right (by exact_mod_cast hab) hg
  have hcell : ∀ x ∈ Icc l r, Ival.Mem ⟨gridPt a, gridPt b⟩ x := fun x hx =>
    ⟨by rw [grid_div]; exact hx.1, by rw [grid_div]; exact hx.2⟩
  have hm := ival_mem hρ (x := (l + r) / 2) ⟨by rw [mid_div], by rw [mid_div]⟩ hV
  have hjet := fun x hx => jet_mem hρ hA (hcell x hx)
  have hmid := hM (denote p ρ) (deriv1 p ρ) (fun x => 2 * deriv2 p ρ x) l r (2 * (A.d2.mag / 2 ^ P)) hlr.le
    (fun x hx => (hjet x hx).2.2.2.1) (fun x hx => (hjet x hx).2.2.2.2) (fun x hx => by
      rw [abs_mul, abs_two]
      exact mul_le_mul_of_nonneg_left (Ival.abs_le_mag (hjet x hx).2.2.1) (by norm_num))
  refine ⟨hab, ?_, fun x hx => ((hjet x hx).2.2.2.1.continuousAt).continuousWithinAt⟩
  dsimp only
  set e := Ival.cdiv (A.d2.mag * (((b : ℤ) - a) * ((b : ℤ) - a) * ((b : ℤ) - a))) (12 * Ival.pow2 (3 * G))
  have hrl : r - l = ((b : ℝ) - a) / 2 ^ G := by
    simp only [l, r]
    ring
  have hrl0 : 0 ≤ r - l := by linarith
  have hw : ((((b : ℤ) - a : ℤ)) : ℝ) = (b : ℝ) - a := by push_cast; ring
  have he : 2 * ((A.d2.mag : ℝ) / 2 ^ P) * (r - l) ^ 3 / 24 ≤ (e : ℝ) / 2 ^ P := by
    refine le_trans (le_of_eq ?_) (div_le_div_of_nonneg_right (Ival.le_cdiv _ _ (by
      rw [Ival.pow2_eq]; positivity)) hp.le)
    rw [hrl, Ival.pow2_eq]
    push_cast
    norm_num [G, P]
    ring
  obtain ⟨hm1, hm2⟩ := hm
  have hlo : (((V.lo * ((b : ℤ) - a)) >>> G : ℤ) : ℝ) / 2 ^ P ≤ (r - l) * denote p ρ ((l + r) / 2) :=
    calc _ ≤ ((V.lo * ((b : ℤ) - a) : ℤ) : ℝ) / 2 ^ G / 2 ^ P :=
          div_le_div_of_nonneg_right (Ival.shiftRight_le _ _) hp.le
      _ = (V.lo : ℝ) / 2 ^ P * (r - l) := by
          rw [hrl, Int.cast_mul, hw]
          ring
      _ ≤ denote p ρ ((l + r) / 2) * (r - l) := mul_le_mul_of_nonneg_right hm1 hrl0
      _ = _ := mul_comm _ _
  have hhi : (r - l) * denote p ρ ((l + r) / 2) ≤ (Ival.ce G (V.hi * ((b : ℤ) - a)) : ℝ) / 2 ^ P :=
    calc _ = denote p ρ ((l + r) / 2) * (r - l) := mul_comm _ _
      _ ≤ (V.hi : ℝ) / 2 ^ P * (r - l) := mul_le_mul_of_nonneg_right hm2 hrl0
      _ = ((V.hi * ((b : ℤ) - a) : ℤ) : ℝ) / 2 ^ G / 2 ^ P := by
          rw [hrl, Int.cast_mul, hw]
          ring
      _ ≤ _ := div_le_div_of_nonneg_right (Ival.le_ce _ _) hp.le
  rw [abs_le] at hmid
  constructor
  · rw [Int.cast_sub, sub_div]
    linarith [hmid.1]
  · rw [Int.cast_add, add_div]
    linarith [hmid.2]

/-- A chunk sum contains the integral over the chunk. -/
theorem chunkSum_mem (hM : MidpointRule) {box : List Ival} {ρ : ℕ → ℝ} {p : List Instr} (hρ : InBox box ρ) :
    ∀ (pts : List ℕ) (a : ℕ) {I : Ival}, chunkSum box p a pts = some I →
      I.Mem (∫ x in (a : ℝ) / 2 ^ G..(lastPt a pts : ℝ) / 2 ^ G, denote p ρ x) ∧ a ≤ lastPt a pts ∧
        IntervalIntegrable (denote p ρ) volume ((a : ℝ) / 2 ^ G) ((lastPt a pts : ℝ) / 2 ^ G)
  | [], a, I, h => by
    obtain rfl := (Option.some_inj.mp h).symm
    exact ⟨by simpa [lastPt] using Ival.mem_zero, le_rfl, IntervalIntegrable.refl⟩
  | b :: pts, a, I, h => by
    obtain ⟨J, hJ, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨K, hK, rfl⟩ := Option.map_eq_some_iff.mp h
    obtain ⟨hab, hJm, hcont⟩ := cellBound_mem hM hρ hJ
    obtain ⟨hKm, hb, hKi⟩ := chunkSum_mem hM hρ pts b hK
    have hg : (0 : ℝ) < 2 ^ G := Ival.two_pow_pos G
    have hle : (a : ℝ) / 2 ^ G ≤ b / 2 ^ G := div_le_div_of_nonneg_right (by exact_mod_cast hab.le) hg.le
    have hJi : IntervalIntegrable (denote p ρ) volume ((a : ℝ) / 2 ^ G) (b / 2 ^ G) :=
      (hcont.mono (by rw [uIcc_of_le hle])).intervalIntegrable
    refine ⟨?_, hab.le.trans hb, hJi.trans hKi⟩
    rw [lastPt, ← intervalIntegral.integral_add_adjacent_intervals hJi hKi]
    exact Ival.memAt_add hJm hKm

/-- Contiguous checked chunks: the claims sum to an enclosure of the integral from a to 8. -/
theorem chainSum_mem (hM : MidpointRule) {box : List Ival} {ρ : ℕ → ℝ} {p : List Instr} (hρ : InBox box ρ) :
    ∀ (cs : List Chunk) (a : ℕ) {I : Ival}, chainSum a cs = some I → (∀ c ∈ cs, c.check box p = true) →
      I.Mem (∫ x in (a : ℝ) / 2 ^ G..8, denote p ρ x) ∧
        IntervalIntegrable (denote p ρ) volume ((a : ℝ) / 2 ^ G) 8
  | [], a, I, h, _ => by
    simp only [chainSum] at h
    split_ifs at h with ha
    obtain rfl := (Option.some_inj.mp h).symm
    have h8 : (a : ℝ) / 2 ^ G = 8 := by
      rw [ha]
      norm_num [G]
    rw [h8]
    exact ⟨by simpa using Ival.mem_zero, IntervalIntegrable.refl⟩
  | c :: cs, a, I, h, hc => by
    simp only [chainSum] at h
    split_ifs at h with ha
    obtain ⟨K, hK, rfl⟩ := Option.map_eq_some_iff.mp h
    have hchk := hc c (List.mem_cons_self ..)
    unfold Chunk.check at hchk
    split at hchk
    case h_2 => exact absurd hchk (by decide)
    rename_i J hJ
    obtain ⟨hJm, -, hJi⟩ := chunkSum_mem hM hρ c.pts c.start hJ
    obtain ⟨hKm, hKi⟩ := chainSum_mem hM hρ cs _ hK fun c' hc' => hc c' (List.mem_cons_of_mem _ hc')
    rw [← ha]
    refine ⟨?_, hJi.trans hKi⟩
    rw [← intervalIntegral.integral_add_adjacent_intervals hJi hKi]
    exact Ival.memAt_add (Ival.subset_sound hchk hJm) hKm

/-- A certified channel encloses the Gaussian expectation of a regular integrand computed by its program. -/
theorem Channel.mem (hM : MidpointRule) (hT : GaussianTail) {g : ℝ → ℝ} (hg : Regular g) {box : List Ival}
    {ρ : ℕ → ℝ} {p : List Instr} (hρ : InBox box ρ) (hden : ∀ x, denote p ρ x = g x * gaussianPDFReal 0 1 x)
    {ch : Channel} (h : ch.Ok box p) : ch.total.Mem (∫ x, g x ∂γ) := by
  obtain ⟨hc, hk⟩ := h
  unfold Channel.chainOk at hc
  split at hc
  case h_2 => exact absurd hc (by decide)
  rename_i I hI
  have hm := (chainSum_mem hM hρ ch.chunks 0 hI hk).1
  simp only [CharP.cast_eq_zero, zero_div] at hm
  rw [show denote p ρ = fun x => g x * gaussianPDFReal 0 1 x from funext hden] at hm
  beta_reduce at hm
  have ht := abs_le.mp (hT g hg.1 hg.2.1 hg.2.2)
  have h40 : (Ival.pow2 (P - 40) : ℝ) / 2 ^ P = 2 ^ (-40 : ℤ) := by
    simp only [Ival.pow2_eq, P]
    norm_num
  rw [zpow_neg, zpow_ofNat] at ht h40
  refine Ival.subset_sound hc ⟨?_, ?_⟩
  · simp only [gaussIval, Int.cast_sub, Int.cast_mul, sub_div, h40]
    have := hm.1
    push_cast
    rw [mul_div_assoc]
    linarith [ht.1]
  · simp only [gaussIval, Int.cast_add, Int.cast_mul, add_div, h40]
    have := hm.2
    push_cast
    rw [mul_div_assoc]
    linarith [ht.2]

/-! ### The certificate format -/

/-- The real parameter vector of a list. -/
noncomputable def params (l : List ℝ) (i : ℕ) : ℝ := l.getD i 0

lemma inBox_params : ∀ {box : List Ival} {l : List ℝ}, List.Forall₂ (fun I x => Ival.Mem I x) box l →
    InBox box (params l)
  | _, _, .nil, i => by
    cases i <;> simpa [params, nth] using Ival.mem_zero
  | _, _, .cons h hs, i => by
    cases i with
    | zero => exact h
    | succ i => simpa [params, nth] using inBox_params hs i

/-- The parameter box (β, s) at one step s. -/
def pointBox (Iβ : Ival) (s : ℚ) : List Ival := [Iβ, Ival.ofRat s s]

/-- A slab [a, b] with centre s0: channels of C̃, ∫ qInt, D̃ at s0 and of C̃′, Q̃′, D̃′ over the slab. -/
structure Slab where
  a : ℚ
  b : ℚ
  s0 : ℚ
  c0 : Channel
  q0 : Channel
  d0 : Channel
  c1 : Channel
  q1 : Channel
  d1 : Channel

/-- An endpoint s: channels of C̃, ∫ qInt, D̃ at s, the outer parameter box and the channel of F̃. -/
structure Endpoint where
  s : ℚ
  c : Channel
  q : Channel
  d : Channel
  box : List Ival
  f : Channel

/-- The whole certificate: q, β, the slabs of [1, 3] and of [3, 5], and the endpoints 3 and 5. -/
structure Cert where
  q : Channel
  beta : Channel
  lo : List Slab
  hi : List Slab
  e3 : Endpoint
  e5 : Endpoint

/-- The channels of a slab are certified. -/
def Slab.Ok (Iβ : Ival) (sl : Slab) : Prop :=
  sl.c0.Ok (pointBox Iβ sl.s0) cIntProg ∧ sl.q0.Ok (pointBox Iβ sl.s0) qIntProg ∧
    sl.d0.Ok (pointBox Iβ sl.s0) dIntProg ∧ sl.c1.Ok [Iβ, Ival.ofRat sl.a sl.b] cInt'Prog ∧
    sl.q1.Ok [Iβ, Ival.ofRat sl.a sl.b] qInt'Prog ∧ sl.d1.Ok [Iβ, Ival.ofRat sl.a sl.b] dInt'Prog

/-- The channels of an endpoint are certified. -/
def Endpoint.Ok (Iβ : Ival) (ep : Endpoint) : Prop :=
  ep.c.Ok (pointBox Iβ ep.s) cIntProg ∧ ep.q.Ok (pointBox Iβ ep.s) qIntProg ∧
    ep.d.Ok (pointBox Iβ ep.s) dIntProg ∧ ep.f.Ok ep.box outerProg

/-- Every channel of the certificate is certified. -/
def Cert.Ok (c : Cert) : Prop :=
  c.q.Ok [] qProg ∧ c.beta.Ok [c.q.total] betaProg ∧ (∀ sl ∈ c.lo, sl.Ok c.beta.total) ∧
    (∀ sl ∈ c.hi, sl.Ok c.beta.total) ∧ c.e3.Ok c.beta.total ∧ c.e5.Ok c.beta.total

end TensorEngine.LearningRateTransfer.Instance.Window.Check
