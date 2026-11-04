import TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Check.Program
import TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Spec

/-! Enclosures of Gaussian expectations (p4b §4.2–§4.3) for all output slots of a program at once: per dyadic cell of
[0, 8] the midpoint rule (the value at the midpoint, the error from the jet over the cell) or the flat rule (the
width times an enclosure over the whole cell), chunks of consecutive cells with claimed partial sums, and channels
composing chunks over [0, 8] with the Gaussian tail. -/

open MeasureTheory ProbabilityTheory Set

namespace TensorEngine.LearningRateTransfer.Instance.Window.Check

/-- Grid exponent: cell endpoints are n·2^−G. -/
def G : ℕ := 20

/-- The grid point n·2^−G at precision P. -/
def gridPt (n : ℕ) : ℤ := n * Ival.pow2 (P - G)

/-- Componentwise inclusion of two lists of intervals of the same length. -/
def boxSub : List Ival → List Ival → Bool
  | [], [] => true
  | I :: is, J :: js => I.subset J && boxSub is js
  | _, _ => false

/-- The midpoint rule on a cell of width w·2^−G: h·V ± (h³/24)·2·sup|J2|, V ∋ f(m), A the jet over the cell. -/
def midOf (w : ℤ) (V : Ival) (A : IJ) : Ival :=
  let e := Ival.cdiv (A.d2.mag * (w * w * w)) (12 * Ival.pow2 (3 * G))
  ⟨(V.lo * w) >>> G - e, Ival.ce G (V.hi * w) + e⟩

/-- The flat rule on a cell of width w·2^−G: h·I, I ∋ f over the cell. -/
def flatOf (w : ℤ) (I : Ival) : Ival := ⟨(I.lo * w) >>> G, Ival.ce G (I.hi * w)⟩

/-- Enclosures of the integrals of the output slots ks over the cell [a, b]·2^−G by the flat or the midpoint rule. -/
def cellBound (box : List Ival) (p : List Instr) (ks : List ℕ) (flat : Bool) (a b : ℕ) : Option (List Ival) :=
  if a < b then
    bif flat then ((ivalOps box ⟨gridPt a, gridPt b⟩).outs p ks).map (List.map (flatOf ((b : ℤ) - a)))
    else ((ivalOps box ⟨((a + b : ℕ) : ℤ) * Ival.pow2 (P - G - 1), ((a + b : ℕ) : ℤ) * Ival.pow2 (P - G - 1)⟩).outs
      p ks).bind fun Vs => ((jetIOps box ⟨gridPt a, gridPt b⟩).outs p ks).map (List.zipWith (midOf ((b : ℤ) - a)) Vs)
  else none

/-- The sums of the cell enclosures over the consecutive grid points a, pts. -/
def chunkSum (box : List Ival) (p : List Instr) (ks : List ℕ) (flat : Bool) : ℕ → List ℕ → Option (List Ival)
  | _, [] => some (ks.map fun _ => Ival.zero)
  | a, b :: pts =>
    (cellBound box p ks flat a b).bind fun I => (chunkSum box p ks flat b pts).map (List.zipWith Ival.add I)

/-- The last of a, pts. -/
def lastPt : ℕ → List ℕ → ℕ
  | a, [] => a
  | _, b :: pts => lastPt b pts

/-- Consecutive cells from `start` through `pts`, all by the flat or all by the midpoint rule, with claimed enclosures
of the integrals of the output slots over them. -/
structure Chunk where
  start : ℕ
  pts : List ℕ
  flat : Bool
  claim : List Ival

/-- The leaf check of a chunk. -/
def Chunk.check (box : List Ival) (p : List Instr) (ks : List ℕ) (c : Chunk) : Bool :=
  match chunkSum box p ks c.flat c.start c.pts with
  | some I => boxSub I c.claim
  | none => false

/-- The sums of the claims of contiguous chunks from a to 8. -/
def chainSum (ks : List ℕ) : ℕ → List Chunk → Option (List Ival)
  | a, [] => if a = 8 * Nat.pow 2 G then some (ks.map fun _ => Ival.zero) else none
  | a, c :: cs => if c.start = a then (chainSum ks (lastPt c.start c.pts) cs).map (List.zipWith Ival.add c.claim)
    else none

/-- 2·I ± 2^−t: a Gaussian expectation from an enclosure I of ∫_0^8 g φ and a tail bound 2^−t. -/
def gaussTail (t : ℕ) (I : Ival) : Ival := ⟨2 * I.lo - Ival.pow2 (P - t), 2 * I.hi + Ival.pow2 (P - t)⟩

/-- Chunks covering [0, 8] and enclosures of the Gaussian expectations of the output slots. -/
structure Channel where
  chunks : List Chunk
  total : List Ival

/-- The i-th total. -/
def Channel.val (ch : Channel) (i : ℕ) : Ival := nth Ival.zero ch.total i

/-- The chunks are contiguous over [0, 8] and their claims give `total`. -/
def Channel.chainOk (ks : List ℕ) (ch : Channel) : Bool :=
  match chainSum ks 0 ch.chunks with
  | some I => boxSub (I.map (gaussTail 40)) ch.total
  | none => false

/-- A channel is certified for a program, its output slots and a parameter box. -/
def Channel.Ok (box : List Ival) (p : List Instr) (ks : List ℕ) (ch : Channel) : Prop :=
  ch.chainOk ks = true ∧ ∀ c ∈ ch.chunks, c.check box p ks = true

/-! ### Lists -/

lemma forall₂_map_same {α β : Type} {R : α → β → Prop} {f : α → β} {l : List α} :
    List.Forall₂ R l (l.map f) ↔ ∀ a ∈ l, R a (f a) := by
  rw [List.forall₂_map_right_iff, List.forall₂_same]

lemma forall₂_zipWith {α β γ δ : Type} {P : α → β → Prop} {Q : α → γ → Prop} {R : α → δ → Prop}
    {f : β → γ → δ} : ∀ {as : List α} {bs : List β} {cs : List γ}, (∀ a ∈ as, ∀ b c, P a b → Q a c → R a (f b c)) →
      List.Forall₂ P as bs → List.Forall₂ Q as cs → List.Forall₂ R as (List.zipWith f bs cs)
  | _, _, _, _, .nil, .nil => .nil
  | _, _, _, H, .cons h1 t1, .cons h2 t2 =>
    .cons (H _ List.mem_cons_self _ _ h1 h2) (forall₂_zipWith (fun a ha => H a (List.mem_cons_of_mem _ ha)) t1 t2)

/-- Two relations from the same list give one between their right lists. -/
lemma forall₂_comb {α β γ : Type} {P : α → β → Prop} {Q : α → γ → Prop} {R : β → γ → Prop} :
    ∀ {as : List α} {bs : List β} {cs : List γ}, (∀ a, ∀ b ∈ bs, ∀ c, P a b → Q a c → R b c) →
      List.Forall₂ P as bs → List.Forall₂ Q as cs → List.Forall₂ R bs cs
  | _, _, _, _, .nil, .nil => .nil
  | _, _, _, H, .cons h1 t1, .cons h2 t2 =>
    .cons (H _ _ List.mem_cons_self _ h1 h2) (forall₂_comb (fun a b hb => H a b (List.mem_cons_of_mem _ hb)) t1 t2)

lemma forall₂_exists {α β : Type} {R : α → β → Prop} :
    ∀ {as : List α} {bs : List β}, List.Forall₂ R as bs → ∀ a ∈ as, ∃ b ∈ bs, R a b
  | _, _, .cons h _, _, .head _ => ⟨_, List.mem_cons_self, h⟩
  | _, _, .cons _ t, a, .tail _ ha => by
    obtain ⟨b, hb, h⟩ := forall₂_exists t a ha
    exact ⟨b, List.mem_cons_of_mem _ hb, h⟩

/-- A relation between two lists of the same length holds for every y with S y once it holds at each such y. -/
lemma forall₂_forall {α β γ : Type} {R : γ → α → β → Prop} {S : γ → Prop} :
    ∀ {as : List α} {bs : List β}, as.length = bs.length → (∀ y, S y → List.Forall₂ (R y) as bs) →
      List.Forall₂ (fun a b => ∀ y, S y → R y a b) as bs
  | [], [], _, _ => .nil
  | _ :: _, _ :: _, hl, h => .cons (fun y hy => (List.forall₂_cons.mp (h y hy)).1)
    (forall₂_forall (by simpa using hl) fun y hy => (List.forall₂_cons.mp (h y hy)).2)
  | [], _ :: _, hl, _ => absurd hl (by simp)
  | _ :: _, [], hl, _ => absurd hl (by simp)

/-- A relation between output slots and functions holds at every x once it holds at each x: the bridges prove all
outputs at one x, so the program's run unfolds once for all of them. -/
lemma forall₂_of_forall {α β : Type} {R : α → β → ℝ → Prop} {ks : List α} {gs : List β}
    (h : ∀ x, List.Forall₂ (fun k g => R k g x) ks gs) : List.Forall₂ (fun k g => ∀ x, R k g x) ks gs :=
  (forall₂_forall (S := fun _ => True) (h 0).length_eq fun x _ => h x).imp fun _ _ h x => h x trivial

lemma boxSub_forall₂ {α : Type} {f : α → ℝ} :
    ∀ {as : List α} {l box : List Ival}, List.Forall₂ (fun a (I : Ival) => I.Mem (f a)) as l →
      boxSub l box = true → List.Forall₂ (fun a (J : Ival) => J.Mem (f a)) as box
  | _, [], [], h, _ => h
  | _, _ :: _, _ :: _, .cons h hl, hs => by
    simp only [boxSub, Bool.and_eq_true] at hs
    exact .cons (Ival.subset_sound hs.1 h) (boxSub_forall₂ hl hs.2)
  | _, [], _ :: _, _, hs => by simp [boxSub] at hs
  | _, _ :: _, [], _, hs => by simp [boxSub] at hs

/-! ### Soundness -/

lemma grid_div (n : ℕ) : (gridPt n : ℝ) / 2 ^ P = n / 2 ^ G := by
  simp only [gridPt, Ival.pow2_eq, P, G]
  push_cast
  ring

lemma mid_div (a b : ℕ) :
    ((((a + b : ℕ) : ℤ) * Ival.pow2 (P - G - 1) : ℤ) : ℝ) / 2 ^ P = ((a : ℝ) / 2 ^ G + b / 2 ^ G) / 2 := by
  simp only [Ival.pow2_eq, P, G]
  push_cast
  ring

lemma width_div (a b : ℕ) : (b : ℝ) / 2 ^ G - a / 2 ^ G = ((((b : ℤ) - a : ℤ)) : ℝ) / 2 ^ G := by
  push_cast
  ring

/-- Points of the cell [a, b]·2^−G lie in its grid interval. -/
lemma mem_cell {a b : ℕ} {x : ℝ} (hx : x ∈ Icc ((a : ℝ) / 2 ^ G) ((b : ℝ) / 2 ^ G)) :
    Ival.Mem ⟨gridPt a, gridPt b⟩ x := by
  constructor
  · rw [grid_div]
    exact hx.1
  · rw [grid_div]
    exact hx.2

/-- The rounded multiple of an interval by w·2^−G = h contains what lies between the h-multiples of its ends. -/
lemma scale_mem {I : Ival} {w : ℤ} {h y : ℝ} (hh : h = (w : ℝ) / 2 ^ G)
    (hlo : (I.lo : ℝ) / 2 ^ P * h ≤ y) (hhi : y ≤ (I.hi : ℝ) / 2 ^ P * h) :
    (((I.lo * w) >>> G : ℤ) : ℝ) / 2 ^ P ≤ y ∧ y ≤ (Ival.ce G (I.hi * w) : ℝ) / 2 ^ P := by
  have hp : (0 : ℝ) < 2 ^ P := Ival.two_pow_pos P
  constructor
  · calc _ ≤ ((I.lo * w : ℤ) : ℝ) / 2 ^ G / 2 ^ P := div_le_div_of_nonneg_right (Ival.shiftRight_le _ _) hp.le
      _ = (I.lo : ℝ) / 2 ^ P * h := by
          rw [hh, Int.cast_mul]
          ring
      _ ≤ y := hlo
  · calc y ≤ (I.hi : ℝ) / 2 ^ P * h := hhi
      _ = ((I.hi * w : ℤ) : ℝ) / 2 ^ G / 2 ^ P := by
          rw [hh, Int.cast_mul]
          ring
      _ ≤ _ := div_le_div_of_nonneg_right (Ival.le_ce _ _) hp.le

/-- The flat rule: h times an enclosure over the cell encloses the integral of a continuous function. -/
theorem flatOf_mem {f : ℝ → ℝ} (hf : Continuous f) {a b : ℕ} (hab : a < b) {I : Ival}
    (hI : ∀ x ∈ Icc ((a : ℝ) / 2 ^ G) ((b : ℝ) / 2 ^ G), I.Mem (f x)) :
    (flatOf ((b : ℤ) - a) I).Mem (∫ x in (a : ℝ) / 2 ^ G..(b : ℝ) / 2 ^ G, f x) := by
  set l : ℝ := (a : ℝ) / 2 ^ G
  set r : ℝ := (b : ℝ) / 2 ^ G
  have hlr : l ≤ r := div_le_div_of_nonneg_right (by exact_mod_cast hab.le) (Ival.two_pow_pos G).le
  have hi := hf.intervalIntegrable (μ := volume) l r
  have h1 := intervalIntegral.integral_mono_on hlr intervalIntegrable_const hi fun x hx => (hI x hx).1
  have h2 := intervalIntegral.integral_mono_on hlr hi intervalIntegrable_const fun x hx => (hI x hx).2
  rw [intervalIntegral.integral_const, smul_eq_mul] at h1 h2
  exact scale_mem (h := r - l) (width_div a b) (by linarith) (by linarith)

/-- The midpoint rule: a cell enclosure contains the integral over the cell. -/
theorem midOf_mem (hM : MidpointRule) {p : List Instr} {ρ : ℕ → ℝ} {k a b : ℕ} (hab : a < b) {V : Ival} {A : IJ}
    (hV : V.Mem (denote p k ρ (((a : ℝ) / 2 ^ G + b / 2 ^ G) / 2)))
    (hA : JetMem p ρ ⟨gridPt a, gridPt b⟩ k A) :
    (midOf ((b : ℤ) - a) V A).Mem (∫ x in (a : ℝ) / 2 ^ G..(b : ℝ) / 2 ^ G, denote p k ρ x) := by
  set l : ℝ := (a : ℝ) / 2 ^ G
  set r : ℝ := (b : ℝ) / 2 ^ G
  have hp : (0 : ℝ) < 2 ^ P := Ival.two_pow_pos P
  have hlr : l < r := div_lt_div_of_pos_right (by exact_mod_cast hab) (Ival.two_pow_pos G)
  have hjet := fun x hx => hA x (mem_cell hx)
  have hmid := hM (denote p k ρ) (deriv1 p k ρ) (fun x => 2 * deriv2 p k ρ x) l r (2 * (A.d2.mag / 2 ^ P)) hlr.le
    (fun x hx => (hjet x hx).2.2.2.1) (fun x hx => (hjet x hx).2.2.2.2) (fun x hx => by
      rw [abs_mul, abs_two]
      exact mul_le_mul_of_nonneg_left (Ival.abs_le_mag (hjet x hx).2.2.1) (by norm_num))
  set e := Ival.cdiv (A.d2.mag * (((b : ℤ) - a) * ((b : ℤ) - a) * ((b : ℤ) - a))) (12 * Ival.pow2 (3 * G))
  have hrl : r - l = ((((b : ℤ) - a : ℤ)) : ℝ) / 2 ^ G := width_div a b
  have he : 2 * ((A.d2.mag : ℝ) / 2 ^ P) * (r - l) ^ 3 / 24 ≤ (e : ℝ) / 2 ^ P := by
    have hd : (0 : ℤ) < 12 * Ival.pow2 (3 * G) := by
      rw [Ival.pow2_eq]
      positivity
    refine le_trans (le_of_eq ?_) (div_le_div_of_nonneg_right (Ival.le_cdiv _ _ hd) hp.le)
    rw [hrl, Ival.pow2_eq]
    push_cast
    norm_num [G, P]
    ring
  obtain ⟨hlo, hhi⟩ := scale_mem hrl (y := (r - l) * denote p k ρ ((l + r) / 2))
    ((mul_le_mul_of_nonneg_right hV.1 (sub_nonneg.mpr hlr.le)).trans_eq (mul_comm _ _))
    ((mul_comm _ _).trans_le (mul_le_mul_of_nonneg_right hV.2 (sub_nonneg.mpr hlr.le)))
  rw [abs_le] at hmid
  constructor
  · simp only [midOf, Int.cast_sub, sub_div]
    linarith [hmid.1]
  · simp only [midOf, Int.cast_add, add_div]
    linarith [hmid.2]

/-- The cell enclosures of the output slots contain their integrals over the cell. -/
theorem cellBound_mem (hM : MidpointRule) {box : List Ival} {ρ : ℕ → ℝ} {p : List Instr} {ks : List ℕ}
    (hρ : InBox box ρ) (hc : ∀ k ∈ ks, Continuous (denote p k ρ)) {flat : Bool} {a b : ℕ} {Is : List Ival}
    (h : cellBound box p ks flat a b = some Is) :
    a < b ∧ ∃ F : ℕ → Ival, Is = ks.map F ∧
      ∀ k ∈ ks, (F k).Mem (∫ x in (a : ℝ) / 2 ^ G..(b : ℝ) / 2 ^ G, denote p k ρ x) := by
  unfold cellBound at h
  split_ifs at h with hab
  refine ⟨hab, ?_⟩
  cases flat with
  | true =>
    obtain ⟨Js, hJs, rfl⟩ := Option.map_eq_some_iff.mp h
    obtain ⟨F, rfl, hF⟩ := ival_mem hρ hJs
    exact ⟨_, List.map_map, fun k hk => flatOf_mem (hc k hk) hab fun x hx => hF k hk x (mem_cell hx)⟩
  | false =>
    obtain ⟨Vs, hVs, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨As, hAs, rfl⟩ := Option.map_eq_some_iff.mp h
    obtain ⟨F, rfl, hF⟩ := ival_mem hρ hVs
    obtain ⟨H, rfl, hH⟩ := jet_mem hρ hAs
    refine ⟨fun k => midOf ((b : ℤ) - a) (F k) (H k), by rw [List.zipWith_map, List.zipWith_self], fun k hk => ?_⟩
    exact midOf_mem hM hab (hF k hk _ ⟨by rw [mid_div], by rw [mid_div]⟩) (hH k hk)

/-- A chunk sum contains the integrals over the chunk. -/
theorem chunkSum_mem (hM : MidpointRule) {box : List Ival} {ρ : ℕ → ℝ} {p : List Instr} {ks : List ℕ}
    (hρ : InBox box ρ) (hc : ∀ k ∈ ks, Continuous (denote p k ρ)) {flat : Bool} :
    ∀ (pts : List ℕ) (a : ℕ) {Is : List Ival}, chunkSum box p ks flat a pts = some Is →
      a ≤ lastPt a pts ∧ ∃ F : ℕ → Ival, Is = ks.map F ∧
        ∀ k ∈ ks, (F k).Mem (∫ x in (a : ℝ) / 2 ^ G..(lastPt a pts : ℝ) / 2 ^ G, denote p k ρ x)
  | [], a, Is, h => by
    obtain rfl := (Option.some_inj.mp h).symm
    exact ⟨le_rfl, fun _ => Ival.zero, rfl, fun k _ => by simpa [lastPt] using Ival.mem_zero⟩
  | b :: pts, a, Is, h => by
    obtain ⟨J, hJ, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨K, hK, rfl⟩ := Option.map_eq_some_iff.mp h
    obtain ⟨hab, F, rfl, hF⟩ := cellBound_mem hM hρ hc hJ
    obtain ⟨hb, H, rfl, hH⟩ := chunkSum_mem hM hρ hc pts b hK
    refine ⟨hab.le.trans hb, fun k => (F k).add (H k), by rw [List.zipWith_map, List.zipWith_self], fun k hk => ?_⟩
    rw [lastPt, ← intervalIntegral.integral_add_adjacent_intervals ((hc k hk).intervalIntegrable _ _)
      ((hc k hk).intervalIntegrable _ _)]
    exact Ival.memAt_add (hF k hk) (hH k hk)

/-- Contiguous chunks whose claims enclose their integrals: the claims sum to enclosures of the integrals from a
to 8. -/
theorem chainSum_mem {ks : List ℕ} {f : ℕ → ℝ → ℝ} (hc : ∀ k ∈ ks, Continuous (f k)) :
    ∀ (cs : List Chunk) (a : ℕ) {Is : List Ival}, chainSum ks a cs = some Is →
      (∀ c ∈ cs, List.Forall₂ (fun k (J : Ival) =>
        J.Mem (∫ x in (c.start : ℝ) / 2 ^ G..(lastPt c.start c.pts : ℝ) / 2 ^ G, f k x)) ks c.claim) →
      List.Forall₂ (fun k (I : Ival) => I.Mem (∫ x in (a : ℝ) / 2 ^ G..8, f k x)) ks Is
  | [], a, Is, h, _ => by
    simp only [chainSum] at h
    split_ifs at h with ha
    obtain rfl := (Option.some_inj.mp h).symm
    have h8 : (a : ℝ) / 2 ^ G = 8 := by
      rw [ha]
      norm_num [G]
    refine forall₂_map_same.mpr fun k _ => ?_
    rw [h8, intervalIntegral.integral_same]
    exact Ival.mem_zero
  | c :: cs, a, Is, h, hcs => by
    simp only [chainSum] at h
    split_ifs at h with ha
    obtain ⟨K, hK, rfl⟩ := Option.map_eq_some_iff.mp h
    have hrest := chainSum_mem hc cs _ hK fun c' hc' => hcs c' (List.mem_cons_of_mem _ hc')
    rw [← ha]
    refine forall₂_zipWith (fun k hk I J hI hJ => ?_) (hcs c List.mem_cons_self) hrest
    rw [← intervalIntegral.integral_add_adjacent_intervals ((hc k hk).intervalIntegrable _ _)
      ((hc k hk).intervalIntegrable _ _)]
    exact Ival.memAt_add hI hJ

/-- The tail 2^−t at precision P. -/
lemma pow2_tail {t : ℕ} (ht : t ≤ P) : (Ival.pow2 (P - t) : ℝ) / 2 ^ P = 2 ^ (-(t : ℤ)) := by
  rw [Ival.pow2_eq, Int.cast_pow, Int.cast_ofNat, ← zpow_natCast, ← zpow_natCast, ← zpow_sub₀ two_ne_zero,
    Nat.cast_sub ht]
  congr 1
  ring

/-- The Gaussian expectation from an enclosure of twice the half-domain integral and the tail. -/
lemma mem_gaussTail {t : ℕ} {I : Ival} {v E : ℝ} (hI : I.Mem v)
    (hE : |E - 2 * v| ≤ (Ival.pow2 (P - t) : ℝ) / 2 ^ P) : (gaussTail t I).Mem E := by
  obtain ⟨h1, h2⟩ := abs_le.mp hE
  constructor
  · simp only [gaussTail, Int.cast_sub, Int.cast_mul, sub_div]
    have := hI.1
    push_cast
    rw [mul_div_assoc]
    generalize ((Ival.pow2 (P - t) : ℤ) : ℝ) / 2 ^ P = c at h1 ⊢
    generalize (I.lo : ℝ) / 2 ^ P = l at this ⊢
    linarith
  · simp only [gaussTail, Int.cast_add, Int.cast_mul, add_div]
    have := hI.2
    push_cast
    rw [mul_div_assoc]
    generalize ((Ival.pow2 (P - t) : ℤ) : ℝ) / 2 ^ P = c at h2 ⊢
    generalize (I.hi : ℝ) / 2 ^ P = u at this ⊢
    linarith

/-- Slots ks of p compute the integrands gs times the Gaussian density. -/
def Computes (p : List Instr) (ks : List ℕ) (ρ : ℕ → ℝ) (gs : List (ℝ → ℝ)) : Prop :=
  List.Forall₂ (fun k (g : ℝ → ℝ) => ∀ x, denote p k ρ x = g x * gaussianPDFReal 0 1 x) ks gs

/-- A certified channel encloses the Gaussian expectations of the regular integrands its output slots compute. -/
theorem Channel.mem (hM : MidpointRule) (hT : GaussianTail) {gs : List (ℝ → ℝ)} (hg : ∀ g ∈ gs, Regular g)
    {box : List Ival} {ρ : ℕ → ℝ} {p : List Instr} {ks : List ℕ} (hρ : InBox box ρ) (hden : Computes p ks ρ gs)
    {ch : Channel} (h : ch.Ok box p ks) : List.Forall₂ (fun g (I : Ival) => I.Mem (∫ x, g x ∂γ)) gs ch.total := by
  obtain ⟨hc, hk⟩ := h
  have hφ : Continuous (gaussianPDFReal 0 1) := by
    unfold gaussianPDFReal
    fun_prop
  have hcont : ∀ k ∈ ks, Continuous (denote p k ρ) := fun k hk => by
    obtain ⟨g, hgm, hkg⟩ := forall₂_exists hden k hk
    rw [show denote p k ρ = fun x => g x * gaussianPDFReal 0 1 x from funext hkg]
    exact (hg g hgm).1.mul hφ
  unfold Channel.chainOk at hc
  split at hc
  case h_2 => exact absurd hc (by decide)
  rename_i I hI
  have hclaims (c : Chunk) (hcm : c ∈ ch.chunks) : List.Forall₂ (fun k (J : Ival) =>
      J.Mem (∫ x in (c.start : ℝ) / 2 ^ G..(lastPt c.start c.pts : ℝ) / 2 ^ G, denote p k ρ x)) ks c.claim := by
    have hchk := hk c hcm
    unfold Chunk.check at hchk
    split at hchk
    case h_2 => exact absurd hchk (by decide)
    rename_i J hJ
    obtain ⟨-, F, rfl, hF⟩ := chunkSum_mem hM hρ hcont c.pts c.start hJ
    exact boxSub_forall₂ (f := fun k => ∫ x in (c.start : ℝ) / 2 ^ G..(lastPt c.start c.pts : ℝ) / 2 ^ G,
      denote p k ρ x) (forall₂_map_same.mpr hF) hchk
  refine boxSub_forall₂ (f := fun g : ℝ → ℝ => ∫ x, g x ∂γ) (List.forall₂_map_right_iff.mpr (forall₂_comb
    (fun k g hgm J hkg hJ => ?_) hden (chainSum_mem hcont ch.chunks 0 hI hclaims))) hc
  simp only [CharP.cast_eq_zero, zero_div, show denote p k ρ = fun x => g x * gaussianPDFReal 0 1 x from
    funext hkg] at hJ
  exact mem_gaussTail hJ (pow2_tail (t := 40) (by decide) ▸ hT g (hg g hgm).1 (hg g hgm).2.1 (hg g hgm).2.2)

/-! ### Parameter vectors -/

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

end TensorEngine.LearningRateTransfer.Instance.Window.Check
