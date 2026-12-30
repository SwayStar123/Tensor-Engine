import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith
import TensorEngine.Core.InitMoment
import TensorEngine.Proofs.HyperDepth

namespace TensorEngine.Core.InitMoment

/-- Lower bounds on the limiting probability of a row floor. -/
def Holds : Level → ℝ → Prop
  | .unknown, _ => True
  | .positive, p => 0 < p
  | .certain, p => 1 ≤ p

/-- Each fold step preserves the lower probability guarantee, under the chain rule
    for conditional readings or the union bound on the two failures otherwise. -/
theorem combine_sound {a b : Level} {p q r : ℝ} {conditional : Bool}
    (ha : Holds a p) (hb : Holds b q) (h : (if conditional then p * q else p + q - 1) ≤ r) :
    Holds (combine conditional a b) r := by
  cases conditional <;> cases a <;> cases b <;> simp [Holds, combine] at *
  · grind
  · grind
  · grind
  · exact (mul_pos ha hb).trans_le h
  · exact (mul_pos ha (lt_of_lt_of_le zero_lt_one hb)).trans_le h
  · exact (mul_pos (lt_of_lt_of_le zero_lt_one ha) hb).trans_le h
  · exact (one_le_mul_of_one_le_of_one_le ha hb).trans h

/-- The probability read at each step may depend on all preceding events.
    No independence is needed for either mode. -/
theorem events_sound (conditional : Bool) (xs : List Level) (p : ℝ)
    (bounds : List Level → ℝ → Prop)
    (start : bounds xs p) (finish : ∀ q, bounds [] q → Holds .certain q)
    (step : ∀ x ys q, bounds (x :: ys) q →
      ∃ r s, Holds x r ∧ bounds ys s ∧ (if conditional then r * s else r + s - 1) ≤ q) :
    Holds (xs.foldl (combine conditional) .certain) p := by
  suffices ∀ a t, Holds a t →
      Holds (xs.foldl (combine conditional) a) (if conditional then t * p else t + p - 1) by
    simpa using this .certain 1 (by simp [Holds])
  induction xs generalizing p with
  | nil =>
    intro a t ha
    have := finish p start
    have h := combine_sound (conditional := conditional) ha this (le_refl _)
    cases a <;> exact h
  | cons x xs ih =>
    intro a t ha
    obtain ⟨r,s,hr,hs,h⟩ := step x xs p start
    have aux := ih s hs _ _ (combine_sound (conditional := conditional) ha hr (le_refl _))
    rw [List.foldl_cons]
    cases a with
    | unknown =>
      suffices ∀ l : List Level, l.foldl (combine conditional) .unknown = .unknown by
        change Holds (xs.foldl (combine conditional) .unknown) _
        rw [this]
        trivial
      intro l
      induction l with
      | nil => rfl
      | cons a l ih => exact ih
    | certain | positive =>
      have ht : 0 ≤ t := by simp [Holds] at ha; linarith
      have le : (if conditional then (if conditional then t * r else t + r - 1) * s
          else (if conditional then t * r else t + r - 1) + s - 1) ≤
          (if conditional then t * p else t + p - 1) := by
        cases conditional <;> simp only [Bool.false_eq_true, ↓reduceIte] at *
        · linarith
        · rw [mul_assoc]
          exact mul_le_mul_of_nonneg_left h ht
      generalize xs.foldl _ _ = k at aux ⊢
      cases k <;> simp only [Holds] at *
      · exact lt_of_lt_of_le aux le
      · exact aux.trans le

theorem fresh_sound (d : Draw) (ok : d.fresh) :
    d.zero = false ∧ d.symmetric ∧ d.mapped = false ∧ d.upstream = false ∧
    d.depthTied = false ∧ (d.tied → d.streamed = false) := by
  simp [Draw.fresh] at ok
  grind

/-- Uniform conditional variance and kurtosis estimates are stochastic premises
    (PROJECTION_MOMENTS), not conclusions of distinct indexing. Chebyshev gives
    a vanishing failure bound for growing rows, Paley-Zygmund a positive floor
    also for fixed rows. Multiply by the probability of the input event. -/
theorem projected_sound {row slices outputs : List Nat} {z i m l pad g : Bool} {input : Level}
    {α : Type} (read : (Nat → Nat) → α)
    (slice : ∀ k ∈ slices, ∀ a b, a k ≠ b k → read a ≠ read b)
    {p q r : ℝ} (initial : Holds input p)
    (estimates : z = false → i → m = false → (l → pad = false) →
      (∀ k ∈ row, k ∈ outputs) →
      (∀ a b, (∃ k ∈ row, a k ≠ b k) → read a ≠ read b) →
      ∃ K v : ℝ, 0 < K ∧ 1 ≤ 4 * K * q ∧ 1 - q ≤ 4 * v ∧ (g → v = 0))
    (chain : (if l then 1 else p) * q ≤ r) :
    Holds (projected row slices outputs z i m l pad g input) r := by
  unfold projected
  split
  · rename_i h
    simp [List.all_eq_true] at h
    obtain ⟨K,v,hK,hq,hv,hg⟩ := estimates (by grind) (by grind) (by grind) (by grind)
      (by grind) (by
        rintro a b ⟨k,hk,hne⟩
        exact slice k (by grind) a b hne)
    apply combine_sound (conditional := true) _ _ chain
    · cases l
      · exact initial
      · simp [Holds]
    · cases g <;> simp [Holds]
      · by_contra! h
        nlinarith
      · linarith [hg rfl]
  · trivial

/-- Every retained (non-gathered) slot has exactly the output index sent
    back to Python, including when there are no such slots. -/
theorem shift_sound {ls : List (List Nat)} {ks : List Nat} (h : shift ls = some ks) :
    ls.dropWhile (·.isEmpty) = ks.map (fun k => [k]) := by
  unfold shift at h
  generalize ls.dropWhile _ = xs at *
  induction xs generalizing ks with
  | nil => simp at h; simp [← h]
  | cons a xs ih =>
    cases a with
    | nil => simp [List.mapM_cons] at h
    | cons k rest =>
      cases rest with
      | cons => simp [List.mapM_cons] at h
      | nil =>
        simp [List.mapM_cons, Option.bind_eq_some_iff] at h
        obtain ⟨ys,hy,rfl⟩ := h
        simp [ih hy]

/-- A shared Gaussian image can be separated only on an odd product.
    The two terms in each orbit of that flip cancel. -/
theorem opposite_sound {oa sa ob sb : List Nat} (ok : opposite oa sa ob sb)
    (x y : ℝ) (X Y : Nat → ℝ)
    (oddA : ∀ k ∈ oa, X k = -x) (evenA : ∀ k ∉ sa, X k = x)
    (oddB : ∀ k ∈ ob, Y k = -y) (evenB : ∀ k ∉ sb, Y k = y) :
    ∃ k, x*y + X k * Y k = 0 := by
  simp [opposite] at ok
  rcases ok with ⟨k,hk,h⟩ | ⟨k,hk,h⟩
  · exact ⟨k, by simp [oddA k hk, evenB k h]⟩
  · exact ⟨k, by simp [oddB k hk, evenA k h]⟩

theorem uncorrelated_sound {z : Bool} {reads own shared : List Nat}
    (ok : uncorrelated z reads own shared) (cross : ℝ)
    (disjoint : shared = [] → z → cross = 0)
    (flip : ∀ k ∈ own, k ∈ reads → k ∉ shared → cross = -cross) : cross = 0 := by
  simp [uncorrelated] at ok
  rcases ok with ⟨h,hz⟩ | ⟨k,hk,hr,hs⟩
  · exact disjoint h hz
  · linarith [flip k hk hr hs]

/-- A separated axis either changes a stored coordinate or is a carried
    coordinate whose pair-error budget is at most linear in its count. -/
theorem apart_sound {w x : List Nat} {a : Axis} (ok : apart w x a)
    {C F err : ℝ} (pos : 0 < F) (nn : 0 ≤ C) (fits : a.fits → C ≤ F)
    (pairs : a.label ∈ x → a.correlated = false → err * F ≤ C * C) :
    a.label ∈ w ∨ (a.label ∈ x ∧ err ≤ C) := by
  simp [apart] at ok
  rcases ok with h | ⟨⟨hx,hf⟩,hc⟩
  · exact Or.inl h
  · exact Or.inr ⟨hx, (mul_le_mul_iff_left₀ pos).mp
      ((pairs hx hc).trans (mul_le_mul_of_nonneg_left (fits hf) nn))⟩

/-- Conditional concentration is a stated premise only for a separated
    growing coordinate. No such coordinate exists for a repeated scalar. -/
theorem normRead_sound {α β γ : Type} {lookup : Bool} {g r : List Nat}
    (nested : α → β) (energy : α → γ)
    (unit : lookup → ∀ i j, energy i = energy j)
    (lln : ∀ k ∈ g, k ∉ r → ∀ i j, nested i = nested j → energy i = energy j)
    (i j : α) (h : match normRead lookup g r with
      | .none => True
      | .nested => nested i = nested j
      | .all => i = j) : energy i = energy j := by
  by_cases hl : lookup
  · exact unit hl i j
  by_cases witness : ∃ k ∈ g, k ∉ r
  · obtain ⟨k,hk,hr⟩ := witness
    apply lln k hk hr i j
    have hex : ∃ k ∈ g, k ∉ r := ⟨k,hk,hr⟩
    simpa [normRead, hl, hex] using h
  · apply congrArg energy
    simpa [normRead, hl, witness] using h


/-- The response includes the mask on *all* output axes, the precise
    norm support, eligibility for parity-based use separation, and the
    orientation whose earlier feeds must be retained. -/
theorem projection_sound (l p t f b : Bool) (g r w x : List Nat) (a : List Axis) :
    let d := projection l p t f b g r w x a
    d.axes = a.map (apart w x) ∧ d.norm = normRead l g r ∧
    (d.parity → p = false ∧ g ≠ [] ∧ (l ∨ ∃ k ∈ g, k ∉ r)) ∧
    (d.reuse ↔ (t ∧ f) ∨ (t = false ∧ b)) := by
  simp [projection, normRead]
  split_ifs <;> grind

/-- Common scale cancellation uses only the fresh rows whose labels cover
    the reduction. Every other group keeps its reads, including those
    differing on a fixed group's subtracted mean or denominator. -/
theorem coupling_sound (features fixed grows centred homogeneous : Bool)
    (d : Draw) (reduced rows : List Nat)
    {x y u v c : ℝ} (image : d.fresh → (∀ k ∈ reduced, k ∈ rows) → c ≠ 0 ∧ y = c * x)
    (divisor : homogeneous → (∀ k ∈ reduced, k ∈ rows) → v = c * u) :
    let action := coupling features fixed grows centred homogeneous d reduced rows
    (action = .cancel → features ∧ grows ∧ y / v = x / u) ∧
    (features → fixed → (centred → action = .centre) ∧ (centred = false → action = .scale)) ∧
    (action = .carry → ¬(features ∧ fixed)) := by
  unfold coupling
  simp only [List.all_eq_true, List.contains_iff_mem, Bool.and_eq_true]
  split_ifs <;> simp_all
  all_goals
    obtain ⟨hc, hy⟩ := image
    exact mul_div_mul_left _ _ hc

/-- For every actual incoming piece, a fixed feature group retains all
    reads, with at least group-scale dependence (and full cross-coordinate
    dependence after mean subtraction). Only a norm-only piece can vanish. -/
theorem transfer_sound (f s g c h : Bool) (d : Draw) (reduced rows : List Nat) (i : Nat) :
    let a := coupling f s g c h d reduced rows
    (transfer a i = none → i = 2 ∧ a = .cancel) ∧
    (∀ j, transfer a i = some j → i ≤ j) ∧
    (f → s → ∃ j, transfer a i = some j ∧ 1 ≤ j ∧ (c → 3 ≤ j)) := by
  intro a
  refine ⟨?_, ?_, ?_⟩
  · cases a <;> simp [transfer]
  · cases a <;> simp [transfer]
  · intro hf hs
    cases c <;> simp [a, coupling, hf, hs, transfer]

/-- A point and its image under the certified measure-preserving flip. -/
def Pair : Write → ℝ → ℝ → Prop
  | .unknown, _, _ => True
  | .zero, x, y => x = 0 ∧ y = 0
  | .odd, x, y => y = -x

theorem leaf_sound (d : Draw) (linear odd : Bool) (x y : ℝ)
    (hz : d.zero → d.mapped = false → linear → x = 0 ∧ y = 0)
    (ho : d.fresh → d.tied = false → odd → y = -x) :
    Pair (leaf d linear odd) x y := by
  unfold leaf
  split_ifs <;> simp only [Pair] <;> grind

theorem conditioned_sound {w : Write} {flips reads : List Nat} {x y a b : ℝ}
    (h : Pair w x y) (fixed : (∀ k ∈ flips, k ∉ reads) → a = b)
    (ok : conditioned w flips reads ≠ .unknown) : a*x + b*y = 0 := by
  unfold conditioned at ok
  split at ok
  · contradiction
  rename_i clean
  have eq := fixed (by simpa using clean)
  cases w <;> simp_all [Pair]

theorem addWrite_sound {a b : Write} {x y u v : ℝ} (ha : Pair a x y) (hb : Pair b u v) :
    Pair (addWrite a b) (x+u) (y+v) := by
  cases a <;> cases b <;> simp_all [Pair, addWrite, add_comm]

theorem pass_sound {w : Write} {x y : ℝ} (h : Pair w x y)
    (f : ℝ → ℝ) (slots : List Nat) (i : Nat)
    (odd : i ∈ slots → ∀ t, f (-t) = -f t) : Pair (pass slots i w) (f x) (f y) := by
  unfold pass
  split
  · have hf := odd (by simp_all)
    have hz : f 0 = 0 := by have := hf 0; simp at this; linarith
    cases w <;> simp_all [Pair]
  · trivial

/-- Per-step stochastic estimates are exactly the premises of the existing
    STREAM_MEAN_RETENTION theorem. The algebra of that theorem supplies both
    the lower factor and the invariant, not just the tag of the mixing. -/
structure Transport (K ρ a s a' s' : ℝ) where
  n : ℝ
  τ : ℝ
  e : ℝ
  δ : ℝ
  φ : ℝ
  θ : ℝ
  W : ℝ
  size : 1 ≤ n
  phi : 0 < φ
  phi' : φ ≤ 1
  theta : 0 < θ
  write : 0 ≤ W
  k : n * (n - 1) ≤ K
  rate : ρ = (1 - φ) * (1 - δ) ^ 2 - (1 / φ - 1) * (δ ^ 2 * K / n)
  mean : (1 - φ) * (1 - δ) ^ 2 * a - (1 / φ - 1) * (δ ^ 2 / n) * s ≤ a' - W
  dev : s' - n * (n - 1) * W ≤ (1 + 1 / θ) * n * e ^ 2 * a + (1 + θ) * τ ^ 2 * s
  bound : (1 + θ) * τ ^ 2 * K + (1 + 1 / θ) * n * e ^ 2 ≤ K * ρ

theorem retain_sound {w : Write} {exact bounded nn : Bool} (ok : retain w exact bounded nn ≠ .unknown)
    {K ρ a s a' s' : ℝ} (ha : 0 ≤ a) (hs : s ≤ K*a)
    (whole : w ≠ .unknown → exact → a ≤ a')
    (estimates : w ≠ .unknown → bounded → nn → Transport K ρ a s a' s') :
    (retain w exact bounded nn = .whole → a ≤ a') ∧
    (retain w exact bounded nn = .share → ρ*a ≤ a' ∧ s' ≤ K*a') := by
  unfold retain at *
  split at ok
  · contradiction
  split at ok
  · simp_all
  split at ok
  · have ht := estimates (by grind) (by grind) (by grind)
    have both := TensorEngine.stream_mean_retention_identity_holds.2.1
      ht.n K ht.τ ht.e ht.δ ht.φ ht.θ ρ a s (a' - ht.W) (s' - ht.n*(ht.n-1)*ht.W) ht.W
      ht.size ht.phi ht.phi' ht.theta ha ht.write ht.k hs ht.rate ht.mean ht.dev ht.bound
    simp at both
    grind
  · contradiction

/-- If all steps keep the same spread invariant, any prefix of this sequence preserves it. -/
theorem spread_sound {axis : Nat} {steps : List (Kept × Nat)}
    (ok : spread axis steps) (P : Nat → Prop) (prior : P 0)
    (each : ∀ i (hi : i < steps.length), steps[i].1 = .share → steps[i].2 = axis → P i → P (i+1)) :
    P steps.length := by
  simp [spread] at ok
  suffices ∀ n ≤ steps.length, P n from this _ le_rfl
  intro n
  induction n with
  | zero => exact fun _ => prior
  | succ n ih =>
    intro h
    have hn : n < steps.length := h
    have H := ok.2 _ _ (List.getElem_mem hn)
    exact each n h H.1 H.2 (ih (by omega))

/-- The state consists of mean energy and spread. -/
def Guarantees (K r : ℝ) (step : ℝ → ℝ → ℝ × ℝ) : Prop :=
  ∀ a s, 0 ≤ a → s ≤ K * a →
    r * a ≤ (step a s).1 ∧ (step a s).2 ≤ K * (step a s).1

/-- Compose any number of blocks: the invariant holds after every prefix of the stream, `n` whole blocks and the
    first `k` steps of the next, up to the last block. -/
theorem budget_sound {blocks : Nat} {rates : List Rat} (ok : budget blocks rates)
    (K : ℝ) (step : Rat → ℝ → ℝ → ℝ × ℝ)
    (h : ∀ r ∈ rates, Guarantees K r (step r)) :
    let block := fun z : ℝ × ℝ => rates.foldl (fun u r => step r u.1 u.2) z
    ∀ n k, n < blocks ∨ n = blocks ∧ k = 0 →
      Guarantees K (1/2) (fun a s => (rates.take k).foldl (fun u r => step r u.1 u.2) (block^[n] (a,s))) := by
  simp [budget, List.all_eq_true] at ok
  have one (l : List Rat) (sub : ∀ r ∈ l, r ∈ rates) :
      Guarantees K (l.prod : ℝ) (fun a s => l.foldl (fun u r => step r u.1 u.2) (a,s)) := by
    induction l with
    | nil => simp [Guarantees]
    | cons r rs ih =>
      intro a s ha hs
      have hr := sub r (by simp)
      obtain ⟨le,inv⟩ := h r hr a s ha hs
      have pos : (0 : ℝ) ≤ r := by exact_mod_cast (ok.1 r hr).1
      have tail := ih (fun x hx => sub x (by simp [hx])) _ _ ((mul_nonneg pos ha).trans le) inv
      have nn : (0 : ℝ) ≤ rs.prod := by
        exact_mod_cast List.prod_nonneg (fun x hx => (ok.1 x (sub x (by simp [hx]))).1)
      refine ⟨?_, tail.2⟩
      simp only [List.prod_cons, Rat.cast_mul, List.foldl_cons]
      rw [mul_comm (r : ℝ), mul_assoc]
      exact (mul_le_mul_of_nonneg_left le nn).trans tail.1
  intro block n k upto a s ha hs
  have nn : (0 : ℝ) ≤ rates.prod := by
    exact_mod_cast List.prod_nonneg (fun x hx => (ok.1 x hx).1)
  have iter (n : Nat) :
      (rates.prod : ℝ)^n * a ≤ (block^[n] (a,s)).1 ∧
      (block^[n] (a,s)).2 ≤ K * (block^[n] (a,s)).1 := by
    induction n with
    | zero => simpa
    | succ n ih =>
      rw [Function.iterate_succ_apply', pow_succ', mul_assoc]
      have hnext := one rates (fun _ hx => hx) _ _ ((mul_nonneg (pow_nonneg nn n) ha).trans ih.1) ih.2
      exact ⟨(mul_le_mul_of_nonneg_left ih.1 nn).trans hnext.1, hnext.2⟩
  have low : (1/2 : ℝ) ≤ (rates.prod : ℝ)^blocks := by
    have h : ((rates.prod ^ blocks : Rat) : ℝ) ≥ ((2⁻¹ : Rat) : ℝ) := Rat.cast_le.mpr ok.2
    simpa using h
  have unit : ∀ l : List ℚ, (∀ x ∈ l, 0 ≤ x ∧ x ≤ 1) → 0 ≤ l.prod ∧ l.prod ≤ 1 := by
    intro l hl
    induction l with
    | nil => simp
    | cons x xs ih =>
      obtain ⟨p0, p1⟩ := ih (fun y hy => hl y (by simp [hy]))
      obtain ⟨x0, x1⟩ := hl x (by simp)
      simp only [List.prod_cons]
      exact ⟨mul_nonneg x0 p0, by nlinarith⟩
  have le1 : (rates.prod : ℝ) ≤ 1 := by exact_mod_cast (unit rates ok.1).2
  have head : (rates.prod : ℝ) ≤ ((rates.take k).prod : ℝ) := by
    have t := unit (rates.take k) (fun x hx => ok.1 x (List.mem_of_mem_take hx))
    have d := unit (rates.drop k) (fun x hx => ok.1 x (List.mem_of_mem_drop hx))
    have q : rates.prod ≤ (rates.take k).prod := by
      conv_lhs => rw [← List.take_append_drop k rates]
      rw [List.prod_append]
      exact mul_le_of_le_one_right t.1 d.2
    exact_mod_cast q
  have rate : (1/2 : ℝ) ≤ ((rates.take k).prod : ℝ) * (rates.prod : ℝ)^n := by
    rcases upto with lt | ⟨rfl, rfl⟩
    · calc (1/2 : ℝ) ≤ (rates.prod : ℝ)^blocks := low
        _ ≤ (rates.prod : ℝ)^(n+1) := pow_le_pow_of_le_one nn le1 lt
        _ = (rates.prod : ℝ) * (rates.prod : ℝ)^n := pow_succ' _ _
        _ ≤ ((rates.take k).prod : ℝ) * (rates.prod : ℝ)^n := mul_le_mul_of_nonneg_right head (pow_nonneg nn n)
    · simpa using low
  have it := iter n
  have next := one (rates.take k) (fun x hx => List.mem_of_mem_take hx) _ _
    ((mul_nonneg (pow_nonneg nn n) ha).trans it.1) it.2
  refine ⟨?_, next.2⟩
  calc (1/2 : ℝ) * a ≤ ((rates.take k).prod : ℝ) * (rates.prod : ℝ)^n * a := mul_le_mul_of_nonneg_right rate ha
    _ = ((rates.take k).prod : ℝ) * ((rates.prod : ℝ)^n * a) := by ring
    _ ≤ ((rates.take k).prod : ℝ) * (block^[n] (a,s)).1 := by
      apply mul_le_mul_of_nonneg_left it.1
      exact_mod_cast List.prod_nonneg (fun x hx => (ok.1 x (List.mem_of_mem_take hx)).1)
    _ ≤ _ := next.1

end TensorEngine.Core.InitMoment
