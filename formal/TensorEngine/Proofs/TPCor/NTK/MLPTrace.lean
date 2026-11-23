import TensorEngine.Proofs.TPCor.NTK.Initialization
import TensorEngine.Proofs.TPCor.NTK.MLPModel
import TensorEngine.Proofs.Programs.Initial.Law
import TensorEngine.Proofs.Programs.K4
import TensorEngine.Proofs.Programs.Measurable.PLLimit

open MeasureTheory ProbabilityTheory
open scoped MatrixOrder

noncomputable section

namespace TensorEngine.TPCor.NTK.MLP

open Programs
open Programs.NoRank.Initial (Draw)

variable {d b : ℕ} (L : ℕ) (x : Fin b → Fin d → ℝ)

abbrev seeds (L d : ℕ) := d + L + 2

/-- The seed and physical matrix slots give exactly the trained parameters, also at L = 0. -/
def unpack {n : ℕ} (q : Draw L (seeds L d) n) : Param L d n → ℝ
  | .inl (i,j) => q.1 i ⟨j, by
      unfold seeds
      omega⟩
  | .inr (.inl (m,i,j)) => q.2 (m,i,j)
  | .inr (.inr (.inl (s,i))) => q.1 i ⟨d + s, by
      unfold seeds
      omega⟩
  | .inr (.inr (.inr i)) => q.1 i (Fin.last (d + L + 1))

def preRead {k : ℕ} (j : ℕ) (a : Fin b) (u : Fin (seeds L d + k) → ℝ) : ℝ :=
  eg u (d + j) + if j = 0 then Training.hinit (x a) (fun i => eg u i)
    else eg u (seeds L d + (j - 1) * b + a)

def upstreamRead {k : ℕ} (j : ℕ) (a : Fin b) (u : Fin (seeds L d + k) → ℝ) : ℝ :=
  if j = L then eg u (d + L + 1) else eg u (seeds L d + L * b + (L - 1 - j) * b + a)

def activationRead (φ : ℝ → ℝ) {k : ℕ} (j : ℕ) (a : Fin b) (u : Fin (seeds L d + k) → ℝ) : ℝ :=
  φ (preRead L x j a u)

def adjointRead (Dφ : ℝ → ℝ) {k : ℕ} (j : ℕ) (a : Fin b) (u : Fin (seeds L d + k) → ℝ) : ℝ :=
  Dφ (preRead L x j a u) * upstreamRead L j a u

def layerIndex (b t : ℕ) := if t < L * b then t / b else L - 1 - (t - L * b) / b

def gate (φ Dφ : ℝ → ℝ) (t : ℕ) (u : Fin (seeds L d + t) → ℝ) : ℝ :=
  if ha : t % b < b then
    let a : Fin b := ⟨t % b, ha⟩
    let j := layerIndex L b t
    if t < L * b then activationRead L x φ j a u
    else if t < 2 * (L * b) then adjointRead L x Dφ (j + 1) a u
    else 0
  else 0

variable {φ Dφ : ℝ → ℝ} (h : Activation φ Dφ)

open Programs.Measurable (PolyBounded polyBounded_eg measurable_eg)

/-- Scalar polynomial growth is preserved by substituting a polynomially bounded read. -/
private theorem polyBounded_scalar_comp {k : ℕ} {f : ℝ → ℝ} {g : (Fin k → ℝ) → ℝ}
    (hf : ∃ (A : ℝ) (p : ℕ), ∀ z, |f z| ≤ A * (1 + |z|) ^ p)
    (hg : PolyBounded g) : PolyBounded (fun u => f (g u)) := by
  obtain ⟨A, p, hA⟩ := hf
  obtain ⟨B, _, q, hB⟩ := hg.exists_nonneg
  have hA₀ : 0 ≤ A := (abs_nonneg (f 0)).trans (by simpa using hA 0)
  refine ⟨A * (1 + B) ^ p, q * p, fun u => ?_⟩
  have hbase : (1 : ℝ) ≤ (1 + ‖u‖) ^ q :=
    one_le_pow₀ (le_add_of_nonneg_right (norm_nonneg u))
  have hsub : 1 + |g u| ≤ (1 + B) * (1 + ‖u‖) ^ q := calc
    _ ≤ (1 + ‖u‖) ^ q + B * (1 + ‖u‖) ^ q := add_le_add hbase (hB u)
    _ = _ := by rw [add_mul, one_mul]
  calc
    |f (g u)| ≤ A * (1 + |g u|) ^ p := hA (g u)
    _ ≤ A * ((1 + B) * (1 + ‖u‖) ^ q) ^ p :=
      mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hsub p) hA₀
    _ = _ := by rw [mul_pow, ← pow_mul, ← mul_assoc]

include h in
theorem gate_regular (t : ℕ) :
    let regular := fun f : (Fin (seeds L d + t) → ℝ) → ℝ => Measurable f ∧ Programs.Measurable.PolyBounded f
    regular (gate L x φ Dφ t) ∧ ∀ j ≤ L, ∀ a : Fin b,
      regular (activationRead L x φ j a) ∧ regular (adjointRead L x Dφ j a) := by
  dsimp only
  obtain ⟨_, _, hpl⟩ := h.regular
  let single : ℝ → Fin 1 → ℝ := fun z _ => z
  have hmφ : Measurable φ :=
    (hpl.continuous.comp (show Continuous single from continuous_pi fun _ => continuous_id)).measurable
  have hbφ : ∃ (A : ℝ) (p : ℕ), ∀ z, |φ z| ≤ A * (1 + |z|) ^ p := by
    obtain ⟨A, hA, p, hp⟩ := (PolyBounded.of_pseudoLipschitz hpl).exists_nonneg
    refine ⟨A, p, fun z => ?_⟩
    have hn : ‖single z‖ ≤ |z| :=
      (pi_norm_le_iff_of_nonneg (abs_nonneg z)).2 fun _ => (Real.norm_eq_abs z).le
    exact (hp (single z)).trans
      (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (add_le_add_left hn 1) p) hA)
  have hpre (j : ℕ) (a : Fin b) :
      Measurable (preRead L x (k := t) j a) ∧ PolyBounded (preRead L x (k := t) j a) := by
    by_cases hj : j = 0
    · simp only [preRead, if_pos hj, Training.hinit]
      have hm : Measurable (fun u : Fin (seeds L d + t) → ℝ => ∑ i : Fin d, eg u i * x a i) :=
        Finset.measurable_sum Finset.univ fun i _ => (measurable_eg _ i).mul measurable_const
      have hp : PolyBounded (fun u : Fin (seeds L d + t) → ℝ => ∑ i : Fin d, eg u i * x a i) :=
        PolyBounded.sum Finset.univ fun i _ => (polyBounded_eg i).mul (PolyBounded.const (x a i))
      exact ⟨(measurable_eg _ _).add (hm.mul measurable_const),
        (polyBounded_eg _).add (hp.mul (PolyBounded.const _))⟩
    · simp only [preRead, if_neg hj]
      exact ⟨(measurable_eg _ _).add (measurable_eg _ _), (polyBounded_eg _).add (polyBounded_eg _)⟩
  have hup (j : ℕ) (a : Fin b) :
      Measurable (upstreamRead L (k := t) j a) ∧ PolyBounded (upstreamRead L (k := t) j a) := by
    by_cases hj : j = L
    · simp only [upstreamRead, if_pos hj]
      exact ⟨measurable_eg _ _, polyBounded_eg _⟩
    · simp only [upstreamRead, if_neg hj]
      exact ⟨measurable_eg _ _, polyBounded_eg _⟩
  have hact (j : ℕ) (a : Fin b) :
      Measurable (activationRead L x φ (k := t) j a) ∧ PolyBounded (activationRead L x φ (k := t) j a) :=
    ⟨hmφ.comp (hpre j a).1, polyBounded_scalar_comp hbφ (hpre j a).2⟩
  have hadj (j : ℕ) (a : Fin b) :
      Measurable (adjointRead L x Dφ (k := t) j a) ∧ PolyBounded (adjointRead L x Dφ (k := t) j a) :=
    ⟨(h.borel.comp (hpre j a).1).mul (hup j a).1,
      (polyBounded_scalar_comp h.growth (hpre j a).2).mul (hup j a).2⟩
  have hzero : Measurable (fun _ : Fin (seeds L d + t) → ℝ => (0 : ℝ)) ∧
      PolyBounded (fun _ : Fin (seeds L d + t) → ℝ => (0 : ℝ)) :=
    ⟨measurable_const, PolyBounded.const 0⟩
  refine ⟨?_, fun j _ a => ⟨hact j a, hadj j a⟩⟩
  by_cases ha : t % b < b
  · by_cases ht : t < L * b
    · simpa only [gate, dif_pos ha, if_pos ht] using hact (layerIndex L b t) ⟨t % b, ha⟩
    · by_cases hr : t < 2 * (L * b)
      · simpa only [gate, dif_pos ha, if_neg ht, if_pos hr] using
          hadj (layerIndex L b t + 1) ⟨t % b, ha⟩
      · simpa only [gate, dif_pos ha, if_neg ht, if_neg hr] using hzero
  · simpa only [gate, dif_neg ha] using hzero

def trace : RowProgram L (seeds L d) where
  mat t := ⟨layerIndex L b t % (L + 1), Nat.mod_lt _ (Nat.succ_pos _)⟩
  tr t := decide (L * b ≤ t ∧ t < 2 * (L * b))
  σ := fun _ => 1
  φ := gate L x φ Dφ
  borel := fun t => (gate_regular L x h t).1.1
  μ := 0
  S := 1
  psd := Matrix.PosSemidef.one

local notation "P" => trace L x h
local notation "k₀" => 2 * (L * b)

theorem unpack_law (n : ℕ) : MeasurePreserving (unpack (d := d) L (n := n))
    (IV.ivLaw L n (0 : Fin (seeds L d) → ℝ) 1) (stdG (Param L d n)) := by
  let slot : Param L d n → (Fin n × Fin (seeds L d)) ⊕ Idx L n := fun
    | .inl (i, j) => .inl (i, ⟨j, by
        have := j.isLt
        unfold seeds
        omega⟩)
    | .inr (.inl m) => .inr m
    | .inr (.inr (.inl (s, i))) => .inl (i, ⟨d + s, by
        have := s.isLt
        unfold seeds
        omega⟩)
    | .inr (.inr (.inr i)) => .inl (i, Fin.last (d + L + 1))
  let recover : (Fin n × Fin (seeds L d)) ⊕ Idx L n → Param L d n := fun
    | .inl (i, j) =>
      if hj : (j : ℕ) < d then .inl (i, ⟨j, hj⟩)
      else if hs : (j : ℕ) < d + L + 1 then
        .inr (.inr (.inl (⟨j - d, by omega⟩, i)))
      else .inr (.inr (.inr i))
    | .inr m => .inr (.inl m)
  have hrecover : Function.LeftInverse recover slot := by
    intro p
    rcases p with ⟨i, j⟩ | (m | (⟨s, i⟩ | i))
    · simp [slot, recover, j.isLt]
    · rfl
    · have hlow : ¬ d + (s : ℕ) < d := by omega
      have hhigh : d + (s : ℕ) < d + L + 1 := by
        have := s.isLt
        omega
      have hsub : d + (s : ℕ) - d = (s : ℕ) := by omega
      simp [slot, recover, hlow, hhigh, hsub]
    · have hlow : ¬ d + L + 1 < d := by omega
      simp [slot, recover, hlow]
  have hcomp : unpack (d := d) L (n := n) ∘ IV.splitE =
      fun (w : (Fin n × Fin (seeds L d)) ⊕ Idx L n → ℝ) p => w (slot p) := by
    funext w p
    rcases p with ⟨i, j⟩ | (m | (⟨s, i⟩ | i)) <;> rfl
  have hm : Measurable (unpack (d := d) L (n := n)) := by
    refine measurable_pi_iff.2 fun p => ?_
    rcases p with ⟨i, j⟩ | (m | (⟨s, i⟩ | i))
    · exact (measurable_pi_apply _).comp ((measurable_pi_apply i).comp measurable_fst)
    · exact (measurable_pi_apply m).comp measurable_snd
    · exact (measurable_pi_apply _).comp ((measurable_pi_apply i).comp measurable_fst)
    · exact (measurable_pi_apply _).comp ((measurable_pi_apply i).comp measurable_fst)
  have hrow : IV.ivRow (0 : Fin (seeds L d) → ℝ) 1 = stdPi (seeds L d) := by
    rw [IV.ivRow_eq, CFC.sqrt_one]
    simp only [Matrix.one_mulVec, zero_add]
    change (stdPi (seeds L d)).map id = _
    rw [Measure.map_id]
  refine ⟨hm, ?_⟩
  rw [IV.ivLaw, hrow, ← IV.map_splitE, Measure.map_map hm IV.measurable_splitE, hcomp]
  exact stdG_map_comp hrecover.injective

theorem trace_backprop :
    (P).BackpropLike (fun i => decide (i.val = d + L + 1)) k₀ := by
  let ro : Fin (seeds L d) → Bool := fun i => decide (i.val = d + L + 1)
  let tr : ℕ → Bool := fun t => decide (L * b ≤ t ∧ t < k₀)
  refine ⟨?_, ?_, ?_⟩
  · intro i _
    rfl
  · intro i j hij
    change (1 : Matrix (Fin (seeds L d)) (Fin (seeds L d)) ℝ) i j = 0
    exact Matrix.one_apply_ne (fun he => hij (congrArg ro he))
  change IV.BPLikeV tr (gate L x φ Dφ) ro k₀
  intro t ht u
  let flipped := flipB (IV.oddV ro tr) u
  change gate L x φ Dφ t flipped = if tr t then -gate L x φ Dφ t u else gate L x φ Dφ t u
  have hread (c : ℕ) : eg flipped c = if IV.oddV ro tr c then -eg u c else eg u c := by
    by_cases hc : c < seeds L d + t
    · simp only [flipped, eg, dif_pos hc, flipB]
    · simp only [flipped, eg, dif_neg hc, neg_zero, ite_self]
  have hseed (c : ℕ) (hc : c < d + L + 1) : eg flipped c = eg u c := by
    have hs : c < seeds L d := by unfold seeds; omega
    rw [hread]
    simp [IV.oddV, hs, ro, Nat.ne_of_lt hc]
  have hforwardRead {c : ℕ} (hc : c < L * b) :
      eg flipped (seeds L d + c) = eg u (seeds L d + c) := by
    have hs : ¬ seeds L d + c < seeds L d := by omega
    have hsub : seeds L d + c - seeds L d = c := by omega
    rw [hread]
    simp [IV.oddV, hs, hsub, tr, not_le_of_gt hc]
  have hreverseRead {c : ℕ} (hc : seeds L d + L * b ≤ c) : eg flipped c = -eg u c := by
    by_cases hbound : c < seeds L d + t
    · have hs : ¬ c < seeds L d := by omega
      have hlo : L * b ≤ c - seeds L d := by omega
      have hhi : c - seeds L d < k₀ := by omega
      rw [hread]
      simp [IV.oddV, hs, tr, hlo, hhi]
    · simp only [eg, dif_neg hbound, neg_zero]
  have hpre (j : ℕ) (hj : j ≤ L) (a : Fin b) : preRead L x j a flipped = preRead L x j a u := by
    unfold preRead
    rw [hseed (d + j) (by omega)]
    by_cases hj₀ : j = 0
    · simp only [if_pos hj₀]
      apply congrArg (fun v : Fin d → ℝ => eg u (d + j) + Training.hinit (x a) v)
      funext i
      exact hseed i (by have := i.isLt; omega)
    · simp only [if_neg hj₀]
      have hj' : j - 1 + 1 = j := by omega
      have hprev : (j - 1) * b + (a : ℕ) < L * b := calc
        _ < (j - 1) * b + b := Nat.add_lt_add_left a.isLt _
        _ = (j - 1 + 1) * b := by rw [Nat.add_mul, Nat.one_mul]
        _ = j * b := by rw [hj']
        _ ≤ L * b := Nat.mul_le_mul_right b hj
      apply congrArg (fun v : ℝ => eg u (d + j) + v)
      simpa only [Nat.add_assoc] using hforwardRead hprev
  have hup (j : ℕ) (a : Fin b) : upstreamRead L j a flipped = -upstreamRead L j a u := by
    unfold upstreamRead
    by_cases hj : j = L
    · simp only [if_pos hj]
      have hs : d + L + 1 < seeds L d := by unfold seeds; omega
      rw [hread]
      simp [IV.oddV, hs, ro]
    · simp only [if_neg hj]
      exact hreverseRead (by omega)
  have hb : 0 < b := by
    by_cases hz : b = 0
    · simp [hz] at ht
    · omega
  have ha : t % b < b := Nat.mod_lt t hb
  by_cases hf : t < L * b
  · have htr : ¬ tr t = true := by simp [tr, not_le_of_gt hf]
    have hj : layerIndex L b t ≤ L := by
      rw [layerIndex, if_pos hf]
      exact (Nat.div_lt_of_lt_mul (m := t) (n := b) (k := L)
        (by simpa only [Nat.mul_comm] using hf)).le
    simp only [if_neg htr, gate, dif_pos ha, if_pos hf, activationRead, hpre _ hj]
  · have htr : tr t = true := by simp [tr, Nat.le_of_not_gt hf, ht]
    have hL : 0 < L := by
      by_cases hz : L = 0
      · simp [hz] at ht
      · omega
    have hj : layerIndex L b t + 1 ≤ L := by
      rw [layerIndex, if_neg hf]
      have := Nat.sub_le (L - 1) ((t - L * b) / b)
      omega
    simp only [if_pos htr, gate, dif_pos ha, if_neg hf, if_pos ht, adjointRead, hpre _ hj, hup, mul_neg]

theorem trace_execution {n : ℕ} (q : Draw L (seeds L d) n) (s : ℕ) (hs : s ≤ L)
    (a : Fin b) (i : Fin n) :
    let u := (P).row k₀ q i
    preRead L x s a u = pre φ (unpack L q) (x a) s i ∧
    adjointRead L x Dφ s a u = delta φ Dφ (unpack L q) (x a) (L - s) i := by
  sorry

/-- The forward preactivations use the preceding activation Gram and the shared bias [M:220-227]. -/
theorem forward_pair_mean (s : ℕ) (hs : s ≤ L) (i j : Fin b) :
    (P).meanTest (k := k₀) (fun u => activationRead L x φ s i u * activationRead L x φ s j u) =
      cov φ x (s + 1) i j := by
  sorry

/-- Independent forward and reverse Gaussian classes factor each derivative pairing [M:247-258,F:179-189]. -/
theorem backward_pair_mean (s : ℕ) (hs : s ≤ L) (i j : Fin b) :
    (P).meanTest (k := k₀) (fun u =>
      adjointRead L x Dφ s i u * adjointRead L x Dφ s j u) = backwardCov φ Dφ x L (L - s) i j := by
  sorry

/- TP2 eq:MLPGradKernelRec [M:254-257], verbatim from maintext.tex:
(\zeta,\bar{\zeta})&\sim\Gaus\left(0,\left(\begin{array}{cc}
    C^{l}(\xi,\xi) & C^{l}(\xi,\bar{\xi})\\
    C^{l}(\bar{\xi},\xi) & C^{l}(\bar{\xi},\bar{\xi})
    \end{array}\right)+1\right)
   The derivative arguments at [M:242] are h^l and h̄^l.
   One hidden layer, one scalar input ξ = 0, unit Gaussian weights and bias, φ(z) = z² and Dφ(z) = 2z
   satisfy [M:165-172,651-660]. Then h¹ has variance 1, C¹ = 3 and D² = 1. -/
/-- TP2 [M:249-257] evaluates the derivative on the preactivation, with covariance C^{l-1}+1. -/
theorem quadratic_gate_covariance_index :
    let x : Fin 1 → Fin 1 → ℝ := 0
    let C₁ := cov (fun z => z ^ 2) x 1
    Rate.CvI Rate.InvSqRate (fun n => stdG (Param 0 1 n))
      (fun n w => ∑ i : Fin n, gradient (output (fun z => z ^ 2)) w (x 0) (.inr (.inr (.inl (0,i)))) ^ 2) 4 ∧
      backwardCov (fun z => z ^ 2) (fun z => 2 * z) x 0 0 0 0 = 4 ∧
      CLT.gaussMean (fun u : Fin 1 → ℝ => (2 * u 0) ^ 2) (fun a a' => C₁ a a' + 1) = 16 := by
  sorry

end TensorEngine.TPCor.NTK.MLP
