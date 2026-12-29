/- The existing Convention II population recursion on an executed simple prefix. -/
import TensorEngine.Proofs.BorelFeedback.VarDim.DirectedMomentFree
import TensorEngine.Proofs.DyckTracking.Paths
import TensorEngine.Proofs.DyckTracking.ThetaJet

open MeasureTheory ProbabilityTheory Finset Real
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K L k t : ℕ} (U : Usage C M L)

def moving (n : PosProfile C) : Scales := ⟨1, fun k => U.edgeRatio k n⟩

abbrev lawAt (n : PosProfile C) (k : ℕ) := (U.skeleton.pop (moving U n) k).law
abbrev pivot (n : PosProfile C) (k : ℕ) := U.skeleton.pivot (moving U n) k
abbrev stein (n : PosProfile C) (k t : ℕ) := U.skeleton.stein (moving U n) k t
abbrev gate (k : ℕ) (u : Row k) (θ : Row L) := U.skeleton.gate k u θ

/-- A gate reads only the scalars executed by its own step. -/
lemma gate_visible (k : ℕ) (u : Row k) {θ θ' : Row L} (h : ∀ ℓ, U.skeleton.time ℓ ≤ k → θ ℓ = θ' ℓ) :
    gate U k u θ = gate U k u θ' :=
  congrArg (fun t => U.skeleton.φ k (_, t)) (funext fun j => h j.val j.property)

/-- The gate of a program without scalars. -/
abbrev gate₀ (U : Usage C M 0) (k : ℕ) (u : Row k) : ℝ := gate U k u 0

/-- The population scalars after the first `k` instructions. -/
abbrev thetaStar (n : PosProfile C) (k : ℕ) : Row L := (U.skeleton.pop (moving U n) k).θ

/-- The frozen gates at the population scalars of a profile have polynomial growth. -/
def FrozenAt (U : Usage C M L) (K : ℕ) (n : PosProfile C) : Prop :=
  ∀ j < K, PolyBounded (U.skeleton.freeze (moving U n) j)

/-- The frozen gates at the population scalars of the profiles of `S` have polynomial growth. -/
def FrozenPoly (U : Usage C M L) (K : ℕ) (S : Set (PosProfile C)) : Prop :=
  ∀ n ∈ S, FrozenAt U K n

/-- Gates are Borel and read only the coordinates their step reads, and scalar maps are locally bounded: any reuse of
matrices, simple or not. -/
structure Reusable (K : ℕ) : Prop where
  borel : U.skeleton.jointBorel K
  reads : ∀ k < K, ∀ (θ : Row L) (u v : Row k), (∀ i : Fin k, i.val ∈ U.reads k → u i = v i) →
    gate U k u θ = gate U k v θ
  map_bdd : ∀ ℓ Φ, U.skeleton.scalar ℓ = .map Φ → LocBdd Φ

/-- Gates and moments have θ-jets on sets containing the balls of radius `r i` around the population scalars of the
profiles `N i`, with positive radii at most one; the gate of step `k` is read at the scalars of every step `k` to
`K`. -/
structure JetBoxes {ι : Type} (K : ℕ) (N : ι → PosProfile C) (r : ι → ℝ) : Prop where
  pos : ∀ i, 0 < r i ∧ r i ≤ 1
  gates : ∀ k < K, ∃ S, PolyJet S (gate U k) ∧
    ∀ i j, k ≤ j → j ≤ K → Metric.closedBall (thetaStar U (N i) j) (r i) ⊆ S
  moments : ∀ ℓ ψ, U.skeleton.scalar ℓ = .moment ψ → ∃ S : Set (Row ℓ.val), PolyJet S (fun u θ => ψ (u, θ)) ∧
    ∀ i, Metric.closedBall (prior ℓ (thetaStar U (N i) (U.skeleton.time ℓ))) (r i) ⊆ S

/-- `JetBoxes` at some radii. -/
def Jetted {ι : Type} (K : ℕ) (N : ι → PosProfile C) : Prop := ∃ r : ι → ℝ, JetBoxes U K N r

/-- Reusable, with every matrix orientation used at most once on the executed prefix. -/
structure Admissible (K : ℕ) : Prop extends Reusable U K where
  simple : simplePrefix U K

/-- Scalar maps with polynomial growth and polynomially bounded difference quotients. -/
def PolyMaps : Prop := ∀ ℓ Φ, U.skeleton.scalar ℓ = .map Φ → PolyLip Φ

/-- Each scalar map sends families of inputs controlled by the population scale to controlled outputs. -/
def MapsCtl {ι : Type} (ρ : ι → ℝ) : Prop :=
  ∀ ℓ Φ (hd_scalar_map_slot : U.skeleton.scalar ℓ = .map Φ) (x : ι → Row ℓ.val)
    (hd_controlled_input : Ctl ρ fun i => ‖x i‖), Ctl ρ fun i => |Φ (x i)|

/-- For quantitative tracking only: bound the slopes from the population inputs, inside the jet boxes. -/
def MapsLipAt {ι : Type} (N : ι → PosProfile C) (r : ι → ℝ) : Prop :=
  ∀ ℓ Φ, U.skeleton.scalar ℓ = .map Φ → ∃ (A : ℝ) (e : ℕ), 0 ≤ A ∧ ∀ i (y : Row ℓ.val),
    let x := prior ℓ (thetaStar U (N i) (U.skeleton.time ℓ))
    ‖y - x‖ ≤ r i → |Φ y - Φ x| ≤ A * (1 + ‖y‖ + ‖x‖) ^ e * ‖y - x‖

section Maps

variable {U} {ι : Type} {ρ : ι → ℝ}

omit [Fintype C] [DecidableEq C] [Nonempty C] in
lemma PolyMaps.mapsCtl (hp : PolyMaps U) (h1 : ∀ i, 1 ≤ ρ i) : MapsCtl U ρ := by
  intro ℓ Φ hs x hx
  obtain ⟨A, e, -, hb, -⟩ := hp ℓ Φ hs
  refine ((Ctl.const ρ A).mul h1 (((Ctl.const ρ 1).add h1 hx).pow h1 e)).mono fun i => ?_
  rw [abs_abs]
  exact (hb _).trans (le_abs_self _)

omit [Fintype C] [Nonempty C] in
lemma PolyMaps.mapsLipAt (hp : PolyMaps U) {N : ι → PosProfile C} {r : ι → ℝ} : MapsLipAt U N r := by
  intro ℓ Φ hs
  obtain ⟨A, e, hA, -, hl⟩ := hp ℓ Φ hs
  exact ⟨A, e, hA, fun _ y _ => hl y _⟩

omit [Fintype C] [Nonempty C] in
/-- Local boundedness alone suffices on bounded scales. -/
lemma Reusable.mapsCtl (h : Reusable U K) (h1 : ∀ i, 1 ≤ ρ i) (hs : ∃ s, ∀ i, ρ i ≤ s) : MapsCtl U ρ := by
  intro ℓ Φ hΦ x hx
  obtain ⟨B, -, hB⟩ := hx.bdd hs.choose_spec h1
  obtain ⟨D, hD⟩ := (h.map_bdd ℓ Φ hΦ).bddOn (isCompact_closedBall (0 : Row ℓ.val) B)
  refine (Ctl.const ρ D).mono fun i => ?_
  rw [abs_abs]
  exact (hD _ (by simpa using (le_abs_self _).trans (hB i))).trans (le_abs_self _)

omit [Fintype C] [DecidableEq C] [Nonempty C] in
/-- Extend inputs by zero outside a subfamily. -/
lemma MapsCtl.restrict (h : MapsCtl U ρ) (h1 : ∀ i, 1 ≤ ρ i) (P : ι → Prop) :
    MapsCtl U (fun i : Subtype P => ρ i.val) := by
  intro ℓ Φ hs x hx
  let y (i : ι) := if hi : P i then x ⟨i, hi⟩ else 0
  obtain ⟨A, e, hA, ha⟩ := h ℓ Φ hs y (by
    obtain ⟨B, c, hB, hb⟩ := hx
    refine ⟨B, c, hB, fun i => ?_⟩
    by_cases hi : P i
    · simpa [y, hi] using hb ⟨i, hi⟩
    · simpa [y, hi] using mul_nonneg hB (pow_nonneg (zero_le_one.trans (h1 i)) c))
  exact ⟨A, e, hA, fun i => by simpa [y, i.property] using ha i.val⟩

end Maps

/-- Scalars are never overwritten, so the norm of the population scalars grows with the prefix. -/
lemma norm_thetaStar_le (n : PosProfile C) {t k : ℕ} (htk : t ≤ k) : ‖thetaStar U n t‖ ≤ ‖thetaStar U n k‖ := by
  refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).mpr fun j => ?_
  by_cases hj : U.skeleton.time j ≤ t
  · have e : thetaStar U n k j = thetaStar U n t j := windowPopulation_slot_preserved (moving U n) htk j hj
    rw [← e]
    exact norm_le_pi_norm (thetaStar U n k) j
  · have e : thetaStar U n t j = 0 := windowPopulation_future_zero (moving U n) j (lt_of_not_ge hj)
    rw [e, norm_zero]
    exact norm_nonneg _

/-- A gate at a later population scalar vector is the gate at its own step's scalars. -/
lemma gate_thetaStar (n : PosProfile C) {t k : ℕ} (htk : t ≤ k) (u : Row t) :
    gate U t u (thetaStar U n k) = gate U t u (thetaStar U n t) :=
  gate_visible U t u fun j hj => windowPopulation_slot_preserved (moving U n) htk j hj

def meanAt (n : PosProfile C) (k : ℕ) :=
  meanStar U.skeleton.mat U.skeleton.tr 1 (U.skeleton.freeze (moving U n)) (U.edgeRatio · n) (lawAt U n k)

def touched (k j : ℕ) : ℝ := if j ∈ U.reads k then 1 else 0

variable {U}

omit [Fintype C] [Nonempty C] in
lemma simplePrefix.no_same (hs : simplePrefix U K) (n : PosProfile C) (hk : k < K) :
    U.skeleton.keep (moving U n) k (cls U.skeleton.mat U.skeleton.tr k) = ∅ := by
  refine eq_empty_of_forall_notMem fun j hj => ?_
  obtain ⟨hl,he,_⟩ := mem_retained_iff.mp hj
  exact hl.ne (hs (hl.trans hk) hk he)

omit [Fintype C] [Nonempty C] in
lemma simplePrefix.residual (hs : simplePrefix U K) (n : PosProfile C) (hk : k < K) (u : Row k) :
    resStar U.skeleton.mat U.skeleton.tr (moving U n).σ (U.skeleton.freeze (moving U n)) (lawAt U n k) u =
      gate U k u (thetaStar U n k) := by
  change inp (moving U n).σ (U.skeleton.freeze (moving U n)) k k u - ∑ j ∈ U.skeleton.keep (moving U n) k
    (cls U.skeleton.mat U.skeleton.tr k), _ = _
  rw [hs.no_same n hk, sum_empty, sub_zero, inp, dite_eq_left le_rfl]
  change 1 * U.skeleton.freeze (moving U n) k u = _
  rw [one_mul]
  rfl

omit [Fintype C] [Nonempty C] in
lemma simplePrefix.pivot_eq (hs : simplePrefix U K) (n : PosProfile C) (hk : k < K) :
    pivot U n k = ∫ u, gate U k u (thetaStar U n k) ^ 2 ∂lawAt U n k := by
  unfold pivot VarDim.Program.pivot qStar
  simp_rw [hs.residual n hk]

/-- A null pivot makes the frozen gate vanish almost everywhere. -/
lemma gate_ae_zero_of (hs : simplePrefix U K) (hb : U.skeleton.jointBorel K) {n : PosProfile C}
    (hg : FrozenAt U K n) (hk : k < K) (hz : pivot U n k = 0) :
    (fun u => gate U k u (thetaStar U n k)) =ᵐ[lawAt U n k] 0 := by
  have hi := population_resStar_integrable hb hg hk
  filter_upwards [resStar_ae_zero hi hz] with u hu
  exact (hs.residual n hk u).symm.trans hu

omit [Fintype C] [Nonempty C] in
lemma Admissible.pivot_nonneg (h : Admissible U K) (hk : k < K) (n : PosProfile C) : 0 ≤ pivot U n k := by
  rw [h.simple.pivot_eq n hk]
  exact integral_nonneg fun _ => sq_nonneg _

/-- Without scalars, moment-free regularity and reads give reusability. -/
lemma Reusable.of_moment_free {U : Usage C M 0} (hr : MomentFreeRegular U.skeleton K)
    (hreads : ∀ k < K, ∀ u v : Row k, (∀ i : Fin k, i.val ∈ U.reads k → u i = v i) →
      gate U k u 0 = gate U k v 0) : Reusable U K where
  borel := moment_free_borel hr.1
  reads k hk θ u v h := by
    rw [Subsingleton.elim θ 0]
    exact hreads k hk u v h
  map_bdd ℓ := Fin.elim0 ℓ

/-- Without scalars, moment-free regularity gives every gate a global θ-jet. -/
lemma PolyJet.of_moment_free {U : Usage C M 0} (hr : MomentFreeRegular U.skeleton K) (hk : k < K) :
    PolyJet Set.univ (gate U k) := by
  obtain ⟨A, d, hb⟩ := hr.2 k hk
  have hm := (moment_free_borel hr.1).1.1 k hk
  refine ⟨A, d, 0, ?_, fun u _ θ => gate U k u θ, fun c r _ _ _ => ?_⟩
  · exact hm
  · exact { at_base := fun _ => rfl
            meas := fun _ => hm
            reg := fun _ => trivial
            growth := fun u _ θ _ => by simpa [Subsingleton.elim θ 0] using hb u }

omit [Fintype C] [Nonempty C] in
lemma Reusable.gate_meas (h : Reusable U K) (hk : k < K) (θ : Row L) : Measurable fun u => gate U k u θ :=
  (h.borel.1.1 k hk).comp (measurable_id.prodMk measurable_const)

omit [Fintype C] [Nonempty C] in
/-- Gates and moments with polynomial jets on the whole scalar space have jets on every box. -/
lemma JetBoxes.of_univ {ι : Type} {N : ι → PosProfile C} {r : ι → ℝ} (hr : ∀ i, 0 < r i ∧ r i ≤ 1)
    (hg : ∀ k < K, PolyJet Set.univ (gate U k))
    (hm : ∀ ℓ ψ, U.skeleton.scalar ℓ = .moment ψ → PolyJet Set.univ fun u θ => ψ (u, θ)) : JetBoxes U K N r where
  pos := hr
  gates k hk := ⟨Set.univ, hg k hk, fun _ _ _ _ => Set.subset_univ _⟩
  moments ℓ ψ hs := ⟨Set.univ, hm ℓ ψ hs, fun _ => Set.subset_univ _⟩

omit [Fintype C] [Nonempty C] in
lemma JetBoxes.comap {ι ι' : Type} {N : ι → PosProfile C} {r : ι → ℝ} (h : JetBoxes U K N r) (f : ι' → ι) :
    JetBoxes U K (N ∘ f) (r ∘ f) where
  pos i := h.pos (f i)
  gates k hk := by
    obtain ⟨S, hS, hB⟩ := h.gates k hk
    exact ⟨S, hS, fun i j => hB (f i) j⟩
  moments ℓ ψ hs := by
    obtain ⟨S, hS, hB⟩ := h.moments ℓ ψ hs
    exact ⟨S, hS, fun i => hB (f i)⟩

omit [Fintype C] [Nonempty C] in
/-- A gate polynomially bounded at one scalar has a coordinate oscillation with `touched` weights there. -/
lemma Reusable.osc_of_bound (h : Reusable U K) (hk : k < K) (θ : Row L) {E : ℝ} {d : ℕ} (hE : 0 ≤ E)
    (hg : ∀ u : Row k, |gate U k u θ| ≤ E * (1 + ‖u‖) ^ d) :
    Osc (2 * E) (d + 1) (touched U k) fun u => gate U k u θ := by
  refine ⟨h.gate_meas hk θ, by linarith, fun j => ?_, fun u => ?_, fun j _ u v huv => ?_⟩
  · unfold touched
    split <;> simp
  · refine (hg u).trans (mul_le_mul ?_ (pow_le_pow_right₀ (one_le_one_add_norm u) (Nat.le_succ d)) (by positivity)
      (by positivity))
    linarith
  · by_cases hj : j ∈ U.reads k
    · rw [touched, ite_eq_left hj, mul_one]
      have hn (w : Row k) (hw : ‖w‖ ≤ ‖(u, v)‖) : (1 + ‖w‖) ^ d ≤ (1 + ‖(u, v)‖) ^ (d + 1) :=
        (pow_le_pow_left₀ (by positivity) (by linarith) d).trans
          (pow_le_pow_right₀ (by linarith [norm_nonneg (u, v)]) (Nat.le_succ d))
      calc |gate U k u θ - gate U k v θ| ≤ |gate U k u θ| + |gate U k v θ| := abs_sub _ _
        _ ≤ E * (1 + ‖(u, v)‖) ^ (d + 1) + E * (1 + ‖(u, v)‖) ^ (d + 1) :=
          add_le_add ((hg u).trans (mul_le_mul_of_nonneg_left (hn u (norm_fst_le (u, v))) hE))
            ((hg v).trans (mul_le_mul_of_nonneg_left (hn v (norm_snd_le (u, v))) hE))
        _ = _ := by ring
    · have eq := h.reads k hk θ u v fun i hi => huv i fun e => hj (e ▸ hi)
      simp [touched, hj, eq]

section Gates

variable {ι : Type} {N : ι → PosProfile C} (hj : Jetted U K N)
include hj

omit [Fintype C] [Nonempty C] in
/-- The envelope of a gate at the population scalars of a profile, at every step that reads it, is polynomial in
them. -/
lemma Jetted.gate_bound (hk : k < K) :
    ∃ (A : ℝ) (d e : ℕ), 0 ≤ A ∧ ∀ (i : ι) (j : ℕ), k ≤ j → j ≤ K → ∀ u : Row k,
      |gate U k u (thetaStar U (N i) j)| ≤ A * (2 + ‖thetaStar U (N i) j‖) ^ e * (1 + ‖u‖) ^ d := by
  obtain ⟨r, h⟩ := hj
  obtain ⟨S, hS, hB⟩ := h.gates k hk
  obtain ⟨A, d, e, hA, hb⟩ := hS.bound
  exact ⟨A, d, e, hA, fun i j hkj hjK u => hb _ (mem_interior_iff_mem_nhds.2
    (Filter.mem_of_superset (Metric.closedBall_mem_nhds _ (h.pos i).1) (hB i j hkj hjK))) u⟩

omit [Fintype C] [Nonempty C] in
/-- The envelope of a moment function at the prior of the population scalars of its step is polynomial in them. -/
lemma Jetted.moment_bound {ℓ : Fin L} {ψ : Row (U.skeleton.time ℓ) × Row ℓ.val → ℝ}
    (hs : U.skeleton.scalar ℓ = .moment ψ) :
    ∃ (A : ℝ) (d e : ℕ), 0 ≤ A ∧ ∀ (i : ι) (u : Row (U.skeleton.time ℓ)),
      |ψ (u, prior ℓ (thetaStar U (N i) (U.skeleton.time ℓ)))| ≤
        A * (2 + ‖prior ℓ (thetaStar U (N i) (U.skeleton.time ℓ))‖) ^ e * (1 + ‖u‖) ^ d := by
  obtain ⟨r, h⟩ := hj
  obtain ⟨S, hS, hB⟩ := h.moments ℓ ψ hs
  obtain ⟨A, d, e, hA, hb⟩ := hS.bound
  exact ⟨A, d, e, hA, fun i u => hb _ (mem_interior_iff_mem_nhds.2
    (Filter.mem_of_superset (Metric.closedBall_mem_nhds _ (h.pos i).1) (hB i))) u⟩

omit [Fintype C] [Nonempty C] in
/-- With `touched` weights, a gate has a coordinate oscillation at the population scalars of every profile. -/
lemma Jetted.gate_osc (h : Reusable U K) (hk : k < K) :
    ∃ (A : ℝ) (d e : ℕ), 0 ≤ A ∧ 1 ≤ d ∧ ∀ (i : ι) (j : ℕ), k ≤ j → j ≤ K →
      Osc (A * (2 + ‖thetaStar U (N i) j‖) ^ e) d (touched U k) fun u => gate U k u (thetaStar U (N i) j) := by
  obtain ⟨A, d, e, hA, hg⟩ := hj.gate_bound hk
  refine ⟨2 * A, d + 1, e, by positivity, by omega, fun i j hkj hjK => ?_⟩
  rw [mul_assoc]
  exact h.osc_of_bound hk _ (by positivity) (hg i j hkj hjK)

omit [Fintype C] [Nonempty C] in
lemma Jetted.growth (i : ι) : FrozenAt U K (N i) := by
  intro j hj'
  obtain ⟨A, d, e, -, hb⟩ := hj.gate_bound hj'
  exact ⟨A * (2 + ‖thetaStar U (N i) j‖) ^ e, d, hb i j le_rfl hj'.le⟩

omit [Fintype C] [Nonempty C] in
lemma Jetted.frozenPoly : FrozenPoly U K (Set.range N) := by
  rintro _ ⟨i, rfl⟩
  exact hj.growth i

end Gates

/-- Without scalars, a reusable prefix with polynomially bounded gates. -/
structure FreeReusable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M : ℕ} (U : Usage C M 0) (K : ℕ) : Prop
    extends Reusable U K where
  poly : ∀ k < K, PolyBounded (gate₀ U k)

lemma FreeReusable.of_moment_free {U : Usage C M 0} (hr : MomentFreeRegular U.skeleton K)
    (hreads : ∀ k < K, ∀ u v : Row k, (∀ i : Fin k, i.val ∈ U.reads k → u i = v i) →
      gate U k u 0 = gate U k v 0) : FreeReusable U K :=
  ⟨.of_moment_free hr hreads, hr.2⟩

lemma FreeReusable.growth {U : Usage C M 0} (h : FreeReusable U K) (n : PosProfile C) : FrozenAt U K n := by
  intro j hj
  have e : U.skeleton.freeze (moving U n) j = gate₀ U j := funext fun u => congrArg (gate U j u) (Subsingleton.elim _ _)
  rw [e]
  exact h.poly j hj

/-- Without scalars, a gate has a single coordinate oscillation. -/
lemma FreeReusable.gate_osc₀ {U : Usage C M 0} (h : FreeReusable U K) (hk : k < K) :
    ∃ (A : ℝ) (d : ℕ), 1 ≤ d ∧ Osc A d (touched U k) (gate₀ U k) := by
  obtain ⟨A, hA, d, hd⟩ := (h.poly k hk).exists_nonneg
  exact ⟨_, d + 1, by omega, h.toReusable.osc_of_bound hk 0 hA hd⟩

variable (n : PosProfile C) (hk : k < K)
include hk

local notation "P" => U.skeleton
local notation "a" => moving U n
local notation "J" => VarDim.Program.keep P a k (oppClass U.skeleton.mat U.skeleton.tr k)

section Reuse

variable (h : Reusable U K) (hg : FrozenAt U K n)
include h hg

/-- The positive-pivot opposite uses of an earlier step are retained. -/
private lemma Reusable.mem_block (ht : U.Opp t k) (hp : 0 < pivot U n t) : t ∈ J :=
  (mem_keep_iff_positive h.borel hg hk).mpr ⟨ht.1,ht.2,hp⟩

private lemma Reusable.stein_zero (hz : pivot U n t ≤ 0) : stein U n k t = 0 := by
  unfold stein VarDim.Program.stein dStar
  apply solveMat_of_not_mem
  exact fun hi => hz.not_gt ((mem_keep_iff_positive h.borel hg hk).mp hi).2.2

/-- The Gram solve defining the Stein vector on the retained opposite block. -/
private lemma Reusable.stein_normal (ht : t ∈ J) :
    ∑ j ∈ J, popGram (a).σ ((P).freeze a) (lawAt U n k) t j * stein U n k j =
      (a).γ k * ∫ u, eg u t * resStar (P).mat (P).tr (a).σ ((P).freeze a) (lawAt U n k) u ∂lawAt U n k :=
  sum_mul_solveMat (isUnit_det_gramMat_retained (population_inp_memLp h.borel hg hk) subset_rfl)
    (fun j => (a).γ k * ∫ u, eg u j * resStar (P).mat (P).tr (a).σ ((P).freeze a) (lawAt U n k) u ∂lawAt U n k) ht

omit h hg hk [Fintype C] [Nonempty C] in
/-- The conditional mean: regression on the retained same-class hats plus the Stein sum over the opposite block. -/
private lemma meanAt_eq (u : Row k) :
    meanAt U n k u = ∑ j ∈ (P).keep a k (cls (P).mat (P).tr k),
        cStar (P).mat (P).tr (a).σ ((P).freeze a) (lawAt U n k) j * eg u j +
      ∑ j ∈ J, stein U n k j * inp (a).σ ((P).freeze a) k j u := rfl

end Reuse

section Simple

variable (h : Admissible U K)
include h

omit [Fintype C] [Nonempty C] in
lemma Admissible.mean_eq (u : Row k) :
    meanAt U n k u = ∑ j ∈ J, stein U n k j * inp (a).σ ((P).freeze a) k j u := by
  rw [meanAt_eq n u, h.simple.no_same n hk, sum_empty, zero_add]

omit [Fintype C] [Nonempty C] in
lemma Admissible.first_mean (h₀ : U.partners k = ∅) : meanAt U n k = 0 := by
  have hz : J = ∅ := by
    refine eq_empty_of_forall_notMem fun j hj => ?_
    obtain ⟨hl,he,_⟩ := mem_retained_iff.mp hj
    exact notMem_empty _ (h₀ ▸ U.mem_partners.mpr (show U.Opp j k from ⟨hl,he⟩))
  funext u
  rw [h.mean_eq n hk, hz, sum_empty]
  rfl

variable (ht : U.Opp t k)
include ht

omit [Fintype C] [Nonempty C] in
lemma Admissible.return_mean (u : Row k) :
    meanAt U n k u = stein U n k t * gate U t (GenX.restrRow ht.1.le u) (thetaStar U n t) := by
  rw [h.mean_eq n hk, sum_eq_single t]
  · rw [inp, dite_eq_left ht.1.le]
    simp only [moving, Pi.one_apply, one_mul]
    rfl
  · intro j hj hne
    obtain ⟨hl,he,_⟩ := mem_retained_iff.mp hj
    exact absurd (h.simple (hl.trans hk) (ht.1.trans hk) (he.trans ht.2.symm)) hne
  · intro hn
    unfold stein VarDim.Program.stein dStar
    unfold VarDim.Program.keep at hn
    rw [solveMat_of_not_mem hn, zero_mul]

lemma Admissible.regression (hg : FrozenAt U K n) :
    (pivot U n t ≤ 0 → stein U n k t = 0) ∧
    (0 < pivot U n t → pivot U n t * stein U n k t =
      U.edgeRatio k n * ∫ u, eg u t * gate U k u (thetaStar U n k) ∂lawAt U n k) := by
  rw [show pivot U n t = (P).pivot a t from rfl]
  refine ⟨h.toReusable.stein_zero n hk hg, fun hp => ?_⟩
  have hj := h.toReusable.mem_block n hk hg ht hp
  have hJ : J = {t} := by
    refine eq_singleton_iff_unique_mem.mpr ⟨hj,fun j hj' => ?_⟩
    obtain ⟨hl,he,_⟩ := mem_retained_iff.mp hj'
    exact h.simple (hl.trans hk) (ht.1.trans hk) (he.trans ht.2.symm)
  have H := h.toReusable.stein_normal n hk hg hj
  rw [hJ, sum_singleton, ← scaled_population_gram_stage h.borel ht.1.le hk.le (ht.1.trans hk) le_rfl le_rfl] at H
  have he : popGram (a).σ ((P).freeze a) (lawAt U n t) t t = (P).pivot a t := by
    rw [popGram, VarDim.Program.pivot, qStar]
    have he := h.simple.no_same n (ht.1.trans hk)
    unfold VarDim.Program.keep at he
    simp only [resStar, he, sum_empty, sub_zero, sq]
  simp_rw [he, h.simple.residual n hk] at H
  exact H

end Simple

end TensorEngine.DyckTracking
