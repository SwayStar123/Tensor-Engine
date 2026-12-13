import TensorEngine.Proofs.DyckTower.Propagation

open MeasureTheory ProbabilityTheory Finset Filter
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim.Tower

open Programs Programs.Measurable
open Real VardimReal VardimReal.Forward VardimRate

namespace Forest

variable {C : Type} {α R B D t L : ℝ} {a o : C} {l p : Forest C} {n : PosProfile C}

private lemma combine {c d e : ℝ≥0∞}
    (ht : 1 < t) (ha : t^4 ≤ α) (hB : 0 ≤ B) (hD : 0 ≤ D)
    (hsize : B ≤ √(n.1 o:ℝ)) (hsmall : B * (2*t*R+1) ≤ √(n.1 o:ℝ) * (t-1))
    (hL : ∀ v : Row (n.1 o), ip v v ≤ t →
      e ≤ stdPi (n.1 o) {w | ip w w ≤ t ∧ √(n.1 o:ℝ) * |ip v w| ≤ L})
    (hR : ratioN (n.1 a) (n.1 o) * l.gain n a ≤ R)
    (hQ : l.power n a ≤ B) (hS : p.power n o ≤ D) (hH : p.gain n o ≤ D)
    (hc : c ≤ (p.draws n o).μ {x | Good t D (p.gain n o) (p.power n o) (p.run n o x)})
    (hd : d ≤ (l.draws n a).μ {y | Good t B (l.gain n a) (l.power n a) (l.run n a y)})
    {Z : ℝ} (hz : (t*R+1)*D + B*(t*D) + √(t*D*(t*B))*L ≤ Z) :
    c*(d*e) ≤ ((node a l p).draws n o).μ {z |
      Good α Z ((node a l p).gain n o) ((node a l p).power n o) ((node a l p).run n o z)} := by
  refine fibre (a := p.draws n o) (b := (l.draws n a).pair (draw false (n.1 o)))
    (p.runMeas n o (goodMeas ..)) hc fun x hx => ?_
  refine fibre (a := l.draws n a) (b := draw false (n.1 o))
    (l.runMeas n a (goodMeas ..)) hd fun y hy => ?_
  let X := p.run n o x
  have hx' : Good t D (p.gain n o) (p.power n o) X := hx
  apply (hL (perp X.2 X.1) ((perp_le ..).trans hx'.1)).trans
  refine measure_mono fun w hw => ?_
  have h := propagate (n.2 o) ht ha hB hD (l.onePower n a) (p.onePower n o) hQ hS
    (p.gainPos n o).le hH (l.gainPos n a).le hR hsize hsmall hx' (y := l.run n a y) hy (w := w) hw
  exact ⟨h.1,h.2.1,h.2.2.trans (add_le_add le_rfl hz)⟩

/-- One-sided A15 substitute: a uniform joint energy cap and a width-scaled angle estimate. -/
lemma stable (F : Forest C) (hR : 0 ≤ R) (ha : 1 < α) :
    ∃ c : ℝ≥0∞, 0 < c ∧ ∃ B : ℝ, 0 ≤ B ∧ ∀ᶠ N : ℕ in atTop, ∀ n : PosProfile C, (∀ i, N ≤ n.1 i) →
      ∀ o, F.bounded n R o → F.gain n o ≤ B ∧ F.power n o ≤ B ∧
        c ≤ (F.draws n o).μ {z | Good α B (F.gain n o) (F.power n o) (F.run n o z)} := by
  induction F generalizing α with
  | leaf =>
    obtain ⟨c,hc,L,_,h⟩ := innovation ha
    refine ⟨c,hc,1,zero_le_one,Eventually.of_forall fun _ n _ o _ => ⟨le_rfl,le_rfl,?_⟩⟩
    have hz : ip (0 : Row (n.1 o)) 0 ≤ α := (ip_zero_left _).trans_le (by linarith)
    apply (h _ (n.2 o) _ hz).trans
    apply measure_mono
    intro w hw
    have hw' : ip w w ≤ α := hw.1
    refine ⟨hw', by simpa [power, run] using hw', ?_⟩
    change √(n.1 o:ℝ)*|ip w w| ≤ √(n.1 o:ℝ)*(α*1)+1
    rw [abs_of_nonneg (ip_self_nonneg _), mul_one]
    exact (mul_le_mul_of_nonneg_left hw' (sqrt_nonneg _)).trans (le_add_of_nonneg_right zero_le_one)
  | node a l p ihl ihp =>
    obtain ⟨t,ht',ht₁,ht₂⟩ := exists_pow_btwn (n := 4) (by decide) ha (by linarith)
    have ht : 1 < t := lt_of_not_ge fun h => ht₁.not_ge (pow_le_one₀ ht'.le h)
    obtain ⟨c,hc,D,hD,hp⟩ := ihp ht
    obtain ⟨d,hd,B,hB,hl⟩ := ihl ht
    obtain ⟨e,he,L,hL,hw⟩ := innovation ht
    let Z := max (max (R*D) ((R^2+B)*D)) ((t*R+1)*D + B*(t*D) + √(t*D*(t*B))*L)
    refine ⟨_, ENNReal.mul_pos hc.ne' (ENNReal.mul_pos hd.ne' he.ne').ne', Z, ?_, ?_⟩
    · exact (mul_nonneg hR hD).trans ((le_max_left ..).trans (le_max_left ..))
    have hg := tendsto_sqrt_atTop.comp (tendsto_natCast_atTop_atTop (R := ℝ))
    filter_upwards [hp,hl,hg.eventually (eventually_ge_atTop B),
      hg.eventually (eventually_ge_atTop (B*(2*t*R+1)/(t-1)))] with N hp' hl' hsize hsmall
    intro n hn o hb
    obtain ⟨hr,hlb,hpb⟩ := hb
    obtain ⟨hH,hS,hx⟩ := hp' n hn o hpb
    obtain ⟨_,hQ,hy⟩ := hl' n hn a hlb
    have h₀ : 0 ≤ ratioN (n.1 a) (n.1 o) * l.gain n a :=
      mul_nonneg (sqrt_nonneg _) (l.gainPos n a).le
    have hn' := sqrt_le_sqrt (Nat.cast_le (α := ℝ) |>.mpr (hn o))
    refine ⟨?_,?_, combine ht ht₂.le hB hD (hsize.trans hn')
      ((div_le_iff₀ (sub_pos.mpr ht)).mp (hsmall.trans hn')) (hw _ (n.2 o))
      hr hQ hS hH hx hy (le_max_right ..)⟩
    · exact (mul_le_mul hr hH (p.gainPos n o).le hR).trans ((le_max_left ..).trans (le_max_left ..))
    exact (mul_le_mul (add_le_add (pow_le_pow_left₀ h₀ hr 2) hQ) hS
      (zero_le_one.trans (p.onePower n o)) (by positivity)).trans ((le_max_right ..).trans (le_max_left ..))

end Forest

end TensorEngine.BorelFeedback.VarDim.Tower
