import TensorEngine.Proofs.BorelFeedback.VarDim.WindowSeeds
import TensorEngine.Proofs.BorelFeedback.VarDim.ActiveRegression
import TensorEngine.Proofs.BorelFeedback.ConditionalGaussianMoment
import TensorEngine.Proofs.Programs.Measurable.ParamSplit

open Set Finset Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical Matrix

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
  {P : Program C M L} {p : Scales} {v : Convention} {F : Filter (PosProfile C)}
  {D : WindowFamily C L} {q : StagePolicy L}

abbrev featureJ (P : Program C M L) (p : Scales) (k : ℕ) := P.keep p k (cls P.mat P.tr k)
abbrev featureU (P : Program C M L) (p : Scales) (k : ℕ) := P.keep p k (oppClass P.mat P.tr k)
abbrev featureWindow (P : Program C M L) (p : Scales) (k : ℕ) := classPos P p k (P.outputClass k)

/-- A polynomial envelope that uses only the tested output class, never a norm on an
    auxiliary padding window. Squared features avoid extra absolute-value regularity. -/
def featureEnergy (P : Program C M L) (p : Scales) (k : ℕ) (u : Row k × Row L) : ℝ :=
  1 + (∑ j ∈ featureWindow P p k, (u.1 j)^2) +
    (∑ j ∈ featureJ P p k, (eg u.1 j)^2) +
    (∑ j ∈ featureU P p k, (windowSeedGate P p j u)^2)

lemma featureEnergy_one_le (u : Row k × Row L) : 1 ≤ featureEnergy P p k u := by
  unfold featureEnergy
  linarith [Finset.sum_nonneg (s := featureWindow P p k) (fun j _ => sq_nonneg (u.1 j)),
    Finset.sum_nonneg (s := featureJ P p k) (fun j _ => sq_nonneg (eg u.1 j)),
    Finset.sum_nonneg (s := featureU P p k) (fun j _ => sq_nonneg (windowSeedGate P p j u))]

lemma featureEnergy_reduced_norm (u : Row k × Row L) :
    ‖pick (featureWindow P p k) u.1‖ ≤ featureEnergy P p k u := by
  refine (pi_norm_le_iff_of_nonneg ((zero_le_one.trans (featureEnergy_one_le u)))).2 fun i => ?_
  let j := (Fintype.equivFin ↑(featureWindow P p k)).symm i
  have hj : (u.1 j.val)^2 ≤ ∑ a ∈ featureWindow P p k, (u.1 a)^2 :=
    single_le_sum (fun _ _ => sq_nonneg _) j.property
  have hg : |u.1 j.val| ≤ 1+(u.1 j.val)^2 := by
    nlinarith [sq_nonneg (|u.1 j.val| - 1), sq_abs (u.1 j.val)]
  change |u.1 j.val| ≤ _
  unfold featureEnergy
  linarith [Finset.sum_nonneg (s := featureJ P p k) (fun j _ => sq_nonneg (eg u.1 j)),
    Finset.sum_nonneg (s := featureU P p k) (fun j _ => sq_nonneg (windowSeedGate P p j u))]

private lemma active_feature_output {a : ℕ} (h : a ∈ featureJ P p k) :
    P.outputClass a = P.outputClass k := by
  obtain ⟨hm,ht⟩ := (cls_eq_iff P.mat P.tr).1 (mem_retained_iff.1 h).2.1
  simp [Program.outputClass,hm,ht]

lemma window_opposite_inputClass {a : ℕ} (h : a ∈ featureU P p k) :
    P.inputClass a = P.outputClass k := by
  obtain ⟨hm,ht⟩ := (cls_eq_opp_iff P.mat P.tr).1 (mem_retained_iff.1 h).2.1
  cases ha : P.tr a <;> cases hk : P.tr k <;>
    simp_all [Program.inputClass,Program.outputClass]

/-- The energy is measurable and admitted, including arbitrary integer powers. -/
lemma active_feature_admitted (h : Valid P p q K) (hk : k < K) (m : ℕ) :
    Admitted P p q (P.classTest (P.outputClass k) (fun u => featureEnergy P p k u ^ m)) := by
  let A := Admitted P p q (k := k)
  have hAlg : ObservableAlgebra A := by
    cases q with
    | restricted => exact programOsc_algebra (dead := Set.univ) (b := fun j _ => P.coef p j) (valid_reduced_moments h hk.le)
    | hybrid dead b => exact programOsc_algebra (dead := dead) (b := b) (valid_reduced_moments h hk.le)
  have hMul (f g) (hf : A f) (hg : A g) : A (fun x => f x*g x) := (hAlg.2 f g hf hg).2
  have hAdd (f g) (hf : A f) (hg : A g) : A (fun x => f x+g x) := by
    simpa only [one_mul] using (hAlg.2 f g hf hg).1 1 1
  have hPow (f) (hf : A f) (m : ℕ) : A (fun x => f x ^ m) := by
    induction m with
    | zero => simpa only [pow_zero] using hAlg.1 1
    | succ m ih => simpa only [pow_succ] using hMul _ _ ih hf
  have hSum {ι : Type} (s : Finset ι) (f : ι → Row k × Row L → ℝ)
      (hf : ∀ j ∈ s, A (f j)) : A (fun x => ∑ j ∈ s, f j x) := by
    induction s using Finset.induction_on with
    | empty => simpa only [Finset.sum_empty] using hAlg.1 0
    | @insert j s hj ih =>
      simpa only [Finset.sum_insert hj] using hAdd _ _ (hf j (Finset.mem_insert_self _ _))
        (ih fun i hi => hf i (Finset.mem_insert_of_mem hi))
  have hPos (j : Fin k) (hj : j ∈ P.pos p k) :
      A (fun x : Row k × Row L => x.1 j) := by
    have he : (fun x : Row k × Row L => eg x.1 j) = fun x => x.1 j :=
      funext fun x => by simp [eg,j.isLt]
    rw [← he]
    cases q with
    | restricted => exact positive_eg_osc hj
    | hybrid dead b => exact positive_eg_osc hj
  have hW : A (fun x => ∑ j ∈ featureWindow P p k, (P.mask (P.outputClass k) x.1 j)^2) := by
    apply hSum (featureWindow P p k) (fun j x => (P.mask (P.outputClass k) x.1 j)^2)
    intro j hj
    have hs := Finset.mem_filter.1 hj
    simpa only [Program.mask,hs.2,ite_true] using hPow _ (hPos j hs.1) 2
  have hJ : A (fun x => ∑ j ∈ featureJ P p k, (eg (P.mask (P.outputClass k) x.1) j)^2) := by
    apply hSum (featureJ P p k) (fun j x => (eg (P.mask (P.outputClass k) x.1) j)^2)
    intro a ha
    obtain ⟨ha₁,_,hp⟩ := (mem_keep_iff_positive_of_memLp (valid_jointBorel h)
      (fun j hj => valid_population_inp_memLp h hj) hk).1 ha
    let j : Fin k := ⟨a,ha₁⟩
    have he : ∀ u : Row k, eg (P.mask (P.outputClass k) u) a = u j := by
      intro u
      simp [eg,ha₁,j,Program.mask,active_feature_output ha]
    simpa only [he] using hPow _ (hPos j (by simp [j,Program.pos,hp])) 2
  have hU : A (fun x => ∑ j ∈ featureU P p k,
      (windowSeedGate P p j (P.mask (P.outputClass k) x.1,x.2))^2) := by
    apply hSum (featureU P p k) (fun j x => (windowSeedGate P p j (P.mask (P.outputClass k) x.1,x.2))^2)
    intro j hj
    have hs : (P.outputClass k,fun x => windowSeedGate P p j x * windowSeedGate P p j x)
        ∈ SeedTests P p k := Or.inr ⟨rfl,Or.inl ⟨j,hj,j,hj,rfl⟩⟩
    simp only [pow_two]
    exact active_seed_admitted h hk _ hs
  exact hPow _ (hAdd _ _ (hAdd _ _ (hAdd _ _ (hAlg.1 1) hW) hJ) hU) m

/-- The energy reads only the class whose active width is used in its average. -/
lemma featureEnergy_mask (u : Row k) (t : Row L) :
    featureEnergy P p k (P.mask (P.outputClass k) u,t) = featureEnergy P p k (u,t) := by
  unfold featureEnergy
  have hW : (∑ j ∈ featureWindow P p k, (P.mask (P.outputClass k) u j)^2) =
      ∑ j ∈ featureWindow P p k, (u j)^2 :=
    sum_congr rfl fun j hj => by simp [Program.mask,(mem_filter.1 hj).2]
  have hJ : (∑ j ∈ featureJ P p k, (eg (P.mask (P.outputClass k) u) j)^2) =
      ∑ j ∈ featureJ P p k, (eg u j)^2 :=
    sum_congr rfl fun j hj => by simp [eg,(mem_retained_iff.1 hj).1,Program.mask,active_feature_output hj]
  have hU : (∑ j ∈ featureU P p k, (windowSeedGate P p j (P.mask (P.outputClass k) u,t))^2) =
      ∑ j ∈ featureU P p k, (windowSeedGate P p j (u,t))^2 := by
    apply sum_congr rfl
    intro j hj
    have hs : (P.outputClass k,fun x => windowSeedGate P p j x * windowSeedGate P p j x)
        ∈ SeedTests P p k := Or.inr ⟨rfl,Or.inl ⟨j,hj,j,hj,rfl⟩⟩
    simpa only [pow_two,Program.classTest] using congrFun (seed_class_mask _ hs) (u,t)
  rw [hW,hJ,hU]

private lemma measurable_feature_average {N : ℕ} {Ω : Type} [MeasurableSpace Ω]
    {G : Ω → Fin N → Row k} {t : Ω → Row L} {c : C} {f : Row k × Row L → ℝ}
    (hm : Measurable (P.classTest c f)) (hG : Measurable G) (ht : Measurable t) (r : ℕ) :
    Measurable (fun E => winAvg r (fun i => f (P.mask c (G E i),t E))) :=
  measurable_winAvg r (F := fun E i => P.classTest c f (G E i,t E))
    (fun i => hm.comp (((measurable_pi_apply i).comp hG).prodMk ht))

/-- Cut off moments of the active features on any measurable subevent of the policy. -/
lemma feature_energy_cutoff (hD : WindowRateAlgebra D) (h : Valid P p q K) (hk : k < K)
    (hs : FamilyInvariant (D := D) P v p (fun _ => PolyBounded) q k)
    (R : ∀ z : D.Index, Set (Fin (Width (D.profile z)) → Row k))
    (hRm : ∀ z, MeasurableSet (R z))
    (hR : ∀ z, R z ⊆ familyRestrict (P := P) (p := p) (v := v) D q z k) (d : ℕ) :
    ∃ H : ℝ, 0 ≤ H ∧ ∃ S : ∀ z : D.Index, Set (Fin (Width (D.profile z)) → Row k),
      (∀ z, MeasurableSet (S z) ∧ S z ⊆ R z) ∧ familyResRate D (fun z => R z \ S z) ∧
      ∀ z E, E ∈ S z →
        let G := familyResampled (P := P) (v := v) D z E
        let t := P.scalarsWith (D.profile z) (D.seed z) G
        winAvg ((D.profile z).1 (P.outputClass k)) (fun i => featureEnergy P p k (G i,t)^d) ≤ H := by
  let c := P.outputClass k
  let f (u : Row k × Row L) := featureEnergy P p k u ^ d
  let a := P.realLimit p c f
  let fN (z : D.Index) (E : Fin (Width (D.profile z)) → Row k) :=
    let G := familyResampled (P := P) (v := v) D z E
    let t := P.scalarsWith (D.profile z) (D.seed z) G
    winAvg ((D.profile z).1 c) (fun i => f (P.mask c (G i),t))
  have hF := active_feature_admitted h hk d
  have hmF : Measurable (P.classTest c f) := by
    cases q with
    | restricted => exact hF.1
    | hybrid dead b => exact hF.1
  have hMeasure (z : D.Index) : Measurable (fN z) := by
    have hG := measurable_family_resampled (v := v) D (valid_jointBorel h) hk.le z
    have ht := (measurable_window_scalars_with (valid_jointBorel h) (D.profile z) (D.seed z) (Width (D.profile z)) k).comp hG
    exact measurable_feature_average hmF hG ht ((D.profile z).1 c)
  obtain ⟨S,hS,hSr,hCut⟩ := family_stat_cutoff hD ({()} : Finset Unit) R hRm
    (fun z _ => fN z) (fun z _ _ => hMeasure z) (fun _ => a)
    (fun _ _ ε hε => family_resRate_mono hD (fun z => Set.inter_subset_inter_left _ (hR z))
      (family_window_transfer hD h hk.le hs c (f := f) hF ε hε)) 1 one_pos
  refine ⟨1+|a|,by positivity,S,hS,hSr,fun z E hE => ?_⟩
  let G := familyResampled (P := P) (v := v) D z E
  let t := P.scalarsWith (D.profile z) (D.seed z) G
  have he : fN z E = winAvg ((D.profile z).1 c) (fun i => featureEnergy P p k (G i,t)^d) := by
    apply winAvg_congr
    intro i _
    change featureEnergy P p k (P.mask c (G i),t)^d = _
    rw [featureEnergy_mask]
  change winAvg ((D.profile z).1 c) (fun i => featureEnergy P p k (G i,t)^d) ≤ 1 + |a|
  rw [← he]
  have ht := hCut z E hE () (Finset.mem_singleton_self _)
  linarith [le_abs_self (fN z E-a),le_abs_self a]

/-- Affine mean in unpadded active features. -/
def featureMean (P : Program C M L) (p : Scales) (k : ℕ) (c d : ℕ → ℝ)
    (x : Row k × Row L) :=
  (∑ j ∈ featureJ P p k, c j*eg x.1 j) + ∑ j ∈ featureU P p k, d j*windowSeedGate P p j x

/-- The actual conditional mean is a dot product in active units. This bounds it
    using the regression coefficient norm and the same class's feature energy. -/
lemma active_condMean_sub_bound (hl : ActiveLimits P v p F K) (hk : k < K)
    (c₀ d₀ : ℕ → ℝ) (z : D.Index) (E : Fin (Width (D.profile z)) → Row k) (i : Fin (Width (D.profile z)))
    (hi : i.val < (D.profile z).1 (P.outputClass k)) :
    let J := featureJ P p k
    let U := featureU P p k
    let X : GenX.InMap := P.paddedWith v (D.profile z) (D.seed z)
    let G := familyResampled (P := P) (v := v) D z E
    let t := P.scalarsWith (D.profile z) (D.seed z) G
    |condMean P.mat P.tr X J U E i-featureMean P p k c₀ d₀ (G i,t)| ≤
      ‖familyRegCoef (D := D) (P := P) (p := p) (v := v) z E -
        regCoef P.mat P.tr p.σ (P.freeze p) (P.pop p k).law c₀ d₀‖ *
        (1+(J.card : ℝ)+U.card) * featureEnergy P p k (G i,t) := by
  classical
  intro J U X G t
  let μ := (P.pop p k).law
  let x := familyInput (P := P) (v := v) D z E
  let y := familyOutput (P := P) (v := v) D z E
  let c := cReg x J k
  let b := dReg x y J U k
  let w := if h : U.Nonempty then oppPad (D := D) (P := P) (p := p) (v := v) z h.choose else 1
  let A := familyRegCoef (D := D) (P := P) (p := p) (v := v) z E
  have hPad (a : ℕ) (ha : a ∈ U) : oppPad (D := D) (P := P) (p := p) (v := v) z a = w := by
    have hU : U.Nonempty := ⟨a,ha⟩
    have hb := hU.choose_spec
    have hcl := (mem_retained_iff.1 ha).2.1.trans (mem_retained_iff.1 hb).2.1.symm
    have hσ := hl.sameScale a ((mem_retained_iff.1 ha).1.trans hk) hU.choose
      ((mem_retained_iff.1 hb).1.trans hk) hcl
    obtain ⟨hm,ht⟩ := (cls_eq_iff P.mat P.tr).1 hcl
    have hn : P.normalizer v a = P.normalizer v hU.choose := by
      cases v <;> simp [Program.normalizer,Program.inputClass,hm,ht]
    dsimp only [w]
    rw [dite_eq_left hU]
    simp only [oppPad,hn,hσ]
  have hPhys (a : ℕ) (ha : a ∈ U) :
      x a i = w * windowSeedGate P p a (G i,t) := by
    have hj := (mem_retained_iff.1 ha).1
    have hjK := (hl.positive a (hj.trans hk)).ne'
    rw [← hPad a ha]
    change GenX.xin X G a i = _
    rw [window_xin_eq (D.profile z) (D.seed z) G hj.le,window_opposite_inputClass ha,if_pos hi]
    simp only [windowSeedGate,dite_eq_left hj.le,t,oppPad]
    field_simp [hjK]
  have hCoef : A = regCoef P.mat P.tr p.σ (P.freeze p) μ c (fun a => w*b a) := by
    change A = regCoefN P.mat P.tr p.σ (P.freeze p) μ X w E
    rw [regCoefN_eq_coefF]
    apply coefF_selected_congr
    · intro a ha b hb
      rfl
    · intro a ha b hb
      rfl
    · intro a ha b hb
      change oppPad (D := D) (P := P) (p := p) (v := v) z a * ip (y a) (x b) = w * ip (y a) (x b)
      rw [hPad a ha]
  let A₀ := regCoef P.mat P.tr p.σ (P.freeze p) μ c₀ d₀
  have hcBound (a : ℕ) (ha : a ∈ J) : |c a-c₀ a| ≤ ‖A-A₀‖ := by
    rw [hCoef]
    exact PiLp.norm_apply_le (regCoef P.mat P.tr p.σ (P.freeze p) μ c (fun b' => w*b b') - A₀)
        (Sum.inl (⟨a,ha⟩ : ↑J))
  have hbBound (a : ℕ) (ha : a ∈ U) : |w*b a-d₀ a| ≤ ‖A-A₀‖ := by
    rw [hCoef]
    exact PiLp.norm_apply_le (regCoef P.mat P.tr p.σ (P.freeze p) μ c (fun b' => w*b b') - A₀)
        (Sum.inr (⟨a,ha⟩ : ↑U))
  have hMean : condMean P.mat P.tr X J U E i =
      (∑ a ∈ J, c a*eg (G i) a) + ∑ a ∈ U, (w*b a)*windowSeedGate P p a (G i,t) := by
    unfold condMean
    simp only [Pi.add_apply,Finset.sum_apply,Pi.smul_apply,smul_eq_mul]
    refine congrArg₂ (· + ·) rfl ?_
    apply sum_congr rfl
    intro a ha
    change b a * x a i = _
    rw [hPhys a ha]
    ring
  have hsq (y : ℝ) : |y| ≤ 1+y^2 := by
    nlinarith [sq_nonneg (|y|-1),sq_abs y]
  have h₁ : |∑ a ∈ J, (c a-c₀ a)*eg (G i) a| ≤ ‖A-A₀‖ * ∑ a ∈ J, (1+(eg (G i) a)^2) := by
    rw [Finset.mul_sum]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun a ha => ?_)
    rw [abs_mul]
    exact mul_le_mul (hcBound a ha) (hsq _) (abs_nonneg _) (norm_nonneg _)
  have h₂ : |∑ a ∈ U, (w*b a-d₀ a)*windowSeedGate P p a (G i,t)| ≤
      ‖A-A₀‖ * ∑ a ∈ U, (1+(windowSeedGate P p a (G i,t))^2) := by
    rw [Finset.mul_sum]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun a ha => ?_)
    rw [abs_mul]
    exact mul_le_mul (hbBound a ha) (hsq _) (abs_nonneg _) (norm_nonneg _)
  let H := featureEnergy P p k (G i,t)
  have hH : 1 ≤ H := featureEnergy_one_le _
  have hEnergy : (∑ a ∈ J, (1+(eg (G i) a)^2)) + (∑ a ∈ U, (1+(windowSeedGate P p a (G i,t))^2)) ≤
      (1+(J.card : ℝ)+U.card)*H := by
    simp only [Finset.sum_add_distrib,Finset.sum_const,nsmul_eq_mul,mul_one]
    have hPos : 0 ≤ ∑ a ∈ featureWindow P p k, ((G i) a)^2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
    have hJ : 0 ≤ (J.card : ℝ) := Nat.cast_nonneg _
    have hU : 0 ≤ (U.card : ℝ) := Nat.cast_nonneg _
    have h₁ := mul_nonneg hJ (sub_nonneg.2 hH)
    have h₂ := mul_nonneg hU (sub_nonneg.2 hH)
    dsimp only [H,featureEnergy] at *
    linarith
  have hDiff : condMean P.mat P.tr X J U E i - featureMean P p k c₀ d₀ (G i,t) =
      (∑ a ∈ J, (c a-c₀ a)*eg (G i) a) +
        ∑ a ∈ U, (w*b a-d₀ a)*windowSeedGate P p a (G i,t) := by
    rw [hMean]
    simp only [featureMean,sub_mul,Finset.sum_sub_distrib]
    abel
  rw [hDiff]
  refine (abs_add_le _ _).trans ((add_le_add h₁ h₂).trans ?_)
  rw [← mul_add,mul_assoc]
  exact mul_le_mul_of_nonneg_left hEnergy (norm_nonneg _)

/-- Bounding the mean itself specializes the same error calculus at zero. -/
lemma active_condMean_bound (hl : ActiveLimits P v p F K) (hk : k < K)
    (z : D.Index) (E : Fin (Width (D.profile z)) → Row k) (i : Fin (Width (D.profile z)))
    (hi : i.val < (D.profile z).1 (P.outputClass k)) :
    let J := featureJ P p k
    let U := featureU P p k
    let X : GenX.InMap := P.paddedWith v (D.profile z) (D.seed z)
    let G := familyResampled (P := P) (v := v) D z E
    let t := P.scalarsWith (D.profile z) (D.seed z) G
    |condMean P.mat P.tr X J U E i| ≤
      ‖familyRegCoef (D := D) (P := P) (p := p) (v := v) z E‖ *
        (1+(J.card : ℝ)+U.card) * featureEnergy P p k (G i,t) := by
  have h := active_condMean_sub_bound hl hk 0 0 z E i hi
  have hZero : regCoef P.mat P.tr p.σ (P.freeze p) (P.pop p k).law 0 0 = 0 := by
    apply WithLp.ofLp_injective
    funext j
    cases j <;> rfl
  simpa only [featureMean,Pi.zero_apply,zero_mul,Finset.sum_const_zero,add_zero,hZero,sub_zero] using h

end TensorEngine.BorelFeedback.VarDim
