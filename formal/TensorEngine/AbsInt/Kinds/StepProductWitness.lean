/- Non-vacuity of the step obligations of `Kinds/StepProduct.lean` on the Gaussian witness space: on a growing ray,
   inputs Gaussian at init and changed by independent Gaussians of exponent width^(-1/2) (`gaussStep`, order 4), an
   independent Gaussian update of exponent width^(-1) with its declared fourth moment, no moment missing, and the
   step certificate computed: the change's channel nonzero, its upper constant from the kind's `κΔ`. -/
import TensorEngine.AbsInt.Kinds.LinearMore
import TensorEngine.AbsInt.Kinds.OrthWitness
import TensorEngine.AbsInt.Kinds.StepProductFac
import TensorEngine.AbsInt.StepWitnessHidden

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory Pre ProbabilityTheory

/-- `a` times coordinates `f l` of the standard Gaussian entries, `d > 0` of them: a factor of bound `3 a⁴`. -/
theorem fac_coords (a : ℝ) (f : ℕ → ℕ × ℕ) {d : ℕ} (hd : 0 < d) :
    Fac gaussianEntries d (fun ω l => a * ω (f l)) (3 * a ^ 4) := by
  have hq : ∀ l, Integrable (fun ω : WΩ => (a * ω (f l)) ^ 4) gaussianEntries ∧
      ∫ ω, (a * ω (f l)) ^ 4 ∂gaussianEntries = 3 * a ^ 4 := fun l => by
    have hi : Integrable (fun z => (a * z) ^ 4) (gaussianReal 0 1) :=
      ((Limits.integrable_abs_pow_gaussian 4 1).const_mul (a ^ 4)).congr
        (ae_of_all _ fun z => show a ^ 4 * |z| ^ 4 = (a * z) ^ 4 by rw [abs_pow_four, mul_pow])
    obtain ⟨h1, h2⟩ := coord_comp (f l) (by fun_prop) hi
    refine ⟨h1, h2.trans ?_⟩
    simp only [mul_pow, integral_const_mul, Limits.integral_pow_four_gaussianReal]
    norm_num [mul_comm]
  obtain ⟨hI, hE⟩ := avg_integral hd hq
  exact ⟨fun l _ => (show Measurable fun ω : WΩ => a * ω (f l) by fun_prop).aestronglyMeasurable, hI, hE.le⟩

/-- The witness input's step certificate: order 4, `E Z⁴ = 3`. -/
abbrev gaussIn4 : StepCert := gaussStepCert 4 3 true

theorem gaussIn4_conc (asm : String → Prop) (k : ℕ) {d : ℝ → ℕ} (hd : ∀ N : ℝ, 1 ≤ N → 0 < d N) :
    StepConc wA (fun _ => 1) asm witnessSrc gaussianEntries (gaussStep k d true) (.ok gaussIn4) :=
  gaussStep_conc asm k hd four_pos gaussian_abs_pow_four three_pos true

theorem gaussStep_aesm (k : ℕ) (d : ℝ → ℕ) {t : ℕ × Tensor WΩ} (ht : t.2 = gaussStep k d true) (N : ℝ)
    (j : ℕ) :
    AEStronglyMeasurable (fun ω => t.2.vt N ω j) gaussianEntries :=
  ht ▸ (measurable_gaussStep_vt k d true N j).aestronglyMeasurable

/-- The witness declaration: parameter `p`'s update has fourth moment `3 N^(4 · (-1))` (exponent `width (-1)`). -/
def pDecl (p : String) : UpdateDecl :=
  ⟨fun q k => if q = p ∧ k = 4 then some (Mlp2.width (-1), 3) else none, fun _ _ => none⟩

/-- The witness update: `sz N` iid N(0, N⁻²) entries for each parameter (`gaussRow 4`, independent of the inputs). -/
noncomputable def gUpdate (sz : ℝ → ℕ) : Update WΩ :=
    ⟨fun _ => sz, fun _ => gaussRow 4 fun N => N ^ (-1 : ℝ)⟩

theorem gUpdate_sat (p : String) {sz : ℝ → ℕ} (hsz : ∀ N : ℝ, 1 ≤ N → 0 < sz N) :
    (pDecl p).MomentSat wA (fun _ => 1) gaussianEntries (gUpdate sz) := by
  intro q k e C h N hN
  simp only [pDecl] at h
  split_ifs at h with hq
  obtain ⟨rfl, rfl⟩ := hq
  obtain ⟨rfl, rfl⟩ := Option.some.inj h |> Prod.mk.inj
  obtain ⟨hI, hE⟩ := gaussRow_moment 4 4 (fun N => N ^ (-1 : ℝ)) (hsz N hN) N
  have hNp : 0 < N := by linarith
  refine ⟨hI, le_of_eq ?_⟩
  simp only [gUpdate]
  rw [hE, gaussian_abs_pow_four, abs_of_pos (Real.rpow_pos_of_pos hNp _), ← Real.rpow_natCast,
    ← Real.rpow_mul hNp.le, val_wwidth]
  push_cast
  ring_nf

theorem gUpdate_aesm (sz : ℝ → ℕ) (p : String) (N : ℝ) (j : ℕ) :
    AEStronglyMeasurable (fun ω => (gUpdate sz).val p N ω j) gaussianEntries :=
  (measurable_pi_iff.mp (measurable_gaussRow 4 (fun N => N ^ (-1 : ℝ)) N (n := j + 1)) ⟨j,
      j.lt_succ_self⟩).aestronglyMeasurable

theorem sqrt_nine : √(9 : ℝ) = 3 := by
  rw [show (9 : ℝ) = 3 * 3 by norm_num]
  exact Real.sqrt_mul_self (by norm_num)

/-- The witness gain node: parameter `w` of scales `(1, width (-1), width (-1))`, init gain `1`. -/
noncomputable def gainWNode : StepNode WΩ where
  op := ⟨{ kind := "gain", paramName := some "w" }, [0], some ⟨some Exp.one, some (Mlp2.width (-1)),
    some (Mlp2.width (-1))⟩, {}⟩
  exec := gainExec fun _ _ _ => 1
  κ := Pre.scaleκ 1 1 1
  law := Pre.scaleLaw 1
  execT := fun U => gainExec fun N ω i => 1 + U.val "w" N ω (i % 1)
  order := 2
  needs := 4
  κΔ := Pre.gainκΔ "w" (1 ^ 2) 1

/-- **`Pre.gainStep` is satisfiable on the growing ray**: the init gain `1` on `⌈N⌉` Gaussian entries changed at
    width^(-1/2), the Gaussian update of exponent width^(-1), the change certified at width^(-1/2) with
    `hi = 3 (√(1 · 3) + √(3 · 3) + √(3 · 3)) = 3 (√3 + 6)`. -/
theorem gain_step_witness (asm : String → Prop) :
    Pre.gainStep (fun _ _ => 1) 1 1 1 wA (fun _ => 1) asm witnessSrc (pDecl "w") gainWNode gaussianEntries
        (gUpdate fun _ => 1) [(0, gaussStep 0 wdim true)] wdim ∧
      (pDecl "w").MomentSat wA (fun _ => 1) gaussianEntries (gUpdate fun _ => 1) ∧
      StepConc wA (fun _ => 1) asm witnessSrc gaussianEntries (gaussStep 0 wdim true) (.ok gaussIn4) ∧
      gainWNode.missing (pDecl "w") [gaussIn4] = none ∧
      ∃ c, gainWNode.certify (pDecl "w") [gaussIn4] = some c ∧ c.2.chans = gaussCh ∧ c.2.hi = 3 * (√3 + 6) := by
  refine ⟨⟨0, gaussStep 0 wdim true, Exp.one, Mlp2.width (-1), "w", fun _ => 1, wdim, rfl,
    ⟨_, Exp.one, _, _, rfl, rfl, rfl, rfl, rfl, rfl, rfl, one_pos, fun N hN _ =>
      ⟨wdim_pos hN, fun _ _ => by simp [val_one]⟩⟩,
    ⟨inferInstance, rfl, rfl, rfl, rfl, fun t ht N j _ => by
      rcases List.mem_singleton.mp ht with rfl
      exact gaussStep_aesm 0 wdim rfl N j,
      fun N _ _ => ⟨rfl, gUpdate_aesm _ _ N⟩⟩, fun _ => (mul_one _).symm, rfl, rfl⟩,
    gUpdate_sat _ fun _ _ => one_pos, gaussIn4_conc asm 0 fun _ hN => wdim_pos hN, ?_, ?_⟩
  · simp [StepNode.missing, StepNode.live, gainWNode, gaussStepCert, DCert.changed, pDecl]
  · obtain ⟨c, hc, hch, hhi, -⟩ := StepNode.certify_of (n := gainWNode) (d := pDecl "w") (cs := [gaussIn4])
      (k := (3 * (1 * √(1 ^ 2 * 3) + √(3 * 3) + 1 * √(3 * 3)), none, max (max 1 1) 1)) (f := Exp.one)
      (ch := gaussCh) rfl (by simp [gainWNode, Pre.gainκΔ, Cert.m4e, pDecl, gaussStepCert, gaussRowCert, chanCount,
        chanList]) (by decide +kernel)
    exact ⟨c, hc, hch, hhi.trans (by norm_num [sqrt_nine]; ring)⟩

/-- The witness deterministic-weight lerp node: as `gainWNode`, two inputs, init weight `1`. -/
noncomputable def lerpDetWNode : StepNode WΩ where
  op := ⟨{ kind := "lerp", paramName := some "w" }, [0, 1], some ⟨some Exp.one, some (Mlp2.width (-1)),
    some (Mlp2.width (-1))⟩, {}⟩
  exec := lerpExec fun _ _ _ => 1
  κ := lerpUpκ 1 1
  execT := fun U => lerpExec fun N ω i => 1 + U.val "w" N ω (i % 1)
  order := 2
  needs := 4
  κΔ := Pre.lerpκΔ "w" (1 ^ 2) 1

/-- **`Pre.lerpDetStep` is satisfiable** as `gain_step_witness`, two independent Gaussian inputs both changed:
    the change certified at width^(-1/2) with `hi = 7 (3 √3 + 4 √(3 · 3)) = 7 (3 √3 + 12)`. -/
theorem lerpDet_step_witness (asm : String → Prop) :
    Pre.lerpDetStep (fun _ _ => 1) 1 1 wA (fun _ => 1) asm witnessSrc (pDecl "w") lerpDetWNode gaussianEntries
        (gUpdate fun _ => 1) [(0, gaussStep 0 wdim true), (1, gaussStep 2 wdim true)] wdim ∧
      (pDecl "w").MomentSat wA (fun _ => 1) gaussianEntries (gUpdate fun _ => 1) ∧
      StepConc wA (fun _ => 1) asm witnessSrc gaussianEntries (gaussStep 0 wdim true) (.ok gaussIn4) ∧
      StepConc wA (fun _ => 1) asm witnessSrc gaussianEntries (gaussStep 2 wdim true) (.ok gaussIn4) ∧
      lerpDetWNode.missing (pDecl "w") [gaussIn4, gaussIn4] = none ∧
      ∃ c, lerpDetWNode.certify (pDecl "w") [gaussIn4, gaussIn4] = some c ∧ c.2.chans = gaussCh ∧
        c.2.hi = 7 * (3 * √3 + 12) := by
  refine ⟨⟨0, gaussStep 0 wdim true, 1, gaussStep 2 wdim true, Exp.one, Mlp2.width (-1), "w", fun _ => 1, wdim, rfl,
    ⟨_, _, Exp.one, _, _, rfl, rfl, rfl, rfl, rfl, rfl, rfl, inferInstance, zero_le_one, fun N _ _ _ _ => by
      simp [val_one]⟩,
    ⟨inferInstance, rfl, rfl, rfl, rfl, fun t ht N j _ => ?_, fun N _ _ => ⟨rfl, gUpdate_aesm _ _ N⟩⟩,
    fun _ => (mul_one _).symm, rfl, rfl⟩, gUpdate_sat _ fun _ _ => one_pos, gaussIn4_conc asm 0 fun _ hN =>
        wdim_pos hN,
    gaussIn4_conc asm 2 fun _ hN => wdim_pos hN, ?_, ?_⟩
  · simp only [List.mem_cons, List.not_mem_nil, or_false] at ht
    rcases ht with rfl | rfl
    exacts [gaussStep_aesm 0 wdim rfl N j, gaussStep_aesm 2 wdim rfl N j]
  · simp [StepNode.missing, StepNode.live, lerpDetWNode, gaussStepCert, DCert.changed, pDecl]
  · obtain ⟨c, hc, hch, hhi, -⟩ := StepNode.certify_of (n := lerpDetWNode) (d := pDecl "w")
      (cs := [gaussIn4, gaussIn4])
      (k := (7 * (1 * √3 + 1 * √(1 ^ 2 * 3) + 1 * √(1 ^ 2 * 3) + √(3 * 3) + √(3 * 3) + 1 * √(3 * 3) +
        1 * √(3 * 3)), none, max (max (max 1 1) (max 1 1)) 1)) (f := Exp.one) (ch := gaussCh) rfl
      (by simp [lerpDetWNode, Pre.lerpκΔ, Cert.m4e, pDecl, gaussStepCert, gaussRowCert, chanCount, chanList])
      (by decide +kernel)
    exact ⟨c, hc, hch, hhi.trans (by norm_num [sqrt_nine]; ring)⟩

/-- The witness drawn-weight lerp node: `W_h2` of scales `(width¹, width (-1), width (-1))`, the init weights row
    `⌈N⌉` of `W_h2`'s block (`rowDraw`, iid N(0, N²)). -/
noncomputable def lerpWNode : StepNode WΩ where
  op := ⟨{ kind := "lerp", paramName := some "W_h2" }, [0, 1], some ⟨some (Mlp2.width 1), some (Mlp2.width (-1)),
    some (Mlp2.width (-1))⟩, {}⟩
  exec := lerpExec (rowDraw fun N => ⌈N⌉₊)
  κ := lerpκ ⟨1, 1, 1⟩ (Mlp2.width 1)
  execT := fun U => lerpExec fun N ω i => rowDraw (fun N => ⌈N⌉₊) N ω i + U.val "W_h2" N ω (i % 1)
  order := 2
  needs := 4
  κΔ := Pre.lerpκΔ "W_h2" 3 1

/-- **`Pre.lerpStep` is satisfiable** with Gaussian init weights of the node's own source (`E ms4 = 3 N⁴`), two
    independent Gaussian inputs both changed at width^(-1/2): the change certified at width^(1/2) (the init weight's
    width¹ times the change) with `hi = 7 (√3 + 6 √(3 · 3)) = 7 (√3 + 18)`. -/
theorem lerp_step_witness (asm : String → Prop) :
    Pre.lerpStep ⟨1, 1, 1⟩ 3 1 wA (fun _ => 1) asm witnessSrc (pDecl "W_h2") lerpWNode gaussianEntries
        (gUpdate fun _ => 1) [(0, gaussStep 0 wdim true), (1, gaussStep 2 wdim true)] wdim ∧
      (pDecl "W_h2").MomentSat wA (fun _ => 1) gaussianEntries (gUpdate fun _ => 1) ∧
      StepConc wA (fun _ => 1) asm witnessSrc gaussianEntries (gaussStep 0 wdim true) (.ok gaussIn4) ∧
      StepConc wA (fun _ => 1) asm witnessSrc gaussianEntries (gaussStep 2 wdim true) (.ok gaussIn4) ∧
      lerpWNode.missing (pDecl "W_h2") [gaussIn4, gaussIn4] = none ∧
      ∃ c, lerpWNode.certify (pDecl "W_h2") [gaussIn4, gaussIn4] = some c ∧
        c.2.chans = (some (Mlp2.width (1/2)), none, none, none) ∧ c.2.hi = 7 * (√3 + 18) := by
  refine ⟨⟨0, gaussStep 0 wdim true, 1, gaussStep 2 wdim true, Mlp2.width 1, Mlp2.width (-1), "W_h2", fun _ => 1,
    wdim, rowDraw fun N => ⌈N⌉₊, rfl,
    ⟨_, _, _, _, _, _, _, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, witnessSrc_sources, inferInstance, one_pos,
      rowDraw_meanZero fun N hN j => ceil_row_w2 N hN j, fun N hN _ => ⟨wdim_pos hN, fun j _ => ?_⟩⟩,
    ⟨inferInstance, rfl, rfl, rfl, rfl, fun t ht N j _ => ?_, fun N _ _ => ⟨rfl, gUpdate_aesm _ _ N⟩⟩,
    fun N hN _ => ?_, fun _ => (mul_one _).symm, rfl, rfl, rfl⟩, gUpdate_sat _ fun _ _ => one_pos,
    gaussIn4_conc asm 0 fun _ hN => wdim_pos hN, gaussIn4_conc asm 2 fun _ hN => wdim_pos hN, ?_, ?_⟩
  · rw [(rowDraw_entry _ N j).2.2, val_wwidth, one_mul, ← Real.rpow_natCast]
    norm_num
  · simp only [List.mem_cons, List.not_mem_nil, or_false] at ht
    rcases ht with rfl | rfl
    exacts [gaussStep_aesm 0 wdim rfl N j, gaussStep_aesm 2 wdim rfl N j]
  · have F := fac_coords N (fun l => (⌈N⌉₊, l)) (wdim_pos hN)
    refine ⟨fun l => (show Measurable fun ω : WΩ => N * ω (⌈N⌉₊, l) by fun_prop).aestronglyMeasurable, F.2.1,
      F.2.2.trans_eq ?_⟩
    rw [val_wwidth, ← Real.rpow_natCast]
    norm_num
  · simp [StepNode.missing, StepNode.live, lerpWNode, gaussStepCert, DCert.changed, pDecl]
  · obtain ⟨c, hc, hch, hhi, -⟩ := StepNode.certify_of (n := lerpWNode) (d := pDecl "W_h2")
      (cs := [gaussIn4, gaussIn4])
      (k := (7 * (1 * √3 + 1 * √(3 * 3) + 1 * √(3 * 3) + √(3 * 3) + √(3 * 3) + 1 * √(3 * 3) + 1 *
          √(3 * 3)), none,
        max (max (max 1 1) (max 1 1)) 1)) (f := Mlp2.width 1) (ch := (some (Mlp2.width (1/2)), none, none, none))
      rfl (by simp [lerpWNode, Pre.lerpκΔ, Cert.m4e, pDecl, gaussStepCert, gaussRowCert, chanCount, chanList])
      (by decide +kernel)
    exact ⟨c, hc, hch, hhi.trans (by norm_num [sqrt_nine]; ring)⟩

/-- The flat init taps of `shortconvWitness`: `N^(-1/2)` times coordinate `(0, l)`. -/
noncomputable def scW0 : ℝ → WΩ → ℕ → ℝ := fun N ω l => N ^ (-1/2 : ℝ) * ω (0, l)

/-- The witness shortconv step node: `shortconvWitness` (its taps `rows scW0 2`), `W0 + U` at step t. -/
noncomputable def shortconvWNode : StepNode WΩ :=
  { shortconvWitness with
    execT := fun U => shortconvWindowExec (B := fun _ => 2) (T := fun _ => 2) (Ch := fun N => ⌈N⌉₊) (fun _ => 2)
      seqLayout (rows (fun N ω l => scW0 N ω l + U.val "W_h1" N ω l) fun _ => 2)
    order := 2
    needs := 4
    κΔ := Pre.shortconvκΔ 2 "W_h1" 3 1 }

/-- **`Pre.shortconvStep` is satisfiable** with `shortconvWitness`'s Gaussian taps (`E ms4 = 3 N^(-2)`) on Gaussian
    inputs changed at width^(-1/2): the change certified at width^(-1) (the taps' width^(-1/2) times the change)
    with `hi = 3 · 2² · 3 √(3 · 3) = 108`. -/
theorem shortconv_step_witness (asm : String → Prop) :
    Pre.shortconvStep ⟨1, 1, 2, 1⟩ 3 1 wA (fun _ => 1) asm witnessSrc (pDecl "W_h1") shortconvWNode gaussianEntries
        (gUpdate fun N => ⌈N⌉₊ * 2) [(0, gaussStep 0 (fun N => 2 * 2 * ⌈N⌉₊) true)]
            (fun N => 2 * 2 * ⌈N⌉₊) ∧
      (pDecl "W_h1").MomentSat wA (fun _ => 1) gaussianEntries (gUpdate fun N => ⌈N⌉₊ * 2) ∧
      StepConc wA (fun _ => 1) asm witnessSrc gaussianEntries (gaussStep 0 (fun N => 2 * 2 * ⌈N⌉₊) true)
        (.ok gaussIn4) ∧
      shortconvWNode.missing (pDecl "W_h1") [gaussIn4] = none ∧
      ∃ c, shortconvWNode.certify (pDecl "W_h1") [gaussIn4] = some c ∧
        c.2.chans = (some (Mlp2.width (-1)), none, none, none) ∧ c.2.hi = 108 := by
  have h4 : ∀ N : ℝ, 1 ≤ N → 0 < 2 * 2 * ⌈N⌉₊ := fun N hN => Nat.mul_pos (by norm_num) (wdim_pos hN)
  refine ⟨⟨0, gaussStep 0 (fun N => 2 * 2 * ⌈N⌉₊) true, Mlp2.width (-1/2), Mlp2.width (-1), "W_h1", fun _ =>
      2,
    fun _ => 2, fun N => ⌈N⌉₊, fun _ => 2, seqLayout, scW0, rfl, shortconv_pre asm _,
    ⟨inferInstance, rfl, rfl, rfl, rfl, fun t ht N j _ => by
      rcases List.mem_singleton.mp ht with rfl
      exact gaussStep_aesm 0 _ rfl N j,
      fun N _ _ => ⟨rfl, gUpdate_aesm _ _ N⟩⟩, fun N hN _ => ?_, fun _ => le_rfl, rfl, rfl, rfl⟩,
    gUpdate_sat _ fun N hN => Nat.mul_pos (wdim_pos hN) two_pos, gaussIn4_conc asm 0 h4, ?_, ?_⟩
  · have hNp : 0 < N := by linarith
    have F := fac_coords (N ^ (-1/2 : ℝ)) (fun l => (0, l)) (Nat.mul_pos (wdim_pos hN) two_pos)
    refine ⟨fun l => (show Measurable fun ω : WΩ => N ^ (-1/2 : ℝ) * ω (0, l) by fun_prop).aestronglyMeasurable,
      F.2.1, F.2.2.trans_eq ?_⟩
    rw [← Real.rpow_natCast, ← Real.rpow_mul hNp.le, val_wwidth]
    norm_num
  · simp [StepNode.missing, StepNode.live, shortconvWNode, shortconvWitness, shortconvWitnessOp, gaussStepCert,
      DCert.changed, pDecl]
  · obtain ⟨c, hc, hch, hhi, -⟩ := StepNode.certify_of (n := shortconvWNode) (d := pDecl "W_h1") (cs := [gaussIn4])
      (k := (3 * 2 ^ 2 * (1 * √(3 * 3) + √(3 * 3) + 1 * √(3 * 3)), none, max (max 1 1) 1))
      (f := Mlp2.width (-1/2)) (ch := (some (Mlp2.width (-1)), none, none, none)) rfl
      (by simp [shortconvWNode, Pre.shortconvκΔ, Cert.m4e, pDecl, gaussStepCert, gaussRowCert, chanCount, chanList])
      (by decide +kernel)
    exact ⟨c, hc, hch, hhi.trans (by norm_num [sqrt_nine])⟩

end TensorEngine.AbsInt
