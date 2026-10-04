/- The embedding of a block program into a square NETSOR⊤+ program (`Programs.GenX`).

   Every block instruction k becomes D² square instructions e = k D² + (b + D a), one per pair (output channel a,
   input channel b), applying the m × m block of the matrix (rows channel a, columns channel b; the transpose of
   the block (b, a) for a transposed use) to the channel b of the input, with σ'_e = σ_k / √(dI w) and the factor
   1/√m of the square op: the dense factor 1/√(m dI w) is the product. The vector t's channel a is the SUM of its
   embedded vectors (a, b), b < D. Pairs outside the block sizes get the zero input (their output is 0 whatever the
   matrix), so no case distinction on the sizes is needed. The moments are the embedded moments at the stages
   k D², averaged over the m rows = blocks. -/
import TensorEngine.Proofs.Blocks.Defs
import TensorEngine.Proofs.Programs.General.X.MlpNet

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX

variable {D : ℕ} (S : Spec D)

/-- Channel pair (a, b) of the embedded instruction e (index b + D a within its group of D²). -/
def Spec.sub (e : ℕ) : Fin D × Fin D :=
  finProdFinEquiv.symm ⟨e % (D * D), Nat.mod_lt _ (Nat.mul_pos S.hD S.hD)⟩

/-- The embedded matrix (w, row channel, column channel) of instruction e. -/
def eMat (e : ℕ) : Fin (S.M * D * D) :=
  finProdFinEquiv (finProdFinEquiv (S.mat (e / (D * D)),
    if S.tr (e / (D * D)) then (S.sub e).2 else (S.sub e).1),
    if S.tr (e / (D * D)) then (S.sub e).1 else (S.sub e).2)

def eTr (e : ℕ) : Bool := S.tr (e / (D * D))

def eσ (e : ℕ) : ℝ := S.σ (e / (D * D)) / Real.sqrt (S.dI (S.mat (e / (D * D))))

/-- Entry e of a vector (0 beyond its length). -/
def rd {N : ℕ} (u : Fin N → ℝ) (e : ℕ) : ℝ := if h : e < N then u ⟨e, h⟩ else 0

/-- The block of vector t assembled from an embedded row: channel a is the sum of the embedded vectors (a, b). -/
def asmRow (D : ℕ) {N : ℕ} (u : Fin N → ℝ) (t : ℕ) : Fin D → ℝ := fun a =>
  ∑ b : Fin D, rd u (t * (D * D) + ((b : ℕ) + D * (a : ℕ)))

/-- The block moments read from embedded moments (moment t sits at stage t D²). -/
def mrect (D : ℕ) {N : ℕ} (m' : Fin N → ℝ) (k : ℕ) : Fin k → ℝ := fun t => rd m' ((t : ℕ) * (D * D))

/-- The embedded input nonlinearity: channel b of Φ_k at the assembled blocks, for a pair inside the block sizes. -/
def eφ (e : ℕ) (m' u' : Fin e → ℝ) : ℝ :=
  if (S.sub e).1.val < S.outD (e / (D * D)) ∧ (S.sub e).2.val < S.inD (e / (D * D)) then
    S.Φ (e / (D * D)) (mrect D m' (e / (D * D))) (fun t : Fin (e / (D * D)) => asmRow D u' t) (S.sub e).2
  else 0

/-- The embedded moments: Ψ_k at the stages k D², 0 elsewhere. -/
def eψ (b : ℕ) (m' u' : Fin b → ℝ) : ℝ :=
  if b % (D * D) = 0 then
    S.Ψ (b / (D * D)) (mrect D m' (b / (D * D))) (fun t : Fin (b / (D * D)) => asmRow D u' t)
  else 0

/-- The assembled block array of an embedded array. -/
def asmArr {m N : ℕ} (G : Fin m → Fin N → ℝ) (k : ℕ) : Fin m → Fin k → Fin D → ℝ :=
  fun j t => asmRow D (G j) t

/-- Position of the dense entry (w, p, q) among the embedded matrices' entries. -/
def kap {m : ℕ} : DIdx S m → Idx (S.M * D * D) m := fun x =>
  (finProdFinEquiv (finProdFinEquiv (x.1, Fin.castLE (S.hO x.1) (finProdFinEquiv.symm x.2.1).2),
      Fin.castLE (S.hI x.1) (finProdFinEquiv.symm x.2.2).2),
    (finProdFinEquiv.symm x.2.1).1, (finProdFinEquiv.symm x.2.2).1)

/-- The dense weights read from the embedded family. -/
def restrictW {m : ℕ} (Ws : Idx (S.M * D * D) m → ℝ) : DIdx S m → ℝ := fun x => Ws (kap S x)

/-! ### Reading entries and restricting -/

lemma rd_castLE {N N' : ℕ} (h : N' ≤ N) (u : Fin N → ℝ) {e : ℕ} (he : e < N') :
    rd (fun c : Fin N' => u (Fin.castLE h c)) e = rd u e := by
  unfold rd
  rw [dif_pos he, dif_pos (he.trans_le h)]
  rfl

lemma rd_of_ge {N : ℕ} (u : Fin N → ℝ) {e : ℕ} (he : N ≤ e) : rd u e = 0 := by
  unfold rd
  rw [dif_neg (by omega)]

lemma asmRow_restrict {N N' : ℕ} (h : N' ≤ N) (u : Fin N → ℝ) {t : ℕ} (ht : (t + 1) * (D * D) ≤ N') :
    asmRow D (fun c : Fin N' => u (Fin.castLE h c)) t = asmRow D u t := by
  funext a
  unfold asmRow
  refine Finset.sum_congr rfl fun b _ => ?_
  apply rd_castLE
  have hb := b.isLt
  have ha := a.isLt
  have : (b : ℕ) + D * a < D * D := by
    calc (b : ℕ) + D * a < D + D * a := by omega
      _ = D * (a + 1) := by ring
      _ ≤ D * D := Nat.mul_le_mul_left D ha
  nlinarith


lemma sub_block (k : ℕ) (a b : Fin D) : S.sub (k * (D * D) + ((b : ℕ) + D * (a : ℕ))) = (a, b) := by
  have hlt : (b : ℕ) + D * (a : ℕ) < D * D := by
    have hb := b.isLt
    have ha := a.isLt
    calc (b : ℕ) + D * a < D + D * a := by omega
      _ = D * (a + 1) := by ring
      _ ≤ D * D := Nat.mul_le_mul_left D ha
  unfold Spec.sub
  have hmod : (k * (D * D) + ((b : ℕ) + D * (a : ℕ))) % (D * D) = (b : ℕ) + D * (a : ℕ) := by
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hlt]
  have : (⟨(k * (D * D) + ((b : ℕ) + D * (a : ℕ))) % (D * D), Nat.mod_lt _ (Nat.mul_pos S.hD S.hD)⟩ : Fin (D * D))
      = finProdFinEquiv (a, b) := by
    apply Fin.ext
    show (k * (D * D) + ((b : ℕ) + D * (a : ℕ))) % (D * D) = _
    rw [hmod]
    simp [finProdFinEquiv]
  rw [this, Equiv.symm_apply_apply]

lemma block_div (hD : 0 < D) (k : ℕ) (a b : Fin D) : (k * (D * D) + ((b : ℕ) + D * (a : ℕ))) / (D * D) = k := by
  have hlt : (b : ℕ) + D * (a : ℕ) < D * D := by
    have hb := b.isLt
    have ha := a.isLt
    calc (b : ℕ) + D * a < D + D * a := by omega
      _ = D * (a + 1) := by ring
      _ ≤ D * D := Nat.mul_le_mul_left D ha
  rw [Nat.add_comm, Nat.add_mul_div_right _ _ (Nat.mul_pos hD hD), Nat.div_eq_of_lt hlt, zero_add]


/-- The embedded moment at stage k D² is the block moment Ψ_k. -/
lemma eψ_block (k : ℕ) (m' u' : Fin (k * (D * D)) → ℝ) :
    eψ S (k * (D * D)) m' u' = S.Ψ k (mrect D m' k) (fun t : Fin k => asmRow D u' t) := by
  unfold eψ
  rw [if_pos (Nat.mul_mod_left _ _)]
  have hd : k * (D * D) / (D * D) = k := Nat.mul_div_cancel k (Nat.mul_pos S.hD S.hD)
  have key : ∀ c, c = k → S.Ψ c (mrect D m' c) (fun t : Fin c => asmRow D u' t)
      = S.Ψ k (mrect D m' k) (fun t : Fin k => asmRow D u' t) := by
    intro c hc
    subst hc
    rfl
  exact key _ hd

/-- The embedded input of the pair (a, b) of block instruction k. -/
lemma eφ_block (k : ℕ) (a b : Fin D) (m' u' : Fin (k * (D * D) + ((b : ℕ) + D * (a : ℕ))) → ℝ) :
    eφ S (k * (D * D) + ((b : ℕ) + D * (a : ℕ))) m' u'
      = if a.val < S.outD k ∧ b.val < S.inD k then
          S.Φ k (mrect D m' k) (fun t : Fin k => asmRow D u' t) b else 0 := by
  unfold eφ
  have hsub := sub_block S k a b
  have hd := block_div S.hD k a b
  simp only [hsub, hd]
  by_cases hv : a.val < S.outD k ∧ b.val < S.inD k
  · rw [if_pos hv, if_pos hv]
    have key : ∀ c, c = k → S.Φ c (mrect D m' c) (fun t : Fin c => asmRow D u' t) b
        = S.Φ k (mrect D m' k) (fun t : Fin k => asmRow D u' t) b := by
      intro c hc
      subst hc
      rfl
    exact key _ hd
  · rw [if_neg hv, if_neg hv]


/-- The embedded moments at the stages t D² are the block moments of the assembled array. -/
lemma momF_asm (m : ℕ) : ∀ (t k : ℕ), t ≤ k → ∀ (G : Fin m → Fin (k * (D * D)) → ℝ),
    momF (eψ S) G (t * (D * D)) = bmom S m (asmArr G k) t := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro k htk G
  have hle : t * (D * D) ≤ k * (D * D) := Nat.mul_le_mul_right _ htk
  rw [momF_eq, dif_pos hle, bmom, dif_pos htk]
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [eψ_block]
  congr 1
  · funext s
    have hs : (s : ℕ) * (D * D) < t * (D * D) := Nat.mul_lt_mul_of_pos_right s.isLt (Nat.mul_pos S.hD S.hD)
    unfold mrect
    rw [rd, dif_pos hs]
    exact ih s s.isLt k (s.isLt.le.trans htk) G
  · funext s
    exact asmRow_restrict hle (G j) (by
      have := s.isLt
      nlinarith [Nat.mul_pos S.hD S.hD])


/-! ### The dense contraction is the sum over channels of the square block contractions -/

lemma sum_flat {α : Type*} [AddCommMonoid α] (m d : ℕ) (F : Fin (m * d) → α) :
    ∑ i, F i = ∑ j : Fin m, ∑ b : Fin d, F (finProdFinEquiv (j, b)) := by
  rw [← Fintype.sum_prod_type']
  exact (Equiv.sum_comp finProdFinEquiv F).symm

lemma sum_fin_pad (d : ℕ) (hd : d ≤ D) (F : Fin D → ℝ) :
    ∑ b : Fin D, (if (b : ℕ) < d then F b else 0) = ∑ b : Fin d, F (Fin.castLE hd b) := by
  rw [← Finset.sum_filter]
  have : (Finset.univ.filter fun b : Fin D => (b : ℕ) < d) = Finset.univ.map (Fin.castLEEmb hd) := by
    ext b
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_map, Fin.castLEEmb_apply]
    constructor
    · intro hb
      exact ⟨⟨b, hb⟩, Fin.ext rfl⟩
    · rintro ⟨c, rfl⟩
      exact c.isLt
  rw [this, Finset.sum_map]
  rfl

/-- The core identity: the sum over the input channels b of the square block contractions (entries E b, input
    channel b, the input scaled by c and zero outside the block sizes) is the dense contraction. -/
lemma contract_channels (m dout din : ℕ) (hdin : din ≤ D) (a : Fin D) (c s : ℝ)
    (A : Fin m → Fin din → ℝ) (E : Fin D → Fin m → ℝ) (x : Fin m → Fin D → ℝ)
    (hE : ∀ (b : Fin D) (j' : Fin m) (hb : (b : ℕ) < din), (a : ℕ) < dout → E b j' = A j' ⟨b, hb⟩) :
    ∑ b : Fin D, (∑ j', E b j' * (c * (if (a : ℕ) < dout ∧ (b : ℕ) < din then x j' b else 0))) * s
      = if (a : ℕ) < dout then
          (∑ j', ∑ b : Fin din, A j' b * x j' (Fin.castLE hdin b)) * (c * s) else 0 := by
  by_cases ha : (a : ℕ) < dout
  · rw [if_pos ha]
    have h1 : ∀ b : Fin D, (∑ j', E b j' * (c * (if (a : ℕ) < dout ∧ (b : ℕ) < din then x j' b else 0))) * s
        = if (b : ℕ) < din then (∑ j', (if h : (b : ℕ) < din then A j' ⟨b, h⟩ else 0) * x j' b) * (c * s) else 0 := by
      intro b
      by_cases hb : (b : ℕ) < din
      · simp only [ha, hb, and_self, if_true, dif_pos]
        rw [Finset.sum_mul, Finset.sum_mul]
        refine Finset.sum_congr rfl fun j' _ => ?_
        rw [hE b j' hb ha]
        ring
      · simp [hb]
    simp_rw [h1]
    rw [sum_fin_pad din hdin (fun b : Fin D => (∑ j', (if h : (b : ℕ) < din then A j' ⟨b, h⟩ else 0) * x j' b) * (c * s))]
    rw [← Finset.sum_mul, Finset.sum_comm]
    congr 1
    refine Finset.sum_congr rfl fun j' _ => ?_
    refine Finset.sum_congr rfl fun b _ => ?_
    simp only [Fin.val_castLE, b.isLt, dif_pos]
  · simp [ha]


/-! ### The embedded executed program computes the dense one -/

/-- The embedded program run to stage k D² (all k blocks), on the embedded weights Ws. -/
abbrev emb (m : ℕ) (Ws : Idx (S.M * D * D) m → ℝ) (k : ℕ) : Fin m → Fin (k * (D * D)) → ℝ :=
  gvarsT (eMat S) (eTr S) (xM (eσ S) (eφ S) (eψ S)) m (k * (D * D)) Ws

lemma emb_restrict (m : ℕ) (Ws : Idx (S.M * D * D) m → ℝ) (k : ℕ) :
    (fun j (c : Fin (k * (D * D))) => emb S m Ws (k + 1) j (Fin.castLE (by nlinarith) c)) = emb S m Ws k :=
  gvarsT_restrict (eMat S) (eTr S) (xM (eσ S) (eφ S) (eψ S)) Ws (by nlinarith)

/-- The input of the embedded instruction (a, b) of block k, in terms of the assembled earlier blocks. -/
lemma emb_input (m : ℕ) (Ws : Idx (S.M * D * D) m → ℝ) (k : ℕ)
    (hIH : asmArr (emb S m Ws k) k = bvars S m (restrictW S Ws) k) (a b : Fin D) (j' : Fin m) :
    xin (xM (eσ S) (eφ S) (eψ S))
        (gvarsT (eMat S) (eTr S) (xM (eσ S) (eφ S) (eψ S)) m (k * (D * D) + ((b : ℕ) + D * (a : ℕ))) Ws)
        (k * (D * D) + ((b : ℕ) + D * (a : ℕ))) j'
      = (1 / Real.sqrt (S.dI (S.mat k))) *
        (if (a : ℕ) < S.outD k ∧ (b : ℕ) < S.inD k then binp S m (bvars S m (restrictW S Ws) k) j' b else 0) := by
  set e := k * (D * D) + ((b : ℕ) + D * (a : ℕ)) with he
  have hlt : (b : ℕ) + D * (a : ℕ) < D * D := by
    have hb := b.isLt
    have ha := a.isLt
    calc (b : ℕ) + D * a < D + D * a := by omega
      _ = D * (a + 1) := by ring
      _ ≤ D * D := Nat.mul_le_mul_left D ha
  have hK : e ≤ (k + 1) * (D * D) := by rw [he]; nlinarith
  rw [xin_xM_gvarsT (eMat S) (eTr S) Ws (eσ S) (eφ S) (eψ S) hK j']
  have hkk : k * (D * D) ≤ (k + 1) * (D * D) := by nlinarith
  have hDD := Nat.mul_pos S.hD S.hD
  -- the earlier rows, assembled
  have hrow : ∀ t : Fin k, asmRow D (fun c : Fin e => emb S m Ws (k + 1) j' (Fin.castLE hK c)) t
      = bvars S m (restrictW S Ws) k j' t := by
    intro t
    have ht := t.isLt
    rw [asmRow_restrict hK (emb S m Ws (k + 1) j') (by rw [he]; nlinarith)]
    have h1 := asmRow_restrict hkk (emb S m Ws (k + 1) j') (t := t) (by nlinarith)
    have h2 := congrFun (emb_restrict S m Ws k) j'
    rw [← h1, h2]
    exact congrFun (congrFun hIH j') t
  -- the earlier moments
  have hmom : mrect D (fun b' : Fin e => momF (eψ S) (emb S m Ws (k + 1)) b') k
      = fun c : Fin k => bmom S m (bvars S m (restrictW S Ws) k) c := by
    funext t
    have ht := t.isLt
    have htk : (t : ℕ) * (D * D) < e := by rw [he]; nlinarith
    unfold mrect
    rw [rd, dif_pos htk]
    show momF (eψ S) (emb S m Ws (k + 1)) (t * (D * D)) = _
    rw [← momF_restrict (eψ S) (emb S m Ws (k + 1)) hkk (t * (D * D)) (by nlinarith),
      emb_restrict, momF_asm S m t k ht.le, hIH]
  rw [eφ_block S k a b, hmom]
  simp only [eσ]
  rw [block_div S.hD k a b]
  have hrow' : (fun t : Fin k => asmRow D (fun c : Fin e => emb S m Ws (k + 1) j' (Fin.castLE hK c)) t)
      = bvars S m (restrictW S Ws) k j' := funext hrow
  by_cases hv : (a : ℕ) < S.outD k ∧ (b : ℕ) < S.inD k
  · rw [if_pos hv, if_pos hv]
    erw [hrow']
    simp only [binp]
    ring
  · rw [if_neg hv, if_neg hv]
    simp


lemma flatIn_flat {m d : ℕ} (hd : d ≤ D) (f : Fin m → Fin D → ℝ) (j : Fin m) (b : Fin d) :
    flatIn m d f (finProdFinEquiv (j, b)) = f j (Fin.castLE hd b) := by
  unfold flatIn
  rw [Equiv.symm_apply_apply]
  simp only
  rw [dif_pos (b.isLt.trans_le hd)]
  rfl

lemma restrict_entry {m : ℕ} (Ws : Idx (S.M * D * D) m → ℝ) (w : Fin S.M) (j j' : Fin m)
    (a : Fin (S.dO w)) (b : Fin (S.dI w)) :
    restrictW S Ws ⟨w, finProdFinEquiv (j, a), finProdFinEquiv (j', b)⟩
      = Ws (finProdFinEquiv (finProdFinEquiv (w, Fin.castLE (S.hO w) a), Fin.castLE (S.hI w) b), j, j') := by
  unfold restrictW kap
  simp only [Equiv.symm_apply_apply]

/-- Column (a, b) of block k of the embedded program: the square op on the scaled input. -/
lemma emb_col (m : ℕ) (Ws : Idx (S.M * D * D) m → ℝ) (k : ℕ)
    (hIH : asmArr (emb S m Ws k) k = bvars S m (restrictW S Ws) k) (j : Fin m) (a b : Fin D) :
    rd (emb S m Ws (k + 1) j) (k * (D * D) + ((b : ℕ) + D * (a : ℕ)))
      = if S.tr k then
          (∑ j', (1 / Real.sqrt (S.dI (S.mat k)) *
              (if (a : ℕ) < S.outD k ∧ (b : ℕ) < S.inD k then binp S m (bvars S m (restrictW S Ws) k) j' b else 0))
            * Ws (finProdFinEquiv (finProdFinEquiv (S.mat k, b), a), j', j)) * (1 / Real.sqrt m)
        else
          (∑ j', Ws (finProdFinEquiv (finProdFinEquiv (S.mat k, a), b), j, j') *
            (1 / Real.sqrt (S.dI (S.mat k)) *
              (if (a : ℕ) < S.outD k ∧ (b : ℕ) < S.inD k then binp S m (bvars S m (restrictW S Ws) k) j' b else 0)))
            * (1 / Real.sqrt m) := by
  have hlt : (b : ℕ) + D * (a : ℕ) < D * D := by
    have hb := b.isLt
    have ha := a.isLt
    calc (b : ℕ) + D * a < D + D * a := by omega
      _ = D * (a + 1) := by ring
      _ ≤ D * D := Nat.mul_le_mul_left D ha
  have he : k * (D * D) + ((b : ℕ) + D * (a : ℕ)) < (k + 1) * (D * D) := by nlinarith
  unfold rd
  rw [dif_pos he]
  show gvarsT (eMat S) (eTr S) (xM (eσ S) (eφ S) (eψ S)) m ((k + 1) * (D * D)) Ws j
      ⟨k * (D * D) + ((b : ℕ) + D * (a : ℕ)), he⟩ = _
  rw [gvarsT_col (eMat S) (eTr S) (xM (eσ S) (eφ S) (eψ S)) Ws he j]
  have hx : xin (xM (eσ S) (eφ S) (eψ S))
        (gvarsT (eMat S) (eTr S) (xM (eσ S) (eφ S) (eψ S)) m (k * (D * D) + ((b : ℕ) + D * (a : ℕ))) Ws)
        (k * (D * D) + ((b : ℕ) + D * (a : ℕ)))
      = fun j' => 1 / Real.sqrt (S.dI (S.mat k)) *
          (if (a : ℕ) < S.outD k ∧ (b : ℕ) < S.inD k then binp S m (bvars S m (restrictW S Ws) k) j' b else 0) :=
    funext fun j' => emb_input S m Ws k hIH a b j'
  rw [hx]
  have htr : eTr S (k * (D * D) + ((b : ℕ) + D * (a : ℕ))) = S.tr k := by
    unfold eTr
    rw [block_div S.hD k a b]
  have hmat : eMat S (k * (D * D) + ((b : ℕ) + D * (a : ℕ)))
      = finProdFinEquiv (finProdFinEquiv (S.mat k, if S.tr k then b else a), if S.tr k then a else b) := by
    unfold eMat
    rw [sub_block S k a b, block_div S.hD k a b]
  rw [htr, hmat]
  cases hk : S.tr k
  · simp only [Bool.false_eq_true, if_false, Ops.linear_apply, blk]
  · simp only [if_true, Ops.linearT_apply, blk]


lemma scale_eq (m d : ℕ) :
    1 / Real.sqrt ((m * d : ℕ) : ℝ) = 1 / Real.sqrt (d : ℝ) * (1 / Real.sqrt (m : ℝ)) := by
  push_cast
  rw [Real.sqrt_mul (Nat.cast_nonneg m), one_div, mul_inv, one_div, one_div, mul_comm]

/-- The new block of the dense program is the sum over input channels of the embedded vectors. -/
lemma emb_newblock (m : ℕ) (Ws : Idx (S.M * D * D) m → ℝ) (k : ℕ)
    (hIH : asmArr (emb S m Ws k) k = bvars S m (restrictW S Ws) k) (j : Fin m) (a : Fin D) :
    asmRow D (emb S m Ws (k + 1) j) k a
      = bnext S m (restrictW S Ws) (bvars S m (restrictW S Ws) k) j a := by
  unfold asmRow
  simp_rw [emb_col S m Ws k hIH j a]
  set w := S.mat k with hw
  unfold bnext
  by_cases htr : S.tr k = true
  · simp only [htr, if_true, Spec.outD, Spec.inD]
    rw [← hw]
    have hc : ∀ b : Fin D, (∑ j', (1 / Real.sqrt (S.dI w) *
          (if (a : ℕ) < S.dI w ∧ (b : ℕ) < S.dO w then binp S m (bvars S m (restrictW S Ws) k) j' b else 0))
          * Ws (finProdFinEquiv (finProdFinEquiv (w, b), a), j', j))
        = ∑ j', Ws (finProdFinEquiv (finProdFinEquiv (w, b), a), j', j) *
          (1 / Real.sqrt (S.dI w) *
          (if (a : ℕ) < S.dI w ∧ (b : ℕ) < S.dO w then binp S m (bvars S m (restrictW S Ws) k) j' b else 0)) :=
      fun b => Finset.sum_congr rfl fun j' _ => mul_comm _ _
    simp_rw [hc]
    rw [contract_channels m (S.dI w) (S.dO w) (S.hO w) a (1 / Real.sqrt (S.dI w)) (1 / Real.sqrt m)
      (fun j' b' => if h : (a : ℕ) < S.dI w then
        restrictW S Ws ⟨w, finProdFinEquiv (j', b'), finProdFinEquiv (j, ⟨a, h⟩)⟩ else 0)
      (fun b j' => Ws (finProdFinEquiv (finProdFinEquiv (w, b), a), j', j))
      (binp S m (bvars S m (restrictW S Ws) k))]
    · unfold readOut
      by_cases ha : (a : ℕ) < S.dI w
      · rw [if_pos ha, dif_pos ha, Ops.linearT_apply, sum_flat, scale_eq, Finset.sum_mul]
        simp only [dif_pos ha, Finset.sum_mul]
        refine Finset.sum_congr rfl fun j' _ => ?_
        refine Finset.sum_congr rfl fun b' _ => ?_
        rw [flatIn_flat (S.hO w)]
        unfold wblk
        ring
      · rw [if_neg ha, dif_neg ha]
    · intro b j' hb ha
      rw [dif_pos ha, restrict_entry]
      have h1 : Fin.castLE (S.hI w) (⟨(a : ℕ), ha⟩ : Fin (S.dI w)) = a := Fin.ext rfl
      have h2 : Fin.castLE (S.hO w) (⟨(b : ℕ), hb⟩ : Fin (S.dO w)) = b := Fin.ext rfl
      rw [h1, h2]
  · have hf : S.tr k = false := by simpa using htr
    simp only [hf, Bool.false_eq_true, if_false, Spec.outD, Spec.inD]
    rw [← hw]
    rw [contract_channels m (S.dO w) (S.dI w) (S.hI w) a (1 / Real.sqrt (S.dI w)) (1 / Real.sqrt m)
      (fun j' b' => if h : (a : ℕ) < S.dO w then restrictW S Ws ⟨w, finProdFinEquiv (j, ⟨a, h⟩), finProdFinEquiv (j', b')⟩ else 0)
      (fun b j' => Ws (finProdFinEquiv (finProdFinEquiv (w, a), b), j, j'))
      (binp S m (bvars S m (restrictW S Ws) k))]
    · unfold readOut
      by_cases ha : (a : ℕ) < S.dO w
      · rw [if_pos ha, dif_pos ha, Ops.linear_apply, sum_flat, scale_eq, Finset.sum_mul]
        simp only [dif_pos ha, Finset.sum_mul]
        refine Finset.sum_congr rfl fun j' _ => ?_
        refine Finset.sum_congr rfl fun b' _ => ?_
        rw [flatIn_flat (S.hI w)]
        rfl
      · rw [if_neg ha, dif_neg ha]
    · intro b j' hb ha
      rw [dif_pos ha, restrict_entry]
      have h1 : Fin.castLE (S.hO w) (⟨(a : ℕ), ha⟩ : Fin (S.dO w)) = a := Fin.ext rfl
      have h2 : Fin.castLE (S.hI w) (⟨(b : ℕ), hb⟩ : Fin (S.dI w)) = b := Fin.ext rfl
      rw [h1, h2]


/-- **The embedding is exact.** For every width m and every embedded weight family, the assembled embedded program
    is the dense block program on the restricted weights (every k, every row = block j, every channel). -/
theorem emb_eq_dense (m : ℕ) (Ws : Idx (S.M * D * D) m → ℝ) :
    ∀ k : ℕ, asmArr (emb S m Ws k) k = bvars S m (restrictW S Ws) k := by
  intro k
  induction k with
  | zero =>
      funext j t
      exact t.elim0
  | succ k ih =>
      funext j t
      refine Fin.lastCases ?_ (fun t' => ?_) t
      · show asmRow D (emb S m Ws (k + 1) j) k = _
        funext a
        rw [emb_newblock S m Ws k ih j a]
        show _ = (Fin.snoc (α := fun _ => Fin D → ℝ) (bvars S m (restrictW S Ws) k j)
          (bnext S m (restrictW S Ws) (bvars S m (restrictW S Ws) k) j) (Fin.last k)) a
        rw [Fin.snoc_last]
      · show asmRow D (emb S m Ws (k + 1) j) t' = _
        have hkk : k * (D * D) ≤ (k + 1) * (D * D) := by nlinarith
        have ht := t'.isLt
        have h1 := asmRow_restrict hkk (emb S m Ws (k + 1) j) (t := t') (by nlinarith [Nat.mul_pos S.hD S.hD])
        have h2 := congrFun (emb_restrict S m Ws k) j
        rw [← h1, h2]
        show _ = (Fin.snoc (α := fun _ => Fin D → ℝ) (bvars S m (restrictW S Ws) k j)
          (bnext S m (restrictW S Ws) (bvars S m (restrictW S Ws) k) j) (Fin.castSucc t'))
        rw [Fin.snoc_castSucc]
        exact congrFun (congrFun ih j) t'

end TensorEngine.Blocks
