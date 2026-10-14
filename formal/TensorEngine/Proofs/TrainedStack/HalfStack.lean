/- alpha = 1/2 on the exact sublayer stack. The coherent depth sums of `substack_ss_bound` cost k² L² Λ in the prop
   channel, O(L) at k = c L^-1/2: alpha = 1/2 needs the propagated changes to add incoherently. The recursion consumes
   only the PREFIX bound along the realised trajectory, k² mxs(Σ_{l<j} db_l,P) ≤ (K/L) Σ_{l<j} mxs s_l (`Prefix`), with
   the own channels' depth sums bounded (`substack_half`; per-sublayer own bounds give them coherently, `ownSum_le`).
   The prop channel splits into γ times the base map on the moved input, b_l(x_l + s_l) − b_l(x_l) (`initProp`), and the
   rest (`remProp`; γ ≠ 1 when a decay scales the sublayer's output): the base-map prefix bound and a per-sublayer
   remainder bound with k² L² R = O(1) give the prefix bound (`prefix_split`). For the exact transformer (`PNTf`) the base map is the init sublayer and the two streams are the init
   and trained networks' (`PNTf.initProp_eq`), so `tf_trained_half_of` bounds the trained displacement at alpha = 1/2 from
   these hypotheses. The stronger certificate λ_max(B) ≤ K/L on the input-normalised Gram B of the propagated changes
   fails at every fixed T and n once L > K T n / tr B (`gram_rank_obstruction`, `certificate_depth_le`). -/
import TensorEngine.Proofs.TrainedStack.TfNet

open Finset

namespace TensorEngine.Rules.TrainedDeep

variable {T n : ℕ}

section
variable (S : ℕ → Sub T n) (k : ℝ) (x0 s0 : Fin T → Fin n → ℝ)

/-- Sublayer l's base map on the moved input: b_l(x_l + s_l) − b_l(x_l). -/
noncomputable def initProp (l : ℕ) : Fin T → Fin n → ℝ := fun i a =>
  (S l).b (fun j c => subx S k x0 s0 l j c + subs S k x0 s0 l j c) i a - (S l).b (subx S k x0 s0 l) i a

/-- The rest of sublayer l's prop channel: its change minus γ times the base map's (γ = 1 without decay; a decay that
    scales the sublayer's output by γ leaves the rest small). -/
noncomputable def remProp (γ : ℝ) (l : ℕ) : Fin T → Fin n → ℝ := fun i a =>
  (S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 2 i a - γ * initProp S k x0 s0 l i a

/-- **Prefix incoherence** of the sublayers' changes v_l over L sublayers with constant K:
    k² mxs(Σ_{l<j} v_l) ≤ (K/L) Σ_{l<j} mxs s_l for every j ≤ L. -/
def Prefix (v : ℕ → Fin T → Fin n → ℝ) (L : ℕ) (K : ℝ) : Prop :=
  ∀ j ≤ L, k ^ 2 * mxs T n (fun i a => ∑ l ∈ range j, v l i a) ≤ K / L * ∑ l ∈ range j, mxs T n (subs S k x0 s0 l)

/-- The own channels' depth sums from per-sublayer bounds (coherent, Cauchy–Schwarz). -/
theorem ownSum_le {U0 U1 : ℝ} {L : ℕ} (hU0 : 0 ≤ U0) (hU1 : 0 ≤ U1)
    (h : ∀ l < L, mxs T n ((S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 0) ≤ U0 ∧
      mxs T n ((S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 1) ≤ U1) :
    ∀ j ≤ L, k ^ 2 * mxs T n (subsum S k x0 s0 j 0) + k ^ 2 * mxs T n (subsum S k x0 s0 j 1)
      ≤ k ^ 2 * (L : ℝ) ^ 2 * (U0 + U1) := fun j hj => by
  have h0 := mxs_subsum_le S k x0 s0 hj hU0 0 fun l hl => (h l (by omega)).1
  have h1 := mxs_subsum_le S k x0 s0 hj hU1 1 fun l hl => (h l (by omega)).2
  have := sq_nonneg k
  nlinarith [mul_le_mul_of_nonneg_left h0 this, mul_le_mul_of_nonneg_left h1 this]

/-- **alpha = 1/2 from prefix incoherence.** If the own channels' depth sums are at most c2 and the prop channel is
    prefix-incoherent with constant K, then mxs s_j ≤ (4 mxs s_0 + 4 c2) exp(4 K) for every j ≤ L: uniform in the depth
    when c2 and K are. No ball: the hypotheses are read along the realised trajectory. -/
theorem substack_half {c2 K : ℝ} (L : ℕ) (hL : 0 < L) (hK : 0 ≤ K)
    (hown : ∀ j ≤ L, k ^ 2 * mxs T n (subsum S k x0 s0 j 0) + k ^ 2 * mxs T n (subsum S k x0 s0 j 1) ≤ c2)
    (hP : Prefix S k x0 s0 (fun l => (S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 2) L K) :
    ∀ j ≤ L, mxs T n (subs S k x0 s0 j) ≤ (4 * mxs T n s0 + 4 * c2) * Real.exp (4 * K) := by
  have hLR : (0 : ℝ) < L := by exact_mod_cast hL
  have hk := sq_nonneg k
  have hc2 : 0 ≤ c2 := le_trans (by have := mxs_nonneg (subsum S k x0 s0 0 0)
                                    have := mxs_nonneg (subsum S k x0 s0 0 1); positivity) (hown 0 (Nat.zero_le _))
  set A0 := 4 * mxs T n s0 + 4 * c2 with hA0
  have hA0n : 0 ≤ A0 := by have := mxs_nonneg s0; positivity
  have hrec : ∀ j ≤ L, (∀ l < j, mxs T n (subs S k x0 s0 l) ≤ A0 * (1 + 4 * K / L) ^ L) →
      mxs T n (subs S k x0 s0 j) ≤ A0 + 4 * K / L * ∑ l ∈ range j, mxs T n (subs S k x0 s0 l) := fun j hj _ => by
    have hsplit := mxs_split4 s0 (subsum S k x0 s0 j 0) (subsum S k x0 s0 j 1) (subsum S k x0 s0 j 2) k
    rw [← subs_eq] at hsplit
    have h1 := hown j hj
    have h2 : k ^ 2 * mxs T n (subsum S k x0 s0 j 2) ≤ K / L * ∑ l ∈ range j, mxs T n (subs S k x0 s0 l) := hP j hj
    have e : 4 * K / L * ∑ l ∈ range j, mxs T n (subs S k x0 s0 l)
        = 4 * (K / L * ∑ l ∈ range j, mxs T n (subs S k x0 s0 l)) := by ring
    rw [e, hA0]
    linarith
  intro j hj
  have hg := gronwall_ball hA0n (by positivity) L le_rfl hrec j hj
  exact hg.trans (mul_le_mul_of_nonneg_left (one_add_pow_le_exp (by positivity) hLR (by exact_mod_cast hj)) hA0n)

/-- **The prop channel's prefix bound from its parts**: the base map's prefix bound with K0 and a per-sublayer remainder
    bound mxs(rem_l) ≤ R mxs s_l (remainder after γ times the base map) with k² L² R ≤ KE give the prefix bound with
    2 γ² K0 + 2 KE. -/
theorem prefix_split {L : ℕ} (hL : 0 < L) {γ K0 R KE : ℝ}
    (hQ : Prefix S k x0 s0 (initProp S k x0 s0) L K0)
    (hR : ∀ l < L, mxs T n (remProp S k x0 s0 γ l) ≤ R * mxs T n (subs S k x0 s0 l))
    (hKE : k ^ 2 * (L : ℝ) ^ 2 * R ≤ KE) :
    Prefix S k x0 s0 (fun l => (S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 2) L (2 * γ ^ 2 * K0 + 2 * KE) := by
  intro j hj
  have hLR : (0 : ℝ) < L := by exact_mod_cast hL
  have hjL : (j : ℝ) ≤ L := by exact_mod_cast hj
  have hk := sq_nonneg k
  set sumS := ∑ l ∈ range j, mxs T n (subs S k x0 s0 l) with hsumS
  have hsum0 : 0 ≤ sumS := Finset.sum_nonneg fun l _ => mxs_nonneg _
  have e : (fun i a => ∑ l ∈ range j, (S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 2 i a)
      = fun i a => (∑ l ∈ range j, remProp S k x0 s0 γ l i a) + γ * ∑ l ∈ range j, initProp S k x0 s0 l i a := by
    funext i a
    rw [Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun l _ => by simp only [remProp]; ring
  have hsplit := mxs_split2 (fun i a => ∑ l ∈ range j, remProp S k x0 s0 γ l i a)
    (fun i a => ∑ l ∈ range j, initProp S k x0 s0 l i a) γ
  rw [← e] at hsplit
  have hrem : mxs T n (fun i a => ∑ l ∈ range j, remProp S k x0 s0 γ l i a) ≤ L * R * sumS := by
    have h1 := mxs_sum_range_le j (remProp S k x0 s0 γ)
    have h2 : ∑ l ∈ range j, mxs T n (remProp S k x0 s0 γ l) ≤ R * sumS := by
      rw [hsumS, Finset.mul_sum]
      exact Finset.sum_le_sum fun l hl => hR l (by have := Finset.mem_range.1 hl; omega)
    have h3 : 0 ≤ ∑ l ∈ range j, mxs T n (remProp S k x0 s0 γ l) := Finset.sum_nonneg fun l _ => mxs_nonneg _
    calc _ ≤ (j : ℝ) * ∑ l ∈ range j, mxs T n (remProp S k x0 s0 γ l) := h1
      _ ≤ (L : ℝ) * (R * sumS) := mul_le_mul hjL h2 h3 hLR.le
      _ = _ := by ring
  have hE : k ^ 2 * (L * R * sumS) ≤ KE / L * sumS := by
    rw [div_mul_eq_mul_div, le_div_iff₀ hLR]
    nlinarith [mul_le_mul_of_nonneg_right hKE hsum0]
  have hQj := mul_le_mul_of_nonneg_left (hQ j hj) (sq_nonneg γ)
  have e2 : (2 * γ ^ 2 * K0 + 2 * KE) / L * sumS = 2 * (γ ^ 2 * (K0 / L * sumS)) + 2 * (KE / L * sumS) := by ring
  have e3 : k ^ 2 * (γ ^ 2 * mxs T n (fun i a => ∑ l ∈ range j, initProp S k x0 s0 l i a))
      = γ ^ 2 * (k ^ 2 * mxs T n (fun i a => ∑ l ∈ range j, initProp S k x0 s0 l i a)) := by ring
  rw [e2]
  nlinarith [mul_le_mul_of_nonneg_left hsplit hk, mul_le_mul_of_nonneg_left hrem hk]

end

/-! ### the exact transformer -/

namespace PNTf

variable {Ω : ℝ → Type} {d0 n m D : ℝ → ℕ} {H : ℕ} (Mt : PNTf Ω d0 n m H D)

/-- **The base map on the moved input is the init sublayer on the trained stream minus on the init stream**: in the
    transformer's stack, `initProp` is out_l^init(x_l^trained) − out_l^init(x_l^init). -/
theorem initProp_eq (N : ℝ) (ω : Ω N) {T : ℕ} (X : Fin T → Fin (d0 N) → ℝ) (l : ℕ) :
    initProp (Mt.blocks T N ω) (Mt.kres N) (Mt.emb false N ω X)
        (fun i a => Mt.emb true N ω X i a - Mt.emb false N ω X i a) l
      = fun i a => Mt.out false T N ω l (Mt.fwd true N ω X l) i a - Mt.out false T N ω l (Mt.fwd false N ω X l) i a := by
  funext i a
  rw [Mt.fwd_trained, Mt.fwd_init]
  simp only [initProp, Mt.blocks_b]

/-- **The trained transformer at alpha = 1/2, from the prefix hypotheses.** At one draw and input, over the L
    sublayers [attention, MLP, ...]: if the own channels' depth sums are at most c2, the init sublayers on the moved
    inputs are prefix-incoherent with constant K0 (`initProp_eq`), and every sublayer's remainder (its prop change minus
    γ times the init map's) obeys mxs ≤ R mxs s with k² L² R ≤ KE, then the trained stream's displacement from the init
    stream is at most (4 mxs s_0 + 4 c2) exp(4 (2 γ² K0 + 2 KE)) at every sublayer: uniform in width, depth and length
    when c2, γ, K0, KE are. -/
theorem tf_trained_half_of (N : ℝ) (ω : Ω N) {T : ℕ} (X : Fin T → Fin (d0 N) → ℝ) (L : ℕ) (hL : 0 < L)
    {c2 γ K0 R KE : ℝ} (hK0 : 0 ≤ K0) (hR0 : 0 ≤ R) (hKE : Mt.kres N ^ 2 * (L : ℝ) ^ 2 * R ≤ KE)
    (hown : ∀ j ≤ L, Mt.kres N ^ 2 * mxs T (n N) (subsum (Mt.blocks T N ω) (Mt.kres N) (Mt.emb false N ω X)
        (fun i a => Mt.emb true N ω X i a - Mt.emb false N ω X i a) j 0)
      + Mt.kres N ^ 2 * mxs T (n N) (subsum (Mt.blocks T N ω) (Mt.kres N) (Mt.emb false N ω X)
        (fun i a => Mt.emb true N ω X i a - Mt.emb false N ω X i a) j 1) ≤ c2)
    (hQ : Prefix (Mt.blocks T N ω) (Mt.kres N) (Mt.emb false N ω X)
      (fun i a => Mt.emb true N ω X i a - Mt.emb false N ω X i a)
      (fun l i a => Mt.out false T N ω l (Mt.fwd true N ω X l) i a - Mt.out false T N ω l (Mt.fwd false N ω X l) i a)
      L K0)
    (hR : ∀ l < L, mxs T (n N) (remProp (Mt.blocks T N ω) (Mt.kres N) (Mt.emb false N ω X)
        (fun i a => Mt.emb true N ω X i a - Mt.emb false N ω X i a) γ l)
      ≤ R * mxs T (n N) (fun i a => Mt.fwd true N ω X l i a - Mt.fwd false N ω X l i a)) :
    ∀ j ≤ L, mxs T (n N) (fun i a => Mt.fwd true N ω X j i a - Mt.fwd false N ω X j i a)
      ≤ (4 * mxs T (n N) (fun i a => Mt.emb true N ω X i a - Mt.emb false N ω X i a) + 4 * c2)
        * Real.exp (4 * (2 * γ ^ 2 * K0 + 2 * KE)) := by
  set S := Mt.blocks T N ω
  set x0 := Mt.emb false N ω X
  set s0 : Fin T → Fin (n N) → ℝ := fun i a => Mt.emb true N ω X i a - Mt.emb false N ω X i a
  have hs : ∀ j, (fun i a => Mt.fwd true N ω X j i a - Mt.fwd false N ω X j i a) = subs S (Mt.kres N) x0 s0 j :=
    fun j => by
      funext i a
      rw [Mt.fwd_trained, Mt.fwd_init]
      dsimp only
      ring
  have hKE0 : 0 ≤ KE := le_trans (by positivity) hKE
  have hQ' : Prefix S (Mt.kres N) x0 s0 (initProp S (Mt.kres N) x0 s0) L K0 := by
    have e : initProp S (Mt.kres N) x0 s0 = fun l i a =>
        Mt.out false T N ω l (Mt.fwd true N ω X l) i a - Mt.out false T N ω l (Mt.fwd false N ω X l) i a :=
      funext fun l => Mt.initProp_eq N ω X l
    rw [e]
    exact hQ
  have hR' : ∀ l < L, mxs T (n N) (remProp S (Mt.kres N) x0 s0 γ l) ≤ R * mxs T (n N) (subs S (Mt.kres N) x0 s0 l) :=
    fun l hl => (hs l) ▸ hR l hl
  have hP := prefix_split S (Mt.kres N) x0 s0 hL hQ' hR' hKE
  intro j hj
  rw [hs j]
  exact substack_half S (Mt.kres N) x0 s0 L hL (by positivity) hown hP j hj

end PNTf

/-! ### the λ_max certificate is not depth-uniform at fixed size -/

/-- The squared Frobenius norm of a sequence. -/
def fro (T n : ℕ) (X : Fin T → Fin n → ℝ) : ℝ := ∑ i, ∑ a, X i a ^ 2

theorem fro_nonneg (X : Fin T → Fin n → ℝ) : 0 ≤ fro T n X :=
  Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _

/-- **Rank obstruction**: for any L sequences u_l of T tokens of width n there is a weighting with Σ y_l² ≤ 1 whose
    combination has squared norm at least the trace Σ_l |u_l|² over T n (λ_max of a Gram matrix of rank ≤ T n is at
    least its trace over T n). -/
theorem gram_rank_obstruction (L : ℕ) (u : ℕ → Fin T → Fin n → ℝ) :
    ∃ y : ℕ → ℝ, ∑ l ∈ range L, y l ^ 2 ≤ 1 ∧
      ∑ l ∈ range L, fro T n (u l) ≤ T * n * fro T n (fun i a => ∑ l ∈ range L, y l * u l i a) := by
  set c : Fin T × Fin n → ℝ := fun p => ∑ l ∈ range L, u l p.1 p.2 ^ 2 with hc
  have htr : ∑ l ∈ range L, fro T n (u l) = ∑ p, c p := by
    simp only [fro, hc, Fintype.sum_prod_type]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_comm
  rcases isEmpty_or_nonempty (Fin T × Fin n) with hE | hE
  · refine ⟨fun _ => 0, by simp, ?_⟩
    rw [htr, Finset.univ_eq_empty, Finset.sum_empty]
    exact mul_nonneg (by positivity) (fro_nonneg _)
  obtain ⟨p, -, hp⟩ := Finset.exists_max_image Finset.univ c Finset.univ_nonempty
  have hsum : ∑ q, c q ≤ T * n * c p := by
    calc ∑ q, c q ≤ ∑ _q : Fin T × Fin n, c p := Finset.sum_le_sum fun q _ => hp q (Finset.mem_univ q)
      _ = T * n * c p := by simp [Finset.card_univ, Fintype.card_prod, Fintype.card_fin]
  have hc0 : 0 ≤ c p := Finset.sum_nonneg fun l _ => sq_nonneg _
  rcases hc0.eq_or_lt with h0 | hpos
  · refine ⟨fun _ => 0, by simp, ?_⟩
    rw [htr]
    exact hsum.trans (by rw [← h0, mul_zero]; exact mul_nonneg (by positivity) (fro_nonneg _))
  set r := Real.sqrt (c p) with hr
  have hr0 : 0 < r := Real.sqrt_pos.2 hpos
  have hr2 : r ^ 2 = c p := Real.sq_sqrt hc0
  refine ⟨fun l => u l p.1 p.2 / r, ?_, ?_⟩
  · have : ∑ l ∈ range L, (u l p.1 p.2 / r) ^ 2 = c p / r ^ 2 := by
      rw [hc, Finset.sum_div]; exact Finset.sum_congr rfl fun l _ => by rw [div_pow]
    rw [this, hr2, div_self hpos.ne']
  · have hcomb : (∑ l ∈ range L, u l p.1 p.2 / r * u l p.1 p.2) = r := by
      have : ∑ l ∈ range L, u l p.1 p.2 / r * u l p.1 p.2 = c p / r := by
        rw [hc, Finset.sum_div]; exact Finset.sum_congr rfl fun l _ => by ring
      rw [this, ← hr2]; field_simp
    have hone : c p ≤ fro T n (fun i a => ∑ l ∈ range L, u l p.1 p.2 / r * u l i a) := by
      have h1 : (fun i a => ∑ l ∈ range L, u l p.1 p.2 / r * u l i a) p.1 p.2 ^ 2
          ≤ ∑ a, (fun i a => ∑ l ∈ range L, u l p.1 p.2 / r * u l i a) p.1 a ^ 2 :=
        Finset.single_le_sum (f := fun a => (fun i a => ∑ l ∈ range L, u l p.1 p.2 / r * u l i a) p.1 a ^ 2)
          (fun a _ => sq_nonneg _) (Finset.mem_univ p.2)
      have h2 : ∑ a, (fun i a => ∑ l ∈ range L, u l p.1 p.2 / r * u l i a) p.1 a ^ 2
          ≤ fro T n (fun i a => ∑ l ∈ range L, u l p.1 p.2 / r * u l i a) :=
        Finset.single_le_sum (f := fun i => ∑ a, (fun i a => ∑ l ∈ range L, u l p.1 p.2 / r * u l i a) i a ^ 2)
          (fun i _ => Finset.sum_nonneg fun a _ => sq_nonneg _) (Finset.mem_univ p.1)
      have h3 : (fun i a => ∑ l ∈ range L, u l p.1 p.2 / r * u l i a) p.1 p.2 ^ 2 = c p := by
        simp only [hcomb, hr2]
      linarith
    rw [htr]
    exact hsum.trans (mul_le_mul_of_nonneg_left hone (by positivity))

/-- **The certificate bounds the depth**: if every weighting of the L normalised changes u_l = Q_l / D_l obeys
    |Σ y_l u_l|² ≤ (K/L) Σ y_l² (λ_max(B) ≤ K/L) and their trace tr B = Σ |u_l|² is at least β > 0, then L ≤ K T n / β. At
    fixed T and n a non-lazy stack (tr B ≥ β) cannot satisfy it at every depth. -/
theorem certificate_depth_le (L : ℕ) (hL : 0 < L) (u : ℕ → Fin T → Fin n → ℝ) {K β : ℝ} (hβ : 0 < β)
    (htr : β ≤ ∑ l ∈ range L, fro T n (u l))
    (hcert : ∀ y : ℕ → ℝ, fro T n (fun i a => ∑ l ∈ range L, y l * u l i a) ≤ K / L * ∑ l ∈ range L, y l ^ 2) :
    (L : ℝ) ≤ K * T * n / β := by
  have hLR : (0 : ℝ) < L := by exact_mod_cast hL
  obtain ⟨y, hy, hob⟩ := gram_rank_obstruction L u
  have hTn : (0 : ℝ) ≤ T * n := by positivity
  have hb := htr.trans (hob.trans (mul_le_mul_of_nonneg_left (hcert y) hTn))
  have hy0 : 0 ≤ ∑ l ∈ range L, y l ^ 2 := Finset.sum_nonneg fun l _ => sq_nonneg _
  rcases le_or_gt 0 K with hK | hK
  · have : T * n * (K / L * ∑ l ∈ range L, y l ^ 2) ≤ T * n * (K / L) :=
      mul_le_mul_of_nonneg_left (mul_le_of_le_one_right (by positivity) hy) hTn
    rw [le_div_iff₀ hβ]
    have h := mul_le_mul_of_nonneg_left (hb.trans this) hLR.le
    have e : (L : ℝ) * (T * n * (K / L)) = K * T * n := by field_simp
    linarith
  · have : K / L * ∑ l ∈ range L, y l ^ 2 ≤ 0 := mul_nonpos_of_nonpos_of_nonneg (div_nonpos_of_nonpos_of_nonneg
      hK.le hLR.le) hy0
    nlinarith [mul_le_mul_of_nonneg_left this hTn]

end TensorEngine.Rules.TrainedDeep
