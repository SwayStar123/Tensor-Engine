/- alpha = 1/2 on the exact sublayer stack: the coherent prop sum of `substack_ss_bound` costs O(L) at k = c L^-1/2, so
   the recursion needs the PREFIX bound k² mxs(Σ_{l<j} db_l,P) ≤ (K/L) Σ_{l<j} mxs s_l along the realised trajectory
   (`Prefix`, `substack_half`). It follows from the same bound on the base maps of the moved input (`initProp`) and an
   O(1)-summed remainder after γ times them (`prefix_split`); for the exact transformer the base maps are the init
   sublayers (`PNTf.initProp_eq`, `tf_trained_half_of`). The Gram certificate λ_max(B) ≤ K/L instead forces
   L ≤ K T n / tr B (`certificate_depth_le`). -/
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

/-! ### the prefix bound from per-block cross bounds -/

theorem ms_add_eq {m : ℕ} (x y : Fin m → ℝ) : ms m (fun c => x c + y c) = ms m x + 2 * crossN x y + ms m y := by
  simp only [ms, Ops.meanSquare_eq, crossN]
  have e : ∑ c, (x c + y c) ^ 2 = ∑ c, x c ^ 2 + 2 * ∑ c, x c * y c + ∑ c, y c ^ 2 := by
    rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun c _ => by ring
  rw [e]
  ring

theorem mxs_smul (X : Fin T → Fin n → ℝ) : mxs T n (fun i a => k * X i a) = k ^ 2 * mxs T n X := by
  simp only [mxs]
  rw [Real.mul_iSup_of_nonneg (sq_nonneg k)]
  exact iSup_congr fun i => ms_smul n k (X i)

/-- **Closure**: if X_0 = 0, X_(j+1) = X_j + 2 c_j + m_j with m_j ≤ (a/L) d_j² and c_j ≤ (b/L) d_j √X_j, then
    X_J ≤ (K/L) Σ_{j<J} d_j² for J ≤ L, with √K = b + √(b² + a), the root of K = a + 2 b √K. -/
theorem prefix_closure {X c m d : ℕ → ℝ} {a b : ℝ} {L : ℕ} (hL : 0 < L) (ha : 0 ≤ a) (hb : 0 ≤ b)
    (hX0 : X 0 = 0) (hX : ∀ j, 0 ≤ X j) (hstep : ∀ j < L, X (j + 1) = X j + 2 * c j + m j)
    (hm : ∀ j < L, m j ≤ a / L * d j ^ 2) (hc : ∀ j < L, c j ≤ b / L * d j * Real.sqrt (X j)) :
    ∀ J ≤ L, X J ≤ (b + Real.sqrt (b ^ 2 + a)) ^ 2 / L * ∑ j ∈ range J, d j ^ 2 := by
  have hLR : (0 : ℝ) < L := by exact_mod_cast hL
  set s := Real.sqrt (b ^ 2 + a) with hs
  set r := b + s with hr
  have hs0 : 0 ≤ s := Real.sqrt_nonneg _
  have hs2 : s ^ 2 = b ^ 2 + a := Real.sq_sqrt (by positivity)
  have hK : r ^ 2 = a + 2 * b * r := by rw [hr]; nlinarith [hs2]
  have hsum : ∀ J ≤ L, X J = ∑ j ∈ range J, (2 * c j + m j) := fun J => by
    induction J with
    | zero => intro _; simp [hX0]
    | succ J ih => intro hJ; rw [hstep J (by omega), ih (by omega), Finset.sum_range_succ]; ring
  have hΔ : ∀ J, 0 ≤ ∑ j ∈ range J, d j ^ 2 := fun J => Finset.sum_nonneg fun j _ => sq_nonneg _
  intro J
  induction J using Nat.strong_induction_on with
  | _ J ih =>
    intro hJ
    have hJL : (J : ℝ) ≤ L := by exact_mod_cast hJ
    set Δ := ∑ j ∈ range J, d j ^ 2 with hΔJ
    -- the earlier prefixes, summed: Σ_{j<J} X_j ≤ J (K/L) Δ ≤ K Δ
    have hXs : ∑ j ∈ range J, X j ≤ r ^ 2 * Δ := by
      have h1 : ∀ j ∈ range J, X j ≤ r ^ 2 / L * Δ := fun j hj => by
        have hj := Finset.mem_range.1 hj
        refine (ih j hj (by omega)).trans (mul_le_mul_of_nonneg_left ?_ (by positivity))
        exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_mono hj.le) fun _ _ _ => sq_nonneg _
      calc _ ≤ ∑ _j ∈ range J, r ^ 2 / L * Δ := Finset.sum_le_sum h1
        _ = J * (r ^ 2 / L * Δ) := by simp
        _ ≤ L * (r ^ 2 / L * Δ) := mul_le_mul_of_nonneg_right hJL (by have := hΔ J; positivity)
        _ = r ^ 2 * Δ := by field_simp
    rw [hsum J hJ]
    have hmJ : ∑ j ∈ range J, m j ≤ a / L * Δ := by
      rw [hΔJ, Finset.mul_sum]
      exact Finset.sum_le_sum fun j hj => hm j (by have := Finset.mem_range.1 hj; omega)
    rcases hb.eq_or_lt with hb0 | hbpos
    · have hcJ : ∑ j ∈ range J, 2 * c j ≤ 0 := Finset.sum_nonpos fun j hj => by
        have := hc j (by have := Finset.mem_range.1 hj; omega)
        rw [← hb0, zero_div, zero_mul, zero_mul] at this
        linarith
      have hr2 : r ^ 2 = a := by rw [hK, ← hb0]; ring
      rw [Finset.sum_add_distrib, hr2]
      linarith
    · have hrpos : 0 < r := by rw [hr]; linarith
      -- 2 d √X ≤ r d² + X / r
      have hcJ : ∑ j ∈ range J, 2 * c j ≤ b / L * (r * Δ + (∑ j ∈ range J, X j) / r) := by
        rw [hΔJ, Finset.mul_sum, Finset.sum_div, ← Finset.sum_add_distrib, Finset.mul_sum]
        refine Finset.sum_le_sum fun j hj => ?_
        have hcj := hc j (by have := Finset.mem_range.1 hj; omega)
        have hq := Real.sq_sqrt (hX j)
        have hsq : 2 * (d j * Real.sqrt (X j)) ≤ r * d j ^ 2 + X j / r := by
          rw [div_eq_mul_inv]
          have hinv : r * r⁻¹ = 1 := mul_inv_cancel₀ hrpos.ne'
          nlinarith [sq_nonneg (r * d j - Real.sqrt (X j)), inv_pos.2 hrpos, mul_nonneg (inv_pos.2 hrpos).le
            (sq_nonneg (r * d j - Real.sqrt (X j)))]
        have hbL : 0 ≤ b / L := by positivity
        nlinarith [mul_le_mul_of_nonneg_left hsq hbL]
      have hXr : (∑ j ∈ range J, X j) / r ≤ r * Δ := by
        rw [div_le_iff₀ hrpos]; nlinarith [hXs]
      have hfin : b / L * (r * Δ + (∑ j ∈ range J, X j) / r) ≤ 2 * b * r / L * Δ := by
        rw [show 2 * b * r / L * Δ = b / L * (r * Δ + r * Δ) by ring]
        exact mul_le_mul_of_nonneg_left (by linarith) (by positivity)
      rw [Finset.sum_add_distrib, hK]
      have e : (a + 2 * b * r) / L * Δ = a / L * Δ + 2 * b * r / L * Δ := by ring
      rw [e]
      linarith

section
variable (S : ℕ → Sub T n) (k : ℝ) (x0 s0 : Fin T → Fin n → ℝ)

/-- **Prefix incoherence from per-block cross bounds**: if at every token i the init-map change of sublayer j obeys
    ms(k Q_j) ≤ (a/L) mxs s_j and its cross term with the earlier sum S_j = Σ_{l<j} k Q_l obeys
    ⟨S_j, k Q_j⟩_n ≤ (b/L) √(mxs s_j) √(ms S_j), the base maps are prefix-incoherent with K = (b + √(b² + a))². -/
theorem prefix_of_cross {L : ℕ} (hL : 0 < L) {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b)
    (hm : ∀ j < L, ∀ i, ms n (fun c => k * initProp S k x0 s0 j i c) ≤ a / L * mxs T n (subs S k x0 s0 j))
    (hc : ∀ j < L, ∀ i, crossN (fun c => ∑ l ∈ range j, k * initProp S k x0 s0 l i c)
        (fun c => k * initProp S k x0 s0 j i c)
      ≤ b / L * Real.sqrt (mxs T n (subs S k x0 s0 j))
        * Real.sqrt (ms n (fun c => ∑ l ∈ range j, k * initProp S k x0 s0 l i c))) :
    Prefix S k x0 s0 (initProp S k x0 s0) L ((b + Real.sqrt (b ^ 2 + a)) ^ 2) := by
  intro J hJ
  have hLR : (0 : ℝ) < L := by exact_mod_cast hL
  have hd : ∀ j, Real.sqrt (mxs T n (subs S k x0 s0 j)) ^ 2 = mxs T n (subs S k x0 s0 j) :=
    fun j => Real.sq_sqrt (mxs_nonneg _)
  rw [← mxs_smul]
  have hsum0 : 0 ≤ ∑ l ∈ range J, mxs T n (subs S k x0 s0 l) := Finset.sum_nonneg fun l _ => mxs_nonneg _
  refine mxs_le (fun i => ?_) (by positivity)
  have hcl := prefix_closure (X := fun j => ms n (fun c => ∑ l ∈ range j, k * initProp S k x0 s0 l i c))
    (c := fun j => crossN (fun c => ∑ l ∈ range j, k * initProp S k x0 s0 l i c) (fun c => k * initProp S k x0 s0 j i c))
    (m := fun j => ms n (fun c => k * initProp S k x0 s0 j i c)) (d := fun j => Real.sqrt (mxs T n (subs S k x0 s0 j)))
    hL ha hb (by simp [ms_zero']) (fun j => ms_nonneg _ _)
    (fun j _ => by
      have e : (fun c => ∑ l ∈ range (j + 1), k * initProp S k x0 s0 l i c)
          = fun c => (∑ l ∈ range j, k * initProp S k x0 s0 l i c) + k * initProp S k x0 s0 j i c := by
        funext c; rw [Finset.sum_range_succ]
      simp only [e]
      exact ms_add_eq _ _)
    (fun j hj => by simp only [hd]; exact hm j hj i) (fun j hj => hc j hj i) J hJ
  simp only [hd] at hcl
  have e : (fun a => k * ∑ l ∈ range J, initProp S k x0 s0 l i a) = fun a => ∑ l ∈ range J, k * initProp S k x0 s0 l i a :=
    funext fun a => Finset.mul_sum _ _ _
  simp only [e]
  exact hcl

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
