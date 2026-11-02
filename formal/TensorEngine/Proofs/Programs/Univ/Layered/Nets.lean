/- Feed-forward networks on a batch are layered programs (task 41), with a general input Gram. The program has d input
   maps (matrices 0..d-1, each applied to the constant vector, so g^{0,j} = σ U_j 1/√n), then L hidden matrices, each
   used once per input of a batch of B. The input x_b ∈ ℝ^d enters inside the first nonlinearity as the linear map
   Σ_j x_{bj} g^{0,j}, so the batch has an arbitrary input Gram. `batchMlpPhi` is the depth-L MLP on top and
   `streamPhi` the residual-stream network x^{l,b} = x^{l-1,b} + act(h^{l,b}); both are `Layered`. -/
import TensorEngine.Proofs.Programs.Univ.Backprop.Defs
import TensorEngine.Proofs.Programs.Univ.Layered.Defs

noncomputable section

namespace TensorEngine.Programs.Univ

/-- The position (in the order of matrices) of instruction k: the input map k for k < d, else its layer d + (k - d)/B. -/
def netPos (d B k : ℕ) : ℕ := if k < d then k else d + (k - d) / B

lemma netPos_lt {d L B k : ℕ} (hk : k < d + L * B) : netPos d B k < d + L := by
  unfold netPos
  split_ifs with h
  · omega
  · have := Nat.div_lt_of_lt_mul (m := k - d) (n := B) (k := L) (by rw [Nat.mul_comm]; omega)
    omega

/-- The matrix of instruction k: input map k for k < d, then layer (k - d)/B of the batch blocks. -/
def netMat (d L B : ℕ) [NeZero (d + L)] (k : ℕ) : Fin (d + L) := Fin.ofNat (d + L) (netPos d B k)

lemma netMat_lt {d L B s k : ℕ} [NeZero (d + L)] (hs : s < d + L * B) (hk : k < d + L * B) :
    netMat d L B s < netMat d L B k ↔ netPos d B s < netPos d B k := by
  simp [netMat, Fin.lt_def, Nat.mod_eq_of_lt (netPos_lt hs), Nat.mod_eq_of_lt (netPos_lt hk)]

/-- A net program is layered when the nonlinearity of instruction k reads only instructions of earlier matrices. -/
theorem layered_net {d L B : ℕ} [NeZero (d + L)] (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)
    (hφ : ∀ k < d + L * B, ∀ u u' : Fin k → ℝ, (∀ s, netPos d B s < netPos d B k → rd u s = rd u' s) →
      φ k u = φ k u') :
    Layered (netMat d L B) φ (d + L * B) := fun k hk u u' h => by
  refine hφ k hk u u' fun s hs => ?_
  by_cases hsk : s < k
  · simp [rd, hsk, h ⟨s, hsk⟩ ((netMat_lt (hsk.trans hk) hk).2 hs)]
  · simp [rd, hsk]

/-- The embedding of the batch input x_b: the linear map Σ_j x_{bj} g^{0,j} of the input-map G-vars. -/
def embed (d : ℕ) (x : Fin d → ℝ) {k : ℕ} (u : Fin k → ℝ) : ℝ := ∑ j : Fin d, x j * rd u j

lemma embed_congr {d : ℕ} (x : Fin d → ℝ) {k : ℕ} {u u' : Fin k → ℝ} (h : ∀ j : Fin d, rd u j = rd u' j) :
    embed d x u = embed d x u' :=
  Finset.sum_congr rfl fun j _ => by rw [h j]

/-- Reading the input maps is reading earlier matrices: position j < d is below that of any layer instruction. -/
lemma netPos_input_lt {d B k : ℕ} (hk : d ≤ k) {j : ℕ} (hj : j < d) : netPos d B j < netPos d B k := by
  have := Nat.zero_le ((k - d) / B)
  simp only [netPos, hj, not_lt.2 hk, ite_true, ite_false]
  omega

/-- The depth-L MLP on a batch of B inputs x_b. Instruction k < d is the input map (φ = 1); use (l, b) = instruction
    d + lB + b of layer matrix l, fed `act` of the first-layer pre-activation Σ_j x_{bj} g^{0,j} for l = 0, else `act`
    of the output of use (l - 1, b). -/
def batchMlpPhi (d B : ℕ) (x : ℕ → Fin d → ℝ) (act : ℝ → ℝ) (k : ℕ) (u : Fin k → ℝ) : ℝ :=
  if k < d then 1 else if k - d < B then act (embed d (x (k - d)) u) else act (rd u (k - B))

theorem layered_batchMlp {d L B : ℕ} [NeZero (d + L)] (act : ℝ → ℝ) (x : ℕ → Fin d → ℝ) :
    Layered (netMat d L B) (batchMlpPhi d B x act) (d + L * B) := by
  refine layered_net _ fun k hk u u' h => ?_
  unfold batchMlpPhi
  split_ifs with h1 h2
  · rfl
  · exact congrArg act (embed_congr _ fun j => h j (netPos_input_lt (not_lt.1 h1) j.isLt))
  · have hB : 0 < B := Nat.pos_of_ne_zero fun h0 => by simp [h0] at hk; omega
    have : netPos d B (k - B) < netPos d B k := by
      simp only [netPos, show ¬k - B < d by omega, h1, ite_false]
      have := Nat.add_div_right (k - d - B) hB
      rw [show k - d - B + B = k - d by omega] at this
      rw [show k - B - d = k - d - B by omega]
      omega
    rw [h _ this]

/-- The residual-stream network on a batch of B inputs: the input of use (l, b) is the stream
    x^{l-1,b} = Σ_j x_{bj} g^{0,j} + Σ_{l' < l} `act` of the output of use (l', b). -/
def streamPhi (d B : ℕ) (x : ℕ → Fin d → ℝ) (act : ℝ → ℝ) (k : ℕ) (u : Fin k → ℝ) : ℝ :=
  if k < d then 1
  else embed d (x ((k - d) % B)) u + ∑ l ∈ Finset.range ((k - d) / B), act (rd u (d + l * B + (k - d) % B))

theorem layered_stream {d L B : ℕ} [NeZero (d + L)] (act : ℝ → ℝ) (x : ℕ → Fin d → ℝ) :
    Layered (netMat d L B) (streamPhi d B x act) (d + L * B) := by
  refine layered_net _ fun k _ u u' h => ?_
  unfold streamPhi
  split_ifs with h1
  · rfl
  · refine congrArg₂ _ (embed_congr _ fun j => h j (netPos_input_lt (not_lt.1 h1) j.isLt))
      (Finset.sum_congr rfl fun l hl => congrArg act (h _ ?_))
    have hB : 0 < B := Nat.pos_of_ne_zero fun h0 => by simp [h0] at hl
    have hl := Finset.mem_range.1 hl
    have hr : (k - d) % B < B := Nat.mod_lt _ hB
    have hs : (l * B + (k - d) % B) / B = l := by
      rw [Nat.mul_comm, Nat.mul_add_div hB, Nat.div_eq_of_lt hr, add_zero]
    simp only [netPos, show ¬d + l * B + (k - d) % B < d by omega, h1, ite_false]
    rw [show d + l * B + (k - d) % B - d = l * B + (k - d) % B by omega, hs]
    omega

end TensorEngine.Programs.Univ
