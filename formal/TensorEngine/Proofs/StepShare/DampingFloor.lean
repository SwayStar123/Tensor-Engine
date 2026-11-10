/- `damping_floor_limit`: with the damping on the same scale c_n as the Frobenius norm F_n, the damped ratio
   F_n / (F_n + ε c_n) is x / (x + ε) at x = F_n / c_n, so it converges with F_n / c_n. -/
import TensorEngine.Generated.StepShare

open Filter Topology

namespace TensorEngine
namespace StepShare

theorem damping_floor_limit : damping_floor_limit_identity := by
  refine ⟨?_, fun ε hε => ⟨?_, fun n => ?_⟩⟩
  · intro F c s ε hF hc hs hε hlim
    have key : (fun n => F n / (F n + ε * c n)) = fun n => F n / c n / (F n / c n + ε) := by
      funext n
      have := hc n
      field_simp
    have hT : Tendsto (fun n => F n / (F n + ε * c n)) atTop (𝓝 (s / (s + ε))) := by
      rw [key]
      exact hlim.div (hlim.add_const ε) (by linarith)
    refine ⟨hT, fun hs0 => ?_⟩
    have hlt : s / (s + 2 * ε) < s / (s + ε) := div_lt_div_of_pos_left hs0 (by linarith) (by linarith)
    exact hT.eventually (eventually_ge_nhds hlt)
  · simpa [one_div] using tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ)
  · have : (0 : ℝ) < (n : ℝ) + 1 := by positivity
    field_simp

end StepShare
end TensorEngine
