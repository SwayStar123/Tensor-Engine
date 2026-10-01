import Mathlib

lemma key (ε x y : ℝ) (hε : 0 < ε) :
    ε * |x * (|y| + ε) - (|x| + ε) * y| ≤ |x - y| * ((|x| + ε) * (|y| + ε)) := by
  rcases abs_cases x with ⟨ha, hx⟩ | ⟨ha, hx⟩ <;> rcases abs_cases y with ⟨hb, hy⟩ | ⟨hb, hy⟩ <;>
    rw [ha, hb] <;>
    rcases abs_cases (x - y) with ⟨hc, _⟩ | ⟨hc, _⟩ <;> rw [hc] <;>
    [rcases abs_cases (x * (y + ε) - (x + ε) * y) with ⟨hd, _⟩ | ⟨hd, _⟩;
     rcases abs_cases (x * (y + ε) - (x + ε) * y) with ⟨hd, _⟩ | ⟨hd, _⟩;
     rcases abs_cases (x * (-y + ε) - (x + ε) * y) with ⟨hd, _⟩ | ⟨hd, _⟩;
     rcases abs_cases (x * (-y + ε) - (x + ε) * y) with ⟨hd, _⟩ | ⟨hd, _⟩;
     rcases abs_cases (x * (y + ε) - (-x + ε) * y) with ⟨hd, _⟩ | ⟨hd, _⟩;
     rcases abs_cases (x * (y + ε) - (-x + ε) * y) with ⟨hd, _⟩ | ⟨hd, _⟩;
     rcases abs_cases (x * (-y + ε) - (-x + ε) * y) with ⟨hd, _⟩ | ⟨hd, _⟩;
     rcases abs_cases (x * (-y + ε) - (-x + ε) * y) with ⟨hd, _⟩ | ⟨hd, _⟩] <;>
    rw [hd] <;> nlinarith [mul_nonneg (mul_nonneg hε.le hε.le) hε.le, mul_pos hε hε, sq_nonneg (x - y), sq_nonneg (x + y),
      mul_self_nonneg x, mul_self_nonneg y]
