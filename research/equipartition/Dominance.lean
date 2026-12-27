import Approximation

namespace Dominance

-- L1 can be optimized by summing only positive deviations, since the
-- total signed deviation of a partition is zero.
theorem overflow_identity (d : Int) :
    max d (-d) = 2*max 0 d-d := by omega

theorem l1_dominance {c a x y t : Int}
    (h₁ : c ≤ a) (h₂ : c+x ≤ a+y) :
    c+max 0 (x+t) ≤ a+max 0 (y+t) := by omega

-- Squared loss has a common quadratic term in any future extension t.
-- Its remaining dependence on an open state is an affine function of t.
theorem squared_line (c d q t : Int) :
    c+(d+q*t)*(d+q*t) =
    (q*t)*(q*t)+(2*q*d)*t+(c+d*d) := by
  simp only [Int.add_mul,Int.mul_add]
  have h₁ : d*(q*t) = (q*d)*t := by
    rw [← Int.mul_assoc,Int.mul_comm d q]
  have h₂ : q*t*d = (q*d)*t := by
    rw [Int.mul_assoc,Int.mul_comm t d,← Int.mul_assoc]
  rw [h₁,h₂,Int.mul_assoc 2 q d,Int.mul_assoc 2 (q*d) t]
  omega

theorem squared_dominance {c a d e q t : Int}
    (h : (2*q*d)*t+(c+d*d) ≤ (2*q*e)*t+(a+e*e)) :
    c+(d+q*t)*(d+q*t) ≤ a+(e+q*t)*(e+q*t) := by
  rw [squared_line,squared_line]
  omega

-- For two distinct slopes, once the smaller slope is no worse at time
-- t0, it remains no worse at every later time.
theorem line_crossing {m n a b t0 t : Int} (hm : n ≤ m) (ht : t0 ≤ t)
    (h : n*t0+b ≤ m*t0+a) : n*t+b ≤ m*t+a := by
  have h' := Int.mul_le_mul_of_nonneg_right hm (show 0 ≤ t-t0 by omega)
  simp only [Int.mul_sub] at h'
  omega

-- The symmetric statement for the higher slope and earlier times.
theorem line_before {m n a b t0 t : Int} (hm : n ≤ m) (ht : t ≤ t0)
    (h : m*t0+a ≤ n*t0+b) : m*t+a ≤ n*t+b := by
  have h' := Int.mul_le_mul_of_nonneg_right hm (show 0 ≤ t0-t by omega)
  simp only [Int.mul_sub] at h'
  omega
end Dominance
