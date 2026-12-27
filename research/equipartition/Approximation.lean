import Scalability
import IntegerRange

namespace Approximation
open Equipartition
open FlowBounds (addRoot total_addRoot)

-- Integer grid spacing d; rational spacings reduce to this by scaling.
def residual (d B : Int) : Int := B % d

theorem residual_bounds {d B : Int} (hd : 0 < d) :
    0 ≤ residual d B ∧ residual d B < d := by
  exact ⟨Int.emod_nonneg _ (by omega),Int.emod_lt_of_pos _ hd⟩

def carry (d a b : Int) : Int := (a+b)/d-a/d-b/d

theorem carry_identity (d a b : Int) :
    d*carry d a b = residual d a+residual d b-residual d (a+b) := by
  have ha := Int.emod_add_ediv a d
  have hb := Int.emod_add_ediv b d
  have hc := Int.emod_add_ediv (a+b) d
  simp only [carry,residual,Int.mul_sub]
  omega

theorem carry_nonnegative {d a b : Int} (hd : 0 < d) : 0 ≤ carry d a b := by
  have h := carry_identity d a b
  have ha := residual_bounds (B:=a) hd
  have hb := residual_bounds (B:=b) hd
  have hc := residual_bounds (B:=a+b) hd
  by_cases hn : 0 ≤ carry d a b
  · exact hn
  · have hm := Int.mul_le_mul_of_nonneg_left (show carry d a b ≤ -1 by omega)
        (show 0 ≤ d by omega)
    simp at hm
    omega

def roundTree (d : Int) : FoldTree → FoldTree
  | .leaf w => .leaf (w/d)
  | .attach p c =>
      .attach (addRoot (carry d (total p) (total c)) (roundTree d p)) (roundTree d c)

theorem rounded_total (d : Int) (t : FoldTree) : total (roundTree d t) = total t/d := by
  induction t with
  | leaf w => rfl
  | attach p c ip ic =>
    simp [roundTree,total,total_addRoot,ip,ic,carry]
    omega

theorem rounded_nonnegative {d : Int} (hd : 0 < d) (t : FoldTree)
    (hn : Additive.nonnegative t) : Additive.nonnegative (roundTree d t) := by
  induction t with
  | leaf w => exact Int.ediv_nonneg hn (by omega)
  | attach p c ip ic =>
    exact ⟨FlowBounds.addRoot_nonnegative _ (carry_nonnegative hd) _ (ip hn.1),ic hn.2⟩

-- Paired cut/keep semantics. x,y are original and rounded open masses;
-- e is the sum of absolute errors of all already closed component masses.
inductive Pair (d : Int) : FoldTree → Nat → Int → Int → Int → Prop where
  | leaf (w : Int) : Pair d (.leaf w) 0 w (w/d) 0
  | keep {p c k j x y a b e f} :
      Pair d p k x y e → Pair d c j a b f →
      Pair d (.attach p c) (k+j) (x+a)
        (y+b+carry d (total p) (total c)) (e+f)
  | cut {p c k j x y a b e f} :
      Pair d p k x y e → Pair d c j a b f →
      Pair d (.attach p c) (k+j+1) x
        (y+carry d (total p) (total c)) (e+f+max (d*b-a) (a-d*b))

def adjusted (d B x y : Int) : Int := d*y-x+residual d B

-- Each cut contributes at most two residuals to the global error budget,
-- independent of the number of vertices or absolute weight magnitude.
theorem pair_bound {d : Int} (hd : 0 < d) {t : FoldTree}
    {k : Nat} {x y e : Int} (h : Pair d t k x y e) :
    0 ≤ adjusted d (total t) x y ∧
    e+adjusted d (total t) x y ≤ 2*(k:Int)*d := by
  induction h with
  | leaf w =>
    have h := Int.emod_add_ediv w d
    simp only [adjusted,total,residual,Int.ofNat_zero,Int.mul_zero,Int.zero_mul,Int.zero_add]
    omega
  | @keep p c k j x y a b e f hp hc ip ic =>
    have hcarry := carry_identity d (total p) (total c)
    simp only [adjusted,total,Int.mul_add,Int.ofNat_add,Int.add_mul] at *
    rw [Int.mul_comm d] at hcarry -- normalize below
    rw [Int.mul_comm (carry d (total p) (total c)) d] at hcarry
    omega
  | @cut p c k j x y a b e f hp hc ip ic =>
    have hcarry := carry_identity d (total p) (total c)
    have hc := residual_bounds (B:=total c) hd
    simp only [adjusted,total,Int.mul_add,Int.ofNat_add,Int.ofNat_one,Int.add_mul,Int.mul_one] at *
    omega

theorem partition_error {d : Int} (hd : 0 < d) {t : FoldTree}
    {k : Nat} {x y e : Int} (h : Pair d t k x y e) :
    e+max (d*y-x) (x-d*y) ≤ (2*(k:Int)+1)*d := by
  have hb := pair_bound hd h
  have hr := residual_bounds (B:=total t) hd
  simp only [adjusted,Int.add_mul,Int.one_mul] at *
  omega

-- Range branch-and-bound: every candidate window inside an enclosing
-- infeasible window can be discarded.
theorem range_interval_prune {q : Nat} (hq : 0 < q) (t : FoldTree)
    {a b l r : Int} (ha : a ≤ l) (hb : l ≤ b) (hr : 0 ≤ r)
    (h : feasible a (b+r) q t = false) :
    feasible l (l+r) q t = false :=
  IntegerRange.skip_infeasible hq t (by omega) ha (by omega) h

-- Approximation transfer for L1, given the two rounding error bounds.
theorem l1_transfer {opt result roundedOpt roundedResult err : Int}
    (h₁ : result ≤ roundedResult+err) (h₂ : roundedResult ≤ roundedOpt)
    (h₃ : roundedOpt ≤ opt+err) : result ≤ opt+2*err := by omega

-- Round a candidate lower endpoint down to a grid. The old upper
-- endpoint remains feasible, increasing the range by less than one step.
theorem grid_lower {l base step : Int} (hs : 0 < step) (hb : base ≤ l) :
    let g := base + step*((l-base)/step)
    base ≤ g ∧ g ≤ l ∧ l-g < step := by
  have h := Int.emod_add_ediv (l-base) step
  have hr := Int.emod_nonneg (l-base) (by omega : step ≠ 0)
  have hlt := Int.emod_lt_of_pos (l-base) hs
  have hq := Int.ediv_nonneg (show 0 ≤ l-base by omega) (by omega : 0 ≤ step)
  have hm := Int.mul_nonneg (show 0 ≤ step by omega) hq
  dsimp
  omega

theorem grid_window {q : Nat} (hq : 0 < q) (t : FoldTree)
    {l u base step : Int} (hs : 0 < step) (hb : base ≤ l) (hlu : l ≤ u)
    (hf : feasible l u q t = true) :
    let g := base + step*((l-base)/step)
    feasible g u q t = true ∧ u-g < u-l+step := by
  have hg := grid_lower hs hb
  exact ⟨IntegerRange.window_mono hq t hlu hg.2.1 (by omega) hf,by omega⟩

-- Multiplicative transfer after L2 norm approximation, written with fixed
-- integer numerator E/denominator N for epsilon in (0,1].
-- (1+epsilon/3)^2 <= 1+epsilon.
theorem square_factor {E N : Int} (he : 0 ≤ E) (hn : E ≤ N) :
    (3*N+E)*(3*N+E) ≤ 9*N*(N+E) := by
  have h := Int.mul_le_mul_of_nonneg_left hn he
  have h' := Int.mul_nonneg he (show 0 ≤ N by omega)
  simp only [Int.add_mul,Int.mul_add]
  -- normalize products
  rw [Int.mul_assoc 3 N E, Int.mul_comm E (3*N), Int.mul_assoc 3 N E]
  rw [Int.mul_assoc 9 N E]
  have hh : 3*N*(3*N) = 9*N*N := by
    rw [Int.mul_assoc 3 N (3*N),Int.mul_comm N (3*N),← Int.mul_assoc,← Int.mul_assoc]
    rfl
  rw [hh]; rw [Int.mul_comm E N] at h h'
  omega

end Approximation
