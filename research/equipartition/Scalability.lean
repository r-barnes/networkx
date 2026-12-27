import Improved
import FlowBounds

namespace Scalability
open Equipartition
open FlowBounds (addRoot total_addRoot)

theorem attainable_nonnegative {L U : Int} {t : FoldTree} {k : Nat} {x : Int}
    (h : Attain L U t k x) (hn : Additive.nonnegative t) :
    0 ≤ x ∧ x ≤ total t := by
  induction h with
  | leaf w => exact ⟨hn,by simp [total]⟩
  | @keep p c k j x y hp hc ip ic =>
    have ha := ip hn.1
    have hb := ic hn.2
    simp only [total]
    omega
  | @cut p c k j x y hp hc hl hu ip ic =>
    have ha := ip hn.1
    have hb := Additive.total_nonnegative c hn.2
    simp only [total]
    omega

-- If the entire subtree is lighter than L, it cannot contain a closed
-- component or be cut from its parent in a feasible partition.
theorem small_subtree {L U : Int} {t : FoldTree} {k : Nat} {x : Int}
    (h : Attain L U t k x) (hn : Additive.nonnegative t) (hs : total t < L) :
    k = 0 ∧ x = total t := by
  have hx := attainable_nonnegative h hn
  have hm := mass_bound h
  have hL : 0 < L := by have := Additive.total_nonnegative t hn; omega
  by_cases hk : k = 0
  · subst k
    simp at hm
    omega
  · have hmul := Int.mul_le_mul_of_nonneg_right (show (1:Int) ≤ (k:Int) by omega)
        (show 0 ≤ L by omega)
    simp at hmul
    omega

theorem uncut (L U : Int) (t : FoldTree) : Attain L U t 0 (total t) := by
  induction t with
  | leaf w => exact Attain.leaf w
  | attach p c ip ic => exact Attain.keep ip ic

theorem leaf_iff (L U w : Int) (k : Nat) (x : Int) :
    Attain L U (.leaf w) k x ↔ k = 0 ∧ x = w := by
  constructor
  · intro h; cases h; exact ⟨rfl,rfl⟩
  · rintro ⟨rfl,rfl⟩; exact Attain.leaf _

theorem addRoot_iff (L U d : Int) (t : FoldTree) (k : Nat) (x : Int) :
    Attain L U (addRoot d t) k (x+d) ↔ Attain L U t k x := by
  induction t generalizing k x with
  | leaf w =>
    simp only [addRoot,leaf_iff]
    omega
  | attach p c ip ic =>
    constructor
    · intro h
      change Attain L U (.attach (addRoot d p) c) k (x+d) at h
      rcases attach_iff.mp h with ⟨i,j,hk,a,b,ha,hb,hz⟩ |
          ⟨i,j,hk,ha,b,hb,hl,hu⟩
      · have he : a = (a-d)+d := by omega
        have hpa := (ip i (a-d)).mp (he ▸ ha)
        have hh := Attain.keep hpa hb
        rw [← hk] at hh
        have hz' : a-d+b = x := by omega
        rwa [hz'] at hh
      · have hh := Attain.cut ((ip i x).mp ha) hb hl (by omega)
        rwa [← hk] at hh
    · intro h
      rcases attach_iff.mp h with ⟨i,j,hk,a,b,ha,hb,hz⟩ |
          ⟨i,j,hk,ha,b,hb,hl,hu⟩
      · have hh := Attain.keep ((ip i a).mpr ha) hb
        rw [← hk] at hh
        have he : a+d+b = x+d := by omega
        rwa [he] at hh
      · have hh := Attain.cut ((ip i x).mpr ha) hb hl (by omega)
        rwa [← hk] at hh

theorem contract_small {L U : Int} (p c : FoldTree) (k : Nat) (x : Int)
    (hn : Additive.nonnegative c) (hs : total c < L) :
    Attain L U (.attach p c) k x ↔ Attain L U (addRoot (total c) p) k x := by
  constructor
  · intro h
    rcases attach_iff.mp h with ⟨i,j,hk,a,b,ha,hb,hz⟩ |
        ⟨i,j,hk,ha,b,hb,hl,hu⟩
    · obtain ⟨hj,hb'⟩ := small_subtree hb hn hs
      subst j
      subst b
      simp at hk
      subst k
      rw [hz]
      exact (addRoot_iff L U (total c) p i a).mpr ha
    · have := attainable_nonnegative hb hn
      omega
  · intro h
    have he : x = x-total c+total c := by omega
    have hp := (addRoot_iff L U (total c) p k (x-total c)).mp (he ▸ h)
    have hh := Attain.keep hp (uncut L U c)
    simp at hh
    exact hh

-- Global mass balance: if k closed components consume B-x, the remaining
-- q-k components must consume W-B+x. This proves the pruning inequalities.
theorem open_band {W B x L U : Int} {q k : Nat}
    (hl : ((q:Int)-k)*L ≤ W-B+x) (hu : W-B+x ≤ ((q:Int)-k)*U) :
    ((q:Int)-k)*L-(W-B) ≤ x ∧ x ≤ ((q:Int)-k)*U-(W-B) := by omega

-- A query of width >= h that hits a span contains a width-h query hitting
-- that span. Thus window equivalence extends to every wider query.
theorem wide_hits {h l u : Int} {S T : Weights}
    (hh : 0 ≤ h) (hw : h ≤ u-l) (he : WEq h S T) :
    (∃ x, S x ∧ l ≤ x ∧ x ≤ u) ↔ (∃ x, T x ∧ l ≤ x ∧ x ≤ u) := by
  have step : ∀ (A B : Weights), WEq h A B →
      (∃ x, A x ∧ l ≤ x ∧ x ≤ u) → ∃ x, B x ∧ l ≤ x ∧ x ≤ u := by
    intro A B hab ⟨x,hx,hxl,hxu⟩
    let a := max l (x-h)
    have ha : hits h A a := ⟨x,hx,by dsimp [a]; omega,by dsimp [a]; omega⟩
    obtain ⟨y,hy,hyl,hyu⟩ := (hab a).mp ha
    exact ⟨y,hy,by dsimp [a] at *; omega,by dsimp [a] at *; omega⟩
  exact ⟨step S T he,step T S (weq_symm he)⟩

-- For a keep transition, find a parent mass in a widened query then
-- retrieve a child mass in a translated query of the original width.
theorem keep_query {h l u b c : Int} {P C R : Weights}
    (hh : 0 ≤ h) (hw : h ≤ u-l) (hbc : b ≤ c)
    (hc : WEq h C R) (hr : ∀ y, span b c y → R y)
    (hp : ∃ x, P x ∧ l-c ≤ x ∧ x ≤ u-b) :
    ∃ x y, P x ∧ C y ∧ l ≤ x+y ∧ x+y ≤ u := by
  obtain ⟨x,hx,hxl,hxu⟩ := hp
  have hi : ∃ y, R y ∧ l-x ≤ y ∧ y ≤ u-x := by
    refine ⟨max b (l-x),hr _ ⟨by omega,by omega⟩,by omega,by omega⟩
  obtain ⟨y,hy,hyl,hyu⟩ := (wide_hits hh (by omega) hc).mpr hi
  exact ⟨x,y,hx,hy,by omega,by omega⟩

-- If a min-max optimum M is at least twice the mean A, then
-- optimizing maximum absolute deviation is exactly the min-max problem.
theorem heavy_minmax_upper {M A x : Int} (h : 2*A ≤ M)
    (hx : 0 ≤ x) (hu : x ≤ M) :
    max (x-A) (A-x) ≤ M-A := by omega

theorem heavy_minmax_lower {M A x : Int} (h : M ≤ x) :
    M-A ≤ max (x-A) (A-x) := by omega

-- After scaling node weights by q, candidate deviations occupy only
-- two residue classes, so skipping other lattice points is exact.
theorem deviation_residue (q x A : Int) :
    (max (q*x-A) (A-q*x)) % q = A % q ∨
    (max (q*x-A) (A-q*x)) % q = (-A) % q := by
  by_cases h : q*x-A ≤ A-q*x
  · left
    rw [Int.max_eq_right h,Int.sub_emod,Int.mul_emod_right,Int.sub_zero,Int.emod_emod]
  · right
    rw [Int.max_eq_left (by omega),Int.sub_emod,Int.mul_emod_right]
    have he := Int.sub_emod 0 A q
    simp at he
    simpa using he.symm

end Scalability
