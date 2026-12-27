import Equipartition

namespace Improved

-- A count-band bound using only conservation, pruning and k < m.
theorem count_band {B U h m l k c : Int}
    (hu : 0 < U) (hh : 0 ≤ h) (hk : k ≤ m)
    (hmin : B ≤ (l+1)*U) (hmax : k*(U-h) ≤ B)
    (hc : c ≤ k-l+1) :
    c*U ≤ 2*U + m*h := by
  have h₁ := Int.mul_le_mul_of_nonneg_right hc (by omega : 0 ≤ U)
  have h₂ := Int.mul_le_mul_of_nonneg_right hk hh
  simp only [Int.add_mul,Int.sub_mul,Int.one_mul,Int.mul_sub] at *
  omega

-- If c counts are possible and r is the maximum number of spans per count,
-- the aggregate size is at most 4m (and hence also the actual sum).
theorem linear_table_bound {U h m c r : Int}
    (hu : 0 < U) (_hh : 0 ≤ h) (hhu : h ≤ U)
    (hm : 0 ≤ m) (hr : 0 ≤ r) (hrm : r ≤ m)
    (hc : c*U ≤ 2*U+m*h) (hg : r*h ≤ U+h) :
    c*r ≤ 4*m := by
  have h₁ := Int.mul_le_mul_of_nonneg_right hc hr
  have h₂ := Int.mul_le_mul_of_nonneg_left hrm (by omega : 0 ≤ U)
  have h₃ := Int.mul_le_mul_of_nonneg_left hg hm
  have h₄ := Int.mul_le_mul_of_nonneg_left hhu hm
  have h₅ : U*(c*r) ≤ U*(4*m) := by
    calc
      U*(c*r) = (c*U)*r := by rw [← Int.mul_assoc,Int.mul_comm U c]
      _ ≤ (2*U+m*h)*r := h₁
      _ = 2*(U*r)+m*(r*h) := by
        rw [Int.add_mul,Int.mul_assoc,Int.mul_assoc,Int.mul_comm h r]
      _ ≤ 2*(U*m)+m*(U+h) := by omega
      _ ≤ U*(4*m) := by
        rw [Int.mul_add, Int.mul_comm m U, Int.mul_comm m h, ← Int.mul_assoc U 4 m, Int.mul_comm U 4,
            Int.mul_assoc]
        rw [Int.mul_comm m h, Int.mul_comm m U] at h₄
        omega
  exact Int.le_of_mul_le_mul_left h₅ hu

-- Piecewise quadratic-linear potential for all binary folds of a tree.
def potential (q s : Int) : Int :=
  if s ≤ q then s*s else 2*q*s-q*q

theorem fold_cost {q a b : Int} (_hq : 0 ≤ q) (ha : 0 ≤ a) (hb : 0 ≤ b) :
    min a q * min b q ≤ potential q (a+b)-potential q a-potential q b := by
  by_cases hab : a+b ≤ q
  · have haq : a ≤ q := by omega
    have hbq : b ≤ q := by omega
    simp only [potential,if_pos hab,if_pos haq,if_pos hbq,Int.min_eq_left haq,Int.min_eq_left hbq,
      Int.add_mul,Int.mul_add]
    rw [Int.mul_comm b a]
    have := Int.mul_nonneg ha hb
    omega
  · by_cases haq : a ≤ q <;> by_cases hbq : b ≤ q
    · simp only [potential,if_neg hab,if_pos haq,if_pos hbq,Int.min_eq_left haq,Int.min_eq_left hbq,
        Int.add_mul,Int.mul_add]
      let t := a+b-q
      have ht : 0 ≤ t := by dsimp [t]; omega
      have hta : t ≤ a := by dsimp [t]; omega
      have htb : t ≤ b := by dsimp [t]; omega
      have h₁ := Int.mul_le_mul_of_nonneg_right hta ht
      have h₂ := Int.mul_le_mul_of_nonneg_left htb ha
      have ht2 : t*t ≤ a*b := Int.le_trans h₁ h₂
      dsimp [t] at ht2
      simp only [Int.sub_mul,Int.mul_sub,Int.add_mul,Int.mul_add] at ht2
      rw [Int.mul_comm b a,Int.mul_comm q a,Int.mul_comm q b] at ht2
      rw [Int.mul_assoc 2 q a, Int.mul_assoc 2 q b, Int.mul_comm q a, Int.mul_comm q b]
      omega
    · have hqb : q ≤ b := by omega
      simp only [potential,if_neg hab,if_pos haq,if_neg hbq,Int.min_eq_left haq,Int.min_eq_right hqb,
        Int.mul_add]
      have h := Int.mul_le_mul_of_nonneg_left haq ha
      rw [Int.mul_comm a q] at h
      rw [Int.mul_comm a q, Int.mul_assoc 2 q a]
      omega
    · have hqa : q ≤ a := by omega
      simp only [potential,if_neg hab,if_neg haq,if_pos hbq,Int.min_eq_right hqa,Int.min_eq_left hbq,
        Int.mul_add]
      have h := Int.mul_le_mul_of_nonneg_left hbq hb
      rw [Int.mul_comm b q] at h
      rw [Int.mul_assoc 2 q b]
      omega
    · have hqa : q ≤ a := by omega
      have hqb : q ≤ b := by omega
      simp only [potential,if_neg hab,if_neg haq,if_neg hbq,Int.min_eq_right hqa,Int.min_eq_right hqb,
        Int.mul_add]
      omega

open Equipartition

-- Tests at or below U are the only tests needed to finish a partition.
def boundedEq (h U : Int) (S T : Weights) : Prop :=
  ∀ a, a+h ≤ U → (hits h S a ↔ hits h T a)

def nonnegative (S : Weights) : Prop := ∀ x, S x → 0 ≤ x

theorem bounded_symm {h U : Int} {S T : Weights}
    (he : boundedEq h U S T) : boundedEq h U T S :=
  fun a ha => (he a ha).symm

theorem bounded_sum {h U : Int} {S S' T T' : Weights}
    (p : boundedEq h U S S') (q : boundedEq h U T T')
    (ns : nonnegative S) (ns' : nonnegative S')
    (nt : nonnegative T) (nt' : nonnegative T') :
    boundedEq h U (sumset S T) (sumset S' T') := by
  have step : ∀ (A B C D : Weights), boundedEq h U A C → boundedEq h U B D →
      nonnegative B → nonnegative C →
      ∀ a, a+h ≤ U → hits h (sumset A B) a → hits h (sumset C D) a := by
    intro A B C D p q nb nc a hab ⟨z,⟨x,y,hx,hy,hz⟩,hl,hu⟩
    have hy0 := nb y hy
    obtain ⟨x',hx',hxl,hxu⟩ :=
      (p (a-y) (by omega)).mp ⟨x,hx,by omega,by omega⟩
    have hx0 := nc x' hx'
    obtain ⟨y',hy',hyl,hyu⟩ :=
      (q (a-x') (by omega)).mp ⟨y,hy,by omega,by omega⟩
    exact ⟨x'+y',⟨x',y',hx',hy',rfl⟩,by omega,by omega⟩
  intro a ha
  exact ⟨step S T S' T' p q nt ns' a ha,
    step S' T' S T (bounded_symm p) (bounded_symm q) nt' ns a ha⟩

def prune (U : Int) (ss : List Span) : List Span :=
  ss.filter (fun s => decide (s.lo ≤ U))

theorem prune_correct (h U : Int) (ss : List Span) :
    boundedEq h U (denote ss) (denote (prune U ss)) := by
  intro a ha
  constructor
  · rintro ⟨x,hx,hl,hu⟩
    obtain ⟨s,hs,hm⟩ := (denote_iff ss x).mp hx
    have hsl : s.lo ≤ U := by have := hm.1; omega
    exact ⟨x,(denote_iff _ _).mpr ⟨s,by simp [prune,hs,hsl],hm⟩,hl,hu⟩
  · rintro ⟨x,hx,hl,hu⟩
    obtain ⟨s,hs,hm⟩ := (denote_iff _ _).mp hx
    exact ⟨x,(denote_iff _ _).mpr ⟨s,by simp [prune] at hs; exact hs.1,hm⟩,hl,hu⟩

-- The starts of retained clusters all lie in [0,U]. This also bounds their
-- number independently of the conservation bound.
theorem cluster_cap {U h : Int} {a : Nat → Int} {r : Nat}
    (hu : 0 ≤ U) (hh : 0 ≤ h) (hs : separated h a r)
    (ha : ∀ i, i < r → 0 ≤ a i ∧ a i ≤ U) :
    (r : Int)*h ≤ U+h := by
  cases r with
  | zero => simp; omega
  | succ r =>
    have h₀ := ha 0 (by omega)
    have h₁ := ha r (by omega)
    have hg := separated_growth hs r (by omega)
    simp only [Int.ofNat_succ,Int.add_mul,Int.one_mul,Int.mul_add] at *
    omega

inductive Fold where
  | leaf
  | join (a b : Fold)
def size : Fold → Int
  | .leaf => 1
  | .join a b => size a + size b

def charge (q : Int) : Fold → Int
  | .leaf => 0
  | .join a b => charge q a + charge q b + min (size a) q * min (size b) q

theorem size_nonneg (t : Fold) : 0 ≤ size t := by
  induction t with
  | leaf => decide
  | join a b ia ib => simp only [size]; omega

theorem potential_upper {q s : Int} (hq : 0 ≤ q) (hs : 0 ≤ s) :
    potential q s ≤ 2*q*s := by
  unfold potential
  split
  · rename_i h
    have h₁ := Int.mul_le_mul_of_nonneg_right h hs
    have h₂ := Int.mul_nonneg hq hs
    rw [Int.mul_assoc]
    omega
  · have h := Int.mul_nonneg hq hq
    omega

theorem charge_potential (q : Int) (hq : 1 ≤ q) (t : Fold) :
    charge q t ≤ potential q (size t) := by
  induction t with
  | leaf => simp [charge,size,potential,if_pos hq]
  | join a b ia ib =>
    have hf := fold_cost (by omega : 0 ≤ q) (size_nonneg a) (size_nonneg b)
    simp only [charge,size]
    omega

theorem total_charge_bound (q : Int) (hq : 1 ≤ q) (t : Fold) :
    charge q t ≤ 2*q*size t :=
  Int.le_trans (charge_potential q hq t) (potential_upper (by omega) (size_nonneg t))

end Improved
