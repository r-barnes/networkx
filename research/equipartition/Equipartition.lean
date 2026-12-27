import Std

namespace Equipartition

abbrev Weights := Int → Prop
def span (l u : Int) : Weights := fun x => l ≤ x ∧ x ≤ u
def hits (h : Int) (S : Weights) (a : Int) : Prop :=
  ∃ x, S x ∧ a ≤ x ∧ x ≤ a + h
def WEq (h : Int) (S T : Weights) : Prop :=
  ∀ a, hits h S a ↔ hits h T a
def union (S T : Weights) : Weights := fun x => S x ∨ T x
def sumset (S T : Weights) : Weights :=
  fun z => ∃ x y, S x ∧ T y ∧ z = x + y

theorem weq_refl (h : Int) (S : Weights) : WEq h S S := fun _ => Iff.rfl

theorem weq_trans {h : Int} {S T V : Weights} (p : WEq h S T)
    (q : WEq h T V) : WEq h S V := fun a => (p a).trans (q a)

theorem weq_symm {h : Int} {S T : Weights} (p : WEq h S T) :
    WEq h T S := fun a => (p a).symm

theorem union_congr {h : Int} {S S' T T' : Weights}
    (p : WEq h S S') (q : WEq h T T') :
    WEq h (union S T) (union S' T') := by
  have step : ∀ (A B C D : Weights), WEq h A C → WEq h B D →
      ∀ a, hits h (union A B) a → hits h (union C D) a := by
    intro A B C D p q a H
    obtain ⟨x, hx, ha, hb⟩ := H
    rcases hx with hx | hx
    · obtain ⟨y, hy, hc, hd⟩ := (p a).mp ⟨x,hx,ha,hb⟩
      exact ⟨y, Or.inl hy,hc,hd⟩
    · obtain ⟨y, hy, hc, hd⟩ := (q a).mp ⟨x,hx,ha,hb⟩
      exact ⟨y, Or.inr hy,hc,hd⟩
  intro a
  exact ⟨step S T S' T' p q a, step S' T' S T (weq_symm p) (weq_symm q) a⟩

-- Shift the query by one summand, then the other: no rounding.
theorem sum_congr {h : Int} {S S' T T' : Weights}
    (p : WEq h S S') (q : WEq h T T') :
    WEq h (sumset S T) (sumset S' T') := by
  have step : ∀ (A B C D : Weights), WEq h A C → WEq h B D →
      ∀ a, hits h (sumset A B) a → hits h (sumset C D) a := by
    intro A B C D p q a H
    obtain ⟨z, ⟨x,y,hx,hy,hz⟩, hl,hu⟩ := H
    obtain ⟨x', hx', hxl, hxu⟩ := (p (a-y)).mp ⟨x,hx,by omega,by omega⟩
    obtain ⟨y', hy', hyl, hyu⟩ := (q (a-x')).mp ⟨y,hy,by omega,by omega⟩
    exact ⟨x'+y', ⟨x',y',hx',hy',rfl⟩,by omega,by omega⟩
  intro a
  exact ⟨step S T S' T' p q a,step S' T' S T (weq_symm p) (weq_symm q) a⟩

theorem span_hits {h a l u : Int} (hh : 0 ≤ h) (hl : l ≤ u) :
    hits h (span l u) a ↔ a ≤ u ∧ l ≤ a+h := by
  constructor
  · rintro ⟨x, ⟨hx,hy⟩, ha,hb⟩
    omega
  · rintro ⟨ha,hb⟩
    by_cases hc : a ≤ l
    · exact ⟨l,⟨by omega,hl⟩,hc,hb⟩
    · exact ⟨a,⟨by omega,ha⟩,by omega,by omega⟩

-- Two spans whose gap is no larger than the query width can be merged.
theorem merge_spans {h l u l' u' : Int} (hh : 0 ≤ h)
    (h₁ : l ≤ u) (h₂ : l' ≤ u') (hs : l ≤ l') (hg : l' ≤ u+h) :
    WEq h (union (span l u) (span l' u')) (span l (max u u')) := by
  intro a
  have hu : l ≤ max u u' := by omega
  rw [span_hits hh hu]
  constructor
  · rintro ⟨x, hx, ha,hb⟩
    rcases hx with hx | hx
    · obtain ⟨hx,hy⟩ := hx
      omega
    · obtain ⟨hx,hy⟩ := hx
      omega
  · rintro ⟨ha,hb⟩
    by_cases hc : a ≤ u
    · obtain ⟨x,hx,hy,hz⟩ := (span_hits hh h₁).mpr ⟨hc,hb⟩
      exact ⟨x,Or.inl hx,hy,hz⟩
    · have hd : a ≤ u' := by omega
      have he : l' ≤ a+h := by omega
      obtain ⟨x,hx,hy,hz⟩ := (span_hits hh h₂).mpr ⟨hd,he⟩
      exact ⟨x,Or.inr hx,hy,hz⟩

theorem span_sum {l u l' u' : Int} (h₁ : l ≤ u) (h₂ : l' ≤ u') (z : Int) :
    sumset (span l u) (span l' u') z ↔ span (l+l') (u+u') z := by
  constructor
  · rintro ⟨x,y,⟨hx,hy⟩,⟨ha,hb⟩,hz⟩
    exact ⟨by omega,by omega⟩
  · rintro ⟨ha,hb⟩
    by_cases hc : z-u' ≤ l
    · exact ⟨l,z-l,⟨by omega,h₁⟩,⟨by omega,by omega⟩,by omega⟩
    · exact ⟨z-u',u',⟨by omega,by omega⟩,⟨h₂,by omega⟩,by omega⟩

-- A rooted tree can be built by starting each node and attaching its child
-- trees one by one. Each attach introduces precisely one edge.
inductive FoldTree where
  | leaf (w : Int)
  | attach (parent child : FoldTree)
  deriving Repr

def total : FoldTree → Int
  | .leaf w => w
  | .attach p c => total p + total c

-- An edge cut closes the child's open component; keeping the edge joins it.
inductive Attain (L U : Int) : FoldTree → Nat → Int → Prop where
  | leaf (w : Int) : Attain L U (.leaf w) 0 w
  | keep {p c k j x y} : Attain L U p k x → Attain L U c j y →
      Attain L U (.attach p c) (k+j) (x+y)
  | cut {p c k j x y} : Attain L U p k x → Attain L U c j y →
      L ≤ y → y ≤ U → Attain L U (.attach p c) (k+j+1) x

-- Mass conservation bounds each state independent of the deviation's magnitude.
theorem mass_bound {L U : Int} {t : FoldTree} {k : Nat} {x : Int}
    (p : Attain L U t k x) :
    total t - (k : Int)*U ≤ x ∧ x ≤ total t - (k : Int)*L := by
  induction p with
  | leaf w => simp [total]
  | @keep p c k j x y hp hc ip ic =>
    simp only [total, Int.ofNat_add, Int.add_mul]
    omega
  | @cut p c k j x y hp hc hl hu ip ic =>
    simp only [total, Int.ofNat_add, Int.add_mul, Int.ofNat_one, Int.one_mul]
    omega

-- Zero-width states have at most one attainable weight.
theorem zero_width {L : Int} {t : FoldTree} {k : Nat} {x y : Int}
    (px : Attain L L t k x) (py : Attain L L t k y) : x = y := by
  have hx := mass_bound px
  have hy := mass_bound py
  omega

-- A sequence of representatives from distinct clusters, each gap > h.
def separated (h : Int) (a : Nat → Int) (r : Nat) : Prop :=
  ∀ i, i+1 < r → a i + h < a (i+1)

theorem separated_growth {h : Int} {a : Nat → Int} {r : Nat}
    (hs : separated h a r) (i : Nat) (hi : i < r) :
    a 0 + (i : Int)*(h+1) ≤ a i := by
  induction i with
  | zero => simp
  | succ i ih =>
    have hstep := hs i (by omega)
    have hprev := ih (by omega)
    simp only [Int.ofNat_succ, Int.add_mul, Int.one_mul] at *
    omega

-- If each representative lies in the mass-conservation band, then there
-- are at most max(1,k) clusters. This is the key polynomial bound.
theorem cluster_bound {L U B : Int} {k r : Nat} {a : Nat → Int}
    (hw : L < U) (hs : separated (U-L) a r)
    (hb : ∀ i, i < r → B-(k : Int)*U ≤ a i ∧ a i ≤ B-(k : Int)*L) :
    r ≤ max 1 k := by
  by_cases hn : r ≤ max 1 k
  · exact hn
  exfalso
  have hkr : k < r := by omega
  have hkpos : (0 : Nat) < k ∨ k = 0 := by omega
  have h0 := hb 0 (by omega)
  have hk := hb k hkr
  have hg := separated_growth hs k hkr
  rw [Int.mul_add, Int.mul_sub, Int.mul_one] at hg
  rcases hkpos with hkpos | hkzero
  · omega
  · subst k
    have h1 := hb 1 (by omega)
    have hstep := hs 0 (by omega)
    simp at hstep
    simp at h0 h1
    omega

-- The uncompressed child-fold recurrence, parameterized by input states.
def foldStep (L U : Int) (P C : Nat → Weights) (k : Nat) : Weights :=
  fun z =>
    (∃ i j, k = i+j ∧ sumset (P i) (C j) z) ∨
    (∃ i j, k = i+j+1 ∧ P i z ∧ hits (U-L) (C j) L)

theorem attach_iff {L U : Int} {p c : FoldTree} {k : Nat} {z : Int} :
    Attain L U (.attach p c) k z ↔
      foldStep L U (Attain L U p) (Attain L U c) k z := by
  constructor
  · intro H
    cases H with
    | @keep _ _ i j x y hp hc =>
      exact Or.inl ⟨i,j,rfl,x,y,hp,hc,rfl⟩
    | @cut _ _ i j x y hp hc hl hu =>
      exact Or.inr ⟨i,j,rfl,hp,y,hc,hl,by omega⟩
  · intro H
    rcases H with ⟨i,j,hk,x,y,hp,hc,hz⟩ | ⟨i,j,hk,hp,y,hc,hl,hu⟩
    · subst k
      subst z
      exact Attain.keep hp hc
    · subst k
      exact Attain.cut hp hc hl (by omega)

theorem foldStep_congr {L U : Int} {P C P' C' : Nat → Weights}
    (hp : ∀ k, WEq (U-L) (P k) (P' k))
    (hc : ∀ k, WEq (U-L) (C k) (C' k)) (k : Nat) :
    WEq (U-L) (foldStep L U P C k) (foldStep L U P' C' k) := by
  have step : ∀ (P C P' C' : Nat → Weights),
      (∀ k, WEq (U-L) (P k) (P' k)) →
      (∀ k, WEq (U-L) (C k) (C' k)) →
      ∀ a, hits (U-L) (foldStep L U P C k) a →
        hits (U-L) (foldStep L U P' C' k) a := by
    intro P C P' C' hp hc a H
    obtain ⟨z,hz,hl,hu⟩ := H
    rcases hz with ⟨i,j,hk,hz⟩ | ⟨i,j,hk,hz,hy⟩
    · obtain ⟨z',hz',hl',hu'⟩ :=
        (sum_congr (hp i) (hc j) a).mp ⟨z,hz,hl,hu⟩
      exact ⟨z',Or.inl ⟨i,j,hk,hz'⟩,hl',hu'⟩
    · obtain ⟨z',hz',hl',hu'⟩ := (hp i a).mp ⟨z,hz,hl,hu⟩
      exact ⟨z',Or.inr ⟨i,j,hk,hz',(hc j L).mp hy⟩,hl',hu'⟩
  intro a
  exact ⟨step P C P' C' hp hc a,
    step P' C' P C (fun k => weq_symm (hp k)) (fun k => weq_symm (hc k)) a⟩

-- Any representation built by the proven local transitions and exact window
-- compression is correct at every count and every subtree.
theorem dp_correct {L U : Int} (R : FoldTree → Nat → Weights)
    (base : ∀ w k, WEq (U-L) (Attain L U (.leaf w) k) (R (.leaf w) k))
    (merge : ∀ p c k, WEq (U-L) (foldStep L U (R p) (R c) k)
      (R (.attach p c) k)) (t : FoldTree) (k : Nat) :
    WEq (U-L) (Attain L U t k) (R t k) := by
  induction t generalizing k with
  | leaf w => exact base w k
  | attach p c ip ic =>
    have h : WEq (U-L) (Attain L U (.attach p c) k)
        (foldStep L U (Attain L U p) (Attain L U c) k) := by
      intro a
      constructor
      · rintro ⟨x,hx,hl,hu⟩
        exact ⟨x,attach_iff.mp hx,hl,hu⟩
      · rintro ⟨x,hx,hl,hu⟩
        exact ⟨x,attach_iff.mpr hx,hl,hu⟩
    exact weq_trans h (weq_trans (foldStep_congr ip ic k) (merge p c k))

theorem root_correct {L U : Int} {t : FoldTree} {k : Nat} {R : Weights}
    (h : WEq (U-L) (Attain L U t k) R) :
    (∃ x, Attain L U t k x ∧ L ≤ x ∧ x ≤ U) ↔ hits (U-L) R L := by
  constructor
  · rintro ⟨x,hx,hl,hu⟩
    exact (h L).mp ⟨x,hx,hl,by omega⟩
  · intro H
    obtain ⟨x,hx,hl,hu⟩ := (h L).mpr H
    exact ⟨x,hx,hl,by omega⟩

-- Window-equivalent representations cannot introduce points outside the
-- conservation band, even though they may fill gaps inside that band.
theorem rep_mass_bound {L U : Int} {t : FoldTree} {k : Nat} {R : Weights}
    (hw : L ≤ U) (he : WEq (U-L) (Attain L U t k) R)
    {x : Int} (hx : R x) :
    total t - (k : Int)*U ≤ x ∧ x ≤ total t - (k : Int)*L := by
  obtain ⟨y,hy,hl,hu⟩ := (he (x-(U-L))).mpr ⟨x,hx,by omega,by omega⟩
  obtain ⟨z,hz,hl',hu'⟩ := (he x).mpr ⟨x,hx,by omega,by omega⟩
  have hyb := mass_bound hy
  have hzb := mass_bound hz
  omega

theorem rep_cluster_bound {L U : Int} {t : FoldTree} {k r : Nat}
    {R : Weights} {a : Nat → Int}
    (hw : L < U) (he : WEq (U-L) (Attain L U t k) R)
    (hs : separated (U-L) a r) (ha : ∀ i, i < r → R (a i)) :
    r ≤ max 1 k :=
  cluster_bound hw hs (fun i hi => rep_mass_bound (by omega) he (ha i hi))

-- Executable interval-list operations; the stored endpoints are exact integers.
structure Span where
  lo : Int
  hi : Int
  valid : lo ≤ hi
  deriving Repr

def Span.mem (s : Span) : Weights := span s.lo s.hi

def denote : List Span → Weights
  | [] => fun _ => False
  | s :: ss => union s.mem (denote ss)

def Span.plus (a b : Span) : Span :=
  ⟨a.lo+b.lo, a.hi+b.hi, by have := a.valid; have := b.valid; omega⟩

def Span.merge (a b : Span) (_h : a.lo ≤ b.lo) : Span :=
  ⟨a.lo, max a.hi b.hi, by have := a.valid; omega⟩

-- Coalesce pairs in an already left-endpoint-sorted list. The caller may
-- sort using any comparison sort. No proof about ordering is used for
-- semantic correctness: unsorted pairs are simply not merged.
def coalesce (h : Int) (a : Span) : List Span → List Span
  | [] => [a]
  | b :: bs =>
    if hs : a.lo ≤ b.lo then
      if b.lo ≤ a.hi+h then coalesce h (a.merge b hs) bs
      else a :: coalesce h b bs
    else a :: coalesce h b bs

theorem denote_congr {h : Int} {a b : Span} {ss : List Span}
    (hh : 0 ≤ h) (hs : a.lo ≤ b.lo) (hg : b.lo ≤ a.hi+h) :
    WEq h (denote (a :: b :: ss)) (denote (a.merge b hs :: ss)) := by
  have H := merge_spans hh a.valid b.valid hs hg
  have assoc : WEq h (denote (a :: b :: ss))
      (union (union a.mem b.mem) (denote ss)) := by
    intro x
    constructor
    · rintro ⟨z, hz, hl,hu⟩
      rcases hz with ha | hb | hc
      · exact ⟨z,Or.inl (Or.inl ha),hl,hu⟩
      · exact ⟨z,Or.inl (Or.inr hb),hl,hu⟩
      · exact ⟨z,Or.inr hc,hl,hu⟩
    · rintro ⟨z, hz, hl,hu⟩
      rcases hz with (ha | hb) | hc
      · exact ⟨z,Or.inl ha,hl,hu⟩
      · exact ⟨z,Or.inr (Or.inl hb),hl,hu⟩
      · exact ⟨z,Or.inr (Or.inr hc),hl,hu⟩
  exact weq_trans assoc (union_congr H (weq_refl h (denote ss)))

theorem coalesce_correct {h : Int} (hh : 0 ≤ h) (a : Span) (ss : List Span) :
    WEq h (denote (a :: ss)) (denote (coalesce h a ss)) := by
  induction ss generalizing a with
  | nil => exact weq_refl h (denote [a])
  | cons b bs ih =>
    simp only [coalesce]
    split
    · rename_i hs
      split
      · rename_i hg
        exact weq_trans (denote_congr hh hs hg) (ih (a.merge b hs))
      · exact union_congr (weq_refl h a.mem) (ih b)
    · exact union_congr (weq_refl h a.mem) (ih b)

end Equipartition
