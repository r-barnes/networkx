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

theorem denote_iff (ss : List Span) (x : Int) :
    denote ss x ↔ ∃ s, s ∈ ss ∧ s.mem x := by
  induction ss with
  | nil => simp [denote]
  | cons a as ih =>
    simp only [denote, union, List.mem_cons]
    constructor
    · intro H
      rcases H with H | H
      · exact ⟨a,Or.inl rfl,H⟩
      · obtain ⟨s,hs,hx⟩ := ih.mp H
        exact ⟨s,Or.inr hs,hx⟩
    · rintro ⟨s,hs,hx⟩
      rcases hs with hs | hs
      · subst s
        exact Or.inl hx
      · exact Or.inr (ih.mpr ⟨s,hs,hx⟩)

def sumLists (P C : List Span) : List Span :=
  P.flatMap (fun a => C.map (fun b => a.plus b))

theorem sumLists_correct (P C : List Span) (z : Int) :
    denote (sumLists P C) z ↔ sumset (denote P) (denote C) z := by
  rw [denote_iff]
  constructor
  · rintro ⟨s,hs,hz⟩
    simp only [sumLists, List.mem_flatMap, List.mem_map] at hs
    obtain ⟨a,ha,b,hb,he⟩ := hs
    subst s
    obtain ⟨x,y,hx,hy,hxy⟩ := (span_sum a.valid b.valid z).mpr hz
    exact ⟨x,y,(denote_iff P x).mpr ⟨a,ha,hx⟩,
      (denote_iff C y).mpr ⟨b,hb,hy⟩,hxy⟩
  · rintro ⟨x,y,hx,hy,hz⟩
    obtain ⟨a,ha,hxa⟩ := (denote_iff P x).mp hx
    obtain ⟨b,hb,hyb⟩ := (denote_iff C y).mp hy
    refine ⟨a.plus b, ?_, (span_sum a.valid b.valid z).mp ⟨x,y,hxa,hyb,hz⟩⟩
    simp only [sumLists,List.mem_flatMap,List.mem_map]
    exact ⟨a,ha,b,hb,rfl⟩

def listHits (L U : Int) (S : List Span) : Bool :=
  S.any (fun a => decide (L ≤ a.hi ∧ a.lo ≤ U))

theorem listHits_correct {L U : Int} (h : L ≤ U) (S : List Span) :
    listHits L U S = true ↔ hits (U-L) (denote S) L := by
  simp only [listHits,List.any_eq_true,decide_eq_true_eq]
  constructor
  · rintro ⟨s,hs,h₁,h₂⟩
    obtain ⟨x,hx,hl,hu⟩ := (span_hits (h := U-L) (a := L) (by omega) s.valid).mpr
      ⟨h₁,by omega⟩
    exact ⟨x,(denote_iff S x).mpr ⟨s,hs,hx⟩,hl,hu⟩
  · rintro ⟨x,hx,hl,hu⟩
    obtain ⟨s,hs,hm⟩ := (denote_iff S x).mp hx
    obtain ⟨h₁,h₂⟩ := (span_hits (h := U-L) (a := L) (by omega) s.valid).mp
      ⟨x,hm,hl,hu⟩
    exact ⟨s,hs,h₁,by omega⟩

-- Sort/merge candidate intervals. Sorting preserves membership.
def compressSorted (h : Int) (ss : List Span) : List Span :=
  match ss with
  | [] => []
  | a :: as => coalesce h a as

def compress (h : Int) (ss : List Span) : List Span :=
  compressSorted h (ss.mergeSort (fun a b => decide (a.lo ≤ b.lo)))

theorem compress_correct {h : Int} (hh : 0 ≤ h) (ss : List Span) :
    WEq h (denote ss) (denote (compress h ss)) := by
  let sorted := ss.mergeSort (fun a b => decide (a.lo ≤ b.lo))
  have he : ∀ x, denote ss x ↔ denote sorted x := by
    intro x
    rw [denote_iff,denote_iff]
    simp [sorted, List.mem_mergeSort]
  have hwe : WEq h (denote ss) (denote sorted) := by
    intro a
    constructor
    · rintro ⟨x,hx,hl,hu⟩
      exact ⟨x,(he x).mp hx,hl,hu⟩
    · rintro ⟨x,hx,hl,hu⟩
      exact ⟨x,(he x).mpr hx,hl,hu⟩
  apply weq_trans hwe
  unfold compress
  change WEq h (denote sorted) (denote (compressSorted h sorted))
  cases sorted with
  | nil => exact weq_refl h (denote [])
  | cons a as => exact coalesce_correct hh a as

def candidates (L U : Int) (P C : Nat → List Span) (k : Nat) : List Span :=
  (List.range (k+1)).flatMap fun i =>
    (List.range (k+1)).flatMap fun j =>
      (if k = i+j then sumLists (P i) (C j) else []) ++
      (if k = i+j+1 ∧ listHits L U (C j) = true then P i else [])

theorem candidates_correct {L U : Int} (hw : L ≤ U)
    (P C : Nat → List Span) (k : Nat) (z : Int) :
    denote (candidates L U P C k) z ↔
      foldStep L U (fun i => denote (P i)) (fun j => denote (C j)) k z := by
  rw [denote_iff]
  constructor
  · rintro ⟨s,hs,hz⟩
    simp only [candidates,List.mem_flatMap,List.mem_range,List.mem_append] at hs
    obtain ⟨i,hi,j,hj,hs⟩ := hs
    rcases hs with hs | hs
    · split at hs
      · rename_i hk
        exact Or.inl ⟨i,j,hk,(sumLists_correct (P i) (C j) z).mp
          ((denote_iff _ z).mpr ⟨s,hs,hz⟩)⟩
      · contradiction
    · split at hs
      · rename_i hk
        exact Or.inr ⟨i,j,hk.1,(denote_iff _ z).mpr ⟨s,hs,hz⟩,
          (listHits_correct hw (C j)).mp hk.2⟩
      · contradiction
  · intro H
    rcases H with ⟨i,j,hk,hz⟩ | ⟨i,j,hk,hz,hc⟩
    · obtain ⟨s,hs,hm⟩ := (denote_iff _ z).mp
        ((sumLists_correct (P i) (C j) z).mpr hz)
      refine ⟨s,?_,hm⟩
      simp only [candidates,List.mem_flatMap,List.mem_range,List.mem_append]
      exact ⟨i,by omega,j,by omega,Or.inl (by simp [hk,hs])⟩
    · obtain ⟨s,hs,hm⟩ := (denote_iff _ z).mp hz
      refine ⟨s,?_,hm⟩
      simp only [candidates,List.mem_flatMap,List.mem_range,List.mem_append]
      have ht := (listHits_correct hw (C j)).mpr hc
      exact ⟨i,by omega,j,by omega,Or.inr (by simp [hk,ht,hs])⟩

def table (L U : Int) (q : Nat) : FoldTree → List (List Span)
  | .leaf w => List.ofFn (fun i : Fin q =>
    if i.val = 0 then [⟨w,w,by omega⟩] else [])
  | .attach p c =>
    let P := table L U q p
    let C := table L U q c
    List.ofFn (fun i : Fin q => compress (U-L)
      (candidates L U (fun j => P[j]?.getD []) (fun j => C[j]?.getD []) i.val))

def state (L U : Int) (q : Nat) (t : FoldTree) (k : Nat) : Weights :=
  denote ((table L U q t)[k]?.getD [])

theorem table_length (L U : Int) (q : Nat) (t : FoldTree) :
    (table L U q t).length = q := by
  cases t <;> simp [table]

theorem table_correct {L U : Int} (hw : L ≤ U) (q : Nat) (t : FoldTree)
    (k : Nat) (hk : k < q) :
    WEq (U-L) (Attain L U t k) (state L U q t k) := by
  induction t generalizing k with
  | leaf w =>
    have hval : (table L U q (.leaf w))[k]?.getD [] =
        (if k = 0 then [⟨w,w,by omega⟩] else []) := by
      simp [table, hk]
    unfold state
    rw [hval]
    intro a
    constructor
    · rintro ⟨x,hx,hl,hu⟩
      cases hx
      exact ⟨w,by simp [denote,union,Span.mem,span],hl,hu⟩
    · rintro ⟨x,hx,hl,hu⟩
      split at hx
      · rename_i hk0
        subst k
        have hxw : x = w := by
          simp [denote,union,Span.mem,span] at hx
          omega
        subst x
        exact ⟨w,Attain.leaf w,hl,hu⟩
      · exact False.elim hx
  | attach p c ip ic =>
    have hv : (table L U q (.attach p c))[k]?.getD [] =
        compress (U-L) (candidates L U
          (fun i => (table L U q p)[i]?.getD [])
          (fun j => (table L U q c)[j]?.getD []) k) := by
      simp [table, hk]
    unfold state
    rw [hv]
    apply weq_trans _ (compress_correct (by omega) _)
    intro a
    constructor
    · rintro ⟨x,hx,hl,hu⟩
      rcases attach_iff.mp hx with ⟨i,j,hkij,x',y,hp,hc,hxy⟩ |
        ⟨i,j,hkij,hp,y,hc,hyl,hyu⟩
      · obtain ⟨z,hz,hzl,hzu⟩ :=
          (sum_congr (ip i (by omega)) (ic j (by omega)) a).mp
          ⟨x,⟨x',y,hp,hc,hxy⟩,hl,hu⟩
        exact ⟨z,(candidates_correct hw _ _ k z).mpr
          (Or.inl ⟨i,j,hkij,hz⟩),hzl,hzu⟩
      · obtain ⟨z,hz,hzl,hzu⟩ := (ip i (by omega) a).mp ⟨x,hp,hl,hu⟩
        have hc' := (ic j (by omega) L).mp ⟨y,hc,hyl,hyu⟩
        exact ⟨z,(candidates_correct hw _ _ k z).mpr
          (Or.inr ⟨i,j,hkij,hz,hc'⟩),hzl,hzu⟩
    · rintro ⟨x,hx,hl,hu⟩
      rcases (candidates_correct hw _ _ k x).mp hx with ⟨i,j,hkij,hz⟩ |
        ⟨i,j,hkij,hz,hc⟩
      · obtain ⟨z,hz',hzl,hzu⟩ :=
          (sum_congr (ip i (by omega)) (ic j (by omega)) a).mpr ⟨x,hz,hl,hu⟩
        exact ⟨z,attach_iff.mpr (Or.inl ⟨i,j,hkij,hz'⟩),hzl,hzu⟩
      · obtain ⟨z,hz',hzl,hzu⟩ := (ip i (by omega) a).mpr ⟨x,hz,hl,hu⟩
        have hc' := (ic j (by omega) L).mpr hc
        exact ⟨z,attach_iff.mpr (Or.inr ⟨i,j,hkij,hz',hc'⟩),hzl,hzu⟩

def feasible (L U : Int) (q : Nat) (t : FoldTree) : Bool :=
  if q = 0 then false else listHits L U ((table L U q t)[q-1]?.getD [])

theorem feasible_correct {L U : Int} (hw : L ≤ U) {q : Nat} (hq : 0 < q)
    (t : FoldTree) :
    feasible L U q t = true ↔ ∃ x, Attain L U t (q-1) x ∧ L ≤ x ∧ x ≤ U := by
  have ht := table_correct hw q t (q-1) (by omega)
  simp only [feasible, if_neg (by omega : q ≠ 0)]
  exact (listHits_correct hw _).trans (root_correct ht).symm

def startsOrdered (ss : List Span) : Prop :=
  ss.Pairwise (fun a b => a.lo ≤ b.lo)

def gaps (h : Int) (ss : List Span) : Prop :=
  ss.Pairwise (fun a b => a.hi+h < b.lo)

theorem coalesce_lower (h : Int) (a : Span) (ss : List Span)
    (ho : startsOrdered (a :: ss)) :
    ∀ s, s ∈ coalesce h a ss → a.lo ≤ s.lo := by
  induction ss generalizing a with
  | nil =>
    intro s hs
    simp [coalesce] at hs
    subst s
    omega
  | cons b bs ih =>
    have ho' := List.pairwise_cons.mp ho
    have hab := ho'.1 b (by simp)
    simp only [coalesce, dif_pos hab]
    split
    · have hm : startsOrdered (a.merge b hab :: bs) := by
        apply List.pairwise_cons.mpr
        exact ⟨fun s hs => ho'.1 s (by simp [hs]),(List.pairwise_cons.mp ho'.2).2⟩
      exact ih (a.merge b hab) hm
    · intro s hs
      rcases List.mem_cons.mp hs with hs | hs
      · subst s
        omega
      · have := ih b ho'.2 s hs
        omega

theorem coalesce_gaps (h : Int) (a : Span) (ss : List Span)
    (ho : startsOrdered (a :: ss)) : gaps h (coalesce h a ss) := by
  induction ss generalizing a with
  | nil => simp [coalesce,gaps]
  | cons b bs ih =>
    have ho' := List.pairwise_cons.mp ho
    have hab := ho'.1 b (by simp)
    simp only [coalesce, dif_pos hab]
    split
    · have hm : startsOrdered (a.merge b hab :: bs) := by
        apply List.pairwise_cons.mpr
        exact ⟨fun s hs => ho'.1 s (by simp [hs]),(List.pairwise_cons.mp ho'.2).2⟩
      exact ih (a.merge b hab) hm
    · rename_i hn
      apply List.pairwise_cons.mpr
      refine ⟨?_,ih b ho'.2⟩
      intro s hs
      have := coalesce_lower h b bs ho'.2 s hs
      omega

theorem compress_gaps (h : Int) (ss : List Span) : gaps h (compress h ss) := by
  have ho : startsOrdered (ss.mergeSort (fun a b => decide (a.lo ≤ b.lo))) := by
    unfold startsOrdered
    have hs := List.sorted_mergeSort
      (le := fun (a b : Span) => decide (a.lo ≤ b.lo))
      (by intro a b c h₁ h₂; simp at h₁ h₂ ⊢; omega)
      (by intro a b; simp; omega) ss
    simpa using hs
  unfold compress
  generalize hs : ss.mergeSort (fun a b => decide (a.lo ≤ b.lo)) = sorted at *
  cases sorted with
  | nil => simp [compressSorted,gaps]
  | cons a as => exact coalesce_gaps h a as ho

theorem table_gaps (L U : Int) (q : Nat) (t : FoldTree) (k : Nat) :
    gaps (U-L) ((table L U q t)[k]?.getD []) := by
  by_cases hk : k < q
  · cases t with
    | leaf w =>
      simp [table,hk]
      split <;> simp [gaps]
    | attach p c =>
      simp [table,hk]
      apply compress_gaps
  · have hge : (table L U q t).length ≤ k := by rw [table_length]; omega
    simp [List.getElem?_eq_none hge,gaps]

theorem compressed_length_bound {L U : Int} (hw : L ≤ U) (q : Nat)
    (t : FoldTree) (k : Nat) (hk : k < q) :
    ((table L U q t)[k]?.getD []).length ≤ max 1 k := by
  let S := (table L U q t)[k]?.getD []
  let a : Nat → Int := fun i => (S.getD i ⟨0,0,by omega⟩).lo
  have hget : ∀ i (hi : i < S.length), a i = S[i].lo := by
    intro i hi
    simp [a,List.getD,List.getElem?_eq_getElem hi]
  have H := table_gaps L U q t k
  change gaps (U-L) S at H
  have hs : separated (U-L) a S.length := by
    intro i hi
    have hi' : i < S.length := by omega
    have hh := List.pairwise_iff_getElem.mp H i (i+1) hi' hi (by omega)
    have hv := S[i].valid
    rw [hget i hi',hget (i+1) hi]
    omega
  have ha : ∀ i, i < S.length → denote S (a i) := by
    intro i hi
    apply (denote_iff _ _).mpr
    refine ⟨S[i],List.getElem_mem hi,?_⟩
    rw [hget i hi]
    exact ⟨by omega,S[i].valid⟩
  have he := table_correct hw q t k hk
  change WEq (U-L) (Attain L U t k) (denote S) at he
  change S.length ≤ max 1 k
  by_cases hp : L < U
  · exact rep_cluster_bound hp he hs ha
  · have heq : U = L := by omega
    subst U
    by_cases hn : S.length ≤ 1
    · omega
    · have h0 := rep_mass_bound (by omega) he (ha 0 (by omega))
      have h1 := rep_mass_bound (by omega) he (ha 1 (by omega))
      have hstep := hs 0 (by omega)
      simp at hstep
      omega

theorem attain_widen {L U L' U' : Int} (hl : L' ≤ L) (hu : U ≤ U')
    {t : FoldTree} {k : Nat} {x : Int} (h : Attain L U t k x) :
    Attain L' U' t k x := by
  induction h with
  | leaf w => exact Attain.leaf w
  | keep _ _ ip ic => exact Attain.keep ip ic
  | cut _ _ h₁ h₂ ip ic => exact Attain.cut ip ic (by omega) (by omega)

def decision (A : Int) (q : Nat) (t : FoldTree) (d : Nat) : Bool :=
  feasible (A-(d : Int)) (A+(d : Int)) q t

theorem decision_monotone {A : Int} {q : Nat} (hq : 0 < q)
    {t : FoldTree} {d e : Nat} (hde : d ≤ e) :
    decision A q t d = true → decision A q t e = true := by
  intro hd
  unfold decision at *
  obtain ⟨x,hx,hl,hu⟩ := (feasible_correct (by omega) hq t).mp hd
  apply (feasible_correct (by omega) hq t).mpr
  exact ⟨x,attain_widen (by omega) (by omega) hx,by omega,by omega⟩

-- Binary search on the integer deviation lattice. It needs a feasible upper
-- bound; for q valid and nonnegative weights the scaled total weight suffices.
def firstTrue (f : Nat → Bool) (lo hi : Nat) : Nat :=
  if h : lo < hi then
    let mid := (lo+hi)/2
    if f mid then firstTrue f lo mid else firstTrue f (mid+1) hi
  else lo
termination_by hi-lo
decreasing_by all_goals omega

theorem firstTrue_spec (f : Nat → Bool)
    (mono : ∀ i j, i ≤ j → f i = true → f j = true)
    (lo hi : Nat) (hlo : lo ≤ hi) (hhi : f hi = true)
    (hex : ∀ i, i < lo → f i = false) :
    let r := firstTrue f lo hi
    lo ≤ r ∧ r ≤ hi ∧ f r = true ∧ ∀ i, i < r → f i = false := by
  rw [firstTrue]
  split
  · rename_i hlt
    dsimp only
    split
    · rename_i hmid
      have hs := firstTrue_spec f mono lo ((lo+hi)/2) (by omega) hmid hex
      exact ⟨hs.1,by omega,hs.2.2⟩
    · rename_i hmid
      have he : ∀ i, i < (lo+hi)/2+1 → f i = false := by
        intro i hi'
        by_cases hb : f i = true
        · have ht := mono i ((lo+hi)/2) (by omega) hb
          contradiction
        · cases hfi : f i <;> simp_all
      have hs := firstTrue_spec f mono ((lo+hi)/2+1) hi (by omega) hhi he
      exact ⟨by omega,hs.2⟩
  · have heq : lo = hi := by omega
    subst hi
    exact ⟨by omega,by omega,hhi,hex⟩
termination_by hi-lo
decreasing_by all_goals omega

def optimalDeviation (A : Int) (q : Nat) (t : FoldTree) (upper : Nat) : Nat :=
  firstTrue (decision A q t) 0 upper

theorem optimalDeviation_correct {A : Int} {q : Nat} (hq : 0 < q)
    (t : FoldTree) (upper : Nat) (hu : decision A q t upper = true) :
    let d := optimalDeviation A q t upper
    d ≤ upper ∧ decision A q t d = true ∧
      ∀ e, e < d → decision A q t e = false := by
  exact (firstTrue_spec (decision A q t)
    (fun i j hij => decision_monotone hq hij) 0 upper (by omega) hu
    (fun i hi => by omega)).2

end Equipartition

-- A weighted three-vertex tree: exact optimum is one.
#eval Equipartition.optimalDeviation 4 2
    (.attach (.attach (.leaf 1) (.leaf 2)) (.leaf 5)) 8
