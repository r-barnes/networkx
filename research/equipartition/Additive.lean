import Equipartition

namespace Additive
open Equipartition (FoldTree)

-- The cost of an open component is charged only when its edge is cut
-- or when the root is closed.
structure State where
  cuts : Nat
  mass : Int
  cost : Nat
  deriving DecidableEq, Repr

def keep (a b : State) : State :=
  ⟨a.cuts+b.cuts, a.mass+b.mass, a.cost+b.cost⟩

def cut (f : Int → Nat) (a b : State) : State :=
  ⟨a.cuts+b.cuts+1, a.mass, a.cost+b.cost+f b.mass⟩

inductive Attain (f : Int → Nat) : FoldTree → State → Prop where
  | leaf (w : Int) : Attain f (.leaf w) ⟨0,w,0⟩
  | keep {p c a b} : Attain f p a → Attain f c b →
      Attain f (.attach p c) (keep a b)
  | cut {p c a b} : Attain f p a → Attain f c b →
      Attain f (.attach p c) (cut f a b)

-- Explicit component-weight semantics for the closed components. This
-- separates the objective from the DP state representation.
def costSum (f : Int → Nat) (xs : List Int) : Nat :=
  (xs.map f).sum

theorem costSum_append (f : Int → Nat) (xs ys : List Int) :
    costSum f (xs ++ ys) = costSum f xs + costSum f ys := by
  induction xs with
  | nil => simp [costSum]
  | cons a as ih => simp [costSum] at *; omega

theorem int_sum_append (xs ys : List Int) : (xs ++ ys).sum = xs.sum + ys.sum := by
  induction xs with
  | nil => simp
  | cons a as ih => simp [ih]; omega

theorem attainable_components {f : Int → Nat} {t : FoldTree} {s : State}
    (h : Attain f t s) :
    ∃ xs : List Int, xs.length = s.cuts ∧ xs.sum + s.mass = Equipartition.total t ∧
      costSum f xs = s.cost := by
  induction h with
  | leaf w => exact ⟨[],by simp,by simp [Equipartition.total],by simp [costSum]⟩
  | @keep p c a b ha hb ia ib =>
    obtain ⟨xs,hx,hmx,hcx⟩ := ia
    obtain ⟨ys,hy,hmy,hcy⟩ := ib
    refine ⟨xs ++ ys,by simp [keep,hx,hy],?_,?_⟩
    · simp only [keep,int_sum_append,Equipartition.total]
      omega
    · simp [keep,costSum_append,hcx,hcy]
  | @cut p c a b ha hb ia ib =>
    obtain ⟨xs,hx,hmx,hcx⟩ := ia
    obtain ⟨ys,hy,hmy,hcy⟩ := ib
    refine ⟨xs ++ ys ++ [b.mass],by simp [cut,hx,hy,Nat.add_assoc],?_,?_⟩
    · simp only [cut,int_sum_append,List.sum_cons,List.sum_nil,Int.add_zero,Equipartition.total]
      omega
    · rw [costSum_append,costSum_append,hcx,hcy]
      simp [cut,costSum]

def nonnegative : FoldTree → Prop
  | .leaf w => 0 ≤ w
  | .attach p c => nonnegative p ∧ nonnegative c

theorem total_nonnegative (t : FoldTree) (h : nonnegative t) :
    0 ≤ Equipartition.total t := by
  induction t with
  | leaf w => exact h
  | attach p c ip ic =>
    have hp := ip h.1
    have hc := ic h.2
    simp only [Equipartition.total]
    omega

theorem mass_bound {f : Int → Nat} {t : FoldTree} {s : State}
    (h : Attain f t s) (hn : nonnegative t) :
    0 ≤ s.mass ∧ s.mass ≤ Equipartition.total t := by
  induction h with
  | leaf w => exact ⟨hn,by simp [Equipartition.total]⟩
  | @keep p c a b ha hb ia ib =>
    have hp := ia hn.1
    have hc := ib hn.2
    simp only [keep,Equipartition.total]
    omega
  | @cut p c a b ha hb ia ib =>
    have hp := ia hn.1
    have hc := total_nonnegative c hn.2
    simp only [cut,Equipartition.total]
    omega

def dominates (a b : State) : Prop :=
  a.cuts = b.cuts ∧ a.mass = b.mass ∧ a.cost ≤ b.cost

theorem dom_refl (a : State) : dominates a a := by simp [dominates]
theorem dom_trans {a b c : State} (h : dominates a b) (g : dominates b c) :
    dominates a c := by rcases h with ⟨h₁,h₂,h₃⟩; rcases g with ⟨g₁,g₂,g₃⟩
                        exact ⟨h₁.trans g₁,h₂.trans g₂,Nat.le_trans h₃ g₃⟩

theorem keep_dom {a b a' b' : State} (h : dominates a' a) (g : dominates b' b) :
    dominates (keep a' b') (keep a b) := by
  rcases h with ⟨h₁,h₂,h₃⟩; rcases g with ⟨g₁,g₂,g₃⟩
  simp [dominates,keep,h₁,h₂,g₁,g₂]
  omega

theorem cut_dom (f : Int → Nat) {a b a' b' : State}
    (h : dominates a' a) (g : dominates b' b) :
    dominates (cut f a' b') (cut f a b) := by
  rcases h with ⟨h₁,h₂,h₃⟩; rcases g with ⟨g₁,g₂,g₃⟩
  simp [dominates,cut,h₁,h₂,g₁,g₂]
  omega

-- A sparse map, represented here by an association list for clarity.
def insert (a : State) : List State → List State
  | [] => [a]
  | b::bs =>
    if a.cuts = b.cuts ∧ a.mass = b.mass then
      (if a.cost ≤ b.cost then a else b)::bs
    else b :: insert a bs

theorem insert_sound (a : State) (bs : List State) (s : State) :
    s ∈ insert a bs → s = a ∨ s ∈ bs := by
  induction bs with
  | nil => simp [insert]
  | cons b bs ih =>
    simp only [insert]
    split
    · split <;> simp_all <;> (intro h; rcases h with h | h; exact Or.inl h; exact Or.inr (Or.inr h))
    · simp only [List.mem_cons]
      intro h
      rcases h with h | h
      · exact Or.inr (Or.inl h)
      · rcases ih h with h | h
        · exact Or.inl h
        · exact Or.inr (Or.inr h)

theorem insert_complete (a : State) (bs : List State) (s : State)
    (hs : s = a ∨ s ∈ bs) : ∃ r ∈ insert a bs, dominates r s := by
  induction bs with
  | nil =>
    have h : s = a := by simpa using hs
    subst s
    exact ⟨a,by simp [insert],dom_refl a⟩
  | cons b bs ih =>
    simp only [insert]
    split
    · rename_i key
      split
      · rename_i cost
        rcases hs with h | h
        · subst s; exact ⟨a,by simp,dom_refl a⟩
        · rcases List.mem_cons.mp h with h | h
          · subst s; exact ⟨a,by simp,⟨key.1,key.2,cost⟩⟩
          · exact ⟨s,by simp [h],dom_refl s⟩
      · rename_i cost
        rcases hs with h | h
        · subst s; exact ⟨b,by simp,⟨key.1.symm,key.2.symm,by omega⟩⟩
        · exact ⟨s,h,dom_refl s⟩
    · rcases hs with h | h
      · obtain ⟨r,hr,hd⟩ := ih (Or.inl h)
        exact ⟨r,by simp [hr],hd⟩
      · rcases List.mem_cons.mp h with h | h
        · subst s; exact ⟨b,by simp,dom_refl b⟩
        · obtain ⟨r,hr,hd⟩ := ih (Or.inr h)
          exact ⟨r,by simp [hr],hd⟩

def compress : List State → List State
  | [] => []
  | a::as => insert a (compress as)

theorem compress_sound (xs : List State) (s : State) :
    s ∈ compress xs → s ∈ xs := by
  induction xs with
  | nil => simp [compress]
  | cons a as ih =>
    intro h
    rcases insert_sound a (compress as) s h with h | h
    · simp [h]
    · exact List.mem_cons_of_mem _ (ih h)

theorem compress_complete (xs : List State) (s : State) :
    s ∈ xs → ∃ r ∈ compress xs, dominates r s := by
  induction xs with
  | nil => simp
  | cons a as ih =>
    intro h
    rcases List.mem_cons.mp h with h | h
    · exact insert_complete a (compress as) s (Or.inl h)
    · obtain ⟨r,hr,hd⟩ := ih h
      obtain ⟨z,hz,hzr⟩ := insert_complete a (compress as) r (Or.inr hr)
      exact ⟨z,hz,dom_trans hzr hd⟩

def key (a : State) : Nat × Int := (a.cuts,a.mass)
def unique (xs : List State) : Prop := xs.Pairwise (fun a b => key a ≠ key b)

theorem insert_unique (a : State) (xs : List State) (h : unique xs) :
    unique (insert a xs) := by
  induction xs with
  | nil => simp [unique,insert]
  | cons b bs ih =>
    have ⟨hhead,htail⟩ := List.pairwise_cons.mp h
    simp only [insert]
    split
    · rename_i hk
      split
      · apply List.pairwise_cons.mpr
        refine ⟨?_,htail⟩
        intro s hs
        have he : key a = key b := by simp [key,hk.1,hk.2]
        rw [he]
        exact hhead s hs
      · exact h
    · rename_i hk
      apply List.pairwise_cons.mpr
      refine ⟨?_,ih htail⟩
      intro s hs
      rcases insert_sound a bs s hs with he | he
      · subst s
        intro hba
        apply hk
        have h' := Prod.mk.inj hba
        exact ⟨h'.1.symm,h'.2.symm⟩
      · exact hhead s he

theorem compress_unique (xs : List State) : unique (compress xs) := by
  induction xs with
  | nil => simp [unique,compress]
  | cons a as ih => exact insert_unique a _ ih

def candidates (f : Int → Nat) (p c : List State) : List State :=
  p.flatMap fun a => c.flatMap fun b => [keep a b, cut f a b]

def table (f : Int → Nat) (q : Nat) : FoldTree → List State
  | .leaf w => if q = 0 then [] else [⟨0,w,0⟩]
  | .attach p c => compress ((candidates f (table f q p) (table f q c)).filter
      fun s => s.cuts < q)

theorem table_unique (f : Int → Nat) (q : Nat) (t : FoldTree) :
    unique (table f q t) := by
  cases t with
  | leaf w => simp [table]; split <;> simp [unique]
  | attach p c => exact compress_unique _

theorem table_sound (f : Int → Nat) (q : Nat) (t : FoldTree) (s : State) :
    s ∈ table f q t → Attain f t s := by
  induction t generalizing s with
  | leaf w =>
    simp [table]
    intro _ h
    subst s
    exact Attain.leaf w
  | attach p c ip ic =>
    intro h
    have hm := (List.mem_filter.mp (compress_sound _ _ h)).1
    simp only [candidates,List.mem_flatMap,List.mem_cons,List.not_mem_nil,or_false] at hm
    obtain ⟨a,ha,b,hb,h⟩ := hm
    rcases h with h | h
    · subst s; exact Attain.keep (ip a ha) (ic b hb)
    · subst s; exact Attain.cut (ip a ha) (ic b hb)

theorem table_complete {f : Int → Nat} {t : FoldTree} {s : State}
    (h : Attain f t s) (q : Nat) (hq : s.cuts < q) :
    ∃ r ∈ table f q t, dominates r s := by
  induction h with
  | leaf w =>
    exact ⟨⟨0,w,0⟩,by simp [table,show q ≠ 0 by simp at hq; omega],dom_refl _⟩
  | @keep p c a b ha hb ia ib =>
    obtain ⟨a',hma,hda⟩ := ia (by simp [keep] at hq; omega)
    obtain ⟨b',hmb,hdb⟩ := ib (by simp [keep] at hq; omega)
    have hd := keep_dom hda hdb
    have hm : keep a' b' ∈ (candidates f (table f q p) (table f q c)).filter
        (fun s => s.cuts < q) := by
      apply List.mem_filter.mpr
      exact ⟨by simp only [candidates,List.mem_flatMap,List.mem_cons,List.not_mem_nil,or_false]; exact ⟨a',hma,b',hmb,Or.inl rfl⟩,by simp [hd.1,hq]⟩
    obtain ⟨r,hr,hdr⟩ := compress_complete _ _ hm
    exact ⟨r,hr,dom_trans hdr hd⟩
  | @cut p c a b ha hb ia ib =>
    obtain ⟨a',hma,hda⟩ := ia (by simp [cut] at hq; omega)
    obtain ⟨b',hmb,hdb⟩ := ib (by simp [cut] at hq; omega)
    have hd := cut_dom f hda hdb
    have hm : cut f a' b' ∈ (candidates f (table f q p) (table f q c)).filter
        (fun s => s.cuts < q) := by
      apply List.mem_filter.mpr
      exact ⟨by simp only [candidates,List.mem_flatMap,List.mem_cons,List.not_mem_nil,or_false]; exact ⟨a',hma,b',hmb,Or.inr rfl⟩,by simp [hd.1,hq]⟩
    obtain ⟨r,hr,hdr⟩ := compress_complete _ _ hm
    exact ⟨r,hr,dom_trans hdr hd⟩

def close (f : Int → Nat) (s : State) : Nat := s.cost + f s.mass

theorem closed_components {f : Int → Nat} {t : FoldTree} {s : State}
    (h : Attain f t s) :
    ∃ xs : List Int, xs.length = s.cuts+1 ∧ xs.sum = Equipartition.total t ∧
      costSum f xs = close f s := by
  obtain ⟨xs,hx,hm,hc⟩ := attainable_components h
  refine ⟨xs ++ [s.mass],by simp [hx],?_,?_⟩
  · simpa [int_sum_append] using hm
  · rw [costSum_append,hc]
    simp [costSum,close]

def feasible (f : Int → Nat) (q : Nat) (t : FoldTree) (budget : Nat) : Bool :=
  (table f q t).any fun s => s.cuts+1 = q ∧ close f s ≤ budget

theorem feasible_correct (f : Int → Nat) (q : Nat) (t : FoldTree) (budget : Nat) :
    feasible f q t budget = true ↔
      ∃ s, Attain f t s ∧ s.cuts+1 = q ∧ close f s ≤ budget := by
  simp only [feasible,List.any_eq_true,decide_eq_true_eq]
  constructor
  · rintro ⟨s,hs,hq,hb⟩
    exact ⟨s,table_sound f q t s hs,hq,hb⟩
  · rintro ⟨s,hs,hq,hb⟩
    obtain ⟨r,hr,hd⟩ := table_complete hs q (by omega)
    refine ⟨r,hr,by rw [hd.1,hq],?_⟩
    unfold close at *
    rw [hd.2.1]
    have := hd.2.2
    omega

def optimum (f : Int → Nat) (q : Nat) (t : FoldTree) : Option Nat :=
  ((table f q t).filter (fun s => s.cuts+1 = q) |>.map (close f)).min?

theorem optimum_correct (f : Int → Nat) (q : Nat) (t : FoldTree) (v : Nat)
    (h : optimum f q t = some v) :
    (∃ s, Attain f t s ∧ s.cuts+1 = q ∧ close f s = v) ∧
    (∀ s, Attain f t s → s.cuts+1 = q → v ≤ close f s) := by
  have hm := (List.min?_eq_some_iff Nat.le_refl (fun a b => by omega)
    (fun a b c => by omega)).mp h
  constructor
  · obtain ⟨s,hs,hv⟩ := List.mem_map.mp hm.1
    have ht := List.mem_filter.mp hs
    exact ⟨s,table_sound f q t s ht.1,by simpa using ht.2,hv⟩
  · intro s hs hq
    obtain ⟨r,hr,hd⟩ := table_complete hs q (by omega)
    have hqr : r.cuts+1 = q := by rw [hd.1,hq]
    have hrv := hm.2 (close f r) (List.mem_map.mpr
      ⟨r,List.mem_filter.mpr ⟨hr,by simp [hqr]⟩,rfl⟩)
    unfold close at *
    rw [hd.2.1] at hrv
    have := hd.2.2
    omega

def absolute (q W : Nat) (x : Int) : Nat := ((q : Int)*x-W).natAbs
def squared (q W : Nat) (x : Int) : Nat := (absolute q W x)^2

end Additive
