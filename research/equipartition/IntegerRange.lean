import Equipartition

namespace IntegerRange
open Equipartition

-- A nonnegative integer lower endpoint is sufficient for nonnegative
-- weights. The caller supplies a bound W on every component weight.
def decision (W q : Nat) (t : FoldTree) (d : Nat) : Bool :=
  (List.range (W+1)).any fun l => feasible (l : Int) ((l : Int)+d) q t

theorem decision_correct (W : Nat) {q : Nat} (hq : 0 < q)
    (t : FoldTree) (d : Nat) :
    decision W q t d = true ↔
      ∃ l : Nat, l ≤ W ∧ ∃ x, Attain (l : Int) ((l : Int)+d) t (q-1) x ∧
        (l : Int) ≤ x ∧ x ≤ (l : Int)+d := by
  simp only [decision,List.any_eq_true,List.mem_range]
  constructor
  · rintro ⟨l,hl,hf⟩
    exact ⟨l,by omega,(feasible_correct (by omega) hq t).mp hf⟩
  · rintro ⟨l,hl,hf⟩
    exact ⟨l,by omega,(feasible_correct (by omega) hq t).mpr hf⟩

theorem monotone (W : Nat) {q : Nat} (hq : 0 < q)
    (t : FoldTree) {d e : Nat} (h : d ≤ e) :
    decision W q t d = true → decision W q t e = true := by
  intro hd
  obtain ⟨l,hl,x,hx,hlo,hhi⟩ := (decision_correct W hq t d).mp hd
  exact (decision_correct W hq t e).mpr
    ⟨l,hl,x,attain_widen (by omega) (by omega) hx,by omega,by omega⟩

def optimum (W q : Nat) (t : FoldTree) : Nat :=
  firstTrue (decision W q t) 0 W

theorem optimum_correct (W : Nat) {q : Nat} (hq : 0 < q)
    (t : FoldTree) (h : decision W q t W = true) :
    let d := optimum W q t
    d ≤ W ∧ decision W q t d = true ∧
      ∀ e, e < d → decision W q t e = false := by
  exact (firstTrue_spec (decision W q t)
    (fun _ _ h => monotone W hq t h) 0 W (by omega) h
    (fun _ h => by omega)).2

-- Monotone staircase rule: an infeasible window rules out every window
-- contained in it, and a feasible window rules out wider windows with
-- the same lower endpoint as improvements.
theorem window_mono {q : Nat} (hq : 0 < q) (t : FoldTree)
    {l u l' u' : Int} (hw : l ≤ u) (hl : l' ≤ l) (hu : u ≤ u') :
    feasible l u q t = true → feasible l' u' q t = true := by
  intro h
  obtain ⟨x,hx,hlo,hhi⟩ := (feasible_correct hw hq t).mp h
  exact (feasible_correct (by omega) hq t).mpr
    ⟨x,attain_widen hl hu hx,by omega,by omega⟩

theorem skip_infeasible {q : Nat} (hq : 0 < q) (t : FoldTree)
    {l u l' u' : Int} (hw : l' ≤ u') (hl : l ≤ l') (hu : u' ≤ u)
    (h : feasible l u q t = false) : feasible l' u' q t = false := by
  cases he : feasible l' u' q t
  · rfl
  · have := window_mono hq t hw hl hu he
    rw [h] at this
    contradiction

-- The simpler two-pointer search evaluates at most 2(W+1) windows.
-- The fallback width W is feasible by hypothesis (window [0,W]).
def sweep (f : Nat → Nat → Bool) (W : Nat) : Nat → Nat → Nat → Nat
  | 0, _, _ => W
  | fuel+1, l, u =>
    if l > W ∨ u > W then W
    else if u < l then sweep f W fuel l (u+1)
    else if f l u then min (u-l) (sweep f W fuel (l+1) u)
    else sweep f W fuel l (u+1)

theorem sweep_sound (f : Nat → Nat → Bool) (W : Nat)
    (hW : f 0 W = true) (fuel l u : Nat) :
    ∃ a b, a ≤ b ∧ b ≤ W ∧ f a b = true ∧
      sweep f W fuel l u = b-a := by
  induction fuel generalizing l u with
  | zero => exact ⟨0,W,by omega,by omega,hW,by simp [sweep]⟩
  | succ fuel ih =>
    simp only [sweep]
    split
    · exact ⟨0,W,by omega,by omega,hW,by omega⟩
    · rename_i h
      split
      · exact ih l (u+1)
      · rename_i hlu
        split
        · rename_i hf
          obtain ⟨a,b,hab,hb,hf',he⟩ := ih (l+1) u
          by_cases hm : u-l ≤ sweep f W fuel (l+1) u
          · exact ⟨l,u,by omega,by omega,hf,by omega⟩
          · exact ⟨a,b,hab,hb,hf',by omega⟩
        · exact ih l (u+1)

theorem sweep_complete (f : Nat → Nat → Bool) (W : Nat)
    (mono : ∀ l u a b, l ≤ a → b ≤ u → a ≤ b →
      f a b = true → f l u = true)
    (fuel l u a b : Nat) (hl : l ≤ a) (hu : u ≤ b)
    (hab : a ≤ b) (hb : b ≤ W) (hf : f a b = true)
    (hfuel : 2*(W+1) ≤ fuel+l+u) :
    sweep f W fuel l u ≤ b-a := by
  induction fuel generalizing l u with
  | zero => omega
  | succ fuel ih =>
    simp only [sweep]
    split
    · omega
    · split
      · exact ih l (u+1) hl (by omega) (by omega)
      · split
        · by_cases he : l = a
          · omega
          · have h := ih (l+1) u (by omega) hu (by omega)
            omega
        · rename_i hn
          have hstrict : u < b := by
            by_cases h : u < b
            · exact h
            · exfalso
              have he : u = b := by omega
              have ht := mono l u a b hl (by omega) hab hf
              contradiction
          exact ih l (u+1) hl (by omega) (by omega)

theorem sweep_optimal (f : Nat → Nat → Bool) (W : Nat)
    (hW : f 0 W = true)
    (mono : ∀ l u a b, l ≤ a → b ≤ u → a ≤ b →
      f a b = true → f l u = true) :
    let r := sweep f W (2*(W+1)) 0 0
    (∃ a b, a ≤ b ∧ b ≤ W ∧ f a b = true ∧ r = b-a) ∧
    (∀ a b, a ≤ b → b ≤ W → f a b = true → r ≤ b-a) := by
  exact ⟨sweep_sound f W hW _ _ _,
    fun a b hab hb hf => sweep_complete f W mono _ 0 0 a b
      (by omega) (by omega) hab hb hf (by omega)⟩

theorem tree_sweep_optimal (W : Nat) {q : Nat} (hq : 0 < q)
    (t : FoldTree) (hW : feasible 0 (W : Int) q t = true) :
    let f := fun l u : Nat => feasible (l : Int) (u : Int) q t
    let r := sweep f W (2*(W+1)) 0 0
    (∃ a b, a ≤ b ∧ b ≤ W ∧ f a b = true ∧ r = b-a) ∧
    (∀ a b, a ≤ b → b ≤ W → f a b = true → r ≤ b-a) := by
  apply sweep_optimal _ W hW
  intro l u a b hl hu hab hf
  exact window_mono hq t (by omega) (by omega) (by omega) hf

end IntegerRange
