import Std

namespace TileFlow

-- A contribution consists of its discharge and its accumulated vertex
-- mass. At a downstream node the discharge also contributes to mass.
structure FlowPair where
  discharge : Nat
  mass : Nat
  deriving DecidableEq, Repr

def add (x y : FlowPair) : FlowPair :=
  ⟨x.discharge+y.discharge,x.mass+y.mass⟩

def advance (x : FlowPair) : FlowPair :=
  ⟨x.discharge,x.mass+x.discharge⟩

def transfer (length : Nat) (x : FlowPair) : FlowPair :=
  ⟨x.discharge,x.mass+length*x.discharge⟩

def walk : Nat → FlowPair → FlowPair
  | 0,x => x
  | k+1,x => advance (walk k x)

theorem walk_eq_transfer (k : Nat) (x : FlowPair) :
    walk k x = transfer k x := by
  induction k with
  | zero => simp [walk,transfer]
  | succ k ih => simp [walk,ih,advance,transfer,Nat.add_mul,Nat.add_assoc]

theorem transfer_add (k : Nat) (x y : FlowPair) :
    transfer k (add x y) = add (transfer k x) (transfer k y) := by
  simp only [transfer,add,Nat.mul_add]
  congr 1
  omega

theorem transfer_compose (k l : Nat) (x : FlowPair) :
    transfer k (transfer l x) = transfer (l+k) x := by
  simp [transfer,Nat.add_mul,Nat.add_assoc]

def sum : List FlowPair → FlowPair
  | [] => ⟨0,0⟩
  | x::xs => add x (sum xs)

theorem transfer_sum (k : Nat) (xs : List FlowPair) :
    transfer k (sum xs) = sum (xs.map (transfer k)) := by
  induction xs with
  | nil => simp [sum,transfer]
  | cons x xs ih => simp [sum,transfer_add,ih]

-- Independent incoming contributions can be propagated to a shared exit
-- and added to the local baseline; confluence does not change the result.
theorem portal_superposition (baseline x y : FlowPair) (k l m : Nat) :
    add baseline (transfer m (add (transfer k x) (transfer l y))) =
      add baseline (add (transfer (k+m) x) (transfer (l+m) y)) := by
  rw [transfer_add,transfer_compose,transfer_compose]

end TileFlow
