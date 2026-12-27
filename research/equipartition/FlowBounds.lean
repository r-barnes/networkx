import Additive

namespace FlowBounds

-- Folded rooted tree with nonnegative local source contributions. Attaching
-- a child adds its discharge once to the parent's accumulated vertex weight.
inductive Flow where
  | leaf (source : Nat)
  | attach (parent child : Flow)

def size : Flow → Nat
  | .leaf _ => 1
  | .attach p c => size p + size c

def discharge : Flow → Nat
  | .leaf s => s
  | .attach p c => discharge p + discharge c

def mass : Flow → Nat
  | .leaf s => s
  | .attach p c => mass p + mass c + discharge c

def bounded (C : Nat) : Flow → Prop
  | .leaf s => s ≤ C
  | .attach p c => bounded C p ∧ bounded C c

theorem size_pos (t : Flow) : 0 < size t := by
  induction t with
  | leaf s => simp [size]
  | attach p c ip ic => simp only [size]; omega

theorem discharge_bound (C : Nat) (t : Flow) (h : bounded C t) :
    discharge t ≤ C * size t := by
  induction t with
  | leaf s => simpa [bounded,discharge,size] using h
  | attach p c ip ic =>
    have hp := ip h.1
    have hc := ic h.2
    simp only [discharge,size,Nat.mul_add]
    omega

-- The sharp quadratic upper bound, stated without division.
theorem mass_bound (C : Nat) (t : Flow) (h : bounded C t) :
    2 * mass t ≤ C * size t * (size t+1) := by
  induction t with
  | leaf s => simp [mass,size,bounded] at *; omega
  | attach p c ip ic =>
    have hp := ip h.1
    have hc := ic h.2
    have hd := discharge_bound C c h.2
    have hpos := size_pos p
    have hx := Nat.mul_le_mul_right (C * size c) (show 1 ≤ size p by omega)
    simp only [Nat.one_mul] at hx
    rw [Nat.mul_comm (size p) (C * size c), Nat.mul_assoc C (size c) (size p), Nat.mul_comm (size c) (size p), ← Nat.mul_assoc] at hx
    simp only [mass,size,Nat.mul_add,Nat.add_mul,Nat.mul_one] at *
    -- Normalize cross terms.
    rw [Nat.mul_assoc C (size c) (size p), Nat.mul_comm (size c) (size p), ← Nat.mul_assoc]
    omega

-- Convert local sources to the actual node weights used by Equipartition.
open Equipartition (FoldTree total)

def addRoot (d : Int) : FoldTree → FoldTree
  | .leaf w => .leaf (w+d)
  | .attach p c => .attach (addRoot d p) c

def accumulated : Flow → FoldTree
  | .leaf s => .leaf s
  | .attach p c => .attach (addRoot (discharge c) (accumulated p)) (accumulated c)

theorem total_addRoot (d : Int) (t : FoldTree) :
    total (addRoot d t) = total t+d := by
  induction t with
  | leaf w => rfl
  | attach p c ip ic => simp [total,addRoot,ip]; omega

theorem accumulated_total (t : Flow) : total (accumulated t) = (mass t : Int) := by
  induction t with
  | leaf s => rfl
  | attach p c ip ic =>
    simp [accumulated,total,total_addRoot,ip,ic,mass]
    omega

theorem accumulated_bound (C : Nat) (t : Flow) (h : bounded C t) :
    2 * total (accumulated t) ≤ (C * size t * (size t+1) : Nat) := by
  rw [accumulated_total]
  have hb := mass_bound C t h
  omega

def rootWeight : FoldTree → Int
  | .leaf w => w
  | .attach p _ => rootWeight p

theorem rootWeight_addRoot (d : Int) (t : FoldTree) :
    rootWeight (addRoot d t) = rootWeight t+d := by
  induction t with
  | leaf w => rfl
  | attach p c ip ic => exact ip

theorem accumulated_root (t : Flow) : rootWeight (accumulated t) = (discharge t : Int) := by
  induction t with
  | leaf s => rfl
  | attach p c ip ic => simp [accumulated,rootWeight,rootWeight_addRoot,ip,discharge]

theorem addRoot_nonnegative (d : Int) (hd : 0 ≤ d) (t : FoldTree)
    (h : Additive.nonnegative t) : Additive.nonnegative (addRoot d t) := by
  induction t with
  | leaf w => simp [Additive.nonnegative,addRoot] at *; omega
  | attach p c ip ic => exact ⟨ip h.1,h.2⟩

theorem accumulated_nonnegative (t : Flow) : Additive.nonnegative (accumulated t) := by
  induction t with
  | leaf s => simp [accumulated,Additive.nonnegative]
  | attach p c ip ic => exact ⟨addRoot_nonnegative _ (by omega) _ ip,ic⟩

end FlowBounds
