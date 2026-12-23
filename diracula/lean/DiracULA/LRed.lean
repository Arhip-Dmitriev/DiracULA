/-
Copyright 2026 Arkhip A. Dmitriev
Licensed under the Apache License, Version 2.0.
-/
import DiracULA.Lang

/-!
# Programs with reduced parts

Two programs built alike from parts of equal value have equal values, so a part can be read as the
normal form a theorem gives it.
-/

namespace DiracULA.LRed

open DiracULA.Sym DiracULA.LSym DiracULA.Lang

variable {V : LV} {a a' b b' : Prog}

theorem app_eq {L : List DMon} (ha : a.sem V = a'.sem V) (hb : b.sem V = b'.sem V) :
    (Prog.app L a b).sem V = (Prog.app L a' b').sem V := by simp only [Prog.sem, ha, hb]

theorem ten_eq {k : ℕ} (ha : a.sem V = a'.sem V) (hb : b.sem V = b'.sem V) :
    (Prog.ten k a b).sem V = (Prog.ten k a' b').sem V := by simp only [Prog.sem, ha, hb]

theorem mul_eq (ha : a.sem V = a'.sem V) (hb : b.sem V = b'.sem V) :
    (Prog.mul a b).sem V = (Prog.mul a' b').sem V := by simp only [Prog.sem, ha, hb]

theorem add_eq (ha : a.sem V = a'.sem V) (hb : b.sem V = b'.sem V) :
    (Prog.add a b).sem V = (Prog.add a' b').sem V := by simp only [Prog.sem, ha, hb]

theorem inn_eq {L : List DMon} (ha : a.sem V = a'.sem V) (hb : b.sem V = b'.sem V) :
    (Prog.inn L a b).sem V = (Prog.inn L a' b').sem V := by simp only [Prog.sem, ha, hb]

theorem cnj_eq (ha : a.sem V = a'.sem V) : (Prog.cnj a).sem V = (Prog.cnj a').sem V := by
  simp only [Prog.sem, ha]

theorem sum_eq {D : DMon} {x : ℕ} (ha : a.sem V = a'.sem V) :
    (Prog.sum D x a).sem V = (Prog.sum D x a').sem V := by simp only [Prog.sem, ha]

theorem ren_eq {m : List (ℕ × ℕ)} (ha : a.sem V = a'.sem V) :
    (Prog.ren m a).sem V = (Prog.ren m a').sem V := by simp only [Prog.sem, ha]

theorem sub_eq {x : ℕ} {v : IPoly} (ha : a.sem V = a'.sem V) :
    (Prog.sub x v a).sem V = (Prog.sub x v a').sem V := by simp only [Prog.sem, ha]

theorem no_counts {p : Prog} (h : p.counts = []) (ν : ℕ → ℤ) :
    ∀ c ∈ p.counts, 0 ≤ ipDen ν c := by simp [h]

end DiracULA.LRed
