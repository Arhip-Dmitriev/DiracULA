/-
Copyright 2026 Arkhip A. Dmitriev
Licensed under the Apache License, Version 2.0.
-/
import DiracULA.LLocal

/-!
# Valuations with given values

Concrete valuations that meet the hypotheses of a certificate.
-/

open DiracULA.Sym DiracULA.LSym DiracULA.Lang DiracULA.LLoc

namespace DiracULA.LWit

/-- The number of the coefficient atom `j`: that of `b ∈ B` with `b.1 = j`, else 1. -/
noncomputable def watom (M : ℕ) (B : List (ℕ × Cyc × Cyc)) (j : ℕ) : ℂ :=
  match B.find? fun b => b.1 == j with
  | none => 1
  | some b => cyD M b.2.1

/-- The valuation with dimensions `ds`, coefficient atoms `B` and constant functions. -/
noncomputable def wit (ds : List ℕ) (M : ℕ) (B : List (ℕ × Cyc × Cyc)) : LV :=
  ⟨⟨fun i => ds.getD i 1, fun j =>
    if j % 2 = 0 then watom M B (j / 2) else starRingEnd ℂ (watom M B (j / 2))⟩,
    fun _ _ => 0, fun _ _ => 1⟩

/-- The index variables with values `l`, every other one 0. -/
def wnu (l : List (ℕ × ℤ)) (i : ℕ) : ℤ :=
  match l.find? fun p => p.1 == i with
  | none => 0
  | some p => p.2

/-- Whether every number of `B` has the inverse listed with it. -/
def witB (M : ℕ) (ps : List ℕ) (B : List (ℕ × Cyc × Cyc)) : Bool :=
  B.all fun b => cyZ M ps (cyAdd (cyMul M b.2.1 b.2.2) [(0, -1)])

theorem wit_dv (ds : List ℕ) (M : ℕ) (B : List (ℕ × Cyc × Cyc)) (i : ℕ) :
    (wit ds M B).ρ.dv i = ds.getD i 1 := rfl

theorem wit_atom (ds : List ℕ) (M : ℕ) (B : List (ℕ × Cyc × Cyc)) (k : ℕ) :
    (wit ds M B).ρ.atom (2 * k) = watom M B k := by
  simp [wit]

theorem watom_nil (M j : ℕ) : watom M [] j = 1 := rfl

theorem wit_val (ds : List ℕ) (M : ℕ) (B : List (ℕ × Cyc × Cyc)) (k : ℕ) (a : Cyc)
    (h : (B.find? fun b => b.1 == k).map (fun b => b.2.1) = some a) :
    (wit ds M B).ρ.atom (2 * k) = cyD M a := by
  rw [wit_atom, watom]
  obtain ⟨b, hb, rfl⟩ := Option.map_eq_some_iff.1 h
  rw [hb]

theorem watom_free (M : ℕ) (B : List (ℕ × Cyc × Cyc)) (k : ℕ)
    (h : (B.find? fun b => b.1 == k) = none) : watom M B k = 1 := by
  rw [watom, h]

theorem wit_real (ds : List ℕ) (M : ℕ) (B : List (ℕ × Cyc × Cyc)) (k : ℕ)
    (h : (B.find? fun b => b.1 == k) = none) :
    starRingEnd ℂ ((wit ds M B).ρ.atom (2 * k)) = (wit ds M B).ρ.atom (2 * k) := by
  rw [wit_atom, watom_free M B k h, map_one]

theorem wit_unit (ds : List ℕ) (M : ℕ) (B : List (ℕ × Cyc × Cyc)) (k : ℕ)
    (h : (B.find? fun b => b.1 == k) = none) :
    (wit ds M B).ρ.atom (2 * k) * starRingEnd ℂ ((wit ds M B).ρ.atom (2 * k)) = 1 := by
  rw [wit_atom, watom_free M B k h, map_one, mul_one]

theorem watom_ne (M : ℕ) (hM : 0 < M) (ps : List ℕ) (B : List (ℕ × Cyc × Cyc))
    (h : witB M ps B = true) (j : ℕ) : watom M B j ≠ 0 := by
  unfold watom
  split
  · exact one_ne_zero
  · rename_i b hb
    have h1 := cyZ_ok M ps _ (List.all_eq_true.1 h b (List.mem_of_find?_eq_some hb))
    rw [cyD_add, cyD_mul M hM] at h1
    intro h0
    rw [h0] at h1
    simp [cyD] at h1

theorem wit_ok (ds : List ℕ) (M : ℕ) (ps : List ℕ) (B : List (ℕ × Cyc × Cyc)) (hM : 0 < M)
    (hd : ds.all (fun d => decide (0 < d)) = true) (hB : witB M ps B = true) :
    (wit ds M B).ρ.OK where
  dpos i := by
    rw [wit_dv]
    by_cases h : i < ds.length
    · rw [List.getD_eq_getElem _ _ h]
      exact of_decide_eq_true (List.all_eq_true.1 hd _ (List.getElem_mem h))
    · rw [List.getD_eq_default _ _ (by omega)]; exact Nat.one_pos
  anz j := by
    simp only [wit]
    split_ifs
    · exact watom_ne M hM ps B hB _
    · exact (map_ne_zero _).2 (watom_ne M hM ps B hB _)
  aconj j := by
    simp only [wit]
    have h1 : (2 * j + 1) % 2 ≠ 0 := by omega
    have h2 : (2 * j) % 2 = 0 := by omega
    have h3 : (2 * j + 1) / 2 = j := by omega
    have h4 : 2 * j / 2 = j := by omega
    simp only [h1, h2, h3, h4, ite_true, ite_false]

/-- The ranges `rg` hold at the values `l`. -/
theorem rg_ok (ds : List ℕ) (M : ℕ) (B : List (ℕ × Cyc × Cyc)) (l : List (ℕ × ℤ))
    (rg : List (ℕ × DMon))
    (h : rg.all (fun p => decide (0 ≤ wnu l p.1) &&
      decide (wnu l p.1 < (p.2.den (fun i => ds.getD i 1) : ℤ))) = true) :
    RgOK (wit ds M B) rg (wnu l) := by
  intro p hp
  have h1 := List.all_eq_true.1 h p hp
  rw [Bool.and_eq_true] at h1
  exact ⟨of_decide_eq_true h1.1, of_decide_eq_true h1.2⟩

end DiracULA.LWit
