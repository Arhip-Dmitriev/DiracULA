/-
Copyright 2026 Arkhip A. Dmitriev
Licensed under the Apache License, Version 2.0.
-/
import Mathlib.Basic.Complex.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic

/-!
# Conditions as divisibilities

The readings of `a = b` and `a < b` between integers of known ranges that certificates use for
`ifelse`: a divisibility, and a sum of divisibilities over the values below a bound; the readings
of equal sizes, of equal digit sums and of the connectives.
-/

namespace DiracULA.LCond

open Finset

/-- `[e = 0]` as `[M ∣ e]` for `|e| < M`. -/
theorem eq_read (M : ℕ) (e : ℤ) (h1 : -(M : ℤ) < e) (h2 : e < M) : ((M : ℤ) ∣ e) ↔ e = 0 := by
  constructor
  · intro h
    exact Int.eq_zero_of_abs_lt_dvd h (abs_lt.2 ⟨h1, h2⟩)
  · rintro rfl
    exact dvd_zero _

/-- A sum of indicators over `k < K` true at one value `c` at most. -/
theorem sum_read (K : ℕ) (p : ℕ → Prop) [DecidablePred p] (c : ℤ)
    (h : ∀ k < K, p k ↔ (k : ℤ) = c) :
    (∑ k ∈ range K, if p k then (1 : ℂ) else 0) = if 0 ≤ c ∧ c < K then 1 else 0 := by
  by_cases hc : 0 ≤ c ∧ c < K
  · rw [ite_eq_left hc, Finset.sum_eq_single_of_mem c.toNat (by rw [mem_range]; omega)]
    · rw [ite_eq_left ((h _ (by omega)).2 (by omega))]
    · intro k hk hne
      rw [mem_range] at hk
      rw [ite_eq_right fun hp => hne (by have := (h k hk).1 hp; omega)]
  · rw [ite_eq_right hc]
    refine Finset.sum_eq_zero fun k hk => ?_
    rw [mem_range] at hk
    rw [ite_eq_right fun hp => hc (by have := (h k hk).1 hp; omega)]

/-- `[0 < e]` as `Σ_{k<K} [M ∣ e - 1 - k]` for `K - M < e ≤ K` and `e ≤ M`. -/
theorem pos_read (K M : ℕ) (e : ℤ) (hK : e ≤ K) (h1 : (K : ℤ) - M < e) (h2 : e ≤ M) :
    (∑ k ∈ range K, if (M : ℤ) ∣ e - 1 - k then (1 : ℂ) else 0) = if 0 < e then 1 else 0 := by
  rw [sum_read K _ (e - 1) fun k hk => by
    rw [eq_read M _ (by omega) (by omega)]; omega]
  congr 1
  exact propext ⟨fun h => by omega, fun h => by omega⟩

/-- `[z < K]` as `Σ_{k<K} [m ∣ z - k]` for `0 ≤ z < m` and `K ≤ m`. -/
theorem below_read (K m : ℕ) (z : ℤ) (h0 : 0 ≤ z) (hz : z < m) (hK : K ≤ m) :
    (∑ k ∈ range K, if (m : ℤ) ∣ z - k then (1 : ℂ) else 0) = if z < K then 1 else 0 := by
  rw [sum_read K _ z fun k hk => by rw [eq_read m _ (by omega) (by omega)]; omega]
  congr 1
  exact propext ⟨fun h => by omega, fun h => by omega⟩

/-- `[z < m - C]` as `1 - Σ_{k<C} [m ∣ z + 1 + k]` for `0 ≤ z < m` and `C ≤ m`. -/
theorem top_read (C m : ℕ) (z : ℤ) (h0 : 0 ≤ z) (hz : z < m) (hC : C ≤ m) :
    1 - (∑ k ∈ range C, if (m : ℤ) ∣ z + 1 + k then (1 : ℂ) else 0) =
      if z < (m : ℤ) - C then 1 else 0 := by
  rw [sum_read C _ (m - 1 - z) fun k hk => by
    rw [show z + 1 + (k : ℤ) = (z + 1 + k - m) + m by ring, dvd_add_self_right,
      eq_read m _ (by omega) (by omega)]; omega]
  by_cases h : z < (m : ℤ) - C
  · rw [ite_eq_left h, ite_eq_right (by omega), sub_zero]
  · rw [ite_eq_right h, ite_eq_left (by omega), sub_self]

/-! ## Equality -/

/-- `[z = v]` as `[m ∣ z - v]` for `0 ≤ z, v < m`; `v` a constant or another index. -/
theorem index_read (m : ℕ) (z v : ℤ) (h0 : 0 ≤ z) (hz : z < m) (h1 : 0 ≤ v) (hv : v < m) :
    ((m : ℤ) ∣ z - v) ↔ z = v := by
  rw [eq_read m _ (by omega) (by omega)]; omega

/-- `[z = v]` on a register of `n` base-`d` digits, for a constant `v < d^L` and `L ≤ n`. -/
theorem index_width (d n L : ℕ) (hd : 1 ≤ d) (hn : L ≤ n) (z v : ℤ) (h0 : 0 ≤ z)
    (hz : z < (d ^ n : ℕ)) (h1 : 0 ≤ v) (hv : v < (d ^ L : ℕ)) :
    (((d ^ n : ℕ) : ℤ) ∣ z - v) ↔ z = v :=
  index_read _ z v h0 hz h1 (hv.trans_le (by exact_mod_cast Nat.pow_le_pow_right hd hn))

/-- The bound on `n` is needed: `[z = 2]` on one bit is not `[2 ∣ z - 2]`. -/
theorem index_width_sharp :
    ¬ ∀ z : ℤ, 0 ≤ z → z < (2 ^ 1 : ℕ) → ((((2 ^ 1 : ℕ) : ℤ) ∣ z - 2) ↔ z = 2) := fun h => by
  have := (h 0 (by norm_num) (by norm_num)).1 (by norm_num)
  norm_num at this

/-- `[a x + y = v]` of the digits `x < b`, `y < a` as `[a b ∣ a x + y - v]`. -/
theorem pair_read (a b : ℕ) (x y v : ℤ) (hx : 0 ≤ x) (hx' : x < b) (hy : 0 ≤ y) (hy' : y < a)
    (h1 : 0 ≤ v) (hv : v < (a * b : ℕ)) : (((a * b : ℕ) : ℤ) ∣ a * x + y - v) ↔ a * x + y = v := by
  have h2 : (a : ℤ) * x ≤ a * (b - 1) := mul_le_mul_of_nonneg_left (by omega) (by omega)
  have h3 : 0 ≤ (a : ℤ) * x := by positivity
  push_cast at hv ⊢
  rw [← Nat.cast_mul] at hv ⊢
  exact index_read _ _ v (by omega) (by push_cast; nlinarith) h1 hv

/-- `[g e + c = 0]` is `0` when `g` does not divide `c`. -/
theorem gcd_read (g e c : ℤ) (h : ¬ g ∣ c) : g * e + c ≠ 0 := fun h0 =>
  h ⟨-e, by linear_combination h0⟩

/-- `[g e = 0]` as `[e = 0]`. -/
theorem scale_read (g e : ℤ) (h : g ≠ 0) : g * e = 0 ↔ e = 0 := by simp [h]

/-- `[M = 1]` of a size as `[M ∣ 1]`. -/
theorem size_read (M : ℕ) : ((M : ℤ) ∣ 1) ↔ M = 1 := by
  rw [show (1 : ℤ) = ((1 : ℕ) : ℤ) from rfl, Int.natCast_dvd_natCast, Nat.dvd_one]

/-- `n (d - 1) < d^n`. -/
theorem count_lt (d n : ℕ) (hd : 1 ≤ d) : (n : ℤ) * (d - 1) < ((d ^ n : ℕ) : ℤ) := by
  induction n with
  | zero => simp
  | succ n ih =>
    have h1 : (1 : ℤ) ≤ ((d ^ n : ℕ) : ℤ) := by exact_mod_cast Nat.one_le_pow _ _ hd
    have h2 : (0 : ℤ) ≤ d - 1 := by omega
    rw [pow_succ]; push_cast at ih h1 ⊢
    nlinarith

/-- `[Σ e = 0]` of a combination of digit sums, `|e i| ≤ d - 1` its value at one digit, as
`[d^n ∣ Σ e]`. -/
theorem count_read (d n : ℕ) (hd : 1 ≤ d) (e : ℕ → ℤ) (he : ∀ i, |e i| ≤ d - 1) :
    (((d ^ n : ℕ) : ℤ) ∣ ∑ i ∈ range n, e i) ↔ ∑ i ∈ range n, e i = 0 := by
  have h1 : |∑ i ∈ range n, e i| ≤ n * (d - 1) :=
    (Finset.abs_sum_le_sum_abs _ _).trans
      ((Finset.sum_le_sum fun i _ => he i).trans (by simp; linarith))
  have h2 := abs_lt.1 (h1.trans_lt (count_lt d n hd))
  exact eq_read _ _ h2.1 h2.2

/-- `n` as the sum of `n` ones. -/
theorem width_read (n : ℕ) : ∑ _i ∈ range n, (1 : ℤ) = n := by simp

/-! ## Order -/

/-- `[z < 1]` as `[m ∣ z]`. -/
theorem first_read (m : ℕ) (z : ℤ) (h0 : 0 ≤ z) (hz : z < m) : ((m : ℤ) ∣ z) ↔ z < 1 := by
  rw [eq_read m z (by omega) hz]; omega

/-- `[z < m - 1]` as `1 - [m ∣ z + 1]`. -/
theorem last_read (m : ℕ) (z : ℤ) (h0 : 0 ≤ z) (hz : z < m) :
    1 - (if (m : ℤ) ∣ z + 1 then (1 : ℂ) else 0) = if z < (m : ℤ) - 1 then 1 else 0 := by
  have h := top_read 1 m z h0 hz (by omega)
  rw [Finset.sum_range_one] at h
  simpa only [Nat.cast_zero, add_zero, Nat.cast_one] using h

/-- `[z < K]` on a register of `n` base-`d` digits, for a constant `K ≤ d^L` and `L ≤ n`. -/
theorem below_width (d n L K : ℕ) (hd : 1 ≤ d) (hn : L ≤ n) (hK : K ≤ d ^ L) (z : ℤ) (h0 : 0 ≤ z)
    (hz : z < (d ^ n : ℕ)) :
    (∑ k ∈ range K, if ((d ^ n : ℕ) : ℤ) ∣ z - k then (1 : ℂ) else 0) = if z < K then 1 else 0 :=
  below_read K _ z h0 hz (hK.trans (Nat.pow_le_pow_right hd hn))

/-- `[x < y]` of two indices below `m` as `Σ_{k<m} [2 m ∣ y - x - 1 - k]`. -/
theorem order_read (m : ℕ) (x y : ℤ) (hx : 0 ≤ x) (hx' : x < m) (hy : 0 ≤ y) (hy' : y < m) :
    (∑ k ∈ range m, if ((2 * m : ℕ) : ℤ) ∣ y - x - 1 - k then (1 : ℂ) else 0) =
      if x < y then 1 else 0 := by
  rw [pos_read m (2 * m) (y - x) (by omega) (by push_cast; omega) (by push_cast; omega)]
  congr 1
  exact propext ⟨fun h => by omega, fun h => by omega⟩

/-! ## Connectives -/

/-- `[¬ p]`; `a ≤ b` is `¬ b < a`. -/
theorem not_read (p : Prop) [Decidable p] :
    (1 : ℂ) - (if p then 1 else 0) = if ¬ p then 1 else 0 := by split_ifs <;> simp_all

/-- `[p ∧ q]`. -/
theorem and_read (p q : Prop) [Decidable p] [Decidable q] :
    (if p then (1 : ℂ) else 0) * (if q then 1 else 0) = if p ∧ q then 1 else 0 := by
  split_ifs <;> simp_all

/-- `[p ∨ q]`. -/
theorem or_read (p q : Prop) [Decidable p] [Decidable q] :
    1 - (1 - (if p then (1 : ℂ) else 0)) * (1 - (if q then 1 else 0)) =
      if p ∨ q then 1 else 0 := by split_ifs <;> simp_all

/-- `ifelse(p, a, b)`. -/
theorem ite_read (p : Prop) [Decidable p] (a b : ℂ) :
    (if p then (1 : ℂ) else 0) * a + (1 - (if p then 1 else 0)) * b = if p then a else b := by
  split_ifs <;> simp

end DiracULA.LCond
