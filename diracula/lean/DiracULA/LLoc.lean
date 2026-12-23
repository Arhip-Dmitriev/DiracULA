/-
Copyright 2026 Arkhip A. Dmitriev
Licensed under the Apache License, Version 2.0.
-/
import DiracULA.Lang

/-!
# Digit-local terms

For `N = d^n` with `d` a constant, a term whose sums range over `N` and whose factors read its
variables digit by digit (digit sums, digit products, exclusive or, equality modulo `N`) is a
product over the `n` digit positions of one function of the digits there: `Σ_{x<N} Π_i g(x_i) =
Π_i Σ_{b<d} g(b)` (`prod_sum_dig`). Two such terms are equal for every `n` when the functions of
one digit are. Values of the function are exact cyclotomic numbers.
-/

namespace DiracULA.LLoc

open DiracULA.Sym DiracULA.LSym DiracULA.Lang Complex Finset

/-! ## Cyclotomic numbers -/

/-- `Σ q ω_M^j`. -/
abbrev Cyc := List (ℕ × ℚ)

/-- The value. -/
noncomputable def cyD (M : ℕ) (a : Cyc) : ℂ := (a.map fun t => (t.2 : ℂ) * om M ^ t.1).sum

/-- One more term, merged with the one of its exponent. -/
def cyI (t : ℕ × ℚ) : Cyc → Cyc
  | [] => [t]
  | u :: a => if u.1 = t.1 then (u.1, u.2 + t.2) :: a else u :: cyI t a

def cyAdd (a b : Cyc) : Cyc := b.foldr cyI a

def cyScale (M j : ℕ) (q : ℚ) (a : Cyc) : Cyc := a.map fun t => ((t.1 + j) % M, t.2 * q)

def cyMul (M : ℕ) (a b : Cyc) : Cyc := a.foldr (fun s acc => cyAdd acc (cyScale M s.1 s.2 b)) []

def cyPow (M : ℕ) (a : Cyc) : ℕ → Cyc
  | 0 => [(0, 1)]
  | k + 1 => cyMul M (cyPow M a k) a

theorem cyD_cons (M : ℕ) (t : ℕ × ℚ) (a : Cyc) :
    cyD M (t :: a) = (t.2 : ℂ) * om M ^ t.1 + cyD M a := by simp [cyD]

theorem cyD_I (M : ℕ) (t : ℕ × ℚ) (a : Cyc) :
    cyD M (cyI t a) = (t.2 : ℂ) * om M ^ t.1 + cyD M a := by
  induction a with
  | nil => simp [cyI, cyD]
  | cons u a ih =>
    unfold cyI
    split_ifs with h
    · rw [cyD_cons, cyD_cons, ← h]; push_cast; ring
    · rw [cyD_cons, cyD_cons, ih]; ring

theorem cyD_add (M : ℕ) (a b : Cyc) : cyD M (cyAdd a b) = cyD M a + cyD M b := by
  induction b with
  | nil => simp [cyAdd, cyD]
  | cons t b ih =>
    simp only [cyAdd, List.foldr_cons] at ih ⊢
    rw [cyD_I, ih, cyD_cons]; ring

theorem om_pow_mod (M : ℕ) (hM : 0 < M) (j : ℕ) : om M ^ (j % M) = om M ^ j := by
  conv_rhs => rw [← Nat.div_add_mod j M, pow_add, pow_mul, om_pow_self M hM, one_pow, one_mul]

theorem cyD_scale (M : ℕ) (hM : 0 < M) (j : ℕ) (q : ℚ) (a : Cyc) :
    cyD M (cyScale M j q a) = (q : ℂ) * om M ^ j * cyD M a := by
  induction a with
  | nil => simp [cyScale, cyD]
  | cons t a ih =>
    simp only [cyScale, List.map_cons] at ih ⊢
    rw [cyD_cons, ih, cyD_cons, om_pow_mod M hM, pow_add]; push_cast; ring

theorem cyD_mul (M : ℕ) (hM : 0 < M) (a b : Cyc) :
    cyD M (cyMul M a b) = cyD M a * cyD M b := by
  induction a with
  | nil => simp [cyMul, cyD]
  | cons t a ih =>
    simp only [cyMul, List.foldr_cons] at ih ⊢
    rw [cyD_add, ih, cyD_scale M hM, cyD_cons]; ring

theorem cyD_pow (M : ℕ) (hM : 0 < M) (a : Cyc) (k : ℕ) :
    cyD M (cyPow M a k) = cyD M a ^ k := by
  induction k with
  | zero => simp [cyPow, cyD]
  | succ k ih => rw [cyPow, cyD_mul M hM, ih, pow_succ]

/-- The `p`-part of `M`. -/
def ppart (p M : ℕ) : ℕ := (List.range M).foldl (fun a _ => if (a * p) ∣ M then a * p else a) 1

/-- Whether `ω_M^j` is outside the basis for the prime `p`. -/
def crit (p M j : ℕ) : Bool :=
  let pa := ppart p M
  let m := M / pa
  let u := j * (((List.range pa).find? fun t => m * t % pa == 1 % pa).getD 0) % pa
  decide (pa / p * (p - 1) ≤ u)

/-- `ω_M^j` outside the basis as `-Σ_{0<i<p} ω_M^(j + i M/p)`. -/
def cyRed (p M : ℕ) (a : Cyc) : Cyc :=
  a.foldr (fun t acc =>
    if crit p M t.1 then
      (List.range (p - 1)).foldr (fun i acc => cyI ((t.1 + (i + 1) * (M / p)) % M, -t.2) acc) acc
    else cyI t acc) []

/-- Whether `a` is zero, by the primes `ps` of `M`. -/
def cyZ (M : ℕ) (ps : List ℕ) (a : Cyc) : Bool :=
  decide (0 < M) && ps.all (fun p => decide (2 ≤ p) && decide (p ∣ M)) &&
    (ps.foldl (fun a p => cyRed p M a) a).all fun t => t.2 == 0

theorem om_root_sum (M p : ℕ) (hM : 0 < M) (hp : 2 ≤ p) (hd : p ∣ M) :
    ∑ i ∈ range (p - 1), om M ^ ((i + 1) * (M / p)) = -1 := by
  obtain ⟨m, rfl⟩ := hd
  have hp0 : 0 < p := by omega
  have hm : 0 < m := Nat.pos_of_mul_pos_left hM |> fun h => by
    rcases Nat.eq_zero_or_pos m with h0 | h0
    · subst h0; simp at hM
    · exact h0
  rw [Nat.mul_div_cancel_left m hp0]
  have hz : IsPrimitiveRoot (om (p * m) ^ m) p :=
    (om_prim (p * m) hM).pow hM (by ring)
  have hg := hz.geom_sum_eq_zero (by omega : 1 < p)
  obtain ⟨q, rfl⟩ : ∃ q, p = q + 1 := ⟨p - 1, by omega⟩
  rw [Finset.sum_range_succ'] at hg
  simp only [pow_zero, Nat.add_sub_cancel] at hg ⊢
  have e : ∑ i ∈ range q, om ((q + 1) * m) ^ ((i + 1) * m) =
      ∑ k ∈ range q, (om ((q + 1) * m) ^ m) ^ (k + 1) :=
    Finset.sum_congr rfl fun i _ => by rw [Nat.mul_comm (i + 1) m, pow_mul]
  rw [e]
  linear_combination hg

theorem cyD_red (M p : ℕ) (hM : 0 < M) (hp : 2 ≤ p) (hd : p ∣ M) (a : Cyc) :
    cyD M (cyRed p M a) = cyD M a := by
  induction a with
  | nil => simp [cyRed]
  | cons t a ih =>
    simp only [cyRed, List.foldr_cons] at ih ⊢
    split_ifs with h
    · have key : ∀ (l : List ℕ) (acc : Cyc),
          cyD M (l.foldr (fun i acc => cyI ((t.1 + (i + 1) * (M / p)) % M, -t.2) acc) acc) =
            -(t.2 : ℂ) * om M ^ t.1 * (l.map fun i => om M ^ ((i + 1) * (M / p))).sum +
              cyD M acc := by
        intro l acc
        induction l with
        | nil => simp
        | cons i l il =>
          rw [List.foldr_cons, cyD_I, il, List.map_cons, List.sum_cons]
          simp only
          rw [om_pow_mod M hM, pow_add]; push_cast; ring
      rw [key, ih, cyD_cons]
      have hs : ((List.range (p - 1)).map fun i => om M ^ ((i + 1) * (M / p))).sum = -1 := by
        rw [← om_root_sum M p hM hp hd, ← List.sum_toFinset _ List.nodup_range,
          List.toFinset_range]
      rw [hs]; ring
    · rw [cyD_I, ih, cyD_cons]

theorem cyZ_ok (M : ℕ) (ps : List ℕ) (a : Cyc) (h : cyZ M ps a = true) : cyD M a = 0 := by
  simp only [cyZ, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, beq_iff_eq] at h
  obtain ⟨⟨hM, hp⟩, hz⟩ := h
  have key : ∀ (ps : List ℕ) (a : Cyc), (∀ p ∈ ps, 2 ≤ p ∧ p ∣ M) →
      cyD M (ps.foldl (fun a p => cyRed p M a) a) = cyD M a := by
    intro ps
    induction ps with
    | nil => intro a _; rfl
    | cons p ps ih =>
      intro a h
      rw [List.foldl_cons, ih _ fun q hq => h q (List.mem_cons_of_mem _ hq),
        cyD_red M p hM (h p List.mem_cons_self).1 (h p List.mem_cons_self).2]
  rw [← key ps a hp]
  unfold cyD
  refine List.sum_eq_zero fun z hz' => ?_
  obtain ⟨t, ht, rfl⟩ := List.mem_map.1 hz'
  rw [hz t ht]; simp

/-! ## Sums over digits -/

/-- `Σ_{x < d^n} Π_{i<n} g_i(x_i) = Π_{i<n} Σ_{y<d} g_i(y)`. -/
theorem prod_sum_dig (d : ℕ) (hd : 0 < d) (n : ℕ) (g : ℕ → ℤ → ℂ) :
    ∑ x ∈ range (d ^ n), ∏ i ∈ range n, g i (dig d i x) =
      ∏ i ∈ range n, ∑ y ∈ range d, g i y := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [pow_succ, sum_range_mul, Finset.prod_range_succ, ← ih, Finset.sum_mul]
    refine Finset.sum_congr rfl fun b hb => ?_
    have hb' := Finset.mem_range.1 hb
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun y hy => ?_
    rw [Finset.prod_range_succ]
    congr 1
    · refine Finset.prod_congr rfl fun i hi => ?_
      rw [dig_nat, dig_nat, nat_dig_low d n i b y hd (Finset.mem_range.1 hi)]
    · rw [dig_nat, nat_dig_top d n b y hd hb' (Finset.mem_range.1 hy)]

theorem dig_range (d : ℕ) (hd : 0 < d) (i : ℕ) (x : ℤ) : 0 ≤ dig d i x ∧ dig d i x < d :=
  ⟨Int.emod_nonneg _ (by omega), Int.emod_lt_of_pos _ (by omega)⟩

/-- A residue modulo `d^n` as its digits. -/
theorem emod_digits (d : ℕ) (hd : 0 < d) (n : ℕ) (x : ℤ) :
    x % ((d ^ n : ℕ) : ℤ) = ∑ i ∈ range n, dig d i x * (d : ℤ) ^ i := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Finset.sum_range_succ, ← ih]
    simp only [dig]
    push_cast
    have hp : (0 : ℤ) < (d : ℤ) ^ n := by positivity
    rw [pow_succ, Int.emod_def, Int.emod_def x, Int.emod_def (x / (d : ℤ) ^ n),
      Int.ediv_ediv_of_nonneg hp.le]
    ring

theorem dig_emod (d : ℕ) (hd : 0 < d) (n i : ℕ) (hi : i < n) (x : ℤ) :
    dig d i (x % ((d ^ n : ℕ) : ℤ)) = dig d i x := by
  have hp : (0 : ℤ) < (d : ℤ) ^ i := by positivity
  simp only [dig]
  obtain ⟨k, rfl⟩ : ∃ k, n = i + 1 + k := ⟨n - i - 1, by omega⟩
  push_cast
  rw [Int.emod_def x, show x - (d : ℤ) ^ (i + 1 + k) * (x / (d : ℤ) ^ (i + 1 + k)) =
    x + (d : ℤ) ^ i * (d * (-((d : ℤ) ^ k * (x / (d : ℤ) ^ (i + 1 + k))))) by ring,
    Int.add_mul_ediv_left _ _ hp.ne', Int.add_mul_emod_self_left]

/-- Equality modulo `d^n` is equality of the digits below `n`. -/
theorem dvd_digits (d : ℕ) (hd : 0 < d) (n : ℕ) (a b : ℤ) :
    ((d ^ n : ℕ) : ℤ) ∣ a - b ↔ ∀ i ∈ range n, dig d i a = dig d i b := by
  constructor
  · intro h i hi
    have : a % ((d ^ n : ℕ) : ℤ) = b % ((d ^ n : ℕ) : ℤ) :=
      Int.emod_eq_emod_iff_emod_sub_eq_zero.2 (Int.emod_eq_zero_of_dvd h)
    rw [← dig_emod d hd n i (Finset.mem_range.1 hi) a, this,
      dig_emod d hd n i (Finset.mem_range.1 hi) b]
  · intro h
    apply Int.dvd_of_emod_eq_zero
    apply Int.emod_eq_emod_iff_emod_sub_eq_zero.1
    rw [emod_digits d hd, emod_digits d hd]
    exact Finset.sum_congr rfl fun i hi => by rw [h i hi]

/-- `d^n` divides a sum of `n` values in `[0, d)` only when each is zero. -/
theorem dvd_count (d : ℕ) (hd : 2 ≤ d) (n : ℕ) (e : ℕ → ℤ) (he : ∀ i, 0 ≤ e i ∧ e i < d) :
    ((d ^ n : ℕ) : ℤ) ∣ ∑ i ∈ range n, e i ↔ ∀ i ∈ range n, e i = 0 := by
  have h0 : 0 ≤ ∑ i ∈ range n, e i := Finset.sum_nonneg fun i _ => (he i).1
  have h1 : ∑ i ∈ range n, e i < ((d ^ n : ℕ) : ℤ) := by
    clear h0
    induction n with
    | zero => simp
    | succ n ih =>
      rw [Finset.sum_range_succ, pow_succ]
      have hp : (1 : ℤ) ≤ ((d ^ n : ℕ) : ℤ) := by exact_mod_cast Nat.one_le_pow _ _ (by omega)
      have h2 := (he n).2
      have h3 : (2 : ℤ) ≤ d := by exact_mod_cast hd
      push_cast at ih hp ⊢
      nlinarith
  constructor
  · intro h
    exact (Finset.sum_eq_zero_iff_of_nonneg fun i _ => (he i).1).1
      (by have := Int.emod_eq_of_lt h0 h1; rw [Int.emod_eq_zero_of_dvd h] at this; exact this.symm)
  · intro h
    rw [Finset.sum_eq_zero h]; exact dvd_zero _

theorem prod_ind (s : Finset ℕ) (p : ℕ → Prop) [DecidablePred p] :
    (∏ i ∈ s, if p i then (1 : ℂ) else 0) = if ∀ i ∈ s, p i then 1 else 0 := by
  split_ifs with h
  · exact Finset.prod_eq_one fun i hi => by rw [if_pos (h i hi)]
  · push Not at h
    obtain ⟨i, hi, hn⟩ := h
    exact Finset.prod_eq_zero hi (if_neg hn)

end DiracULA.LLoc
