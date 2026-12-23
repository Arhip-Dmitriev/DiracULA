/-
Copyright 2026 Arkhip A. Dmitriev
Licensed under the Apache License, Version 2.0.
-/
import DiracULA.LLoc
import DiracULA.LRep

/-!
# Closing digit-local differences

`locT` evaluates the function of one digit of a term, its bound variables summed over their
digits; `locZero` closes a sum of terms that cancel in pairs with equal functions.
-/

namespace DiracULA.LLoc

open DiracULA.Sym DiracULA.LSym DiracULA.Lang Complex Finset

/-- Values of variables at one digit position. -/
abbrev Env := List (ℕ × ℤ)

def look : Env → ℕ → Option ℤ
  | [], _ => none
  | p :: E, z => if p.1 = z then some p.2 else look E z

/-- The digit of a word: a variable, `0` or `-1`; `S` holds the variables that are digit sums. -/
def wP (d : ℕ) (E S : Env) : IPoly → Option ℤ
  | [] => some 0
  | [([], c)] => if c = -1 then some ((d : ℤ) - 1) else none
  | [([z], c)] => if c = 1 ∧ look S z = none then look E z else none
  | _ => none

/-- Whether an atom is a sum over digits. -/
def atB (a : Atom) : Bool := a.f == 0 || a.f == 6

/-- An atom's digit, or its summand at one digit. -/
def atS (d : ℕ) (N : DMon) (E S : Env) (a : Atom) : Option ℤ :=
  if a.ks = [] then
    if a.f = 6 ∧ a.dp = [⟨d, []⟩, N] then
      match a.args with
      | [(p, M)] => if M = N then wP d E S p else none
      | _ => none
    else if a.f = 0 ∧ a.dp = [⟨d, []⟩, N] then
      match a.args with
      | [(p, M), (q, M')] =>
        if M = N ∧ M' = N then
          match wP d E S p, wP d E S q with
          | some b, some c => some (b * c)
          | _, _ => none
        else none
      | _ => none
    else if a.f = 4 ∧ a.dp = [⟨d, []⟩, N] then some 1
    else if a.f = 1 ∧ d = 2 then
      match a.args with
      | [(p, M), (q, M')] =>
        if M = N ∧ M' = N then
          match wP d E S p, wP d E S q with
          | some b, some c => some ((b + c) % 2)
          | _, _ => none
        else none
      | _ => none
    else none
  else none

/-- The digits of a table's atoms, read in order. -/
def tabS (d : ℕ) (N : DMon) : List Atom → Env → Env → Option (Env × Env)
  | [], E, S => some (E, S)
  | a :: l, E, S =>
    match atS d N E S a with
    | none => none
    | some v =>
      if atB a then tabS d N l E ((a.id, v) :: S)
      else if look S a.id = none then tabS d N l ((a.id, v) :: E) S else none

/-- The summand at one digit of a linear combination of digit sums. -/
def linS (S : Env) : IPoly → Option ℤ
  | [] => some 0
  | ([z], c) :: p =>
    match look S z, linS S p with
    | some v, some e => some (c * v + e)
    | _, _ => none
  | _ => none

/-- `± (u - v)` as two words. -/
def spl : IPoly → Option (IPoly × IPoly)
  | [([z], c)] => if c = 1 ∨ c = -1 then some ([([z], 1)], []) else none
  | [([x], c), ([y], e)] =>
    if c = 1 ∧ e = -1 ∨ c = -1 ∧ e = 1 then some ([([x], 1)], [([y], 1)]) else none
  | [([], c), ([z], e)] =>
    if c = 1 ∧ e = 1 ∨ c = -1 ∧ e = -1 then some ([([z], 1)], [([], -1)]) else none
  | _ => none

/-- A delta at one digit: equality of words for `sg = 0`, a count of the sign `sg` else. -/
def dlS (d : ℕ) (N : DMon) (E S : Env) (sg : ℤ) (f : Fac) : Option Bool :=
  if f.1 = N then
    if sg = 0 then
      match spl f.2 with
      | some (u, v) =>
        match wP d E S u, wP d E S v with
        | some a, some b => some (decide (a = b))
        | _, _ => none
      | none => none
    else
      match linS S f.2 with
      | some e =>
        if (sg = 1 ∨ sg = -1) ∧ 0 ≤ sg * e ∧ sg * e < d then some (decide (e = 0)) else none
      | none => none
  else none

def dlsS (d : ℕ) (N : DMon) (E S : Env) : List ℤ → List Fac → Option Bool
  | [], [] => some true
  | s :: ss, f :: fs =>
    match dlS d N E S s f, dlsS d N E S ss fs with
    | some a, some b => some (a && b)
    | _, _ => none
  | _, _ => none

/-- The exponent of `ω_M` at one digit. -/
def phS (M : ℕ) (S : Env) : List Fac → Option ℤ
  | [] => some 0
  | f :: fs =>
    match linS S f.2, phS M S fs with
    | some e, some r =>
      if f.1.e = [] ∧ 0 < f.1.c ∧ f.1.c ∣ M then some (e * ((M / f.1.c : ℕ) : ℤ) + r) else none
    | _, _ => none

/-- The powers at one digit; `BT` holds each base and its inverse. -/
def apS (M d : ℕ) (N : DMon) (BT : List (ℕ × Cyc × Cyc)) (E : Env) : List APw → Option Cyc
  | [] => some [(0, 1)]
  | a :: l =>
    match tabS d N a.2.2 E [], apS M d N BT E l with
    | some T, some r =>
      match linS T.2 a.2.1, BT.find? (fun b => b.1 == a.1) with
      | some e, some b =>
        if a.1 < FB then
          some (cyMul M (if 0 ≤ e then cyPow M b.2.1 e.toNat else cyPow M b.2.2 (-e).toNat) r)
        else none
      | _, _ => none
    | _, _ => none

/-- The summand at one digit. -/
def bodyS (M d : ℕ) (N : DMon) (BT : List (ℕ × Cyc × Cyc)) (sg : List ℤ) (t : ATm) (E : Env) :
    Option Cyc :=
  match tabS d N t.ats E [], apS M d N BT E t.aps with
  | some T, some r =>
    match dlsS d N T.1 T.2 sg t.dels, phS M T.2 t.phs with
    | some q, some x => some (if q then cyScale M (x % (M : ℤ)).toNat 1 r else [])
    | _, _ => none
  | _, _ => none

def osum (f : ℕ → Option Cyc) : ℕ → Option Cyc
  | 0 => some []
  | k + 1 =>
    match osum f k, f k with
    | some a, some b => some (cyAdd a b)
    | _, _ => none

/-- The bound variables summed over their digits. -/
def sumS (d : ℕ) (B : Env → Option Cyc) : List ℕ → Env → Option Cyc
  | [], E => B E
  | x :: xs, E => osum (fun y => sumS d B xs ((x, (y : ℤ)) :: E)) d

/-- `√N^a` as `√N^(a % 2)` and `N^(a / 2)`. -/
def sqA : ℕ → List ℤ → List ℤ
  | _, [] => []
  | 0, a :: v => a % 2 :: v
  | k + 1, a :: v => a :: sqA k v

def dpw (d : ℕ) (h : ℤ) : ℚ :=
  if 0 ≤ h then ((d ^ h.toNat : ℕ) : ℚ) else 1 / ((d ^ (-h).toNat : ℕ) : ℚ)

/-- The function of one digit of a term, the constant and the root of `N` apart. -/
def locT (M d ix : ℕ) (N : DMon) (BT : List (ℕ × Cyc × Cyc)) (sg : List ℤ) (t : ATm) (E : Env) :
    Option Cyc :=
  match sumS d (bodyS M d N BT sg t) (t.sums.map (·.1)) E with
  | some r => some (cyScale M 0 (dpw d (t.c.sq.getD ix 0 / 2)) r)
  | none => none

/-- The part of a coefficient `locT` leaves. -/
def cRest (ix : ℕ) (c : CMon) : CMon := { c with q := 0, sq := ztrim (sqA ix c.sq) }

def envs (d : ℕ) : List ℕ → List Env
  | [] => [[]]
  | z :: zs => (List.range d).flatMap fun (y : ℕ) => (envs d zs).map ((z, (y : ℤ)) :: ·)

/-- Whether two terms cancel. -/
def pairOK (M d ix : ℕ) (N : DMon) (ps : List ℕ) (BT : List (ℕ × Cyc × Cyc)) (F : List ℕ)
    (x : (ATm × List ℤ) × (ATm × List ℤ)) : Bool :=
  decide (∀ s ∈ x.1.1.sums, s.2 = N) && decide (∀ s ∈ x.2.1.sums, s.2 = N) &&
    decide (cRest ix x.1.1.c = cRest ix x.2.1.c) && decide (x.1.1.c.q + x.2.1.c.q = 0) &&
    (envs d F).all fun E =>
      match locT M d ix N BT x.1.2 x.1.1 E, locT M d ix N BT x.2.2 x.2.1 E with
      | some a, some b => cyZ M ps (cyAdd a (cyScale M 0 (-1) b))
      | _, _ => false

/-- Whether a base and its inverse multiply to one. -/
def btOK (M : ℕ) (ps : List ℕ) (BT : List (ℕ × Cyc × Cyc)) : Bool :=
  BT.all fun b => cyZ M ps (cyI (0, -1) (cyMul M b.2.1 b.2.2))

/-- Whether the terms cancel in the pairs `xs`. -/
def locZero (M d ix : ℕ) (N : DMon) (ps : List ℕ) (BT : List (ℕ × Cyc × Cyc)) (F : List ℕ)
    (xs : List ((ATm × List ℤ) × (ATm × List ℤ))) (f : List ATm) : Bool :=
  decide (2 ≤ d) && decide (0 < M) && btOK M ps BT &&
    decide (N = ⟨1, List.replicate ix 0 ++ [1]⟩) &&
    f.isPerm (xs.flatMap fun x => [x.1.1, x.2.1]) && xs.all (pairOK M d ix N ps BT F)

/-- The values of the coefficient atoms that stand for constants. -/
def BasesOK (M : ℕ) (BT : List (ℕ × Cyc × Cyc)) (V : LV) : Prop :=
  ∀ b ∈ BT, V.ρ.atom b.1 = cyD M b.2.1

/-! ## Correctness -/

section
variable {d n : ℕ}

/-- The environments `E i`, `S i` hold the digit `i` of each word and its summand of each digit
sum. -/
structure Inv (d n : ℕ) (μ : ℕ → ℤ) (E S : ℕ → Env) : Prop where
  w : ∀ z (b : ℕ → ℤ), (∀ i, look (S i) z = none ∧ look (E i) z = some (b i)) →
    ∀ i < n, dig d i (μ z) = b i
  s : ∀ z (e : ℕ → ℤ), (∀ i, look (S i) z = some (e i)) → μ z = ∑ i ∈ range n, e i

theorem dig_neg_one (d : ℕ) (hd : 0 < d) (i : ℕ) : dig d i (-1) = (d : ℤ) - 1 := by
  have hp : (0 : ℤ) < (d : ℤ) ^ i := by positivity
  simp only [dig]
  have h1 : (-1 : ℤ) / (d : ℤ) ^ i = -1 := by
    rw [Int.ediv_eq_iff_of_pos hp]; constructor <;> nlinarith
  rw [h1]
  have h2 : (0 : ℤ) < d := by exact_mod_cast hd
  rw [show (-1 : ℤ) = (d - 1) + d * (-1) by ring, Int.add_mul_emod_self_left,
    Int.emod_eq_of_lt (by omega) (by omega)]

theorem wP_ok (hd : 0 < d) {μ : ℕ → ℤ} {E S : ℕ → Env} (hI : Inv d n μ E S) (p : IPoly)
    (b : ℕ → ℤ) (h : ∀ i, wP d (E i) (S i) p = some (b i)) :
    ∀ i < n, dig d i (ipDen μ p) = b i := by
  intro i hi
  have h0 := h i
  unfold wP at h0
  split at h0
  · simp only [Option.some.injEq] at h0
    rw [← h0]; simp [ipDen, dig]
  · split_ifs at h0 with hc
    simp only [Option.some.injEq] at h0
    rw [← h0, hc]
    simp only [ipDen, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, imDen,
      List.prod_nil, mul_one, add_zero]
    exact dig_neg_one d hd i
  · next z c =>
    have hs : c = 1 ∧ ∀ i, look (S i) z = none ∧ look (E i) z = some (b i) := by
      constructor
      · split_ifs at h0 with hc; exact hc.1
      · intro j
        have hj := h j
        simp only [wP] at hj
        split_ifs at hj with hc
        exact ⟨hc.2, hj⟩
    rw [hs.1]
    simp only [ipDen, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, imDen,
      List.prod_cons, List.prod_nil, mul_one, add_zero, one_mul]
    exact hI.w z b hs.2 i hi
  · simp at h0

theorem linS_ok {μ : ℕ → ℤ} {E S : ℕ → Env} (hI : Inv d n μ E S) (p : IPoly) (e : ℕ → ℤ)
    (h : ∀ i, linS (S i) p = some (e i)) : ipDen μ p = ∑ i ∈ range n, e i := by
  induction p generalizing e with
  | nil =>
    have : ∀ i, e i = 0 := fun i => by have := h i; simp [linS] at this; exact this.symm
    simp [ipDen, this]
  | cons t p ih =>
    obtain ⟨m, c⟩ := t
    match m, h with
    | [], h => have := h 0; simp [linS] at this
    | _ :: _ :: _, h => have := h 0; simp [linS] at this
    | [z], h =>
      have hx : ∀ i, ∃ v r, look (S i) z = some v ∧ linS (S i) p = some r ∧ c * v + r = e i := by
        intro i
        have hi := h i
        simp only [linS] at hi
        split at hi
        · next v r h1 h2 => exact ⟨v, r, h1, h2, by simpa using hi⟩
        · simp at hi
      choose v r h1 h2 h3 using hx
      rw [ipDen_cons, ih r h2]
      have := hI.s z v h1
      simp only [imDen, List.map_cons, List.map_nil, List.prod_cons, List.prod_nil, mul_one]
      rw [this, Finset.mul_sum, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun i _ => h3 i

variable (V : LV) (N : DMon)

theorem den_c (dv : ℕ → ℕ) (d : ℕ) : DMon.den dv ⟨d, []⟩ = d := by simp [DMon.den, npow]

theorem dig_argV (hd : 0 < d) (hN : N.den V.ρ.dv = d ^ n) (μ : ℕ → ℤ) (p : IPoly) (i : ℕ)
    (hi : i < n) : dig d i (argV V.ρ.dv μ (p, N)) = dig d i (ipDen μ p) := by
  simp only [argV, hN]
  exact dig_emod d hd n i hi _

theorem repunit_dig (d n i : ℕ) (hd : 2 ≤ d) (hi : i < n) :
    dig d i (((d ^ n - 1) / (d - 1) : ℕ) : ℤ) = 1 := by
  have hs : (d ^ n - 1) / (d - 1) = ∑ j ∈ range n, d ^ j := by
    rw [Nat.geomSum_eq hd n]
  rw [hs, dig_nat]
  obtain ⟨k, rfl⟩ : ∃ k, n = i + 1 + k := ⟨n - i - 1, by omega⟩
  rw [Finset.sum_range_add, Finset.sum_range_succ]
  have hlt : ∑ j ∈ range i, d ^ j < d ^ i := by
    rw [Nat.geomSum_eq hd i]
    have : 1 ≤ d ^ i := Nat.one_le_pow _ _ (by omega)
    calc (d ^ i - 1) / (d - 1) ≤ d ^ i - 1 := Nat.div_le_self _ _
      _ < d ^ i := by omega
  have e : ∑ j ∈ range i, d ^ j + d ^ i + ∑ x ∈ range k, d ^ (i + 1 + x) =
      ∑ j ∈ range i, d ^ j + d ^ i * (1 + d * ∑ x ∈ range k, d ^ x) := by
    rw [mul_add, mul_one, ← add_assoc]
    congr 1
    rw [← mul_assoc, Finset.mul_sum]
    exact Finset.sum_congr rfl fun x _ => by rw [← pow_succ, ← pow_add]
  rw [e, Nat.add_mul_div_left _ _ (by positivity), Nat.div_eq_of_lt hlt, zero_add,
    Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt (by omega)]
  rfl

theorem dig_two_xor (a b : ℤ) (ha : 0 ≤ a) (hb : 0 ≤ b) (i : ℕ) :
    dig 2 i ((a.toNat ^^^ b.toNat : ℕ) : ℤ) = (dig 2 i a + dig 2 i b) % 2 := by
  obtain ⟨a, rfl⟩ := Int.eq_ofNat_of_zero_le ha
  obtain ⟨b, rfl⟩ := Int.eq_ofNat_of_zero_le hb
  simp only [Int.toNat_natCast, dig_nat]
  have key : ∀ m : ℕ, m / 2 ^ i % 2 = (m.testBit i).toNat := fun m => by
    rw [Nat.testBit_eq_decide_div_mod_eq]
    rcases Nat.mod_two_eq_zero_or_one (m / 2 ^ i) with h | h <;> simp [h]
  rw [key, key, key, Nat.testBit_xor]
  cases a.testBit i <;> cases b.testBit i <;> rfl

/-- What an atom's digit says of its value. -/
theorem atS_ok (hd : 2 ≤ d) (hN : N.den V.ρ.dv = d ^ n) {μ : ℕ → ℤ} {E S : ℕ → Env}
    (hI : Inv d n μ E S) (a : Atom) (v : ℕ → ℤ) (h : ∀ i, atS d N (E i) (S i) a = some (v i)) :
    (atB a = true → aval V μ a = ∑ i ∈ range n, v i) ∧
      (atB a = false → ∀ i < n, dig d i (aval V μ a) = v i) := by
  have hd0 : 0 < d := by omega
  have hks : a.ks = [] := by
    have := h 0; unfold atS at this; split_ifs at this with h1 <;> first | exact h1 | simp at this
  have hpos : pos d (d ^ n) = range n := pos_pow d n hd
  by_cases h6 : a.f = 6 ∧ a.dp = [⟨d, []⟩, N]
  · have h' : ∀ i, ∃ p, a.args = [(p, N)] ∧ wP d (E i) (S i) p = some (v i) := by
      intro i
      have hi := h i
      unfold atS at hi
      rw [if_pos hks, if_pos h6] at hi
      split at hi
      · next p M he => split_ifs at hi with hM; subst hM; exact ⟨p, he, hi⟩
      · simp at hi
    obtain ⟨p, hp, -⟩ := h' 0
    have hw : ∀ i, wP d (E i) (S i) p = some (v i) := fun i => by
      obtain ⟨q, hq, hv⟩ := h' i
      rw [hp] at hq; simp only [List.cons.injEq, Prod.mk.injEq, and_true] at hq
      rw [hq]; exact hv
    have hb : atB a = true := by simp [atB, h6.1]
    refine ⟨fun _ => ?_, fun hf => by simp [hb] at hf⟩
    have := wP_ok hd0 hI p v hw
    simp only [aval, h6.1, h6.2, hks, hp, bfn, List.map_cons, List.map_nil, List.getD_cons_zero,
      List.getD_cons_succ, den_c, hN, hpos, show (6 : ℕ) < 100 by norm_num, if_true]
    refine Finset.sum_congr rfl fun i hi => ?_
    rw [dig_argV V N hd0 hN μ p i (Finset.mem_range.1 hi)]
    exact this i (Finset.mem_range.1 hi)
  by_cases h0 : a.f = 0 ∧ a.dp = [⟨d, []⟩, N]
  · have h' : ∀ i, ∃ p q x y, a.args = [(p, N), (q, N)] ∧ wP d (E i) (S i) p = some x ∧
        wP d (E i) (S i) q = some y ∧ x * y = v i := by
      intro i
      have hi := h i
      unfold atS at hi
      rw [if_pos hks, if_neg h6, if_pos h0] at hi
      split at hi
      · next p M q M' he =>
        split_ifs at hi with hM
        obtain ⟨rfl, rfl⟩ := hM
        split at hi
        · next x y h1 h2 => exact ⟨p, q, x, y, he, h1, h2, by simpa using hi⟩
        · simp at hi
      · simp at hi
    obtain ⟨p, q, -, -, hp, -⟩ := h' 0
    have hw : ∀ i, ∃ x y, wP d (E i) (S i) p = some x ∧ wP d (E i) (S i) q = some y ∧
        x * y = v i := fun i => by
      obtain ⟨p', q', x, y, hq, r⟩ := h' i
      rw [hp] at hq; simp only [List.cons.injEq, Prod.mk.injEq, and_true] at hq
      rw [hq.1, hq.2]; exact ⟨x, y, r⟩
    choose x y hx hy hxy using hw
    have hb : atB a = true := by simp [atB, h0.1]
    refine ⟨fun _ => ?_, fun hf => by simp [hb] at hf⟩
    have h1 := wP_ok hd0 hI p x hx
    have h2 := wP_ok hd0 hI q y hy
    simp only [aval, h0.1, h0.2, hks, hp, bfn, List.map_cons, List.map_nil, List.getD_cons_zero,
      List.getD_cons_succ, den_c, hN, hpos, show (0 : ℕ) < 100 by norm_num, if_true]
    refine Finset.sum_congr rfl fun i hi => ?_
    rw [dig_argV V N hd0 hN μ p i (Finset.mem_range.1 hi),
      dig_argV V N hd0 hN μ q i (Finset.mem_range.1 hi), h1 i (Finset.mem_range.1 hi),
      h2 i (Finset.mem_range.1 hi), hxy]
  by_cases h4 : a.f = 4 ∧ a.dp = [⟨d, []⟩, N]
  · have hv : ∀ i, v i = 1 := fun i => by
      have hi := h i
      unfold atS at hi
      rw [if_pos hks, if_neg h6, if_neg h0, if_pos h4] at hi
      simpa using hi.symm
    have hb : atB a = false := by simp [atB, h4.1]
    refine ⟨fun hf => by simp [hb] at hf, fun _ i hi => ?_⟩
    simp only [aval, h4.1, h4.2, bfn, List.map_cons, List.map_nil, List.getD_cons_zero,
      List.getD_cons_succ, den_c, hN, show (4 : ℕ) < 100 by norm_num, if_true]
    rw [hv, repunit_dig d n i hd hi]
  by_cases h1 : a.f = 1 ∧ d = 2
  · obtain ⟨hf1, rfl⟩ := h1
    have h' : ∀ i, ∃ p q x y, a.args = [(p, N), (q, N)] ∧ wP 2 (E i) (S i) p = some x ∧
        wP 2 (E i) (S i) q = some y ∧ (x + y) % 2 = v i := by
      intro i
      have hi := h i
      unfold atS at hi
      rw [if_pos hks, if_neg h6, if_neg h0, if_neg h4, if_pos ⟨hf1, rfl⟩] at hi
      split at hi
      · next p M q M' he =>
        split_ifs at hi with hM
        obtain ⟨rfl, rfl⟩ := hM
        split at hi
        · next x y h1 h2 => exact ⟨p, q, x, y, he, h1, h2, by simpa using hi⟩
        · simp at hi
      · simp at hi
    obtain ⟨p, q, -, -, hp, -⟩ := h' 0
    have hw : ∀ i, ∃ x y, wP 2 (E i) (S i) p = some x ∧ wP 2 (E i) (S i) q = some y ∧
        (x + y) % 2 = v i := fun i => by
      obtain ⟨p', q', x, y, hq, r⟩ := h' i
      rw [hp] at hq; simp only [List.cons.injEq, Prod.mk.injEq, and_true] at hq
      rw [hq.1, hq.2]; exact ⟨x, y, r⟩
    choose x y hx hy hxy using hw
    have hb : atB a = false := by simp [atB, hf1]
    refine ⟨fun hf => by simp [hb] at hf, fun _ i hi => ?_⟩
    have h1 := wP_ok hd0 hI p x hx i hi
    have h2 := wP_ok hd0 hI q y hy i hi
    simp only [aval, hf1, hp, bfn, List.map_cons, List.map_nil, List.getD_cons_zero,
      List.getD_cons_succ, show (1 : ℕ) < 100 by norm_num, if_true]
    have hp0 : (0 : ℤ) < ((N.den V.ρ.dv : ℕ) : ℤ) := by rw [hN]; positivity
    have hpos1 : ∀ r : IPoly, 0 ≤ argV V.ρ.dv μ (r, N) := fun r => Int.emod_nonneg _ hp0.ne'
    rw [dig_two_xor _ _ (hpos1 p) (hpos1 q),
      dig_argV V N hd0 hN μ p i hi, dig_argV V N hd0 hN μ q i hi, h1, h2, hxy]
  · exfalso
    have hi := h 0
    unfold atS at hi
    rw [if_pos hks, if_neg h6, if_neg h0, if_neg h4, if_neg h1] at hi
    simp at hi

theorem tabS_ok (hd : 2 ≤ d) (hN : N.den V.ρ.dv = d ^ n) (l : List Atom) {μ : ℕ → ℤ}
    {E S : ℕ → Env} (hI : Inv d n μ E S) (T : ℕ → Env × Env)
    (h : ∀ i, tabS d N l (E i) (S i) = some (T i)) :
    Inv d n (aext V l μ) (fun i => (T i).1) (fun i => (T i).2) := by
  induction l generalizing μ E S with
  | nil =>
    have : ∀ i, T i = (E i, S i) := fun i => by have := h i; simp [tabS] at this; exact this.symm
    simp only [this, aext]; exact hI
  | cons a l ih =>
    have hv : ∀ i, ∃ v, atS d N (E i) (S i) a = some v ∧
        (if atB a then tabS d N l (E i) ((a.id, v) :: S i)
          else if look (S i) a.id = none then tabS d N l ((a.id, v) :: E i) (S i) else none) =
        some (T i) := by
      intro i
      have hi := h i
      simp only [tabS] at hi
      split at hi
      · simp at hi
      · next v hv => exact ⟨v, hv, hi⟩
    choose v hv1 hv2 using hv
    obtain ⟨hsc, hwd⟩ := atS_ok V N hd hN hI a v hv1
    simp only [aext]
    by_cases hb : atB a = true
    · simp only [hb, if_true] at hv2
      refine ih ⟨?_, ?_⟩ hv2
      · intro z b hz i hi
        have hne : a.id ≠ z := fun e => by have := (hz 0).1; simp [look, e] at this
        rw [Function.update_of_ne hne.symm]
        refine hI.w z b (fun j => ?_) i hi
        have := hz j
        simpa [look, hne] using this
      · intro z e hz
        by_cases hne : a.id = z
        · subst hne
          have he : ∀ i, v i = e i := fun i => by have := hz i; simpa [look] using this
          rw [Function.update_self, hsc hb]
          exact Finset.sum_congr rfl fun i _ => he i
        · rw [Function.update_of_ne (Ne.symm hne)]
          exact hI.s z e fun i => by have := hz i; simpa [look, hne] using this
    · have hbf : atB a = false := by simpa using hb
      simp only [hbf, Bool.false_eq_true, if_false] at hv2
      have hn : ∀ i, look (S i) a.id = none := fun i => by
        have := hv2 i; split_ifs at this with h1; exact h1
      have hv3 : ∀ i, tabS d N l ((a.id, v i) :: E i) (S i) = some (T i) := fun i => by
        have := hv2 i; rwa [if_pos (hn i)] at this
      refine ih ⟨?_, ?_⟩ hv3
      · intro z b hz i hi
        by_cases hne : a.id = z
        · subst hne
          have he : ∀ i, v i = b i := fun i => by have := (hz i).2; simpa [look] using this
          rw [Function.update_self, hwd hbf i hi, he]
        · rw [Function.update_of_ne (Ne.symm hne)]
          refine hI.w z b (fun j => ?_) i hi
          have := hz j
          simpa [look, hne] using this
      · intro z e hz
        have hne : z ≠ a.id := fun e' => by have := hz 0; rw [e', hn 0] at this; simp at this
        rw [Function.update_of_ne hne]
        exact hI.s z e hz

theorem spl_ok (p u v : IPoly) (h : spl p = some (u, v)) (μ : ℕ → ℤ) :
    ipDen μ p = ipDen μ u - ipDen μ v ∨ ipDen μ p = -(ipDen μ u - ipDen μ v) := by
  unfold spl at h
  split at h
  · split_ifs at h with hc
    simp only [Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    rcases hc with rfl | rfl <;> simp [ipDen, imDen]
  · split_ifs at h with hc
    simp only [Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    rcases hc with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · left; (simp [ipDen, imDen] <;> ring)
    · right; (simp [ipDen, imDen] <;> ring)
  · split_ifs at h with hc
    simp only [Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    rcases hc with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · left; (simp [ipDen, imDen] <;> ring)
    · right; (simp [ipDen, imDen] <;> ring)
  · simp at h

theorem dlS_ok (hd : 2 ≤ d) (hN : N.den V.ρ.dv = d ^ n) {μ : ℕ → ℤ} {E S : ℕ → Env}
    (hI : Inv d n μ E S) (sg : ℤ) (f : Fac) (q : ℕ → Bool)
    (h : ∀ i, dlS d N (E i) (S i) sg f = some (q i)) :
    delV V.ρ.dv μ f = ∏ i ∈ range n, if q i = true then (1 : ℂ) else 0 := by
  have hf : f.1 = N := by
    have := h 0; unfold dlS at this; split_ifs at this with h1 <;> first | exact h1 | simp at this
  rw [prod_ind]
  unfold delV
  rw [hf, hN]
  refine if_congr ?_ rfl rfl
  by_cases hs : sg = 0
  · have h' : ∀ i, ∃ u v a b, spl f.2 = some (u, v) ∧ wP d (E i) (S i) u = some a ∧
        wP d (E i) (S i) v = some b ∧ decide (a = b) = q i := by
      intro i
      have hi := h i
      unfold dlS at hi
      rw [if_pos hf, if_pos hs] at hi
      split at hi
      · next u v he =>
        split at hi
        · next a b h1 h2 => exact ⟨u, v, a, b, he, h1, h2, by simpa using hi⟩
        · simp at hi
      · simp at hi
    obtain ⟨u, v, -, -, hp, -⟩ := h' 0
    have hw : ∀ i, ∃ a b, wP d (E i) (S i) u = some a ∧ wP d (E i) (S i) v = some b ∧
        decide (a = b) = q i := fun i => by
      obtain ⟨u', v', a, b, hq, r⟩ := h' i
      rw [hp] at hq; simp only [Option.some.injEq, Prod.mk.injEq] at hq
      rw [hq.1, hq.2]; exact ⟨a, b, r⟩
    choose a b ha hb hab using hw
    have h1 := wP_ok (by omega) hI u a ha
    have h2 := wP_ok (by omega) hI v b hb
    have e : ((d ^ n : ℕ) : ℤ) ∣ ipDen μ f.2 ↔ ((d ^ n : ℕ) : ℤ) ∣ ipDen μ u - ipDen μ v := by
      rcases spl_ok f.2 u v hp μ with e | e <;> rw [e]
      exact dvd_neg
    rw [e, dvd_digits d (by omega)]
    refine forall₂_congr fun i hi => ?_
    rw [h1 i (Finset.mem_range.1 hi), h2 i (Finset.mem_range.1 hi), ← hab i]
    simp
  · have h' : ∀ i, ∃ e, linS (S i) f.2 = some e ∧ (sg = 1 ∨ sg = -1) ∧ 0 ≤ sg * e ∧ sg * e < d ∧
        decide (e = 0) = q i := by
      intro i
      have hi := h i
      unfold dlS at hi
      rw [if_pos hf, if_neg hs] at hi
      split at hi
      · next e he =>
        split_ifs at hi with hc
        exact ⟨e, he, hc.1, hc.2.1, hc.2.2, by simpa using hi⟩
      · simp at hi
    choose e he hsg h0 h1 hq using h'
    have hl := linS_ok hI f.2 e he
    have hm : ((d ^ n : ℕ) : ℤ) ∣ ipDen μ f.2 ↔ ((d ^ n : ℕ) : ℤ) ∣ ∑ i ∈ range n, sg * e i := by
      rw [← Finset.mul_sum, ← hl]
      rcases hsg 0 with r | r <;> rw [r]
      · rw [one_mul]
      · rw [neg_one_mul, dvd_neg]
    rw [hm, dvd_count d hd n (fun i => sg * e i) fun i => ⟨h0 i, h1 i⟩]
    refine forall₂_congr fun i _ => ?_
    rw [← hq i]
    simp [hs]

theorem dlsS_ok (hd : 2 ≤ d) (hN : N.den V.ρ.dv = d ^ n) {μ : ℕ → ℤ} {E S : ℕ → Env}
    (hI : Inv d n μ E S) (sg : List ℤ) (fs : List Fac) (q : ℕ → Bool)
    (h : ∀ i, dlsS d N (E i) (S i) sg fs = some (q i)) :
    (fs.map (delV V.ρ.dv μ)).prod = ∏ i ∈ range n, if q i = true then (1 : ℂ) else 0 := by
  induction fs generalizing sg q with
  | nil =>
    cases sg with
    | nil =>
      have : ∀ i, q i = true := fun i => by have := h i; simp [dlsS] at this; exact this
      simp [this]
    | cons s sg => have := h 0; simp [dlsS] at this
  | cons f fs ih =>
    cases sg with
    | nil => have := h 0; simp [dlsS] at this
    | cons s sg =>
      have h' : ∀ i, ∃ a b, dlS d N (E i) (S i) s f = some a ∧
          dlsS d N (E i) (S i) sg fs = some b ∧ (a && b) = q i := by
        intro i
        have hi := h i
        simp only [dlsS] at hi
        split at hi
        · next a b h1 h2 => exact ⟨a, b, h1, h2, by simpa using hi⟩
        · simp at hi
      choose a b h1 h2 h3 using h'
      rw [List.map_cons, List.prod_cons, dlS_ok V N hd hN hI s f a h1, ih sg b h2,
        ← Finset.prod_mul_distrib]
      refine Finset.prod_congr rfl fun i _ => ?_
      rw [← h3 i]
      cases a i <;> cases b i <;> simp

theorem om_dvd (M m : ℕ) (hm : 0 < m) (hM : 0 < M) (h : m ∣ M) : om m = om M ^ (M / m) := by
  obtain ⟨k, rfl⟩ := h
  have hk : 0 < k := by
    rcases Nat.eq_zero_or_pos k with h0 | h0
    · subst h0; simp at hM
    · exact h0
  rw [Nat.mul_div_cancel_left k hm]
  simp only [om]
  rw [← Complex.exp_nat_mul]
  congr 1
  have h1 : (m : ℂ) ≠ 0 := by exact_mod_cast hm.ne'
  have h2 : (k : ℂ) ≠ 0 := by exact_mod_cast hk.ne'
  push_cast
  field_simp

theorem zpow_sum' (z : ℂ) (hz : z ≠ 0) (s : Finset ℕ) (e : ℕ → ℤ) :
    z ^ (∑ i ∈ s, e i) = ∏ i ∈ s, z ^ e i := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | insert a s ha ih => rw [Finset.sum_insert ha, Finset.prod_insert ha, zpow_add₀ hz, ih]

theorem phS_ok (M : ℕ) (hM : 0 < M) {μ : ℕ → ℤ} {E S : ℕ → Env} (hI : Inv d n μ E S)
    (fs : List Fac) (x : ℕ → ℤ) (h : ∀ i, phS M (S i) fs = some (x i)) :
    (fs.map (phV V.ρ.dv μ)).prod = ∏ i ∈ range n, om M ^ x i := by
  have hz := om_ne_zero M hM
  induction fs generalizing x with
  | nil =>
    have : ∀ i, x i = 0 := fun i => by have := h i; simp [phS] at this; exact this.symm
    simp [this]
  | cons f fs ih =>
    have h' : ∀ i, ∃ e r, linS (S i) f.2 = some e ∧ phS M (S i) fs = some r ∧
        (f.1.e = [] ∧ 0 < f.1.c ∧ f.1.c ∣ M) ∧ e * ((M / f.1.c : ℕ) : ℤ) + r = x i := by
      intro i
      have hi := h i
      simp only [phS] at hi
      split at hi
      · next e r h1 h2 =>
        split_ifs at hi with hc
        exact ⟨e, r, h1, h2, hc, by simpa using hi⟩
      · simp at hi
    choose e r h1 h2 h3 h4 using h'
    obtain ⟨he, hc, hdv⟩ := h3 0
    rw [List.map_cons, List.prod_cons, ih r h2]
    have hden : f.1.den V.ρ.dv = f.1.c := by simp [DMon.den, he, npow]
    unfold phV
    rw [hden, om_dvd M f.1.c hc hM hdv, linS_ok hI f.2 e h1, ← zpow_natCast, ← zpow_mul,
      Finset.mul_sum, zpow_sum' _ hz, ← Finset.prod_mul_distrib]
    refine Finset.prod_congr rfl fun i _ => ?_
    rw [← zpow_add₀ hz, ← h4 i]
    congr 1; ring

theorem apS_ok (hd : 2 ≤ d) (hN : N.den V.ρ.dv = d ^ n) (M : ℕ) (hM : 0 < M)
    (BT : List (ℕ × Cyc × Cyc)) (hB : BasesOK M BT V)
    (hB1 : ∀ b ∈ BT, cyD M b.2.1 * cyD M b.2.2 = 1) {μ : ℕ → ℤ} {E : ℕ → Env}
    (hI : Inv d n μ E fun _ => []) (l : List APw) (r : ℕ → Cyc)
    (h : ∀ i, apS M d N BT (E i) l = some (r i)) :
    apsV V l μ = ∏ i ∈ range n, cyD M (r i) := by
  induction l generalizing r with
  | nil =>
    have : ∀ i, r i = [(0, 1)] := fun i => by have := h i; simp [apS] at this; exact this.symm
    simp [this, apsV, cyD]
  | cons a l ih =>
    have h' : ∀ i, ∃ T r' e b, tabS d N a.2.2 (E i) [] = some T ∧ apS M d N BT (E i) l = some r' ∧
        linS T.2 a.2.1 = some e ∧ BT.find? (fun b => b.1 == a.1) = some b ∧ a.1 < FB ∧
        cyMul M (if 0 ≤ e then cyPow M b.2.1 e.toNat else cyPow M b.2.2 (-e).toNat) r' = r i := by
      intro i
      have hi := h i
      simp only [apS] at hi
      split at hi
      · next T r' h1 h2 =>
        split at hi
        · next e b h3 h4 =>
          split_ifs at hi with hF
          · exact ⟨T, r', e, b, h1, h2, h3, h4, hF, by simp [*] at hi ⊢; exact hi⟩
          · exact ⟨T, r', e, b, h1, h2, h3, h4, hF, by simp [*] at hi ⊢; exact hi⟩
        · simp at hi
      · simp at hi
    choose T r' e b h1 h2 h3 h4 h5 h6 using h'
    have hb0 : ∀ i, b i = b 0 := fun i => by
      have := h4 i; rw [h4 0] at this; simpa using this.symm
    have hmem : b 0 ∈ BT := List.mem_of_find?_eq_some (h4 0)
    have hid : (b 0).1 = a.1 := by simpa using List.find?_some (h4 0)
    have hT := tabS_ok V N hd hN a.2.2 hI T h1
    have hl := linS_ok hT a.2.1 e h3
    have hat : V.ρ.atom a.1 = cyD M (b 0).2.1 := by rw [← hid]; exact hB _ hmem
    have h11 := hB1 _ hmem
    have hne : cyD M (b 0).2.1 ≠ 0 := left_ne_zero_of_mul_eq_one h11
    have hinv : cyD M (b 0).2.2 = (cyD M (b 0).2.1)⁻¹ := eq_inv_of_mul_eq_one_right h11
    have hcons : apsV V (a :: l) μ = apF V a.1 (ipDen (aext V a.2.2 μ) a.2.1) * apsV V l μ := by
      simp [apsV]
    rw [hcons, ih r' h2, hl]
    have hap : apF V a.1 (∑ i ∈ range n, e i) = V.ρ.atom a.1 ^ (∑ i ∈ range n, e i) := by
      unfold apF; rw [if_pos (h5 0)]
    rw [hap, hat, zpow_sum' _ hne, ← Finset.prod_mul_distrib]
    refine Finset.prod_congr rfl fun i _ => ?_
    rw [← h6 i, cyD_mul M hM, hb0 i]
    congr 1
    split_ifs with hs
    · rw [cyD_pow M hM, ← zpow_natCast, Int.toNat_of_nonneg hs]
    · rw [cyD_pow M hM, hinv, inv_pow, ← zpow_natCast, Int.toNat_of_nonneg (by omega), zpow_neg,
        inv_inv]

theorem bodyS_ok (hd : 2 ≤ d) (hN : N.den V.ρ.dv = d ^ n) (M : ℕ) (hM : 0 < M)
    (BT : List (ℕ × Cyc × Cyc)) (hB : BasesOK M BT V)
    (hB1 : ∀ b ∈ BT, cyD M b.2.1 * cyD M b.2.2 = 1) (sg : List ℤ) (t : ATm) {μ : ℕ → ℤ}
    {E : ℕ → Env} (hI : Inv d n μ E fun _ => []) (r : ℕ → Cyc)
    (h : ∀ i, bodyS M d N BT sg t (E i) = some (r i)) :
    abody V t μ = ∏ i ∈ range n, cyD M (r i) := by
  have h' : ∀ i, ∃ T r' q x, tabS d N t.ats (E i) [] = some T ∧
      apS M d N BT (E i) t.aps = some r' ∧ dlsS d N T.1 T.2 sg t.dels = some q ∧
      phS M T.2 t.phs = some x ∧
      (if q = true then cyScale M (x % (M : ℤ)).toNat 1 r' else []) = r i := by
    intro i
    have hi := h i
    unfold bodyS at hi
    split at hi
    · next T r' h1 h2 =>
      split at hi
      · next q x h3 h4 => exact ⟨T, r', q, x, h1, h2, h3, h4, by simpa using hi⟩
      · simp at hi
    · simp at hi
  choose T r' q x h1 h2 h3 h4 h5 using h'
  have hT := tabS_ok V N hd hN t.ats hI T h1
  unfold abody bodyOf
  rw [dlsS_ok V N hd hN hT sg t.dels q h3, phS_ok V M hM hT t.phs x h4,
    apS_ok V N hd hN M hM BT hB hB1 hI t.aps r' h2, ← Finset.prod_mul_distrib,
    ← Finset.prod_mul_distrib]
  refine Finset.prod_congr rfl fun i _ => ?_
  rw [← h5 i]
  have hx : om M ^ (x i % (M : ℤ)).toNat = om M ^ x i := by
    rw [← zpow_natCast, Int.toNat_of_nonneg (Int.emod_nonneg _ (by omega))]
    exact om_zpow_congr M hM _ _ (by
      rw [show x i % (M : ℤ) - x i = (M : ℤ) * (-(x i / M)) by rw [Int.emod_def]; ring]
      exact dvd_mul_right _ _)
  by_cases hq : q i = true
  · rw [if_pos hq, if_pos hq, cyD_scale M hM, hx]; push_cast; ring
  · rw [if_neg hq, if_neg hq]; simp [cyD]

theorem osum_ok (M : ℕ) (f : ℕ → Option Cyc) (k : ℕ) (r : Cyc) (h : osum f k = some r) :
    ∃ g : ℕ → Cyc, (∀ y < k, f y = some (g y)) ∧ cyD M r = ∑ y ∈ range k, cyD M (g y) := by
  induction k generalizing r with
  | zero => simp only [osum, Option.some.injEq] at h; subst h; exact ⟨fun _ => [], by simp, by simp [cyD]⟩
  | succ k ih =>
    simp only [osum] at h
    split at h
    · next a b h1 h2 =>
      simp only [Option.some.injEq] at h
      subst h
      obtain ⟨g, hg, hs⟩ := ih a h1
      refine ⟨fun y => if y = k then b else g y, fun y hy => ?_, ?_⟩
      · by_cases e : y = k
        · subst e; simp [h2]
        · simp [e, hg y (by omega)]
      · rw [Finset.sum_range_succ, cyD_add, hs]
        simp only [if_true]
        congr 1
        refine Finset.sum_congr rfl fun y hy => ?_
        rw [if_neg (by have := Finset.mem_range.1 hy; omega)]
    · simp at h

theorem sumS_ok (hd : 2 ≤ d) (hN : N.den V.ρ.dv = d ^ n) (M : ℕ) (B : Env → Option Cyc)
    (F : (ℕ → ℤ) → ℂ)
    (hF : ∀ (μ : ℕ → ℤ) (E : ℕ → Env) (r : ℕ → Cyc), Inv d n μ E (fun _ => []) →
      (∀ i, B (E i) = some (r i)) → F μ = ∏ i ∈ range n, cyD M (r i))
    (s : List (ℕ × DMon)) (hs : ∀ p ∈ s, p.2 = N) (μ : ℕ → ℤ) (E : ℕ → Env) (r : ℕ → Cyc)
    (hI : Inv d n μ E fun _ => []) (h : ∀ i, sumS d B (s.map (·.1)) (E i) = some (r i)) :
    sumsV V.ρ.dv s F μ = ∏ i ∈ range n, cyD M (r i) := by
  induction s generalizing μ E r with
  | nil => exact hF μ E r hI h
  | cons p s ih =>
    simp only [List.map_cons, sumS] at h
    have h' := fun i => osum_ok M _ _ _ (h i)
    choose g hg hs' using h'
    simp only [sumsV]
    rw [hs p List.mem_cons_self, hN]
    have hstep : ∀ j ∈ range (d ^ n), sumsV V.ρ.dv s F (Function.update μ p.1 (j : ℤ)) =
        ∏ i ∈ range n, cyD M (g i (dig d i j).toNat) := by
      intro j _
      refine ih (fun q hq => hs q (List.mem_cons_of_mem _ hq)) _
        (fun i => (p.1, dig d i j) :: E i) _ ⟨?_, ?_⟩ fun i => ?_
      · intro z b hz i hi
        by_cases hne : p.1 = z
        · subst hne
          have := (hz i).2
          simp only [look, if_true, Option.some.injEq] at this
          rw [Function.update_self, this]
        · rw [Function.update_of_ne (Ne.symm hne)]
          exact hI.w z b (fun j => ⟨rfl, by have := (hz j).2; simpa [look, hne] using this⟩) i hi
      · intro z e hz; have := hz 0; simp [look] at this
      · obtain ⟨h0, h1⟩ := dig_range d (by omega) i j
        have := hg i (dig d i j).toNat (by omega)
        rwa [Int.toNat_of_nonneg h0] at this
    rw [Finset.sum_congr rfl hstep,
      prod_sum_dig d (by omega) n fun i y => cyD M (g i y.toNat)]
    exact Finset.prod_congr rfl fun i _ => by rw [hs' i]; simp

theorem zpw_sqA (f : ℕ → ℂ) (hf : ∀ i, f i ≠ 0) (ix : ℕ) (v : List ℤ) (k : ℕ) :
    zpw f k v = zpw f k (sqA ix v) * f (k + ix) ^ (2 * (v.getD ix 0 / 2)) := by
  induction v generalizing ix k with
  | nil => simp [sqA]
  | cons a v ih =>
    cases ix with
    | zero =>
      simp only [sqA, zpw, List.getD_cons_zero, add_zero]
      conv_lhs => rw [← Int.emod_add_mul_ediv a 2, zpow_add₀ (hf k)]
      ring
    | succ ix =>
      simp only [sqA, zpw, List.getD_cons_succ]
      rw [ih ix (k + 1), show k + 1 + ix = k + (ix + 1) by ring]; ring

theorem dpw_ok (d : ℕ) (h : ℤ) : ((dpw d h : ℚ) : ℂ) = (d : ℂ) ^ h := by
  unfold dpw
  split_ifs with h0
  · push_cast
    rw [← zpow_natCast, Int.toNat_of_nonneg h0]
  · push_cast
    rw [← zpow_natCast, Int.toNat_of_nonneg (by omega), zpow_neg, one_div, inv_inv]

theorem locT_ok (hρ : V.ρ.OK) (hd : 2 ≤ d) (hN : N.den V.ρ.dv = d ^ n) (M ix : ℕ) (hM : 0 < M)
    (hix : N = ⟨1, List.replicate ix 0 ++ [1]⟩) (BT : List (ℕ × Cyc × Cyc))
    (hB : BasesOK M BT V) (hB1 : ∀ b ∈ BT, cyD M b.2.1 * cyD M b.2.2 = 1) (sg : List ℤ) (t : ATm)
    (hs : ∀ p ∈ t.sums, p.2 = N) (ν : ℕ → ℤ) (E : ℕ → Env) (hI : Inv d n ν E fun _ => [])
    (r : ℕ → Cyc) (h : ∀ i, locT M d ix N BT sg t (E i) = some (r i)) :
    t.den V ν = (t.c.q : ℂ) * (CMon.den V.ρ { cRest ix t.c with q := 1 }) *
      ∏ i ∈ range n, cyD M (r i) := by
  have h' : ∀ i, ∃ r', sumS d (bodyS M d N BT sg t) (t.sums.map (·.1)) (E i) = some r' ∧
      cyScale M 0 (dpw d (t.c.sq.getD ix 0 / 2)) r' = r i := by
    intro i
    have hi := h i
    unfold locT at hi
    split at hi
    · next r' hr => exact ⟨r', hr, by simpa using hi⟩
    · simp at hi
  choose r' h1 h2 using h'
  have hsum := sumS_ok V N hd hN M (bodyS M d N BT sg t) (abody V t)
    (fun μ E r hI h => bodyS_ok V N hd hN M hM BT hB hB1 sg t hI r h) t.sums hs ν E r' hI h1
  have hdv : V.ρ.dv ix = d ^ n := by
    rw [← hN, hix]
    have : ∀ k j, npow V.ρ.dv k (List.replicate j 0 ++ [1]) = V.ρ.dv (k + j) := by
      intro k j
      induction j generalizing k with
      | zero => simp [npow]
      | succ j ih =>
        simp only [List.replicate_succ, List.cons_append, npow, pow_zero, one_mul]
        rw [ih]; congr 1; ring
    simp [DMon.den, this]
  have hrt : rtv V.ρ.dv ix ^ (2 * (t.c.sq.getD ix 0 / 2)) =
      ∏ i ∈ range n, ((dpw d (t.c.sq.getD ix 0 / 2) : ℚ) : ℂ) := by
    rw [zpow_mul, show rtv V.ρ.dv ix ^ (2 : ℤ) = ((d ^ n : ℕ) : ℂ) by
      rw [rtv, hdv]; exact_mod_cast rt_sq' (d ^ n), Finset.prod_const, Finset.card_range, dpw_ok]
    push_cast
    rw [← zpow_natCast, ← zpow_natCast, ← zpow_mul, ← zpow_mul, mul_comm]
  unfold ATm.den
  rw [hsum]
  have hc : t.c.den V.ρ = (t.c.q : ℂ) * (CMon.den V.ρ { cRest ix t.c with q := 1 }) *
      rtv V.ρ.dv ix ^ (2 * (t.c.sq.getD ix 0 / 2)) := by
    have := zpw_sqA (rtv V.ρ.dv) (rt_ne' V.ρ hρ) ix t.c.sq 0
    simp only [CMon.den, cRest, zpw_ztrim]
    rw [this, zero_add]; push_cast; ring
  rw [hc, hrt, mul_assoc, ← Finset.prod_mul_distrib]
  congr 1
  refine Finset.prod_congr rfl fun i _ => ?_
  rw [← h2 i, cyD_scale M hM, pow_zero, mul_one]

theorem envs_mem (d : ℕ) (F : List ℕ) (σ : ℕ → ℤ) (h : ∀ z, 0 ≤ σ z ∧ σ z < d) :
    F.map (fun z => (z, σ z)) ∈ envs d F := by
  induction F with
  | nil => simp [envs]
  | cons z F ih =>
    simp only [envs, List.map_cons, List.mem_flatMap, List.mem_range, List.mem_map]
    have h1 := h z
    refine ⟨(σ z).toNat, (Int.toNat_lt h1.1).2 h1.2, _, ih, ?_⟩
    rw [Int.toNat_of_nonneg h1.1]

theorem look_map (F : List ℕ) (σ : ℕ → ℤ) (z : ℕ) (b : ℤ)
    (h : look (F.map fun z => (z, σ z)) z = some b) : σ z = b := by
  induction F with
  | nil => simp [look] at h
  | cons y F ih =>
    simp only [List.map_cons, look] at h
    split_ifs at h with e
    · subst e; simpa using h
    · exact ih h

theorem locZero_ok (hρ : V.ρ.OK) (d ix M n : ℕ) (hN : N.den V.ρ.dv = d ^ n) (ps : List ℕ)
    (BT : List (ℕ × Cyc × Cyc)) (hB : BasesOK M BT V) (F : List ℕ)
    (xs : List ((ATm × List ℤ) × (ATm × List ℤ))) (f : List ATm)
    (h : locZero M d ix N ps BT F xs f = true) (ν : ℕ → ℤ) : axDen V ν f = 0 := by
  simp only [locZero, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at h
  obtain ⟨⟨⟨⟨⟨hd, hM⟩, hbt⟩, hix⟩, hperm⟩, hall⟩ := h
  have hB1 : ∀ b ∈ BT, cyD M b.2.1 * cyD M b.2.2 = 1 := fun b hb => by
    simp only [btOK, List.all_eq_true] at hbt
    have := cyZ_ok M ps _ (hbt b hb)
    rw [cyD_I, cyD_mul M hM] at this
    push_cast at this
    linear_combination this
  have hp : axDen V ν f = axDen V ν (xs.flatMap fun x => [x.1.1, x.2.1]) := by
    unfold axDen
    exact ((List.isPerm_iff.1 hperm).map _).sum_eq
  rw [hp]
  clear hp hperm
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    rw [List.flatMap_cons, axDen_append, ih fun y hy => hall y (List.mem_cons_of_mem _ hy), add_zero]
    have hx := hall x List.mem_cons_self
    simp only [pairOK, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at hx
    obtain ⟨⟨⟨⟨hs1, hs2⟩, hr⟩, hq⟩, hE⟩ := hx
    set E : ℕ → Env := fun i => F.map fun z => (z, dig d i (ν z)) with hEd
    have hI : Inv d n ν E fun _ => [] :=
      ⟨fun z b hz i _ => look_map F (fun z => dig d i (ν z)) z (b i) (hz i).2,
        fun z e hz => by have := hz 0; simp [look] at this⟩
    have hv : ∀ i, ∃ a b, locT M d ix N BT x.1.2 x.1.1 (E i) = some a ∧
        locT M d ix N BT x.2.2 x.2.1 (E i) = some b ∧ cyD M a = cyD M b := by
      intro i
      have := hE (E i) (envs_mem d F _ fun z => dig_range d (by omega) i (ν z))
      split at this
      · next a b h1 h2 =>
        refine ⟨a, b, h1, h2, ?_⟩
        have hz := cyZ_ok M ps _ this
        rw [cyD_add, cyD_scale M hM] at hz
        push_cast at hz
        linear_combination hz
      · simp at this
    choose a b h1 h2 h3 using hv
    have e1 := locT_ok V N hρ hd hN M ix hM hix BT hB hB1 x.1.2 x.1.1 hs1 ν E hI a h1
    have e2 := locT_ok V N hρ hd hN M ix hM hix BT hB hB1 x.2.2 x.2.1 hs2 ν E hI b h2
    simp only [axDen, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero]
    rw [e1, e2, hr, Finset.prod_congr rfl fun i _ => h3 i]
    have hq' : (x.1.1.c.q : ℂ) + (x.2.1.c.q : ℂ) = 0 := by exact_mod_cast hq
    linear_combination (CMon.den V.ρ { cRest ix x.2.1.c with q := 1 } *
      ∏ i ∈ range n, cyD M (b i)) * hq'

/-- The conjugate. -/
def cyC (M : ℕ) (a : Cyc) : Cyc := a.map fun t => ((M - t.1 % M) % M, t.2)

theorem cyD_conj (M : ℕ) (hM : 0 < M) (a : Cyc) : cyD M (cyC M a) = starRingEnd ℂ (cyD M a) := by
  have hc : ∀ j : ℕ, om M ^ ((M - j % M) % M) = starRingEnd ℂ (om M ^ j) := fun j => by
    have h1 : om M ^ ((M - j % M) % M) * om M ^ j = 1 := by
      rw [om_pow_mod M hM, ← om_pow_mod M hM j, ← pow_add,
        Nat.sub_add_cancel (Nat.mod_lt j hM).le, om_pow_self M hM]
    rw [map_pow, conj_om, inv_pow]
    exact eq_inv_of_mul_eq_one_left h1
  induction a with
  | nil => simp [cyC, cyD]
  | cons t a ih =>
    simp only [cyC, List.map_cons] at ih ⊢
    rw [cyD_cons, cyD_cons, ih, map_add, map_mul, hc]
    simp only
    rw [map_ratCast]

/-- Each base with its conjugate at the next atom. -/
def withC (M : ℕ) (B : List (ℕ × Cyc × Cyc)) : List (ℕ × Cyc × Cyc) :=
  B.flatMap fun b => [(2 * b.1, b.2), (2 * b.1 + 1, cyC M b.2.1, cyC M b.2.2)]

theorem bases_ok (hρ : V.ρ.OK) (M : ℕ) (hM : 0 < M) (B : List (ℕ × Cyc × Cyc))
    (h : ∀ b ∈ B, V.ρ.atom (2 * b.1) = cyD M b.2.1) : BasesOK M (withC M B) V := by
  intro b hb
  obtain ⟨c, hc, hb⟩ := List.mem_flatMap.1 hb
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hb
  rcases hb with rfl | rfl
  · exact h c hc
  · simp only
    rw [cyD_conj M hM, ← h c hc]
    exact hρ.aconj c.1

/-- A normal form of the difference whose terms cancel in digit-local pairs proves the value. -/
theorem certify_loc (hρ : V.ρ.OK) (fl : List ℕ) (hfl : FloorOK fl V.ρ) (PW : List (DMon × DMon))
    (hPW : PowOK PW V.ρ) (M d ix : ℕ) (hm : (⟨d, []⟩, N) ∈ PW) (ps : List ℕ)
    (BT : List (ℕ × Cyc × Cyc)) (hB : BasesOK M BT V) (F : List ℕ)
    (xs : List ((ATm × List ℤ) × (ATm × List ℤ))) (rg : List (ℕ × DMon)) (p : Prog)
    (r e : List ATm) (ns : List (Option ATm)) (hc : p.counts = []) (he : p.sym fl PW = some e)
    (hn : ((e ++ axNeg r).map (rgT rg)).map (normA fl PW AROUNDS) = ns)
    (hz : locZero M d ix N ps BT F xs
      ((ns.filterMap id).foldl (fun acc t => taAdd t acc) []) = true) :
    ∀ ν, RgOK V rg ν → p.sem V ν = axDen V ν r := by
  obtain ⟨-, n, hN⟩ := hPW _ hm
  rw [den_c] at hN
  exact LRep.certify_by V hρ fl hfl PW hPW rg p r e ns hc he hn fun ν =>
    locZero_ok V N hρ d ix M n hN ps BT hB F xs _ hz ν

end

end DiracULA.LLoc
