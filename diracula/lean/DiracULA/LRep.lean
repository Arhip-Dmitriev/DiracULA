/-
Copyright 2026 Arkhip A. Dmitriev
Licensed under the Apache License, Version 2.0.
-/
import DiracULA.LGauss

/-!
# Equality of repeated digits and of powers

For `N = D^n` and `c = (N - 1)/(D - 1)`, the word of `n` digits `k < D` is `c k`, and
`[c k = c k'] = [k = k'] + [N = 1](1 - [k = k'])`. For `N = d^D` and `j, k < D`,
`[d^j = d^k] = [j = k]`.
-/

namespace DiracULA.LRep

open DiracULA.Sym DiracULA.LSym DiracULA.Lang Complex Finset

/-- Whether `u` lies in `[0, D)`: a sum variable of that range or a value modulo `D`. -/
def below (t : ATm) (u : ℕ) (D : DMon) : Bool :=
  isRed t.ats u D && wfA t.ats && decide (ids t.ats).Nodup ||
    t.sums.contains (u, D) && decide (t.sums.map (·.1)).Nodup && !(ids t.ats).contains u

/-- Whether `a` is a difference of two values in `[0, D)`. -/
def dif (t : ATm) (D : DMon) (a : IPoly) : Bool :=
  match a with
  | [([u], s)] => (s == 1 || s == -1) && below t u D
  | [([u], s), ([w], r)] =>
    (s == 1 && r == -1 || s == -1 && r == 1) && below t u D && below t w D
  | [([], k), ([u], s)] => (k == 1 && s == -1 || k == -1 && s == 1) && below t u D
  | _ => false

/-- The terms with a delta replaced by signed products of deltas. -/
def subDel (t : ATm) (pre post : List Fac) (o : List (Bool × List Fac)) : List ATm :=
  o.map fun q => ⟨if q.1 then { t.c with q := -t.c.q } else t.c, t.sums, t.ats,
    pre ++ q.2 ++ post, t.phs, t.aps⟩

/-- `[N | c a]` for the repeated digit `c` of `(D, N)`. -/
def repAt (PW : List (DMon × DMon)) (t : ATm) (sp : List Fac × Fac × List Fac) :
    Option (List ATm) :=
  firstSome (fun c =>
    match findAt t.ats c with
    | some b =>
      match b.f, b.dp with
      | 4, [D, N] =>
        let a : IPoly := sp.2.1.2.map fun m => (m.1.erase c, m.2)
        if N = sp.2.1.1 ∧ (D, N) ∈ PW ∧ D.c ≠ 0 ∧ (∀ m ∈ sp.2.1.2, c ∈ m.1) ∧ dif t D a = true ∧
            wfA t.ats = true ∧ (ids t.ats).Nodup then
          some (subDel t sp.1 sp.2.2 [(false, [(D, a)]), (false, [(N, ipC 1)]),
            (true, [(D, a), (N, ipC 1)])])
        else none
      | _, _ => none
    | none => none) (facVars sp.2.1)

/-- The index of an atom `d^j`. -/
def powIx (t : ATm) (x : ℕ) (d D : DMon) : Option ℕ :=
  match findAt t.ats x with
  | some b =>
    match b.f, b.args with
    | 7, [([([j], 1)], Z)] =>
      if (b.dp = [d] ∨ b.dp = [] ∧ d = ⟨2, []⟩) ∧ Z = ZM ∧ below t j D = true then some j else none
    | _, _ => none
  | none => none

/-- `[N | ±(d^j - d^k)]` for `(d, N, D)` in `WD`. -/
def powAt (WD : List (DMon × DMon × DMon)) (t : ATm) (sp : List Fac × Fac × List Fac) :
    Option (List ATm) :=
  match sp.2.1.2 with
  | [([x], s), ([y], r)] =>
    if (s = 1 ∧ r = -1 ∨ s = -1 ∧ r = 1) ∧ wfA t.ats = true ∧ (ids t.ats).Nodup then
      firstSome (fun w =>
        match powIx t x w.1 w.2.2, powIx t y w.1 w.2.2 with
        | some j, some k =>
          if w.2.1 = sp.2.1.1 ∧ w.2.2.c ≠ 0 then
            some (subDel t sp.1 sp.2.2 [(false, [(w.2.2, ipAdd (ipV j) (ipSmul (-1) (ipV k)))])])
          else none
        | _, _ => none) WD
    else none
  | _ => none

def repOne (PW : List (DMon × DMon)) (WD : List (DMon × DMon × DMon)) (t : ATm) :
    Option (List ATm) :=
  match firstSome (repAt PW t) (splits t.dels) with
  | some ts => some ts
  | none => firstSome (powAt WD t) (splits t.dels)

/-- `k` rounds of the rules. -/
def repA (PW : List (DMon × DMon)) (WD : List (DMon × DMon × DMon)) : ℕ → List ATm → List ATm
  | 0, e => e
  | k + 1, e => repA PW WD k (e.flatMap fun t => (repOne PW WD t).getD [t])

/-- `N = d^D` for each `(d, N, D)`. -/
def WidthOK (WD : List (DMon × DMon × DMon)) (ρ : Val) : Prop :=
  ∀ w ∈ WD, 2 ≤ w.1.den ρ.dv ∧ w.2.1.den ρ.dv = w.1.den ρ.dv ^ w.2.2.den ρ.dv

/-! ## Correctness -/

/-- The variables of `s` in their ranges. -/
def InRg (dv : ℕ → ℕ) (s : List (ℕ × DMon)) (μ : ℕ → ℤ) : Prop :=
  ∀ p ∈ s, 0 ≤ μ p.1 ∧ μ p.1 < (p.2.den dv : ℤ)

theorem sumsV_congr_rg (dv : ℕ → ℕ) (s : List (ℕ × DMon)) (hn : (s.map (·.1)).Nodup)
    (f g : (ℕ → ℤ) → ℂ) (h : ∀ μ, InRg dv s μ → f μ = g μ) (ν : ℕ → ℤ) :
    sumsV dv s f ν = sumsV dv s g ν := by
  have key : ∀ (s s0 : List (ℕ × DMon)) (ν : ℕ → ℤ), ((s0 ++ s).map (·.1)).Nodup →
      InRg dv s0 ν → (∀ μ, InRg dv (s0 ++ s) μ → f μ = g μ) →
      sumsV dv s f ν = sumsV dv s g ν := by
    intro s
    induction s with
    | nil => intro s0 ν _ h0 h; exact h ν (by simpa using h0)
    | cons p s ih =>
      intro s0 ν hn h0 h
      simp only [sumsV]
      refine Finset.sum_congr rfl fun j hj => ?_
      refine ih (s0 ++ [p]) _ (by simpa using hn) ?_ (by simpa using h)
      intro q hq
      rcases List.mem_append.1 hq with hq | hq
      · have hne : q.1 ≠ p.1 := by
          rw [List.map_append, List.nodup_append] at hn
          exact hn.2.2 _ (List.mem_map_of_mem hq) _ (by simp)
        rw [Function.update_of_ne hne]
        exact h0 q hq
      · rw [List.mem_singleton.1 hq, Function.update_self]
        have := Finset.mem_range.1 hj
        exact ⟨by omega, by exact_mod_cast this⟩
  exact key s [] ν (by simpa using hn) (fun p hp => by simp at hp) (by simpa using h)

theorem sumsV_add (dv : ℕ → ℕ) (s : List (ℕ × DMon)) (f g : (ℕ → ℤ) → ℂ) (ν : ℕ → ℤ) :
    sumsV dv s (fun μ => f μ + g μ) ν = sumsV dv s f ν + sumsV dv s g ν := by
  induction s generalizing ν with
  | nil => rfl
  | cons p s ih => simp only [sumsV, ih, Finset.sum_add_distrib]

/-- The value of a signed product of deltas. -/
noncomputable def oV (dv : ℕ → ℕ) (E : ℕ → ℤ) (q : Bool × List Fac) : ℂ :=
  (if q.1 then -1 else 1) * (q.2.map (delV dv E)).prod

theorem subDel_ok (V : LV) (t : ATm) (pre post : List Fac) (f : Fac)
    (hsp : t.dels = pre ++ f :: post) (o : List (Bool × List Fac)) (P : (ℕ → ℤ) → Prop)
    (hP : ∀ F G : (ℕ → ℤ) → ℂ, (∀ μ, P μ → F μ = G μ) →
      ∀ ν, sumsV V.ρ.dv t.sums F ν = sumsV V.ρ.dv t.sums G ν)
    (h : ∀ μ, P μ → (o.map (oV V.ρ.dv (aext V t.ats μ))).sum = delV V.ρ.dv (aext V t.ats μ) f)
    (ν : ℕ → ℤ) : axDen V ν (subDel t pre post o) = t.den V ν := by
  set R : (ℕ → ℤ) → ℂ := fun μ => bodyOf V.ρ.dv (pre ++ post) t.phs (aext V t.ats μ) *
    apsV V t.aps μ with hR
  have h1 : ∀ o : List (Bool × List Fac), axDen V ν (subDel t pre post o) =
      t.c.den V.ρ * sumsV V.ρ.dv t.sums
        (fun μ => (o.map (oV V.ρ.dv (aext V t.ats μ))).sum * R μ) ν := by
    intro o
    induction o with
    | nil => simp [subDel, axDen, sumsV_zero]
    | cons q o ih =>
      have hq : ATm.den V ν ⟨if q.1 then { t.c with q := -t.c.q } else t.c, t.sums, t.ats,
          pre ++ q.2 ++ post, t.phs, t.aps⟩ = t.c.den V.ρ * sumsV V.ρ.dv t.sums
            (fun μ => oV V.ρ.dv (aext V t.ats μ) q * R μ) ν := by
        have hc : (if q.1 then { t.c with q := -t.c.q } else t.c : CMon).den V.ρ =
            t.c.den V.ρ * (if q.1 then -1 else 1) := by
          split_ifs
          · simp only [CMon.den]; push_cast; ring
          · ring
        unfold ATm.den
        simp only
        rw [hc, mul_assoc, ← sumsV_mul_left]
        congr 1
        refine sumsV_congr _ _ _ _ (fun μ => ?_) ν
        simp only [abody, bodyOf, oV, hR, List.map_append, List.prod_append]
        ring
      have e : subDel t pre post (q :: o) = ⟨if q.1 then { t.c with q := -t.c.q } else t.c, t.sums,
          t.ats, pre ++ q.2 ++ post, t.phs, t.aps⟩ :: subDel t pre post o := rfl
      rw [e, axDen_cons, hq, ih, ← mul_add, ← sumsV_add]
      congr 1
      refine sumsV_congr _ _ _ _ (fun μ => ?_) ν
      simp only [List.map_cons, List.sum_cons]
      ring
  rw [h1]
  unfold ATm.den
  congr 1
  refine hP _ _ (fun μ hμ => ?_) ν
  rw [h μ hμ]
  simp only [abody, bodyOf, hR, hsp, List.map_append, List.map_cons, List.prod_append,
    List.prod_cons]
  ring

/-- The valuations a term's sums reach. -/
def Reach (V : LV) (t : ATm) (μ : ℕ → ℤ) : Prop :=
  (t.sums.map (·.1)).Nodup → InRg V.ρ.dv t.sums μ

theorem reach_congr (V : LV) (t : ATm) (F G : (ℕ → ℤ) → ℂ)
    (h : ∀ μ, Reach V t μ → F μ = G μ) (ν : ℕ → ℤ) :
    sumsV V.ρ.dv t.sums F ν = sumsV V.ρ.dv t.sums G ν := by
  by_cases hn : (t.sums.map (·.1)).Nodup
  · exact sumsV_congr_rg _ _ hn F G (fun μ hμ => h μ fun _ => hμ) ν
  · exact sumsV_congr _ _ _ _ (fun μ => h μ fun hc => absurd hc hn) ν

theorem below_ok (V : LV) (hρ : V.ρ.OK) (t : ATm) (u : ℕ) (D : DMon) (hD : D.c ≠ 0)
    (h : below t u D = true) (μ : ℕ → ℤ) (hμ : Reach V t μ) :
    0 ≤ aext V t.ats μ u ∧ aext V t.ats μ u < (D.den V.ρ.dv : ℤ) := by
  have hpos : 0 < D.den V.ρ.dv := DMon.den_pos _ hρ.dpos _ (Nat.pos_of_ne_zero hD)
  simp only [below, Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq, Bool.not_eq_true',
    List.contains_eq_mem, decide_eq_false_iff_not] at h
  rcases h with ⟨⟨hred, hw⟩, hn⟩ | ⟨⟨hs, hn⟩, hi⟩
  · unfold isRed at hred
    cases hc : findAt t.ats u with
    | none => simp [hc] at hred
    | some c =>
      rw [hc] at hred
      simp only [Option.any_some, Bool.and_eq_true, beq_iff_eq] at hred
      obtain ⟨hcf, hca⟩ := hred
      obtain ⟨hcm, hcid⟩ := findAt_spec _ _ _ hc
      rw [← hcid, aext_fix V t.ats hw hn μ c hcm]
      split at hca
      · next y M hcargs =>
        simp only [beq_iff_eq] at hca
        subst hca
        simp only [aval, hcf, hcargs, show (2 : ℕ) < 100 by norm_num, if_true, bfn,
          List.map_cons, List.map_nil, argV, List.getD_cons_zero]
        exact ⟨Int.emod_nonneg _ (by omega), Int.emod_lt_of_pos _ (by omega)⟩
      · simp at hca
  · rw [aext_off V t.ats μ u hi]
    exact hμ hn _ hs

theorem dif_ok (V : LV) (hρ : V.ρ.OK) (t : ATm) (D : DMon) (hD : D.c ≠ 0)
    (h2 : 2 ≤ D.den V.ρ.dv) (a : IPoly) (h : dif t D a = true) (μ : ℕ → ℤ) (hμ : Reach V t μ) :
    |ipDen (aext V t.ats μ) a| < (D.den V.ρ.dv : ℤ) := by
  unfold dif at h
  rw [abs_lt]
  have hb := fun u hu => below_ok V hρ t u D hD hu μ hμ
  split at h
  · next u s =>
    simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at h
    have h1 := hb u h.2
    rcases h.1 with rfl | rfl <;> simp only [ipDen, imDen, List.map_cons, List.map_nil,
      List.sum_cons, List.sum_nil, List.prod_cons, List.prod_nil] <;> constructor <;> omega
  · next u s w r =>
    simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at h
    have h1 := hb u h.1.2
    have h3 := hb w h.2
    rcases h.1.1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> simp only [ipDen, imDen, List.map_cons,
      List.map_nil, List.sum_cons, List.sum_nil, List.prod_cons, List.prod_nil] <;>
      constructor <;> omega
  · next k u s =>
    simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at h
    have h1 := hb u h.2
    rcases h.1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> simp only [ipDen, imDen, List.map_cons,
      List.map_nil, List.sum_cons, List.sum_nil, List.prod_cons, List.prod_nil] <;>
      constructor <;> omega
  · simp at h

theorem ipDen_erase (E : ℕ → ℤ) (c : ℕ) (p : IPoly) (h : ∀ m ∈ p, c ∈ m.1) :
    ipDen E p = E c * ipDen E (p.map fun m => (m.1.erase c, m.2)) := by
  induction p with
  | nil => simp [ipDen]
  | cons m p ih =>
    rw [List.map_cons, ipDen_cons, ipDen_cons, ih fun q hq => h q (List.mem_cons_of_mem _ hq)]
    have e : imDen E m.1 = E c * imDen E (m.1.erase c) := by
      simp only [imDen]
      exact (List.prod_map_erase E (h m List.mem_cons_self)).symm
    rw [e]; ring

/-- `[D^n | c a] = [D | a] + [D^n | 1] - [D | a][D^n | 1]` for `|a| < D`. -/
theorem rep_dvd (D n : ℕ) (hD : 2 ≤ D) (a : ℤ) (ha : |a| < D) :
    (if ((D ^ n : ℕ) : ℤ) ∣ (((D ^ n - 1) / (D - 1) : ℕ) : ℤ) * a then (1 : ℂ) else 0) =
      (if (D : ℤ) ∣ a then 1 else 0) + (if ((D ^ n : ℕ) : ℤ) ∣ 1 then 1 else 0) -
        (if (D : ℤ) ∣ a then 1 else 0) * (if ((D ^ n : ℕ) : ℤ) ∣ 1 then 1 else 0) := by
  have hz : (D : ℤ) ∣ a ↔ a = 0 :=
    ⟨fun h => Int.eq_zero_of_abs_lt_dvd h ha, fun h => h ▸ dvd_zero _⟩
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp
  have hN : 2 ≤ D ^ n := hD.trans (Nat.le_self_pow hn.ne' D)
  have h1 : ¬ ((D ^ n : ℕ) : ℤ) ∣ 1 := fun h => by
    have := Int.le_of_dvd one_pos h
    omega
  have hs : (D ^ n - 1) / (D - 1) * (D - 1) = D ^ n - 1 := by
    apply Nat.div_mul_cancel
    simpa using Nat.sub_dvd_pow_sub_pow D 1 n
  set c := (D ^ n - 1) / (D - 1) with hc
  have hc0 : c ≠ 0 := by
    intro h0
    rw [h0, zero_mul] at hs
    omega
  have hcz : ((D ^ n : ℕ) : ℤ) ∣ (c : ℤ) * a ↔ a = 0 := by
    constructor
    · intro h
      have hlt : |(c : ℤ) * a| < ((D ^ n : ℕ) : ℤ) := by
        rw [abs_mul, Nat.abs_cast]
        have h3 : (c : ℤ) * (D - 1) = (D ^ n : ℕ) - 1 := by
          have : ((c * (D - 1) : ℕ) : ℤ) = ((D ^ n - 1 : ℕ) : ℤ) := by rw [hs]
          rw [Nat.cast_mul, Nat.cast_sub (by omega), Nat.cast_sub (by omega)] at this
          simpa using this
        have h4 : (c : ℤ) * |a| ≤ c * (D - 1) :=
          mul_le_mul_of_nonneg_left (by omega) (by positivity)
        omega
      have := Int.eq_zero_of_abs_lt_dvd h hlt
      rcases mul_eq_zero.1 this with h5 | h5
      · exact absurd (by exact_mod_cast h5) hc0
      · exact h5
    · rintro rfl; simp
  rw [if_neg h1]
  by_cases h0 : a = 0
  · rw [if_pos (hcz.2 h0), if_pos (hz.2 h0)]; ring
  · rw [if_neg (mt hcz.1 h0), if_neg (mt hz.1 h0)]; ring

theorem repAt_ok (V : LV) (hρ : V.ρ.OK) (PW : List (DMon × DMon)) (hPW : PowOK PW V.ρ) (t : ATm)
    (ts : List ATm) (sp : List Fac × Fac × List Fac) (hsp : t.dels = sp.1 ++ sp.2.1 :: sp.2.2)
    (h : repAt PW t sp = some ts) (ν : ℕ → ℤ) : axDen V ν ts = t.den V ν := by
  obtain ⟨c, -, h⟩ := firstSome_spec _ _ _ h
  split at h
  · next b hb =>
    split at h
    · next D N hf hdp =>
      simp only at h
      split_ifs at h with hc
      simp only [Option.some.injEq] at h
      subst h
      obtain ⟨hN, hpw, hD, hcm, hdif, hw, hnd⟩ := hc
      obtain ⟨hbm, hbid⟩ := findAt_spec _ _ _ hb
      obtain ⟨h2, n, hn⟩ := hPW _ hpw
      refine subDel_ok V t sp.1 sp.2.2 sp.2.1 hsp _ (Reach V t) (reach_congr V t) (fun μ hμ => ?_) ν
      set E := aext V t.ats μ with hE
      have hEc : E c = (((D.den V.ρ.dv ^ n - 1) / (D.den V.ρ.dv - 1) : ℕ) : ℤ) := by
        rw [← hbid, hE, aext_fix V t.ats hw hnd μ b hbm]
        simp only [aval, hf, hdp, bfn, List.map_cons, List.map_nil, List.getD_cons_zero,
          List.getD_cons_succ, show (4 : ℕ) < 100 by norm_num, if_true]
        simp only at hn
        rw [hn]
      have hd := dif_ok V hρ t D hD h2 _ hdif μ hμ
      have key := rep_dvd (D.den V.ρ.dv) n h2 _ hd
      simp only [oV, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, List.prod_cons,
        List.prod_nil, delV, ipDen_C, ← hN]
      simp only at hn
      rw [ipDen_erase E c _ hcm, hEc, hn, key]
      simp only [if_true, Bool.false_eq_true, if_false]
      ring
    · simp at h
  · simp at h

theorem powIx_ok (V : LV) (t : ATm) (x j : ℕ) (d D : DMon) (hw : wfA t.ats = true)
    (hnd : (ids t.ats).Nodup) (h : powIx t x d D = some j) (μ : ℕ → ℤ) :
    aext V t.ats μ x = (d.den V.ρ.dv : ℤ) ^ (aext V t.ats μ j).toNat ∧ below t j D = true := by
  unfold powIx at h
  split at h
  · next b hb =>
    split at h
    · next i Z hf hargs =>
      split_ifs at h with hc
      simp only [Option.some.injEq] at h
      subst h
      obtain ⟨hdp, rfl, hbel⟩ := hc
      obtain ⟨hbm, hbid⟩ := findAt_spec _ _ _ hb
      refine ⟨?_, hbel⟩
      rw [← hbid, aext_fix V t.ats hw hnd μ b hbm]
      rcases hdp with hdp | ⟨hdp, rfl⟩
      · simp only [aval, hf, hdp, hargs, bfn, List.map_cons, List.map_nil, List.getD_cons_zero,
          show (7 : ℕ) < 100 by norm_num, if_true, argV_zm]
        simp [ipDen, imDen]
      · simp only [aval, hf, hdp, hargs, bfn, List.map_cons, List.map_nil, List.getD_cons_zero,
          show (7 : ℕ) < 100 by norm_num, if_true, argV_zm]
        simp [ipDen, imDen, DMon.den, npow]
    · simp at h
  · simp at h

theorem powAt_ok (V : LV) (hρ : V.ρ.OK) (WD : List (DMon × DMon × DMon)) (hWD : WidthOK WD V.ρ)
    (t : ATm) (ts : List ATm) (sp : List Fac × Fac × List Fac)
    (hsp : t.dels = sp.1 ++ sp.2.1 :: sp.2.2) (h : powAt WD t sp = some ts) (ν : ℕ → ℤ) :
    axDen V ν ts = t.den V ν := by
  unfold powAt at h
  split at h
  · next x s y r hp =>
    split_ifs at h with hc
    obtain ⟨hsr, hw, hnd⟩ := hc
    obtain ⟨w, hwm, h⟩ := firstSome_spec _ _ _ h
    split at h
    · next j k hj hk =>
      split_ifs at h with hc2
      simp only [Option.some.injEq] at h
      subst h
      obtain ⟨hN, hD⟩ := hc2
      obtain ⟨h2, hNd⟩ := hWD w hwm
      refine subDel_ok V t sp.1 sp.2.2 sp.2.1 hsp _ (Reach V t) (reach_congr V t) (fun μ hμ => ?_) ν
      obtain ⟨hx, hbj⟩ := powIx_ok V t x j w.1 w.2.2 hw hnd hj μ
      obtain ⟨hy, hbk⟩ := powIx_ok V t y k w.1 w.2.2 hw hnd hk μ
      have rj := below_ok V hρ t j _ hD hbj μ hμ
      have rk := below_ok V hρ t k _ hD hbk μ hμ
      set E := aext V t.ats μ
      set d := w.1.den V.ρ.dv
      set D := w.2.2.den V.ρ.dv
      have hpj : (d : ℤ) ^ (E j).toNat < ((d ^ D : ℕ) : ℤ) := by
        exact_mod_cast Nat.pow_lt_pow_right (by omega) (by omega : (E j).toNat < D)
      have hpk : (d : ℤ) ^ (E k).toNat < ((d ^ D : ℕ) : ℤ) := by
        exact_mod_cast Nat.pow_lt_pow_right (by omega) (by omega : (E k).toNat < D)
      have p0 : ∀ i : ℕ, (0 : ℤ) < (d : ℤ) ^ i := fun i => by
        have : 0 < d := by omega
        positivity
      have hdd : ((d ^ D : ℕ) : ℤ) ∣ ipDen E sp.2.1.2 ↔ E j = E k := by
        have e : ((d ^ D : ℕ) : ℤ) ∣ ipDen E sp.2.1.2 ↔
            ((d ^ D : ℕ) : ℤ) ∣ (d : ℤ) ^ (E j).toNat - (d : ℤ) ^ (E k).toNat := by
          rw [hp]
          simp only [ipDen, imDen, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
            List.prod_cons, List.prod_nil, hx, hy]
          rcases hsr with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
          · rw [show ∀ a b : ℤ, 1 * (a * 1) + (-1 * (b * 1) + 0) = a - b from fun a b => by ring]
          · rw [show ∀ a b : ℤ, -1 * (a * 1) + (1 * (b * 1) + 0) = -(a - b) from
              fun a b => by ring, dvd_neg]
        rw [e]
        constructor
        · intro hd
          have h0 := Int.eq_zero_of_abs_lt_dvd hd (by
            rw [abs_lt]; constructor <;> have := p0 (E j).toNat <;> have := p0 (E k).toNat <;> omega)
          have h1 : d ^ (E j).toNat = d ^ (E k).toNat := by
            have : (d : ℤ) ^ (E j).toNat = (d : ℤ) ^ (E k).toNat := by omega
            exact_mod_cast this
          have := Nat.pow_right_injective h2 h1
          omega
        · intro he; rw [he, sub_self]; exact dvd_zero _
      have hdk : (D : ℤ) ∣ E j + -1 * E k ↔ E j = E k := by
        constructor
        · intro hd
          have := Int.eq_zero_of_abs_lt_dvd hd (by rw [abs_lt]; constructor <;> omega)
          omega
        · intro he; rw [he]; simp
      simp only [oV, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, List.prod_cons,
        List.prod_nil, delV, ipDen_add, ipDen_smul, ipDen_V, ← hN, hNd, Bool.false_eq_true,
        if_false, mul_one, one_mul, add_zero]
      exact if_congr (hdk.trans hdd.symm) rfl rfl
    · simp at h
  · simp at h

theorem repOne_ok (V : LV) (hρ : V.ρ.OK) (PW : List (DMon × DMon)) (hPW : PowOK PW V.ρ)
    (WD : List (DMon × DMon × DMon)) (hWD : WidthOK WD V.ρ) (t : ATm) (ts : List ATm)
    (h : repOne PW WD t = some ts) (ν : ℕ → ℤ) : axDen V ν ts = t.den V ν := by
  unfold repOne at h
  split at h
  · next ts' h' =>
    simp only [Option.some.injEq] at h
    subst h
    obtain ⟨sp, hsp, he⟩ := firstSome_spec _ _ _ h'
    exact repAt_ok V hρ PW hPW t _ sp (splits_spec _ _ hsp) he ν
  · obtain ⟨sp, hsp, he⟩ := firstSome_spec _ _ _ h
    exact powAt_ok V hρ WD hWD t _ sp (splits_spec _ _ hsp) he ν

theorem axDen_repA (V : LV) (hρ : V.ρ.OK) (PW : List (DMon × DMon)) (hPW : PowOK PW V.ρ)
    (WD : List (DMon × DMon × DMon)) (hWD : WidthOK WD V.ρ) (k : ℕ) (e : List ATm) (ν : ℕ → ℤ) :
    axDen V ν (repA PW WD k e) = axDen V ν e := by
  induction k generalizing e with
  | zero => rfl
  | succ k ih =>
    rw [repA, ih]
    induction e with
    | nil => rfl
    | cons t e ihe =>
      rw [List.flatMap_cons, axDen_append, ihe, axDen_cons]
      congr 1
      cases hg : repOne PW WD t with
      | none => simp [axDen]
      | some out => simpa using repOne_ok V hρ PW hPW WD hWD t out hg ν

/-- A normal form of the difference that `Z` shows zero proves the value, for every valuation
whose variables of `rg` lie in their ranges. -/
theorem certify_by (V : LV) (hρ : V.ρ.OK) (fl : List ℕ) (hfl : FloorOK fl V.ρ)
    (PW : List (DMon × DMon)) (hPW : PowOK PW V.ρ) (rg : List (ℕ × DMon)) (p : Prog)
    (r e : List ATm) (ns : List (Option ATm)) (hc : p.counts = []) (he : p.sym fl PW = some e)
    (hn : ((e ++ axNeg r).map (rgT rg)).map (normA fl PW AROUNDS) = ns)
    (hz : ∀ ν, axDen V ν ((ns.filterMap id).foldl (fun acc t => taAdd t acc) []) = 0) :
    ∀ ν, RgOK V rg ν → p.sem V ν = axDen V ν r := by
  intro ν hR
  have h1 := nfA_den V hρ fl hfl PW hPW ((e ++ axNeg r).map (rgT rg)) ν
  rw [nfA_of_lit fl PW _ ns hn, hz, axDen_rg V rg _ ν hR, axDen_append, axDen_neg] at h1
  rw [Prog.sym_ok V hρ fl hfl PW hPW p e he ν (hi_of p (by simp [hc]) ν (by simp [hc]))]
  linear_combination -h1

/-- `certify_by` with the rules of repeated digits and powers and a second normal form. -/
theorem certify_rep (V : LV) (hρ : V.ρ.OK) (fl : List ℕ) (hfl : FloorOK fl V.ρ)
    (PW : List (DMon × DMon)) (hPW : PowOK PW V.ρ) (WD : List (DMon × DMon × DMon))
    (hWD : WidthOK WD V.ρ) (k : ℕ) (rg : List (ℕ × DMon)) (p : Prog)
    (r e : List ATm) (ns ns2 : List (Option ATm)) (hc : p.counts = []) (he : p.sym fl PW = some e)
    (hn : ((e ++ axNeg r).map (rgT rg)).map (normA fl PW AROUNDS) = ns)
    (hn2 : (repA PW WD k ((ns.filterMap id).foldl (fun acc t => taAdd t acc) [])).map
      (normA fl PW AROUNDS) = ns2)
    (hz : (ns2.filterMap id).foldl (fun acc t => taAdd t acc) [] = []) :
    ∀ ν, RgOK V rg ν → p.sem V ν = axDen V ν r := by
  refine certify_by V hρ fl hfl PW hPW rg p r e ns hc he hn fun ν => ?_
  rw [← axDen_repA V hρ PW hPW WD hWD k]
  exact nfA_zero V hρ fl hfl PW hPW _ (by rw [nfA_of_lit fl PW _ ns2 hn2, hz]) ν

end DiracULA.LRep
