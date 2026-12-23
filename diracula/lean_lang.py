# Copyright 2026 Arkhip A. Dmitriev
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Lean 4 certificates for results of the .ula language, by translation validation over the
verified normaliser of symbolic sums with integer atoms (``DiracULA.LCanon``).

The left side of a certificate is the program's structure (``DiracULA.Lang.Prog``), built
from the syntax trees the interpreter keeps: every gate instance, literal state and identity
is a leaf expression; applications, tensor products, scalar products, sums, inner products,
conjugates and loops are ``Prog`` nodes whose meaning ``Prog.sem`` is a sum or product over
ℂ. The right side is the printed value, as an expression. ``certify_lit`` proves the two equal
when the kernel normalises their difference to nothing (``decide +kernel``), for every value
of the dimension symbols, parameters, functions and output registers.

Variables: output register ``i`` is ``i``, input register ``i`` of a gate is ``IN + i``,
parameter ``k`` is ``PAR + k``, summation indices start at ``BV`` and atoms at ``AID``.

The functions under "the mirror" follow their Lean namesakes in ``DiracULA.Lang`` on the
tuples of :mod:`diracula.lean_lsym`, so that :func:`cert_check` predicts
``certCheck``.
"""

from __future__ import annotations

import copy
import functools
import math
import os
import re
import shutil
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, TypeVar, cast

import sympy  # type: ignore[import-untyped]  # sympy ships no py.typed marker

from diracula import lean_lsym as Z
from diracula import lean_sym as Y
from diracula.lean_lsym import ATm, Atom
from diracula.pathsum import State

IN = 1000
PAR = 2000
BV = 10000


class CertifyError(Exception):
    """A result that cannot be certified; the message names what lies outside the fragment, its
    ``{}`` filled with the arguments as printed by :func:`shown`."""

    def __init__(self, text: str, *args: object) -> None:
        super().__init__(text.format(*shown(args)) if args else text)


def shown(values: Sequence[object]) -> list[str]:
    """The values in the input syntax, every internal index under its own name."""
    from diracula import display as D

    exprs = [v for v in values if isinstance(v, sympy.Basic)]
    names = {x.name for e in exprs for x in e.atoms(sympy.Symbol) - e.atoms(sympy.Dummy)}
    sub = {}
    for x in sorted({x for e in exprs for x in e.atoms(sympy.Dummy)}, key=sympy.default_sort_key):
        name = base = x.name.strip("_") or "x"
        while name in names:
            name += "'"
        names.add(name)
        sub[x] = x if name == base else sympy.Dummy(name, **x.assumptions0)
    show = D._Text(False)
    return [
        str(show.doprint(v.xreplace(sub))) if isinstance(v, sympy.Basic) else str(v) for v in values
    ]


# the mirror


def ax_ren(m: Callable[[int], int], e: Sequence[ATm]) -> list[ATm]:
    return [Z.t_ren(m, t) for t in e]


def ren_oka(m: Callable[[int], int], e: Sequence[ATm]) -> bool:
    return all(Z.inj_on(m, Z.all_v(t)) for t in e)


def ax_sums(s: Sequence[tuple[int, Y.DMon]], e: Sequence[ATm]) -> list[ATm]:
    return [(t[0], tuple(s) + t[1], t[2], t[3], t[4], t[5]) for t in e]


def max_var(e: Sequence[ATm]) -> int:
    return max([0, *(x for t in e for x in Z.all_v(t))])


def fresh(a: Sequence[ATm], b: Sequence[ATm]) -> int:
    return max(3 * IN, max(max_var(a), max_var(b)) + 1)


def t_apart(base: int, t: ATm) -> ATm:
    bl = Z.abvs(t)
    al = [v for v in Z.ids(t[2]) if v not in bl]

    def m(v: int) -> int:
        if v in bl:
            return base + bl.index(v)
        if v in al:
            return base + len(bl) + al.index(v)
        return v

    if Z.inj_on(m, Z.all_v(t)) and Z.wf_a(t[2]) and all(v not in Z.ids(t[2]) for v in Z.aps_vs(t)):
        return Z.t_ren(m, t)
    return t


def apart(base: int, e: Sequence[ATm]) -> list[ATm]:
    return [t_apart(base, t) for t in e]


def in_map(t0: int, k: int) -> Callable[[int], int]:
    return lambda v: t0 + (v - IN) if IN <= v < IN + k else v


def out_map(t0: int, k: int) -> Callable[[int], int]:
    return lambda v: t0 + v if v < k else v


def shift_n(k: int) -> Callable[[int], int]:
    return lambda v: v + k if v < 2 * IN else v


def to_in(k: int) -> Callable[[int], int]:
    return lambda v: IN + v if v < k else v


def avoids(t0: int, k: int, e: Sequence[ATm]) -> bool:
    return all(not (t0 <= v < t0 + k) for v in Z.ax_vs(e))


def blk(t0: int, levels: Sequence[Y.DMon]) -> list[tuple[int, Y.DMon]]:
    return [(t0 + i, d) for i, d in enumerate(levels)]


def app_sym(levels: Sequence[Y.DMon], a: Sequence[ATm], b: Sequence[ATm]) -> list[ATm] | None:
    t0, k = fresh(a, b), len(levels)
    a2, b2 = ax_ren(in_map(t0, k), a), ax_ren(out_map(t0, k), b)
    if (
        k < IN
        and 3 * IN <= t0
        and avoids(t0, k, a)
        and avoids(t0, k, b)
        and ren_oka(in_map(t0, k), a)
        and ren_oka(out_map(t0, k), b)
        and Z.ax_mul_ok(a2, b2)
    ):
        return ax_sums(blk(t0, levels), Z.ax_mul(a2, b2))
    return None


def ten_sym(k: int, a: Sequence[ATm], b: Sequence[ATm]) -> list[ATm] | None:
    b2 = ax_ren(shift_n(k), b)
    if ren_oka(shift_n(k), b) and Z.ax_mul_ok(a, b2):
        return Z.ax_mul(a, b2)
    return None


def pswap(l: Sequence[int]) -> tuple[int, ...]:
    """``pswap``."""
    out: list[int] = []
    for k in range(0, len(l), 2):
        out += [l[k + 1], l[k]] if k + 1 < len(l) else [0, l[k]]
    return tuple(out)


def c_conj(c: Y.CMon) -> Y.CMon:
    q, r = Y.rnorm(c[0], -c[1])
    return (q, r, c[2], c[3], pswap(c[4]), c[5])


def a_swap(k: int) -> int:
    return k + 1 if k % 2 == 0 else k - 1


def t_conj(t: ATm) -> ATm:
    return (
        c_conj(t[0]),
        t[1],
        t[2],
        t[3],
        tuple((f[0], Y.ip_smul(-1, f[1])) for f in t[4]),
        tuple((a_swap(a[0]), a[1], a[2]) for a in t[5]),
    )


def inn_sym(levels: Sequence[Y.DMon], a: Sequence[ATm], b: Sequence[ATm]) -> list[ATm] | None:
    k = len(levels)
    ca = [t_conj(t) for t in a]
    if ren_oka(to_in(k), ca) and avoids(IN, k, a):
        return app_sym(levels, ax_ren(to_in(k), ca), b)
    return None


def t_sub(x: int, v: Y.IPoly, t: ATm) -> ATm:
    return (
        t[0],
        t[1],
        tuple(Z.at_sub(x, v, a) for a in t[2]),
        tuple(Y.fac_sub(x, v, f) for f in t[3]),
        tuple(Y.fac_sub(x, v, f) for f in t[4]),
        tuple(
            a
            for a in ((b[0], Y.ip_subst(x, v, b[1]), ()) if not b[2] else b for b in t[5])
            if a[2] or a[1] or not Z.ap_merge(a[0])
        ),
    )


def tab_vs(l: Sequence[Z.APw]) -> list[int]:
    """``tabVs``."""
    return [x for a in l if a[2] for x in Z.ap_vs(a)]


def sub_ok(x: int, v: Y.IPoly, t: ATm) -> bool:
    b = Z.abvs(t)
    return (
        x not in b
        and x not in Z.ids(t[2])
        and Z.plain_p(t[2], v)
        and all(y not in b for y in Z.ip_vs(v))
        and x not in tab_vs(t[5])
    )


def loop_chk(
    fl: Sequence[int],
    pw: Sequence[tuple[Y.DMon, Y.DMon]],
    levels: Sequence[Y.DMon],
    j: int,
    lo: int,
    s: Sequence[ATm],
    i0: Sequence[ATm],
    inv: Sequence[ATm],
    k0: Sequence[tuple[ATm, int, int]] = (),
    k1: Sequence[tuple[ATm, int, int]] = (),
) -> bool:
    v0 = Y.ip_c(lo)
    v1 = Y.ip_add(Y.ip_v(j), Y.ip_c(1))
    if not (
        2 * IN <= j and all(sub_ok(j, v0, t) for t in inv) and all(sub_ok(j, v1, t) for t in inv)
    ):
        return False
    c0: Z.Ctx = ((), (), ())
    if not (Z.rel_ok(fl, k0) and Z.rel_ok(fl, k1)):
        return False
    if not Z.close2(fl, pw, c0, list(i0) + Z.ax_neg([t_sub(j, v0, t) for t in inv]) + Z.rel_x(k0)):
        return False
    e1 = app_sym(levels, apart(fresh(s, inv), s), inv)
    return e1 is not None and Z.close2(
        fl, pw, c0, e1 + Z.ax_neg(j_pass(lo, j, [t_sub(j, v1, t) for t in inv])) + Z.rel_x(k1)
    )


def j_pass(lo: int, j: int, e: Sequence[ATm]) -> list[ATm]:
    """``jPass``."""
    return Z.x_pass(((j,), (), ()), e) if 0 <= lo else list(e)


def _laurent(t: ATm) -> tuple[Any, dict[tuple[str, int], int], sympy.Expr] | None:
    """A term as ``(shape, monomial exponents, coefficient)``: the shape without its coefficient
    and the constant parts of its built-in powers; ``None`` for a coefficient other than rational,
    ``i`` and powers of square roots of dimensions, atoms and built-in powers."""
    q, r, sq, rc, am, gc = t[0]
    if rc or gc or r not in (0, Fraction(1, 4)):
        return None
    ex: dict[tuple[str, int], int] = {}
    for i, k in enumerate(sq):
        if k:
            ex[("w", i)] = k
    for j, k in enumerate(am):
        if k:
            ex[("a", j)] = k
    rest: list[Any] = []
    for a in t[5]:
        if a[0] >= GB and not a[2]:
            c = Y.ip_const(tuple(m for m in a[1] if not m[0])) or 0
            if c:
                ex[("g", a[0])] = c
            var = tuple(m for m in a[1] if m[0])
            if var:
                rest.append((a[0], var))
        else:
            rest.append(a)
    coef = sympy.Rational(q.numerator, q.denominator) * (sympy.I if r else 1)
    return (t[1], t[2], t[3], t[4], tuple(rest)), ex, coef


def rel_cofactors(
    fl: Sequence[int], pw: Sequence[tuple[Y.DMon, Y.DMon]], e: Sequence[ATm]
) -> list[tuple[ATm, int, int]] | None:
    """Cofactors ``(p, r, i)`` with ``e + relX`` normalising to zero: the residue of ``e``,
    grouped by shape, solved as a combination of the relations ``r`` of dimension ``i`` by
    linear algebra over cofactor monomials in a growing box."""
    import itertools

    from sympy.polys.domains import QQ_I  # type: ignore[import-untyped]
    from sympy.polys.matrices import DomainMatrix  # type: ignore[import-untyped]

    res = Z.nf_a(fl, pw, Z.x_pass(((), (), ()), e))
    if not res:
        return []
    groups: dict[Any, list[tuple[dict[tuple[str, int], int], sympy.Expr]]] = {}
    for t in res:
        lt = _laurent(t)
        if lt is None:
            return None
        groups.setdefault(lt[0], []).append((lt[1], lt[2]))
    dims = sorted(
        {(a[0] - GB) // 4 for sh in groups for a in sh[4] if len(a) == 2}
        | {(k[1] - GB) // 4 for g in groups.values() for ex, _ in g for k in ex if k[0] == "g"}
    )
    rels: list[tuple[int, int, list[tuple[dict[tuple[str, int], int], sympy.Expr]]]] = []
    for i in dims:
        u, w, qv = ("g", GB + 4 * i), ("w", i), ("g", GB + 4 * i + 2)
        rels.append(
            (
                0,
                i,
                [
                    ({w: 1, u: 1}, sympy.Integer(1)),
                    ({w: 1, u: -1}, sympy.Integer(-1)),
                    ({}, -2 * sympy.I),
                ],
            )
        )
        rels.append(
            (
                1,
                i,
                [
                    ({qv: 1, u: 1}, sympy.Integer(1)),
                    ({qv: 1, u: -1}, sympy.Integer(1)),
                    ({}, sympy.Integer(-1)),
                ],
            )
        )
    out: list[tuple[ATm, int, int]] = []
    for shape, mons in groups.items():
        keys = sorted(
            {k for ex, _ in mons for k in ex} | {k for _, _, rm in rels for ex, _ in rm for k in ex}
        )
        lo = {k: min([ex.get(k, 0) for ex, _ in mons] + [0]) for k in keys}
        hi = {k: max([ex.get(k, 0) for ex, _ in mons] + [0]) for k in keys}
        sol = None
        for pad in range(1, 4):
            box = [
                dict(zip(keys, v, strict=True))
                for v in itertools.product(*[range(lo[k] - pad, hi[k] + pad + 1) for k in keys])
            ]
            unknowns = [(ri, m) for ri in range(len(rels)) for m in box]

            def key(
                ex: dict[tuple[str, int], int], keys: list[tuple[str, int]] = keys
            ) -> tuple[int, ...]:
                return tuple(ex.get(k, 0) for k in keys)

            rows: dict[tuple[int, ...], int] = {}
            entries: dict[tuple[int, int], Any] = {}
            for col, (ri, m) in enumerate(unknowns):
                for ex, c in rels[ri][2]:
                    prod = {k: m.get(k, 0) + ex.get(k, 0) for k in keys}
                    row = rows.setdefault(key(prod), len(rows))
                    entries[(row, col)] = entries.get((row, col), 0) + c
            rhs: dict[int, Any] = {}
            for ex, c in mons:
                full = {k: ex.get(k, 0) for k in keys}
                row = rows.setdefault(key(full), len(rows))
                rhs[row] = rhs.get(row, 0) - c
            nr, nc = len(rows), len(unknowns)
            mat = [
                [QQ_I.from_sympy(sympy.sympify(entries.get((r_, c_), 0))) for c_ in range(nc)]
                + [QQ_I.from_sympy(sympy.sympify(rhs.get(r_, 0)))]
                for r_ in range(nr)
            ]
            dm = DomainMatrix(mat, (nr, nc + 1), QQ_I)
            red, piv = dm.rref()
            if nc in piv:
                continue
            rr = red.to_Matrix()
            vals = [sympy.Integer(0)] * nc
            for row_i, col in enumerate(piv):
                vals[col] = rr[row_i, nc]
            sol = [(unknowns[c_], vals[c_]) for c_ in range(nc) if vals[c_] != 0]
            break
        if sol is None:
            return None
        sums, ats, dels, phs, rest = shape
        for (ri, m), v in sol:
            r_, i_, _ = rels[ri]
            for part, ph in ((sympy.re(v), Fraction(0)), (sympy.im(v), Fraction(1, 4))):
                if part == 0:
                    continue
                qf = Fraction(int(sympy.fraction(part)[0]), int(sympy.fraction(part)[1]))
                sq = Y.trim(
                    tuple(
                        m.get(("w", i), 0)
                        for i in range(1 + max([k[1] for k in keys if k[0] == "w"] + [-1]))
                    )
                )
                am = Y.trim(
                    tuple(
                        m.get(("a", j), 0)
                        for j in range(1 + max([k[1] for k in keys if k[0] == "a"] + [-1]))
                    )
                )
                cm: Y.CMon = (qf, ph, sq, (), am, ())
                aps: tuple[Z.APw, ...] = tuple(a for a in rest if len(a) == 3)
                gs = {a[0]: a[1] for a in rest if len(a) == 2}
                for k in keys:
                    if k[0] == "g" and m.get(k, 0):
                        gs[k[1]] = Y.ip_add(gs.get(k[1], ()), Y.ip_c(m[k]))
                for k2 in sorted(gs):
                    poly = Y.ip_add((), gs[k2])
                    if poly:
                        aps = (*aps, (k2, poly, ()))
                out.append(((cm, sums, ats, dels, phs, aps), r_, i_))
    return out


@dataclass(frozen=True, eq=False)
class Prog:
    """``Prog``: ``kind`` is leaf, app, ten, mul, add, inn, cnj, loop, sum, ren or sub;
    ``name`` is the Lean definition a named node is written as."""

    kind: str
    args: tuple[Any, ...]
    name: str | None = None


def rmap(pairs: Sequence[tuple[int, int]]) -> Callable[[int], int]:
    """``rmap``: the first ``w`` with ``(v, w)`` in ``pairs``, else ``v``."""

    def m(v: int) -> int:
        return next((w for u, w in pairs if u == v), v)

    return m


LOW = 2800
ANALYTIC = ("exp", "sqrt", "cos", "sin", "tan", "log")
"""The scalar functions applied to operators."""


def p_tidy(e: sympy.Expr) -> sympy.Expr:
    """``e`` simplified and tidied by the engine."""
    from diracula import pathsum as P

    return P.tidy(sympy.simplify(sympy.sympify(e)))


"""The first variable of a trace's summed register values."""


def cm_inverse(c: Y.CMon) -> Y.CMon | None:
    """``1/c`` of a coefficient without gcd factors: ``1/sqrt(x) = sqrt(x)/x``."""
    q, r, sq, rc, am, gc = c
    if gc or q == 0:
        return None
    den = Fraction(1)
    for x in rc:
        den *= x
    return (1 / (q * den), (-r) % 1, tuple(-x for x in sq), tuple(rc), tuple(-a for a in am), ())


def _op_label(node: object) -> str:
    """The name of an operator tree, or A."""
    return getattr(node, "id", "A")


def swap_io(k: int) -> tuple[tuple[int, int], ...]:
    """Output register ``i`` and input register ``i`` exchanged, for ``i < k``."""
    return tuple((i, IN + i) for i in range(k)) + tuple((IN + i, i) for i in range(k))


def counts(p: Prog) -> list[Y.IPoly]:
    """``Prog.counts``."""
    if p.kind == "leaf":
        return []
    if p.kind == "loop":
        return [p.args[3], *counts(p.args[4]), *counts(p.args[5])]
    return [c for q in p.args if isinstance(q, Prog) for c in counts(q)]


def prog_sym(
    p: Prog, fl: Sequence[int] = (), pw: Sequence[tuple[Y.DMon, Y.DMon]] = ()
) -> list[ATm] | None:
    """``Prog.sym``."""
    if p.kind == "leaf":
        return list(p.args[0])
    if p.kind == "loop":
        levels, j, lo, cnt, step, init, inv, k0, k1 = p.args
        x0, y0 = prog_sym(step, fl, pw), prog_sym(init, fl, pw)
        if x0 is None or y0 is None:
            return None
        v = Y.ip_add(Y.ip_c(lo), cnt)
        if (
            not counts(step)
            and not counts(init)
            and len(levels) < IN
            and all(2 * IN <= y for y in Z.ip_vs(cnt))
            and all(sub_ok(j, v, t) for t in inv)
            and loop_chk(fl, pw, levels, j, lo, x0, y0, inv, k0, k1)
        ):
            return [t_sub(j, v, t) for t in inv]
        return None
    if p.kind == "sum":
        d, x, body = p.args
        e = prog_sym(body, fl, pw)
        if e is None or counts(body):
            return None
        return ax_sums(((x, d),), e)
    if p.kind == "cnj":
        x0 = prog_sym(p.args[0], fl, pw)
        if x0 is None:
            return None
        return [t_conj(t) for t in x0]
    if p.kind == "sub":
        x, v, a = p.args
        x0 = prog_sym(a, fl, pw)
        if x0 is None or counts(a) or not all(sub_ok(x, v, t) for t in x0):
            return None
        return [t_sub(x, v, t) for t in x0]
    if p.kind == "ren":
        pairs, a = p.args
        x0 = prog_sym(a, fl, pw)
        m = rmap(pairs)
        if x0 is None or counts(a) or not ren_oka(m, x0):
            return None
        return ax_ren(m, x0)
    xs = [prog_sym(q, fl, pw) for q in p.args if isinstance(q, Prog)]
    if any(x is None for x in xs):
        return None
    x, y = xs[0], xs[1]
    assert x is not None and y is not None
    if p.kind == "app":
        return app_sym(p.args[0], apart(fresh(x, y), x), y)
    if p.kind == "ten":
        return ten_sym(p.args[0], x, apart(fresh(x, y), y))
    if p.kind == "mul":
        y2 = apart(fresh(x, y), y)
        return Z.ax_mul(x, y2) if Z.ax_mul_ok(x, y2) else None
    if p.kind == "inn":
        return inn_sym(p.args[0], apart(fresh(x, y), x), y)
    return x + y


def cert_check(
    fl: Sequence[int],
    pw: Sequence[tuple[Y.DMon, Y.DMon]],
    p: Prog,
    r: Sequence[ATm],
    ctx: Z.Ctx | None = None,
    rounds: int = 1,
) -> bool:
    """``certCheck``; with a context, the program's expression passed under it, and with two
    rounds the normal form passed and normalised again."""
    e = prog_sym(p, fl, pw)
    if e is None:
        return False
    if ctx is not None:
        e = Z.x_pass(ctx, e)
    nf = Z.nf_a(fl, pw, e + Z.ax_neg(r))
    if nf and ctx is not None and rounds == 2:
        nf = Z.nf_a(fl, pw, Z.x_pass(ctx, nf))
    return not nf


# Lean text


def lean_q(q: Fraction) -> str:
    if q.denominator == 1:
        return f"({q.numerator} : ℚ)"
    return f"(({q.numerator} : ℚ) / {q.denominator})"


def lean_ints(xs: Sequence[int]) -> str:
    return "[" + ", ".join(f"({x} : ℤ)" if x < 0 else str(x) for x in xs) + "]"


def cyc_text(a: Z.Cyc) -> str:
    """A ``Cyc`` literal."""
    return "[" + ", ".join(f"({j}, {q})" for j, q in sorted(a.items())) + "]"


def lean_nats(xs: Sequence[int]) -> str:
    return "[" + ", ".join(map(str, xs)) + "]"


@dataclass
class Text:
    """Lean text of expressions, dimension monomials by their names in ``dms``."""

    dms: dict[Y.DMon, str] = field(default_factory=dict)

    def dm(self, m: Y.DMon) -> str:
        return self.dms.get(m, f"⟨{m[0]}, {lean_nats(m[1])}⟩")

    def cm(self, c: Y.CMon) -> str:
        if c[1:] == (Fraction(0), (), (), (), ()):
            return f"CMon.ofQ {lean_q(c[0])}"
        gc = "[" + ", ".join(f"({a}, {self.dm(m)})" for a, m in c[5]) + "]"
        return (
            f"⟨{lean_q(c[0])}, {lean_q(c[1])}, {lean_ints(c[2])}, {lean_nats(c[3])}, "
            f"{lean_ints(c[4])}, {gc}⟩"
        )

    @staticmethod
    def ip(p: Y.IPoly) -> str:
        return "[" + ", ".join(f"({lean_nats(m)}, {c})" for m, c in p) + "]"

    def fac(self, f: Y.Fac) -> str:
        return f"({self.dm(f[0])}, {self.ip(f[1])})"

    def atom(self, a: Atom) -> str:
        dp = "[" + ", ".join(self.dm(m) for m in a[3]) + "]"
        args = "[" + ", ".join(f"({self.ip(p)}, {self.dm(m)})" for p, m in a[4]) + "]"
        return f"⟨{a[0]}, {a[1]}, {lean_ints(a[2])}, {dp}, {args}⟩"

    def tm(self, t: ATm) -> str:
        sums = "[" + ", ".join(f"({x}, {self.dm(m)})" for x, m in t[1]) + "]"
        ats = "[" + ", ".join(self.atom(a) for a in t[2]) + "]"
        dels = "[" + ", ".join(self.fac(f) for f in t[3]) + "]"
        phs = "[" + ", ".join(self.fac(f) for f in t[4]) + "]"
        aps = (
            "["
            + ", ".join(
                f"({a[0]}, {self.ip(a[1])}, [" + ", ".join(self.atom(b) for b in a[2]) + "])"
                for a in t[5]
            )
            + "]"
        )
        return f"⟨{self.cm(t[0])}, {sums}, {ats}, {dels}, {phs}, {aps}⟩"

    def ex(self, e: Sequence[ATm], indent: str = "  ") -> str:
        if not e:
            return "[]"
        return "[" + f",\n{indent} ".join(self.tm(t) for t in e) + "]"

    def rels(self, ks: Sequence[tuple[ATm, int, int]]) -> str:
        if not ks:
            return "[]"
        return "[" + ",\n     ".join(f"({self.tm(t)}, {r}, {i})" for t, r, i in ks) + "]"

    def prog(self, p: Prog, top: bool = True) -> str:
        if p.name is not None and not top:
            return p.name
        if p.kind == "leaf":
            text = f".leaf {self.ex(p.args[0], '    ')}"
        elif p.kind in ("app", "inn"):
            levels = "[" + ", ".join(self.dm(m) for m in p.args[0]) + "]"
            text = f".{p.kind} {levels} {self.prog(p.args[1], False)} {self.prog(p.args[2], False)}"
        elif p.kind == "cnj":
            text = f".cnj {self.prog(p.args[0], False)}"
        elif p.kind == "ren":
            pairs = "[" + ", ".join(f"({u}, {w})" for u, w in p.args[0]) + "]"
            text = f".ren {pairs} {self.prog(p.args[1], False)}"
        elif p.kind == "sub":
            text = f".sub {p.args[0]} {self.ip(p.args[1])} {self.prog(p.args[2], False)}"
        elif p.kind == "loop":
            levels, j, lo, cnt, step, init, inv, k0, k1 = p.args
            ls = "[" + ", ".join(self.dm(m) for m in levels) + "]"
            text = (
                f".loop {ls} {j} ({lo}) {self.ip(cnt)} {self.prog(step, False)} "
                f"{self.prog(init, False)}\n    {self.ex(inv, '    ')}\n    {self.rels(k0)}"
                f"\n    {self.rels(k1)}"
            )
        elif p.kind == "ten":
            text = f".ten {p.args[0]} {self.prog(p.args[1], False)} {self.prog(p.args[2], False)}"
        elif p.kind == "sum":
            text = f".sum {self.dm(p.args[0])} {p.args[1]} {self.prog(p.args[2], False)}"
        else:
            text = f".{p.kind} {self.prog(p.args[0], False)} {self.prog(p.args[1], False)}"
        return text if top else f"({text})"


# sympy expressions as expressions

LONG = 200
"""The terms above which a program is read with reduced parts."""

REP = 4
Local = tuple[int, int, Y.DMon, list[int], list[tuple[Z.Signed, Z.Signed]]]
"""The rounds of the rules of repeated digits and powers."""

SHORT = 16
"""The terms from which a part is reduced."""

AID = 5000000
PID = 9000000
FB = 1000000
GB = 2000000
"""The first atom variable of a leaf."""


@dataclass
class Vars:
    """The variable of every symbol: dimension symbols (and powers ``d^n`` as their own
    symbols) by index, parameters from ``PAR``, pattern variables from ``IN``, summation
    indices from ``BV``, atoms from ``AID``; the range of every index variable that has one."""

    dsyms: list[sympy.Symbol] = field(default_factory=list)
    params: list[str] = field(default_factory=list)
    ids: dict[sympy.Symbol, int] = field(default_factory=dict)
    ranges: dict[int, sympy.Expr] = field(default_factory=dict)
    pw: list[tuple[Y.DMon, Y.DMon]] = field(default_factory=list)
    powers: dict[sympy.Symbol, tuple[sympy.Expr, sympy.Symbol]] = field(default_factory=dict)
    widths: list[sympy.Symbol] = field(default_factory=list)
    loops: list[sympy.Symbol] = field(default_factory=list)
    size_dims: dict[sympy.Symbol, sympy.Symbol] = field(default_factory=dict)
    """The dimension symbol whose value is the width, for each width read as a size."""
    divs: list[tuple[sympy.Expr, sympy.Expr]] = field(default_factory=list)
    default: sympy.Expr | None = None
    catoms: list[sympy.Symbol] = field(default_factory=list)
    cfuncs: list[tuple[sympy.Symbol, sympy.Expr]] = field(default_factory=list)
    angle_atoms: dict[sympy.Symbol, sympy.Symbol] = field(default_factory=dict)
    """The atom ``e^(i t)`` of each real angle symbol ``t``."""
    angle_bases: dict[tuple[sympy.Symbol, sympy.Expr], sympy.Expr] = field(default_factory=dict)
    """The unit ``u`` of each angle ``r t``, ``r`` irrational: the atom is ``e^(i u r t)``."""
    gsyms: dict[sympy.Symbol, int] = field(default_factory=dict)
    """The built-in power index of ``u_N = e^(i asin(N^(-1/2)))`` and ``q_N = 1/(u_N + 1/u_N)``."""
    unit_params: set[sympy.Symbol] = field(default_factory=set)
    """The real parameters assumed in ``0..1``, each read as ``sin^2`` of an angle."""
    anchors: dict[tuple[sympy.Expr, sympy.Symbol], int] = field(default_factory=dict)
    funcs: list[str] = field(default_factory=list)
    needs_width: bool = False
    sized: bool = False
    """Whether a condition compares a size with 1."""
    needs: dict[sympy.Symbol, int] = field(default_factory=dict)
    """The least value of each dimension symbol a condition needs, above its usual floor."""
    wide_dims: bool = False
    """Whether every dimension symbol is taken at least 2."""
    count_exprs: list[sympy.Expr] = field(default_factory=list)
    """The loop counts read."""
    limits: dict[sympy.Symbol, sympy.Expr] = field(default_factory=dict)
    """The greatest value of each nonnegative parameter an assumption bounds."""
    unfold: bool = False
    """Whether user functions defined by a case split are read by their bodies."""
    width_lows: dict[sympy.Symbol, int] = field(default_factory=dict)
    """The least value an assumption gives each width."""
    ket_levels: list[sympy.Expr] = field(default_factory=list)
    """The levels of the registers whose kets are being read."""
    bases: dict[sympy.Symbol, tuple[int, Z.Cyc, Z.Cyc]] = field(default_factory=dict)
    """The order, the value and the inverse of each coefficient atom that is a cyclotomic
    number."""
    next_bound: int = BV
    next_atom: int = AID
    atoms: list[Atom] = field(default_factory=list)

    def dim(self, s: sympy.Symbol) -> None:
        if s not in self.dsyms:
            self.dsyms.append(s)

    def size_dim(self, n: sympy.Symbol) -> sympy.Symbol:
        """The dimension symbol of the width ``n`` read as a size."""
        if n not in self.size_dims:
            self.size_dims[n] = sympy.Symbol(f"size_{n}", integer=True, positive=True)
            self.dim(self.size_dims[n])
        return self.size_dims[n]

    def bound(self, s: sympy.Symbol, size: sympy.Expr | None = None) -> int:
        if s not in self.ids:
            self.ids[s] = self.next_bound
            self.next_bound += 1
        if size is not None:
            self.ranges[self.ids[s]] = size
        return self.ids[s]

    def var(self, s: sympy.Basic) -> int:
        if s in self.ids:
            return self.ids[s]
        if not isinstance(s, sympy.Symbol) or isinstance(s, sympy.Dummy):
            raise CertifyError("{} is not an index variable", s)
        if s in self.dsyms or s in self.widths:
            raise CertifyError("the size {} appears in an index expression", s)
        if s.name not in self.params:
            self.params.append(s.name)
        return PAR + self.params.index(s.name)

    def count(self, e: sympy.Expr) -> Y.IPoly:
        """A loop count as a polynomial in parameters; a width symbol is read as one."""
        saved = self.widths
        self.widths = []
        try:
            return self.ipoly(e)
        finally:
            self.widths = saved

    def loop_count(self, e: sympy.Expr) -> Y.IPoly:
        """``count`` of a loop, whose polynomial reads no atom."""
        out = self.count(e)
        if any(v >= AID for m, _ in out for v in m):
            raise CertifyError("the loop count {}", e)
        if e not in self.count_exprs:
            self.count_exprs.append(e)
        return out

    def dim_low(self, s: sympy.Basic) -> int:
        """The least value taken of the dimension symbol ``s``."""
        base = any(b == s for b, _ in self.powers.values())
        return max(self.needs.get(cast(sympy.Symbol, s), 1), 2 if base or self.wide_dims else 1)

    def power(self, base: sympy.Expr, n: sympy.Symbol) -> sympy.Symbol:
        """The dimension symbol standing for ``base^n``."""
        for a, (b, m) in self.powers.items():
            if b == base and m == n:
                return a
        a = sympy.Symbol(
            f"{base}^{n}" if isinstance(n, sympy.Symbol) else f"{base}^({n})", positive=True
        )
        self.powers[a] = (base, n)
        for w in sorted(sympy.sympify(n).free_symbols, key=str):
            if w not in self.widths:
                self.widths.append(w)
        self.dim(a)
        self.pw.append((self.dmon(base), self.dmon(a)))
        return a

    def dmon(self, e: sympy.Expr) -> Y.DMon:
        e = sympy.expand(sympy.sympify(e))
        if e == 0:
            return (0, ())
        c, rest = e.as_coeff_Mul()
        out = sympy.Integer(1)
        for f in sympy.Mul.make_args(rest):
            if f == 1:
                continue
            base, k = f.as_base_exp()
            if k.free_symbols:
                widths = [s for s in k.free_symbols]
                if len(widths) != 1:
                    raise CertifyError("the size {}", e)
                n = widths[0]
                p = k.as_poly(n)
                if p is None or p.degree() != 1 or not all(x.is_Integer for x in p.all_coeffs()):
                    raise CertifyError("the size {}, whose exponent is not linear in {}", e, n)
                a, b = (int(x) for x in p.all_coeffs())
                if a < 1:
                    raise CertifyError("the size {}", e)
                c0 = self.anchors.get((base, n), 0)
                if b - a * c0 < 0:
                    out *= self.power(base, a * n + b)
                else:
                    out *= self.power(base, n + c0) ** a * base ** (b - a * c0)
            else:
                out *= f
        if isinstance(c, sympy.Integer) and int(c) > 1:
            pass
        e2 = sympy.expand(c * out)
        fresh = [n for n in self.widths if e2.has(n) and n not in self.size_dims]
        e2 = e2.xreplace({n: self.size_dim(n) for n in self.widths if e2.has(n)})
        for s in e2.free_symbols:
            if (
                s not in self.dsyms
                and isinstance(s, sympy.Symbol)
                and not isinstance(s, sympy.Dummy)
                and s.is_integer
                and s not in self.ids
                and s not in self.widths
                and s not in self.loops
            ):
                self.dim(s)
            if s not in self.dsyms:
                raise CertifyError("the size {} depends on {}, which is not a dimension", e, s)
        try:
            return Y._dmon(e2, self.dsyms)
        except Y.SymUnsupported as exc:
            for n in fresh:
                self.dsyms.remove(self.size_dims.pop(n))
            if e2.has(sympy.pi):
                raise CertifyError(str(exc)) from exc
            raise CertifyError("the size {} is not a monomial in the dimensions", e2) from exc

    def range_of(self, e: sympy.Expr, ctx: sympy.Expr | None) -> sympy.Expr:
        """The modulus an atom's argument is reduced by."""
        if isinstance(e, sympy.Symbol) and e in self.ids and self.ids[e] in self.ranges:
            return self.ranges[self.ids[e]]
        if ctx is not None:
            return ctx
        if self.default is not None:
            return self.default
        raise CertifyError("no range is known for the atom argument {}", e)

    def arg_range(self, e: sympy.Expr, ctx: sympy.Expr | None) -> sympy.Expr:
        """The modulus of an argument read exactly: the range of an index variable, a modulus
        above every value of ``e``, or 0, which does not reduce it."""
        m = self.known_range(e)
        if m is not None:
            return m
        m = self.covering(e, (ctx, self.default))
        return sympy.Integer(0) if m is None else m

    def has_range(self, e: sympy.Expr) -> bool:
        """Whether ``e`` is an expression in indices of known range."""
        try:
            self.bounds(sympy.sympify(e), {})
        except CertifyError:
            return False
        return True

    def covering(self, e: sympy.Expr, ms: Sequence[sympy.Expr | None]) -> sympy.Expr | None:
        """The first of ``ms`` above every value of ``e``, a nonnegative expression in indices
        of known range."""
        try:
            lo, hi = self.bounds(sympy.sympify(e), {})
        except CertifyError:
            return None
        if not self.nonneg(lo):
            return None
        return next((m for m in ms if m is not None and self.nonneg(m - 1 - hi)), None)

    def known_range(self, e: sympy.Expr) -> sympy.Expr | None:
        """The range of an index variable that has one."""
        if isinstance(e, sympy.Symbol) and e in self.ids and self.ids[e] in self.ranges:
            return self.ranges[self.ids[e]]
        return None

    def atom(
        self,
        f: int,
        ks: Sequence[int],
        dp: Sequence[sympy.Expr],
        args: Sequence[tuple[sympy.Expr, sympy.Expr]],
    ) -> int:
        a: Atom = (
            0,
            f,
            tuple(ks),
            tuple(self.dmon(x) for x in dp),
            tuple((self.ipoly(x), self.dmon(m)) for x, m in args),
        )
        for b in self.atoms:
            if b[1:] == a[1:]:
                return b[0]
        a = (self.next_atom, *a[1:])
        self.next_atom += 1
        self.atoms.append(a)
        return a[0]

    def quotients(self, e: sympy.Expr) -> sympy.Expr:
        """``e`` with each ``D2 / D1`` of an assumed divisibility written as a quotient atom's
        variable."""
        for d2, d1 in self.divs:
            q = sympy.expand(d2 / d1)
            if not e.has(d1):
                continue
            z = sympy.Dummy("quo", integer=True)
            e2 = sympy.expand(e).subs(q, z)
            if e2.has(z) and not sympy.fraction(sympy.together(e2))[1].has(d1):
                self.ids[z] = self.atom(12, [], [d2, d1], [])
                e = e2
        return e

    def repunits(self, e: sympy.Expr) -> sympy.Expr:
        """``e`` with each ``(d^k - 1)/(d - 1)`` written as a repunit atom's variable."""
        e = sympy.sympify(e)
        mods = {m: sympy.Dummy("mod") for m in e.atoms(sympy.Mod)}
        e = e.xreplace(mods)
        for p in sorted(e.atoms(sympy.Pow), key=str):
            b, k = p.base, p.exp
            if not (k.free_symbols and b in self.dsyms) or k.free_symbols & set(self.loops):
                continue
            r = sympy.Dummy("rep", integer=True)
            e2 = sympy.cancel(sympy.together(e.subs(p, r * (b - 1) + 1)))
            if sympy.fraction(e2)[1].free_symbols:
                continue
            self.ids[r] = self.atom(4, [], [b, p], [])
            e = e2
        return e.xreplace({v: k for k, v in mods.items()})

    def ipoly(self, e: sympy.Expr, ctx: sympy.Expr | None = None) -> Y.IPoly:
        """An integer polynomial in index variables and atoms; ``ctx`` the modulus it is read
        under (a register's levels or a root of unity's order)."""
        p: Y.IPoly = ()
        e = self.quotients(sympy.sympify(e))
        for term in sympy.Add.make_args(sympy.expand(self.repunits(e))):
            c, rest = term.as_coeff_Mul()
            if not c.is_Integer:
                raise CertifyError("the index expression {} has a non-integer coefficient", e)
            mon: list[int] = []
            for f in sympy.Mul.make_args(rest):
                if f == 1:
                    continue
                base, k = f.as_base_exp()
                if k.free_symbols and (base.is_Integer or base in self.dsyms):
                    if k.free_symbols <= set(self.widths) or (
                        base.is_Integer and k.free_symbols & set(self.widths)
                    ):
                        mon.append(self.atom(8, [], [f], []))
                        continue
                    if base == 2 and isinstance(k, sympy.Symbol):
                        mon.append(self.atom(7, [], [], [(k, sympy.Integer(0))]))
                        continue
                    if k in self.loops:
                        mon.append(self.atom(7, [], [base], [(k, sympy.Integer(0))]))
                        continue
                if not (k.is_Integer and int(k) > 0):
                    raise CertifyError("the index expression {} is not a polynomial", e)
                if isinstance(base, sympy.Symbol) and base in self.dsyms:
                    mon += [self.atom(8, [], [base], [])] * int(k)
                    continue
                if isinstance(base, sympy.Symbol):
                    mon += [self.var(base)] * int(k)
                    continue
                inner = self.atom_poly(base, ctx)
                if len(inner) == 1 and inner[0][1] == 1 and len(inner[0][0]) <= 1:
                    mon += list(inner[0][0]) * int(k)
                else:
                    for _ in range(int(k) - 1):
                        inner = Y.ip_mul(inner, self.atom_poly(base, ctx))
                    rest_mon = tuple(sorted(mon))
                    for m2, c2 in Y.ip_mul(inner, ((rest_mon, 1),)):
                        p = Y.ip_ins(m2, int(c) * c2, p)
                    mon = []
                    c = sympy.Integer(0)
                    break
            if c != 0:
                p = Y.ip_ins(tuple(sorted(mon)), int(c), p)
        return p

    def atom_poly(self, f: sympy.Expr, ctx: sympy.Expr | None) -> Y.IPoly:
        """A function application as a polynomial: an atom, or a polynomial it equals under
        ``ctx``."""
        from diracula import pathsum as P

        two = ctx is not None and sympy.expand(ctx - 2) == 0
        digit = self.digit_atom(f, ctx)
        if digit is not None:
            return digit
        if isinstance(f, sympy.Mod):
            v, m = f.args
            if ctx is not None and sympy.expand(m - ctx) == 0:
                return self.ipoly(v, ctx)
            big = self.less_one(m)
            if big is not None:
                return Y.ip_v(
                    self.atom(13, [], [big], [(self.wrap_range(v, big), sympy.Integer(0))])
                )
            return Y.ip_v(self.atom(2, [], [], [(v, m)]))
        if isinstance(f, P.xor):
            a, b = f.args
            if two:
                return self.ipoly(a + b, ctx)
            ma = self.range_of(a, ctx)
            a, b = self.bit_wrap(a), self.bit_wrap(b)
            return Y.ip_v(self.atom(1, [], [], [(a, ma), (b, self.range_of(b, ma))]))
        if isinstance(f, P.bit):
            x, j = f.args
            if j == 0:
                if two:
                    return self.ipoly(x, ctx)
                return Y.ip_v(self.atom(2, [], [], [(x, 2)]))
            mx = self.arg_range(x, ctx)
            return Y.ip_v(self.atom(5, [], [], [(x, mx), (j, j + 1)]))
        if isinstance(f, (P.bitdot, P.ddot)):
            a, b = f.args[0], f.args[1]
            d = sympy.Integer(2) if isinstance(f, P.bitdot) else f.args[2]
            n = self.known_range(a) or self.known_range(b)
            for x in (a, b):
                n = n or self.covering(x, (self.default, ctx))
            if n is None and not (self.has_range(a) or self.has_range(b)):
                n = self.default
            if n is None:
                raise CertifyError("no range is known for the atom argument {}", a)
            return Y.ip_v(self.atom(0, [], [d, n], [(a, n), (b, n)]))
        if isinstance(f, (P.pop, P.dsum)):
            v = f.args[0]
            d = sympy.Integer(2) if isinstance(f, P.pop) else f.args[1]
            n = self.known_range(v) or self.covering(v, (ctx, self.default))
            if n is None:
                raise CertifyError("no range is known for the atom argument {}", v)
            return Y.ip_v(self.atom(6, [], [d, n], [(v, n)]))
        if isinstance(f, (sympy.Piecewise, sympy.KroneckerDelta)):
            raise CertifyError("the piecewise value {}", f)
        if isinstance(f, P.xorladder):
            raise CertifyError("the function xorladder")
        body = getattr(type(f), "_body", None)
        if isinstance(f, sympy.Function) and body is not None:
            unfolded = body.xreplace(dict(zip(type(f)._params, f.args, strict=True)))
            saved = (list(self.atoms), self.next_atom, list(self.funcs))
            try:
                return self.ipoly(unfolded, ctx)
            except CertifyError:
                self.atoms, self.next_atom, self.funcs = saved
        if isinstance(f, sympy.Function):
            name = type(f).__name__
            if name not in self.funcs:
                self.funcs.append(name)
            args = [(a, self.arg_range(a, ctx)) for a in f.args]
            return Y.ip_v(self.atom(100 + self.funcs.index(name), [], [], args))
        raise CertifyError("the index expression {}", f)

    def less_one(self, m: sympy.Expr) -> sympy.Expr | None:
        """``N`` when ``m = N - 1`` for a dimension monomial ``N`` that is not constant."""
        big = sympy.expand(m + 1)
        if big.is_Integer or not big.free_symbols:
            return None
        try:
            dm = self.dmon(big)
        except CertifyError:
            return None
        return big if not Y.dm_const(dm) else None

    def wrap_range(self, e: sympy.Expr, big: sympy.Expr) -> sympy.Expr:
        """``e`` with each index variable of range ``big`` read modulo ``big``."""
        sub = {
            v: sympy.Mod(v, big, evaluate=False)
            for v in sympy.sympify(e).free_symbols
            if isinstance(v, sympy.Symbol)
            and v in self.ids
            and self.ids[v] in self.ranges
            and sympy.expand(self.ranges[self.ids[v]] - big) == 0
        }
        return sympy.sympify(e).xreplace(sub)

    def bit_wrap(self, e: sympy.Expr) -> sympy.Expr:
        """``e`` with each index of two levels that multiplies another factor read as itself
        modulo 2."""
        e = sympy.expand(e)
        bits = set()
        for term in sympy.Add.make_args(e):
            fs = [f for f in sympy.Mul.make_args(term) if not f.is_Number]
            if len(fs) >= 2:
                bits |= {
                    f
                    for f in fs
                    if isinstance(f, sympy.Symbol)
                    and f in self.ids
                    and sympy.sympify(self.ranges.get(self.ids[f], 0)) == 2
                }
        return e.xreplace({f: sympy.Mod(f, 2, evaluate=False) for f in bits})

    def loop_power(self, e: sympy.Expr) -> tuple[sympy.Expr, sympy.Symbol] | None:
        """``(d, j)`` when ``e`` is ``d^j`` for a loop variable ``j`` and a dimension or
        integer ``d``."""
        if (
            isinstance(e, sympy.Pow)
            and e.exp in self.loops
            and (e.base.is_Integer or e.base in self.dsyms)
        ):
            return e.base, cast(sympy.Symbol, e.exp)
        return None

    def digit_atom(self, f: sympy.Expr, ctx: sympy.Expr | None) -> Y.IPoly | None:
        """``floor(x/d^j) % d``, ``x % d^j`` and ``floor(x/d^j)`` for a loop variable ``j`` as
        the atoms digit, low digits and high digits."""
        z = sympy.Integer(0)
        if isinstance(f, sympy.Mod):
            u, m = f.args
            lp = self.loop_power(m)
            if lp is not None:
                return Y.ip_v(self.atom(10, [], [lp[0]], [(u, self.arg_range(u, ctx)), (lp[1], z)]))
            if isinstance(u, sympy.floor):
                q = self.high_parts(u.args[0])
                if q is not None and sympy.expand(q[1] - m) == 0:
                    x, d, j = q
                    return Y.ip_v(self.atom(9, [], [d], [(x, self.arg_range(x, ctx)), (j, z)]))
        if isinstance(f, sympy.floor):
            q = self.high_parts(f.args[0])
            if q is not None:
                x, d, j = q
                return Y.ip_v(self.atom(11, [], [d], [(x, self.arg_range(x, ctx)), (j, z)]))
        return None

    def high_parts(self, w: sympy.Expr) -> tuple[sympy.Expr, sympy.Expr, sympy.Symbol] | None:
        """``(x, d, j)`` when ``w`` is ``x / d^j`` for a loop variable ``j``."""
        num, den = sympy.fraction(sympy.together(w))
        lp = self.loop_power(den)
        if lp is None:
            for f in sympy.Mul.make_args(w):
                b, k = f.as_base_exp()
                if (-k) in self.loops and (b.is_Integer or b in self.dsyms):
                    return sympy.expand(w * b ** (-k)), b, cast(sympy.Symbol, -k)
            return None
        return num, lp[0], lp[1]

    def phase(self, r: sympy.Expr) -> tuple[Y.CMon, list[Y.Fac]]:
        """``e^(2 pi i r)`` as a root of unity of a dimension monomial."""
        r = sympy.expand(r)
        den: sympy.Expr = sympy.Integer(1)
        for term in sympy.Add.make_args(r):
            den = sympy.lcm(den, sympy.fraction(term)[1])
        num = sympy.expand(r * den)
        dm = self.dmon(den)
        if not num.free_symbols and not num.atoms(sympy.Function):
            if dm[1]:
                return Y.of_q(1), [(dm, self.ipoly(num))]
            q = sympy.Rational(num, dm[0])
            return Y.ex_q(Fraction(int(q.p), int(q.q))), []
        poly = self.ipoly(num, den)
        if dm == (1, ()):
            return Y.of_q(1), []
        if Y.dm_const(dm):
            c0 = next((c for m, c in poly if m == ()), 0)
            if c0:
                poly = Y.ip_sub(poly, Y.ip_c(c0))
                ex = Y.ex_q(Fraction(c0, dm[0]))
                return ex, [(dm, poly)] if poly else []
        return Y.of_q(1), [(dm, poly)]

    def amp(
        self, amp: sympy.Expr
    ) -> list[tuple[Y.CMon, list[Y.Fac], list[Y.Fac], tuple[Z.APw, ...]]]:
        """An amplitude as terms: a coefficient, deltas, roots of unity and powers of coefficient
        atoms."""
        out = []
        amp = self.constant_powers(sympy.sympify(amp))
        amp = self.angles(self.unit_param(self.grover(self.root_atoms(amp))))
        expanded = sympy.expand(amp, log=False, power_exp=False, power_base=False)
        for term in sympy.Add.make_args(expanded):
            if term == 0:
                continue
            try:
                out.append(self.amp_term(term))
            except CertifyError:
                simpler = sympy.expand(sympy.radsimp(term), log=False, power_exp=False)
                if sympy.expand(simpler - term) == 0 and simpler == term:
                    raise
                out += self.amp(simpler)
        return out

    def constant_powers(self, e: sympy.Expr) -> sympy.Expr:
        """``e`` with each power of a cyclotomic number by an exponent in digit sums and widths
        read as a power of a coefficient atom of its own, named by the number."""
        from diracula import pathsum as P

        def read(f: sympy.Basic) -> sympy.Expr | None:
            if not isinstance(f, sympy.Pow) or not f.exp.free_symbols:
                return None
            b, k = f.base, sympy.expand(f.exp)
            if b.free_symbols or b in (-1, sympy.I) or b.is_number is not True:
                return None
            counted = k.has(P.pop, P.dsum, P.bitdot, P.ddot)
            if not counted and (b.is_Rational or not k.free_symbols <= set(self.widths)):
                return None
            out, rest = sympy.Integer(1), sympy.Integer(0)
            for term in sympy.Add.make_args(k):
                if term.is_number or (b.is_Integer and term.free_symbols <= set(self.widths)):
                    out *= b**term
                else:
                    rest += term
            if rest == 0:
                return None
            got = cyclotomic(b)
            if got is None or not got[1]:
                raise CertifyError("the power {}, whose base is no cyclotomic number", f)
            z = sympy.Symbol(sympy.sstr(b), complex=True)
            self.bases[z] = got
            return out * z ** self.counted(rest)

        return e.replace(lambda f: read(f) is not None, lambda f: read(f))

    def counted(self, e: sympy.Expr) -> sympy.Expr:
        """``e`` with each width ``n`` read as the digit sum of ``n`` ones."""
        base = digit_base(e)
        for n in sorted(e.free_symbols & set(self.widths), key=str):
            d = base or next(
                (b for b, m in self.powers.values() if m == n and b.is_Integer), sympy.Integer(2)
            )
            big = d**n
            if d == 2:
                ones = sympy.Integer(-1)
            else:
                ones = sympy.Dummy("ones", integer=True)
                self.ids[ones] = self.atom(4, [], [d, big], [])
            z = sympy.Dummy(n.name, integer=True)
            self.ids[z] = self.atom(6, [], [d, big], [(ones, big)])
            e = e.xreplace({n: z})
        return e

    def count_equal(self, e: sympy.Expr, rng: Mapping[Any, sympy.Expr]) -> sympy.Expr | None:
        """``[e = 0]`` for a combination ``e`` of sums of ``n`` digits as ``[d^n | e]``, where
        ``|e| <= n (d - 1) < d^n``."""
        from diracula import pathsum as P

        d = digit_base(e)
        if d is None or not d.is_Integer:
            return None
        big, lo, hi, n = None, 0, 0, None
        ones = []
        for term in sympy.Add.make_args(e):
            c, f = term.as_coeff_Mul()
            if not c.is_Integer:
                return None
            if f in self.widths:
                top = 1
                ones.append(f)
            elif isinstance(f, (P.pop, P.dsum, P.bitdot, P.ddot)) and digit_base(f) == d:
                two = isinstance(f, (P.bitdot, P.ddot))
                top = int(d - 1) ** (2 if two else 1)
                for x in f.args[: 2 if two else 1]:
                    m = rng.get(x) or self.known_range(x)
                    if m is None or (big is not None and sympy.expand(m - big) != 0):
                        return None
                    big = m
            else:
                return None
            lo, hi = lo + min(int(c) * top, 0), hi + max(int(c) * top, 0)
        if big is None or max(-lo, hi) > int(d) - 1:
            return None
        self.dmon(big)
        b, n = big.as_base_exp()
        if b != d or n not in self.widths or any(x != n for x in ones):
            return None
        return Divides(big, self.counted(e))

    def root_atoms(self, e: sympy.Expr) -> sympy.Expr:
        """``e`` with each function value at an eigenvalue symbol read as a coefficient atom of
        its own, named by the value."""
        from diracula import operators as O

        roots = set(O.ROOTS)
        if not (e.free_symbols & roots):
            return e

        def hit(g: sympy.Basic) -> bool:
            if isinstance(g, (sympy.exp, sympy.cos, sympy.sin, sympy.tan, sympy.log)):
                return bool(g.free_symbols & roots)
            return (
                isinstance(g, sympy.Pow) and not g.exp.is_Integer and bool(g.free_symbols & roots)
            )

        def name(g: sympy.Basic) -> sympy.Symbol:
            return sympy.Symbol(sympy.sstr(g), complex=True)

        return e.replace(hit, name)

    def grover_dim(self, big: sympy.Expr) -> tuple[sympy.Symbol, sympy.Symbol] | None:
        """``(u_N, q_N)`` of a dimension ``N`` that is one dimension symbol, registered; None
        otherwise."""
        try:
            dm = self.dmon(big)
        except CertifyError:
            return None
        if dm[0] != 1 or sum(dm[1]) != 1 or dm[1][-1] != 1:
            return None
        i = len(dm[1]) - 1
        self.needs_width = True
        u = sympy.Symbol(f"u_{i}", nonzero=True)
        q = sympy.Symbol(f"q_{i}", positive=True)
        self.gsyms[u], self.gsyms[q] = GB + 4 * i, GB + 4 * i + 2
        return u, q

    def grover(self, e: sympy.Expr) -> sympy.Expr:
        """``e`` with ``cos(c θ)``, ``sin(c θ)`` of ``θ = acos(1 - 2/N)`` for a dimension ``N``
        read through ``u = u_N``, ``θ = 2 asin(N^(-1/2))``: ``cos(c θ) = (u^(2c) + u^(-2c))/2``,
        ``sin(c θ) = (u^(2c) - u^(-2c))/(2 i)``; and half-integer powers of ``N - 1`` and
        ``1 - 1/N`` read through ``sqrt(N - 1) = sqrt(N)/(2 q_N)``."""
        acs = [f for f in e.atoms(sympy.acos) if f.args[0].free_symbols]
        for f in acs:
            got = self.grover_dim(sympy.simplify(2 / (1 - f.args[0])))
            if got is None:
                continue
            u, _ = got

            def trig(g: sympy.Basic, f: sympy.Basic = f) -> bool:
                return isinstance(g, (sympy.cos, sympy.sin)) and g.args[0].has(f)

            def rd(g: sympy.Basic, f: sympy.Basic = f, u: sympy.Symbol = u) -> sympy.Expr:
                c = sympy.simplify(g.args[0] / f)
                if c.has(sympy.acos):
                    raise CertifyError("the angle {}", g.args[0])
                a, b = u ** sympy.expand(2 * c), u ** sympy.expand(-2 * c)
                return (a + b) / 2 if isinstance(g, sympy.cos) else (a - b) / (2 * sympy.I)

            e = e.replace(trig, rd)

        def half(g: sympy.Basic) -> sympy.Expr | None:
            if not (g.is_Pow and (2 * g.exp).is_Integer and not g.exp.is_Integer):
                return None
            b = sympy.expand(g.base)
            for big, form in ((b + 1, "m"), (sympy.simplify(1 / (1 - b)), "r")):
                if not big.free_symbols or big.has(sympy.Pow) is False:
                    continue
                got = self.grover_dim(big)
                if got is None:
                    continue
                q = got[1]
                base = sympy.sqrt(big) / (2 * q) if form == "m" else 1 / (2 * q)
                return base ** int(2 * g.exp)
            return None

        e = e.replace(lambda g: half(g) is not None, lambda g: half(g))
        e = e.replace(
            lambda g: isinstance(g, sympy.conjugate), lambda g: sympy.conjugate(g.args[0])
        )
        return e

    def prime_angles(self, exprs: Sequence[sympy.Expr]) -> None:
        """Fixes the unit of each angle ``r t`` of the exponents ``i c t`` in ``exprs`` as the
        reciprocal of the least common denominator of its rational multiples."""
        dens: dict[tuple[sympy.Symbol, sympy.Expr], int] = {}
        for e in exprs:
            for term in sympy.Add.make_args(sympy.expand(e)):
                syms = self.real_angle_symbols(term)
                if len(syms) != 1:
                    continue
                t = syms[0]
                c = sympy.simplify(term / (sympy.I * t))
                if not (c.is_real and not c.free_symbols):
                    continue
                q, r = sympy.sympify(c).as_coeff_Mul()
                key = (t, r)
                dens[key] = int(sympy.ilcm(dens.get(key, 1), sympy.Rational(q).q))
        for key, den in dens.items():
            if key in self.angle_bases:
                continue
            if key[1] == 1 and (den == 1 or key[0] in self.angle_atoms):
                continue
            self.angle_bases[key] = sympy.Rational(1, den)

    def real_angle_symbols(self, e: sympy.Basic) -> list[sympy.Symbol]:
        return [
            x
            for x in e.free_symbols
            if isinstance(x, sympy.Symbol)
            and x.is_real
            and not x.is_integer
            and x not in self.dsyms
            and x not in self.angle_atoms.values()
        ]

    def unit_param(self, e: sympy.Expr) -> sympy.Expr:
        """``e`` with each parameter ``p`` of :attr:`unit_params` read as ``sin^2(a)`` of an angle
        ``a`` in ``0..pi/2``, through the atom ``z = e^(i a)``: ``sqrt(p) = (z - conj z)/(2 i)``,
        ``sqrt(1 - p) = (z + conj z)/2`` and ``p = (2 z conj z - z^2 - conj(z)^2)/4``."""
        hit = [q for q in self.unit_params if q in e.free_symbols]
        if not hit:
            return e
        for q in hit:
            z = self.angle_atoms.setdefault(
                sympy.Symbol(f"asin(sqrt({q.name}))", real=True),
                sympy.Symbol(f"e^(i*asin(sqrt({q.name})))", complex=True),
            )
            zc = sympy.conjugate(z)
            sin, cos = (z - zc) / (2 * sympy.I), (z + zc) / 2
            e = e.replace(
                lambda f, q=q: f.is_Pow and f.exp == sympy.Rational(1, 2) and f.base == q,
                lambda f, sin=sin: sin,
            )
            e = e.replace(
                lambda f, q=q: (
                    f.is_Pow and f.exp == sympy.Rational(1, 2) and sympy.expand(f.base - 1 + q) == 0
                ),
                lambda f, cos=cos: cos,
            )
            e = e.xreplace({q: (2 * z * zc - z**2 - zc**2) / 4})
        return e

    def angles(self, e: sympy.Expr) -> sympy.Expr:
        """``e`` with ``e^(i c t)``, ``cos(c t)`` and ``sin(c t)`` of a real symbol ``t`` and an
        integer ``c`` read through the atom ``z_t = e^(i t)``: ``e^(i c t)`` is ``z_t^c`` and
        ``e^(-i c t)`` is ``conj(z_t)^c``."""

        def trig(f: sympy.Basic) -> bool:
            return isinstance(f, (sympy.exp, sympy.cos, sympy.sin)) and bool(
                self.real_angle_symbols(f)
            )

        if not e.atoms(sympy.exp, sympy.cos, sympy.sin) or not any(
            trig(f) for f in e.atoms(sympy.exp, sympy.cos, sympy.sin)
        ):
            return e
        e = e.replace(
            lambda f: isinstance(f, (sympy.cos, sympy.sin)) and bool(self.real_angle_symbols(f)),
            lambda f: f.rewrite(sympy.exp),
        )

        def split(f: sympy.exp) -> sympy.Expr:
            out: sympy.Expr = sympy.Integer(1)
            rest: sympy.Expr = sympy.Integer(0)
            for term in sympy.Add.make_args(sympy.expand(f.args[0])):
                syms = self.real_angle_symbols(term)
                if not syms:
                    rest += term
                    continue
                if len(syms) != 1:
                    raise CertifyError("the angle {}", term)
                t = syms[0]
                c = sympy.simplify(term / (sympy.I * t))
                if not (c.is_Integer or integer_index(c)) and self.cfunc_match(term):
                    rest += term
                    continue
                if (
                    c.is_real
                    and not c.free_symbols
                    and (not c.is_Integer or (t, sympy.Integer(1)) in self.angle_bases)
                ):
                    q, r = sympy.sympify(c).as_coeff_Mul()
                    key = (t, r)
                    if key not in self.angle_bases:
                        if r == 1 and t in self.angle_atoms:
                            raise CertifyError(
                                "the angle {}: not an integer multiple of {}", term, t
                            )
                        self.angle_bases[key] = sympy.Rational(1, sympy.Rational(q).q)
                    unit = self.angle_bases[key]
                    mult = sympy.Rational(q) / unit
                    if not mult.is_Integer:
                        raise CertifyError(
                            "the angle {}: not a multiple of {}{}", term, unit * r, t
                        )
                    name = sympy.sstr(unit * r)
                    z = self.angle_atoms.setdefault(
                        sympy.Symbol(f"({name})*{t.name}", real=True),
                        sympy.Symbol(f"e^(i*({name})*{t.name})", complex=True),
                    )
                    out *= z ** int(mult) if mult > 0 else sympy.conjugate(z) ** int(-mult)
                    continue
                if not (c.is_Integer or integer_index(c)):
                    raise CertifyError("the angle {}: not an integer multiple of {}", term, t)
                if any(k[0] == t and k[1] == 1 for k in self.angle_bases):
                    raise CertifyError("the angle {}: not an integer multiple of {}", term, t)
                z = self.angle_atoms.setdefault(t, sympy.Symbol(f"e^(i*{t.name})", complex=True))
                if not c.is_Integer:
                    out *= z ** sympy.expand(c)
                    continue
                out *= z ** int(c) if c > 0 else sympy.conjugate(z) ** int(-c)
            return out * sympy.exp(rest)

        e = e.replace(
            lambda f: isinstance(f, sympy.exp) and bool(self.real_angle_symbols(f)), split
        )
        return e

    def amp_term(
        self, term: sympy.Expr
    ) -> tuple[Y.CMon, list[Y.Fac], list[Y.Fac], tuple[Z.APw, ...]]:
        """One product of an amplitude: a coefficient, deltas, roots of unity and powers of
        coefficient atoms."""
        left_sum = next(iter(term.atoms(sympy.Sum)), None)
        if left_sum is not None:
            raise CertifyError("the sum {}, left unevaluated", left_sum)
        cm, dels, phs = Y.of_q(1), [], []
        aps: list[Z.APw] = []
        for f in sympy.Mul.make_args(term):
            base, k = f.as_base_exp()
            if isinstance(base, (sympy.KroneckerDelta, Divides)) and k.is_Integer and int(k) > 0:
                dels.append(
                    self.kronecker(base)
                    if isinstance(base, sympy.KroneckerDelta)
                    else (self.dmon(base.args[0]), self.ipoly(base.args[1], base.args[0]))
                )
                continue
            ap = self.atom_power(f)
            if ap is not None:
                aps.append(ap)
                continue
            if isinstance(f, sympy.exp):
                left = sympy.Integer(0)
                for part in sympy.Add.make_args(sympy.expand(f.args[0])):
                    hit = self.cfunc_match(part)
                    if hit is None:
                        left += part
                        continue
                    aps.append((FB + 2 * hit[0], self.ipoly(hit[1]), ()))
                if left != sympy.expand(f.args[0]):
                    f = sympy.exp(left)
                    if left == 0:
                        continue
            c2, p2 = self.factor(f)
            cm = Y.cm_mul(cm, c2)
            phs += p2
        return cm, dels, phs, tuple(sorted(aps))

    def cfunc(self, arg: sympy.Expr, k: sympy.Symbol) -> int:
        """The opaque function ``k -> e^(arg(k))`` of an index, numbered in order."""
        for i, (kk, a) in enumerate(self.cfuncs):
            if sympy.simplify(a.xreplace({kk: k}) - arg) == 0:
                return i
        kk = sympy.Dummy("K", integer=True)
        self.cfuncs.append((kk, arg.xreplace({k: kk})))
        return len(self.cfuncs) - 1

    def cfunc_match(self, part: sympy.Expr) -> tuple[int, sympy.Expr] | None:
        """``(i, k)`` when ``e^part`` is the opaque function ``i`` at the index ``k``."""
        for i, (kk, a) in enumerate(self.cfuncs):
            for k in part.free_symbols:
                if k in self.ids and sympy.simplify(a.xreplace({kk: k}) - part) == 0:
                    return i, k
        return None

    def atom_power(self, f: sympy.Expr) -> Z.APw | None:
        """``z^E`` of a coefficient atom ``z`` and an integer index expression ``E`` as the power
        of the atom by ``E``, read through its own table of atoms numbered from ``PID``."""
        base, k = f.as_base_exp()
        if base in self.gsyms:
            return (self.gsyms[base], Y.ip_c(int(k)) if k.is_Integer else self.count(k), ())
        if k.is_Integer or not k.free_symbols:
            return None
        j = self.coefficient(base)
        if j is None and isinstance(base, sympy.conjugate):
            j = self.coefficient(base.args[0])
            j = None if j is None else j + 1
        if j is None:
            return None
        poly = self.count(k)
        need = {v for m, _ in poly for v in m if v >= AID}
        grew = True
        while grew:
            grew = False
            for a in self.atoms:
                if a[0] in need:
                    for v in Z.at_vs(a):
                        if v >= AID and v not in need:
                            need.add(v)
                            grew = True
        table = [a for a in self.atoms if a[0] in need]
        names = {a[0]: PID + i for i, a in enumerate(table)}

        def m(v: int) -> int:
            return names.get(v, v)

        return (j, Z.ip_ren(m, poly), tuple(Z.at_ren(m, a) for a in table))

    def kronecker(self, f: sympy.KroneckerDelta) -> Y.Fac:
        """``[a = b]`` as a delta modulo the range of an index on one side, the other side a
        constant 0 or 1 or an index of the same range."""
        a, b = f.args[0], f.args[1]
        for x, y in ((a, b), (b, a)):
            if isinstance(x, sympy.Symbol) and x in self.ids and self.ids[x] in self.ranges:
                m = self.ranges[self.ids[x]]
                ok = (
                    (y.is_Integer and 0 <= int(y) <= 1)
                    or (y.is_Integer and m.is_Integer and 0 <= int(y) < int(m))
                    or (
                        isinstance(y, sympy.Symbol)
                        and y in self.ids
                        and self.ranges.get(self.ids[y]) == m
                    )
                    or (
                        isinstance(y, sympy.Symbol)
                        and not isinstance(y, sympy.Dummy)
                        and y.is_integer
                        and y not in self.ids
                        and y not in self.dsyms
                        and y not in self.widths
                        and y not in self.loops
                        and y in self.limits
                        and self.nonneg(m - 1 - self.limits[y])
                    )
                )
                if ok:
                    if y.is_Integer and int(y) == 1:
                        self.needs_width = True
                    return self.dmon(m), Y.ip_sub(self.ipoly(x), self.ipoly(y))
        for x, y in ((a, b), (b, a)):
            if y == 0 and isinstance(x, sympy.Mod):
                try:
                    return self.dmon(x.args[1]), self.ipoly(x.args[0])
                except CertifyError:
                    break
        raise CertifyError("the delta {}", f)

    # conditions

    def nonneg(self, q: sympy.Expr) -> bool:
        """Whether ``q`` over dimension symbols is shown at least 0 by the coefficients of its
        expansion about their least values, or about 2, which is then required of them."""
        if self.nonneg_from(q, 1):
            return True
        if not self.nonneg_from(q, 2):
            return False
        for x in sympy.expand(q).free_symbols:
            if x not in self.widths and self.dim_low(x) < 2:
                self.needs[cast(sympy.Symbol, x)] = 2
        return True

    def nonneg_from(self, q: sympy.Expr, least: int) -> bool:
        """``nonneg`` with every dimension symbol at least ``least``."""
        q = sympy.expand(q)
        sub: dict[sympy.Basic, sympy.Expr] = {}
        for p in q.atoms(sympy.Pow):
            if p.exp.free_symbols:
                a = next((a for a, bn in self.powers.items() if bn[0] ** bn[1] == p), None)
                low = self.needs.get(a, 1) if a is not None else 1
                sub[p] = low + sympy.Dummy(nonnegative=True)
        rest = q.xreplace(sub)
        dims = {}
        for x in rest.free_symbols - {y for v in sub.values() for y in v.free_symbols}:
            if x in self.ids or x in self.widths or x in self.loops or not x.is_integer:
                return False
            if x in self.params or x in self.limits:
                return False
            dims[x] = max(self.dim_low(x), least) + sympy.Dummy(nonnegative=True)
        rest = sympy.expand(rest.xreplace(dims))
        if not rest.free_symbols:
            return bool(rest >= 0)
        try:
            return all(c >= 0 for c in sympy.Poly(rest).coeffs())
        except (sympy.PolynomialError, TypeError):
            return False

    def is_int(self, e: sympy.Expr) -> bool:
        """Whether ``e`` is an integer, powers ``b^(n + c)`` read under the widths' bounds."""
        sub = {}
        for p in sympy.sympify(e).atoms(sympy.Pow):
            low = p.exp.xreplace({n: n + v for n, v in self.width_lows.items()})
            if p.base.is_integer and low.is_integer and low.is_nonnegative:
                sub[p] = sympy.Dummy(integer=True)
        return bool(e.xreplace(sub).is_integer)

    def need(self, m: sympy.Expr, c: int) -> None:
        """Requires ``c <= m`` of the register size ``m``, by a floor of its dimension symbol
        where it does not hold for every value."""
        if self.nonneg(m - c):
            return
        k, e = self.dmon(m)
        syms = [i for i, x in enumerate(e) if x]
        if len(syms) != 1 or e[syms[0]] != 1 or k < 1:
            raise CertifyError("a condition that needs {} >= {}", m, c)
        s = self.dsyms[syms[0]]
        if s in self.powers and not isinstance(self.powers[s][1], sympy.Symbol):
            raise CertifyError("a condition that needs {} >= {}", m, c)
        self.needs[s] = max(self.needs.get(s, 0), -(-c // k))
        if s in self.powers:
            self.needs_width = True

    def index_range(self, f: sympy.Expr, rng: Mapping[Any, sympy.Expr]) -> sympy.Expr | None:
        """The number of values ``0, ..., m - 1`` of an index variable, remainder or bit."""
        from diracula import pathsum as P

        if f in rng:
            return rng[f]
        if isinstance(f, sympy.Mod):
            return f.args[1]
        if isinstance(f, P.bit):
            return sympy.Integer(2)
        if f in self.limits:
            return self.limits[f] + 1
        return self.known_range(f)

    def split_linear(
        self, e: sympy.Expr, rng: Mapping[Any, sympy.Expr]
    ) -> tuple[sympy.Expr, list[tuple[sympy.Expr, tuple[tuple[sympy.Expr, int], ...]]]]:
        """``(c, [(k, ((z, a), ...)), ...])`` with ``e = c + sum k prod z^a``, ``c`` over the
        dimensions and each ``z`` an index of known range."""
        const: sympy.Expr = sympy.Integer(0)
        out = []
        for term in sympy.Add.make_args(sympy.expand(e)):
            k: sympy.Expr = sympy.Integer(1)
            zs = []
            for f in sympy.Mul.make_args(term):
                base, a = f.as_base_exp()
                if self.index_range(base, rng) is not None and a.is_Integer and int(a) > 0:
                    zs.append((base, int(a)))
                elif base.has(sympy.Function) or any(
                    x in self.ids or x in rng or x in self.loops or x.name in self.params
                    for x in f.free_symbols
                ):
                    raise CertifyError("a condition on {}, whose range is not known", f)
                else:
                    k *= f
            if zs:
                out.append((k, tuple(zs)))
            else:
                const += k
        for x in const.free_symbols:
            if isinstance(x, sympy.Symbol) and not self.is_size(x, const):
                raise CertifyError("a condition on {}, whose range is not known", x)
        return const, out

    def is_size(self, x: sympy.Symbol, e: sympy.Expr) -> bool:
        """Whether ``x`` is a dimension symbol, or occurs in ``e`` only as a width."""
        if x in self.dsyms:
            return True
        z = sympy.Dummy()
        pows = {p: z for p in e.atoms(sympy.Pow) if p.exp.has(x) and not p.base.has(x)}
        return bool(pows) and not e.xreplace(pows).has(x)

    def bounds(self, e: sympy.Expr, rng: Mapping[Any, sympy.Expr]) -> tuple[sympy.Expr, sympy.Expr]:
        """The least and greatest value the ranges of its indices give ``e``."""
        lo, terms = self.split_linear(e, rng)
        hi = lo
        for k, zs in terms:
            top = k
            for z, a in zs:
                m = self.index_range(z, rng)
                assert m is not None
                top *= (m - 1) ** a
            if self.nonneg(k):
                hi += top
            elif self.nonneg(-k):
                lo += top
            else:
                raise CertifyError("a condition with the coefficient {}", k)
        return sympy.expand(lo), sympy.expand(hi)

    def cover(self, q: sympy.Expr) -> sympy.Expr:
        """A dimension monomial at least ``q`` and at least 1."""
        q = sympy.expand(q)
        parts = [t.as_coeff_Mul() for t in sympy.Add.make_args(q)]
        top = max(1, int(sympy.ceiling(sum(max(c, 0) for c, _ in parts))))
        for m in sorted({m for _, m in parts}, key=lambda m: (len(sympy.Mul.make_args(m)), str(m))):
            for c in (1, 2, 3, 4, top):
                if c <= top and self.nonneg(c * m - q) and self.nonneg(c * m - 1):
                    return c * m
        raise CertifyError("a condition over a range of size {}", q)

    def wrapped(self, e: sympy.Expr, rng: Mapping[Any, sympy.Expr]) -> sympy.Expr:
        """``e`` with each index variable read modulo its range."""
        sub = {}
        for x in e.free_symbols:
            m = rng.get(x) or self.known_range(x)
            if m is not None:
                sub[x] = sympy.Mod(x, m, evaluate=False)
        return e.xreplace(sub)

    def is_monomial(self, m: sympy.Expr) -> bool:
        """Whether ``m`` is a dimension monomial."""
        try:
            self.dmon(m)
        except CertifyError:
            return False
        return True

    def equal(self, a: sympy.Expr, b: sympy.Expr, rng: Mapping[Any, sympy.Expr]) -> sympy.Expr:
        """``[a = b]`` as ``[M | a - b]`` with ``|a - b| < M``; ``[M = 1]`` as ``[M | 1]``,
        ``[n = 0]`` of a width as ``[2^n | 1]``."""
        e = sympy.expand(a - b)
        if not (self.is_int(a) and self.is_int(b)):
            raise CertifyError("the condition {} = {}", a, b)
        got = self.count_equal(e, rng)
        if got is not None:
            return got
        for w in (e, -e):
            if w in self.widths:
                return Divides(sympy.Integer(2) ** w, sympy.Integer(1))
        const, terms = self.split_linear(e, rng)
        if not terms:
            if const == 0:
                return sympy.Integer(1)
            if self.nonneg(const - 1) or self.nonneg(-const - 1):
                return sympy.Integer(0)
            for m in (sympy.expand(const + 1), sympy.expand(1 - const)):
                if self.is_monomial(m):
                    self.sized = True
                    return Divides(m, sympy.Integer(1))
            raise CertifyError("the condition {} = {} on the sizes", a, b)
        ks = [k for k, _ in terms]
        if const.is_Integer and all(k.is_Integer for k in ks):
            g = sympy.igcd(0, *ks)
            if const % g:
                return sympy.Integer(0)
            if ks[0] < 0:
                g = -g
            e, const = sympy.expand(e / g), const / g
            terms = [(k / g, zs) for k, zs in terms]
        if len(terms) == 1 and abs(terms[0][0]) == 1 and [x for _, x in terms[0][1]] == [1]:
            z, v = terms[0][1][0][0], -const * terms[0][0]
            m = cast(sympy.Expr, self.index_range(z, rng))
            if self.nonneg(-v - 1) or self.nonneg(v - m):
                return sympy.Integer(0)
            if v.is_Integer:
                self.need(m, int(v) + 1)
                return Divides(m, z - v)
            if self.nonneg(v) and self.nonneg(m - 1 - v):
                return Divides(m, z - v)
        lo, hi = self.bounds(e, rng)
        for z in [z for _, zs in terms for z, _ in zs]:
            m = cast(sympy.Expr, self.index_range(z, rng))
            if self.nonneg(m - 1 - hi) and self.nonneg(m - 1 + lo):
                return Divides(m, e)
        for m in (self.cover(hi + 1), self.cover(1 - lo), self.cover(hi - lo + 1)):
            if self.nonneg(m - 1 - hi) and self.nonneg(m - 1 + lo):
                return Divides(m, self.wrapped(e, rng))
        raise CertifyError("the condition {} = {}", a, b)

    def below(self, a: sympy.Expr, b: sympy.Expr, rng: Mapping[Any, sympy.Expr]) -> sympy.Expr:
        """``[a < b]`` as ``sum_{k<K} [M | b - a - 1 - k]``, ``K >= b - a`` and
        ``M > |b - a - 1 - k|``; an index ``z < K`` of range ``m >= K`` as
        ``sum_{k<K} [m | z - k]``."""
        e = sympy.expand(b - a)
        if not (self.is_int(a) and self.is_int(b)):
            raise CertifyError("the condition {} < {}", a, b)
        const, terms = self.split_linear(e, rng)
        lo, hi = self.bounds(e, rng)
        if self.nonneg(-hi):
            return sympy.Integer(0)
        if self.nonneg(lo - 1):
            return sympy.Integer(1)
        if not terms:
            raise CertifyError("the condition {} < {} on the sizes", a, b)
        if len(terms) == 1 and abs(terms[0][0]) == 1 and [x for _, x in terms[0][1]] == [1]:
            z = terms[0][1][0][0]
            m = cast(sympy.Expr, self.index_range(z, rng))
            up = terms[0][0] == 1
            got = self.initial(z, 1 - const if up else const, m)
            if got is not None:
                return 1 - got if up else got
        k = self.cover(hi)
        m = self.cover(k - lo + 1)
        if not self.nonneg(m - hi):
            raise CertifyError("the condition {} < {}", a, b)
        x = sympy.Dummy("k", integer=True)
        return Below(x, k, m, self.wrapped(e, rng) - 1 - x)

    def initial(self, z: sympy.Expr, k: sympy.Expr, m: sympy.Expr) -> sympy.Expr | None:
        """``[z < k]`` for an index ``z`` of range ``m``, over the values below ``k`` or the
        constantly many from ``k``."""
        x = sympy.Dummy("k", integer=True)
        c = sympy.expand(m - k)
        if c.is_Integer and not k.is_Integer and int(c) > 0:
            self.need(m, int(c))
            if c == 1:
                return 1 - Divides(m, z + 1)
            return 1 - Below(x, c, m, z + 1 + x)
        if k.is_Integer:
            self.need(m, int(k))
        elif not self.nonneg(m - k):
            return None
        k = sympy.powsimp(k)
        try:
            self.dmon(k)
        except CertifyError:
            return None
        return Divides(m, z) if k == 1 else Below(x, k, m, z - x)

    def indicator(self, c: Any, rng: Mapping[Any, sympy.Expr]) -> sympy.Expr:
        """``[c]`` of a condition over indices of known range."""
        if c is sympy.true:
            return sympy.Integer(1)
        if c is sympy.false:
            return sympy.Integer(0)
        inner = [d for d in c.atoms(sympy.KroneckerDelta) if not _holds_delta(d)]
        if inner:
            d = min(inner, key=sympy.default_sort_key)
            one, none = (c.xreplace({d: sympy.Integer(v)}) for v in (1, 0))
            ind = self.plain_delta(d, rng)
            return ind * self.indicator(one, rng) + (1 - ind) * self.indicator(none, rng)
        if isinstance(c, sympy.Eq):
            return self.equal(c.lhs, c.rhs, rng)
        if isinstance(c, sympy.Ne):
            return 1 - self.equal(c.lhs, c.rhs, rng)
        if isinstance(c, (sympy.StrictLessThan, sympy.StrictGreaterThan)):
            return self.below(c.lts, c.gts, rng)
        if isinstance(c, (sympy.LessThan, sympy.GreaterThan)):
            return 1 - self.below(c.gts, c.lts, rng)
        if isinstance(c, sympy.Not):
            return 1 - self.indicator(c.args[0], rng)
        if isinstance(c, sympy.And):
            return sympy.Mul(*(self.indicator(x, rng) for x in c.args))
        if isinstance(c, sympy.Or):
            return 1 - sympy.Mul(*(1 - self.indicator(x, rng) for x in c.args))
        raise CertifyError("the condition {}", c)

    def plain_delta(self, f: sympy.KroneckerDelta, rng: Mapping[Any, sympy.Expr]) -> sympy.Expr:
        """``f`` where :meth:`kronecker` reads it, else :meth:`equal` of its sides."""
        for x, y in (f.args, f.args[::-1]):
            if y.is_Integer and 0 <= int(y) <= 1 and self.known_range(x) is not None:
                return f
        probe = copy.deepcopy(self)
        try:
            for s, n in rng.items():
                probe.bound(s, n)
            probe.kronecker(f)
            return f
        except CertifyError:
            return self.equal(f.args[0], f.args[1], rng)

    def factor(self, f: sympy.Expr) -> tuple[Y.CMon, list[Y.Fac]]:
        cm, phs = self.factor_raw(f)
        return prime_radicals(cm), phs

    def coefficient(self, s: sympy.Basic) -> int | None:
        """The coefficient atom of a complex parameter ``s``: ``2 k`` for the ``k``-th, its
        conjugate ``2 k + 1``."""
        if not isinstance(s, sympy.Symbol) or s in self.dsyms or s in self.widths:
            return None
        if s.is_integer and (isinstance(s, sympy.Dummy) or s in self.ids or s in self.loops):
            return None
        if s not in self.catoms:
            self.catoms.append(s)
        return 2 * self.catoms.index(s)

    def factor_raw(self, f: sympy.Expr) -> tuple[Y.CMon, list[Y.Fac]]:
        base, k = f.as_base_exp()
        if k.is_Integer:
            j = self.coefficient(base)
            if j is not None:
                return Y.atom_p(j, int(k)), []
            if isinstance(base, sympy.conjugate):
                j = self.coefficient(base.args[0])
                if j is not None:
                    return Y.atom_p(j + 1, int(k)), []
            if isinstance(base, sympy.Abs) and int(k) % 2 == 0:
                j = self.coefficient(base.args[0])
                if j is not None:
                    return Y.cm_mul(Y.atom_p(j, int(k) // 2), Y.atom_p(j + 1, int(k) // 2)), []
        return self.factor_core(f)

    def factor_core(self, f: sympy.Expr) -> tuple[Y.CMon, list[Y.Fac]]:
        if f.is_Rational:
            return Y.of_q(Fraction(int(f.p), int(f.q))), []
        if f == sympy.I:
            return Y.ex_q(Fraction(1, 4)), []
        if isinstance(f, sympy.exp):
            return self.phase(f.args[0] / (2 * sympy.pi * sympy.I))
        base, k = f.as_base_exp()
        if base == -1:
            return self.phase(k / 2)
        if base == sympy.I:
            return self.phase(k / 4)
        if base.is_Rational and base < 0:
            raise CertifyError("the amplitude factor {}", f)
        if k.is_Rational and (2 * k).is_Integer:
            base = base.xreplace(
                {n: self.size_dim(n) for n in self.widths if base == n or base == n**-1}
            )
            for x in sorted(base.free_symbols, key=str):
                if x in self.widths or x in self.loops:
                    raise CertifyError(
                        "the amplitude factor {}, which reads {} outside an exponent", f, x
                    )
            try:
                size = self.dmon(base)
            except CertifyError as exc:
                raise CertifyError("the amplitude factor {}", f) from exc
            return Y.rt_d(size, int(2 * k)), []
        if k.free_symbols and (base.is_Integer or base in self.dsyms):
            e2 = sympy.expand(2 * k)
            if len(e2.free_symbols) == 1:
                n = next(iter(e2.free_symbols))
                poly = e2.as_poly(n)
                cs = poly.all_coeffs() if poly is not None else []
                if len(cs) == 2 and all(c.is_Integer for c in cs):
                    a, b = int(cs[0]), int(cs[1])
                    c0 = self.anchors.get((base, n), 0)
                    m = Y.rt_d(self.dmon(self.power(base, n + c0)), a)
                    return Y.cm_mul(m, Y.rt_d(self.dmon(base), b - a * c0)), []
        raise CertifyError("the amplitude factor {}", f)


def digit_base(e: sympy.Expr) -> sympy.Expr | None:
    """The base of the first digit sum in ``e``."""
    from diracula import pathsum as P

    fs = e.atoms(P.pop, P.dsum, P.bitdot, P.ddot)
    if not fs:
        return None
    f = min(fs, key=sympy.default_sort_key)
    return sympy.Integer(2) if isinstance(f, (P.pop, P.bitdot)) else f.args[-1]


def _quadratic_root(p: int) -> tuple[int, Z.Cyc]:
    """``sqrt(p)`` of a prime as an order and a combination of roots of unity."""
    if p == 2:
        return 8, {1: Fraction(1), 7: Fraction(1)}
    chi = {j: Fraction(1 if pow(j, (p - 1) // 2, p) == 1 else -1) for j in range(1, p)}
    if p % 4 == 1:
        return p, chi
    return 4 * p, {(4 * j + 3 * p) % (4 * p): q for j, q in chi.items()}


def _cyclotomic(e: sympy.Expr) -> tuple[int, Z.Cyc] | None:
    """``e`` as an order ``M`` and rational coefficients of the powers of ``ω_M``."""

    def lift(m: int, a: tuple[int, Z.Cyc]) -> Z.Cyc:
        return {j * (m // a[0]): q for j, q in a[1].items()}

    if e.is_Rational:
        return 1, {0: Fraction(int(e.p), int(e.q))}
    if e == sympy.I:
        return 4, {1: Fraction(1)}
    if isinstance(e, sympy.exp):
        r = sympy.expand(e.args[0] / (2 * sympy.pi * sympy.I))
        return (int(r.q), {int(r.p) % int(r.q): Fraction(1)}) if r.is_Rational else None
    if isinstance(e, (sympy.cos, sympy.sin)):
        r = sympy.expand(e.args[0] / (2 * sympy.pi))
        return _cyclotomic(sympy.expand(e.rewrite(sympy.exp))) if r.is_Rational else None
    if e.is_Pow and e.exp == sympy.S.Half and e.base.is_Rational and e.base > 0:
        n = int(e.base.p * e.base.q)
        out: tuple[int, Z.Cyc] = (1, {0: Fraction(1, int(e.base.q))})
        for p, k in sympy.factorint(n).items():
            out = (out[0], {j: q * int(p) ** (k // 2) for j, q in out[1].items()})
            if k % 2:
                r = _quadratic_root(int(p))
                m = math.lcm(out[0], r[0])
                out = (m, Z.cy_mul(m, lift(m, out), lift(m, r)))
        return out
    if e.is_Pow and e.exp.is_Integer and e.exp > 0:
        got = _cyclotomic(e.base)
        return None if got is None else (got[0], Z.cy_pow(got[0], got[1], int(e.exp)))
    if e.is_Add or e.is_Mul:
        parts = [_cyclotomic(a) for a in e.args]
        if any(a is None for a in parts):
            return None
        m = math.lcm(*(a[0] for a in parts if a is not None))
        val: Z.Cyc = {} if e.is_Add else {0: Fraction(1)}
        for a in parts:
            assert a is not None
            val = Z.cy_add(val, lift(m, a)) if e.is_Add else Z.cy_mul(m, val, lift(m, a))
        return m, val
    return None


def cyclotomic(e: sympy.Expr) -> tuple[int, Z.Cyc, Z.Cyc] | None:
    """The order of a cyclotomic number, the number and its inverse, empty for zero."""
    got = _cyclotomic(e)
    if got is None:
        return None
    m, a = got[0], Z.cy_red(got[0], got[1])
    if not a:
        return m, {}, {}
    keys = sorted({j for i in range(m) for j in Z.cy_red(m, {i: Fraction(1)})})
    cols = [Z.cy_red(m, Z.cy_mul(m, a, {j: Fraction(1)})) for j in keys]
    mat = [[sympy.Rational(c.get(i, Fraction(0))) for c in cols] for i in keys]
    one = Z.cy_red(m, {0: Fraction(1)})
    rhs = sympy.Matrix([sympy.Rational(one.get(i, Fraction(0))) for i in keys])
    sol = sympy.Matrix(mat).LUsolve(rhs)
    inv = {j: Fraction(int(x.p), int(x.q)) for j, x in zip(keys, sol, strict=True) if x != 0}
    return m, a, inv


class Divides(sympy.Function):  # type: ignore[misc]
    """``[M | e]``, written ``Divides(M, e)``."""

    nargs = 2


class Below(sympy.Function):  # type: ignore[misc]
    """``sum_{k<K} [M | e]`` for ``e`` reading ``k``, written ``Below(k, K, M, e)``."""

    nargs = 4


def conditions(vs: Vars, terms: Sequence[Any]) -> list[Any]:
    """The terms with each condition of an amplitude or a ket read as divisibilities; a condition
    in a ket or an exponent splits its term into the values where it holds and where it fails."""
    out: list[Any] = []
    for term in terms:
        amp, sums, kets = sympy.sympify(term[0]), term[1], tuple(sympy.sympify(k) for k in term[2])
        marks = (sympy.Piecewise, sympy.KroneckerDelta)
        if vs.unfold:
            amp = amp.replace(lambda f: hasattr(type(f), "_body"), _unfold)
            kets = tuple(k.replace(lambda f: hasattr(type(f), "_body"), _unfold) for k in kets)
        flat = [f for f in amp.atoms(sympy.Function) if _polynomial_in(amp, f)]
        amp = amp.xreplace({f: _unfold(f) for f in flat if hasattr(type(f), "_body")})
        if not (amp.has(*marks) or any(unfold_user(k).has(*marks) for k in kets)):
            out.append(term)
            continue
        rng = dict(sums)
        try:
            out += _condition_terms(vs, amp, sums, kets, rng)
        except CertifyError:
            if not sums or not all(n.is_Integer and int(n) <= UNROLL for _, n in sums):
                raise
            out.append(term)
    return out


def _unfold(f: sympy.Expr) -> sympy.Expr:
    """A user function's body where it is a case split."""
    body = type(f)._body.xreplace(dict(zip(type(f)._params, f.args, strict=True)))
    return body if body.has(sympy.Piecewise, sympy.KroneckerDelta) else f


def _polynomial_in(e: sympy.Expr, f: sympy.Expr) -> bool:
    """Whether ``f`` occurs in ``e`` only in sums, products and integer powers."""
    if e == f or not e.has(f):
        return True
    if isinstance(e, (sympy.Add, sympy.Mul)):
        return all(_polynomial_in(a, f) for a in e.args)
    if isinstance(e, sympy.Pow) and e.exp.is_Integer and int(e.exp) > 0:
        return _polynomial_in(e.base, f)
    return False


def _condition_terms(
    vs: Vars,
    amp: sympy.Expr,
    sums: tuple[Any, ...],
    kets: tuple[sympy.Expr, ...],
    rng: Mapping[Any, sympy.Expr],
) -> list[Any]:
    """One term of :func:`conditions`."""

    def cases(p: sympy.Piecewise) -> sympy.Expr:
        total, rest = sympy.Integer(0), sympy.Integer(1)
        for v, c in p.args:
            ind = vs.indicator(c, rng)
            total += rest * ind * v
            rest *= 1 - ind
        if rest != 0:
            raise CertifyError("the piecewise value {}", p)
        return total

    def read(e: sympy.Expr) -> sympy.Expr:
        while e.has(sympy.Piecewise):
            inner = next(p for p in e.atoms(sympy.Piecewise) if not _nested(p))
            e = e.xreplace({inner: cases(inner)})
        outer = {d: vs.indicator(sympy.Eq(*d.args), rng) for d in deltas(e) if _holds_delta(d)}
        e = e.xreplace(outer)
        return e.xreplace({d: vs.plain_delta(d, rng) for d in deltas(e)})

    def deltas(e: sympy.Expr) -> list[sympy.Expr]:
        found = e.atoms(sympy.KroneckerDelta)
        return [d for d in found if not any(x is not d and x.has(d) for x in found)]

    lexprs = vs.ket_levels
    done = []
    for i, k in enumerate(kets):
        u = unfold_user(k)
        if isinstance(u, sympy.Piecewise) and i < len(lexprs) and _split_of(vs, k, lexprs[i]):
            done.append(k)
        else:
            done.append(read(u) if u.has(sympy.Piecewise, sympy.KroneckerDelta) else k)
    todo = [(read(amp), sums, tuple(done))]
    kinds = (Divides, Below, sympy.KroneckerDelta)
    out = []
    while todo:
        a, ss, ks = todo.pop(0)
        inner = [d for k in ks if not k.has(sympy.Piecewise) for d in k.atoms(*kinds)]
        inner += [d for d in a.atoms(*kinds) if not _polynomial_in(a, d)]
        if inner:
            d = min(inner, key=sympy.default_sort_key)
            on = tuple(k.xreplace({d: sympy.Integer(1)}) for k in ks)
            off = tuple(k.xreplace({d: sympy.Integer(0)}) for k in ks)
            a1, a0 = a.xreplace({d: sympy.Integer(1)}), a.xreplace({d: sympy.Integer(0)})
            todo += [x for x in ((a1 * d, ss, on), (a0, ss, off), (-a0 * d, ss, off)) if x[0] != 0]
            continue
        found = sorted(a.atoms(Below), key=sympy.default_sort_key)
        if found:
            b = found[0]
            a1, a0 = a.xreplace({b: sympy.Integer(1)}), a.xreplace({b: sympy.Integer(0)})
            x, size, m, e = b.args
            y = sympy.Dummy("k", integer=True)
            with_b = sympy.expand(a1 - a0) * Divides(m, e.xreplace({x: y}))
            todo += [t for t in ((a0, ss, ks), (with_b, (*ss, (y, size)), ks)) if t[0] != 0]
            continue
        out.append((a, ss, ks))
    return out or [(sympy.Integer(0), sums, tuple(sympy.Integer(0) for _ in kets))]


def _holds_delta(d: sympy.KroneckerDelta) -> bool:
    """Whether a side of ``d`` holds another delta."""
    return any(a.has(sympy.KroneckerDelta) for a in d.args)


def _nested(p: sympy.Piecewise) -> bool:
    """Whether an argument of ``p`` holds another case split."""
    return any(a.has(sympy.Piecewise) for a in p.args)


def _split_of(vs: Vars, k: sympy.Expr, lx: sympy.Expr) -> bool:
    """Whether :func:`pieces` reads the ket ``k`` on a register of ``lx`` levels."""
    if case_split(vs, k, lx) is not None:
        return True
    if isinstance(k, sympy.Piecewise) or len(k.args) != 1:
        return False
    return case_split(vs, k.func(sympy.Mod(k.args[0], lx)), lx) is not None


def exp_text(n: sympy.Expr) -> str:
    """A width exponent ``a n + b`` as Lean text over ``ℕ``."""
    if isinstance(n, sympy.Symbol):
        return str(n.name)
    (w,) = sympy.sympify(n).free_symbols
    a, b = (int(x) for x in sympy.Poly(n, w).all_coeffs())
    head = w.name if a == 1 else f"{a} * {w.name}"
    return f"({head} - {-b})" if b < 0 else f"({head} + {b})"


def prime_radicals(cm: Y.CMon) -> Y.CMon:
    """``cm`` with each constant radicand written as distinct primes, squares moved into the
    rational factor."""
    if not cm[3]:
        return cm
    q = cm[0]
    rc: tuple[int, ...] = ()
    for c in cm[3]:
        for p, e in sympy.factorint(c).items():
            q *= int(p) ** (e // 2)
            if e % 2:
                k, rc = Y.rc_ins(int(p), rc)
                q *= k
    return (q, cm[1], cm[2], rc, cm[4], cm[5])


# path sums read from syntax trees


@dataclass(frozen=True)
class Ket:
    """A ket built from a syntax tree: registers and terms ``(amp, sums, kets)``, each sum a
    symbol and its number of values from 0."""

    widths: tuple[sympy.Expr, ...]
    dims: tuple[sympy.Expr | None, ...]
    terms: tuple[
        tuple[sympy.Expr, tuple[tuple[sympy.Symbol, sympy.Expr], ...], tuple[sympy.Expr, ...]], ...
    ]


def _tensor(a: Ket, b: Ket) -> Ket:
    terms = tuple((x[0] * y[0], x[1] + y[1], x[2] + y[2]) for x in a.terms for y in b.terms)
    return Ket(a.widths + b.widths, a.dims + b.dims, terms)


def _merge(k: Ket) -> Ket | None:
    """``k`` with its registers, of one dimension, joined into one big-endian register."""
    if len(k.widths) <= 1:
        return k
    if any(w is None for w in k.widths) or any(d is None for d in k.dims):
        return None
    d = k.dims[0]
    if any(sympy.expand(x - d) != 0 for x in k.dims):  # type: ignore[operator]
        return None
    shifts = [sympy.Add(*k.widths[i + 1 :]) for i in range(len(k.widths))]
    terms = tuple(
        (t[0], t[1], (sympy.Add(*(v * d**sh for v, sh in zip(t[2], shifts, strict=True))),))
        for t in k.terms
    )
    return Ket((sympy.Add(*k.widths),), (d,), terms)


def _scale(c: sympy.Expr, k: Ket) -> Ket:
    return Ket(k.widths, k.dims, tuple((c * t[0], t[1], t[2]) for t in k.terms))


@dataclass(frozen=True)
class Slot:
    """A pattern variable in scope: its symbol, width and dimension."""

    symbol: sympy.Symbol
    width: sympy.Expr | None = None
    dim: sympy.Expr | None = None
    size: sympy.Expr | None = None


class Reader:
    """Evaluates the syntax trees of states and gate bodies into :class:`Ket` and sympy
    scalars, against a snapshot of the program's variables."""

    def __init__(
        self,
        parse: Callable[[str], object],
        values: Mapping[str, object],
        funcs: Mapping[str, Callable[..., sympy.Expr]] | None = None,
    ) -> None:
        self.parse = parse
        self.values = values
        self.globals = values
        """The program's variables, without the names bound around the tree."""
        self.funcs = funcs or {}

    def scalar(self, node: object, loc: Mapping[str, Slot]) -> sympy.Expr:
        v = self.eval(node, loc)
        if isinstance(v, Ket):
            raise CertifyError("a state where a scalar is expected")
        return v

    def eval(self, node: object, loc: Mapping[str, Slot]) -> sympy.Expr | Ket:
        from diracula import lang as L
        from diracula import pathsum as P

        if isinstance(node, L.Num):
            return node.value
        if isinstance(node, L.Name):
            if node.id in loc:
                return loc[node.id].symbol
            if node.id in self.values:
                v = self.values[node.id]
                if isinstance(v, sympy.Basic):
                    return v
                raise CertifyError("{} is not a scalar", node.id)
            consts = {"pi": sympy.pi, "e": sympy.E, "i": sympy.I}
            if node.id in consts:
                return consts[node.id]
            raise CertifyError("{} is not a scalar", node.id)
        if isinstance(node, L.Neg):
            v = self.eval(node.arg, loc)
            return _scale(sympy.Integer(-1), v) if isinstance(v, Ket) else -v
        if isinstance(node, L.Call):
            fns = {"sqrt": sympy.sqrt, "exp": sympy.exp, **self.funcs}
            if node.name not in fns or node.name in ("rand", "arg", "normalise", "xorladder"):
                raise CertifyError("the function {}", node.name)
            body = getattr(fns[node.name], "_body", None)
            if isinstance(body, sympy.Basic) and body.has(P.xorladder):
                raise CertifyError("the function xorladder")
            return fns[node.name](*(self.scalar(a, loc) for a in node.args))
        if isinstance(node, L.SumNode):
            lo = self.scalar(node.lo, loc)
            hi = self.scalar(node.hi, loc) + (1 if node.inclusive else 0)
            if lo != 0:
                raise CertifyError("a sum that does not start at 0")
            s = sympy.Dummy(node.var, integer=True)
            body = self.eval(node.body, {**loc, node.var: Slot(s, size=hi)})
            if not isinstance(body, Ket):
                if not (hi.is_Integer and int(hi) <= UNROLL):
                    raise CertifyError("a scalar sum over a symbolic range")
                return sympy.Add(*(body.xreplace({s: sympy.Integer(j)}) for j in range(int(hi))))
            return Ket(
                body.widths, body.dims, tuple((t[0], ((s, hi),) + t[1], t[2]) for t in body.terms)
            )
        if isinstance(node, L.Braket):
            if node.bra:
                raise CertifyError("a bra inside a state")
            return self.ket(node, loc)
        if isinstance(node, L.VectorNode):
            amps = [self.scalar(e, loc) for e in node.items]
            w, d = L._matrix_layout(sympy.Integer(len(amps)))
            terms = tuple((a, (), (sympy.Integer(k),)) for k, a in enumerate(amps) if a != 0)
            return Ket((w,), (d,), terms or ((sympy.Integer(0), (), (sympy.Integer(0),)),))
        if isinstance(node, L.Juxt) or (isinstance(node, L.Bin) and node.op in ("@", "*")):
            a, b = self.eval(node.left, loc), self.eval(node.right, loc)
            if isinstance(a, Ket) and isinstance(b, Ket):
                if isinstance(node, L.Bin) and node.op == "*":
                    raise CertifyError("a product of states")
                return _tensor(a, b)
            if isinstance(a, Ket):
                return _scale(b, a)
            if isinstance(b, Ket):
                return _scale(a, b)
            return a * b
        if isinstance(node, L.Bin):
            a, b = self.eval(node.left, loc), self.eval(node.right, loc)
            if node.op in ("+", "-") and isinstance(a, Ket) and isinstance(b, Ket):
                if a.widths != b.widths or a.dims != b.dims:
                    ma, mb = _merge(a), _merge(b)
                    if ma is None or mb is None:
                        raise CertifyError("a sum of states of different layouts")
                    a, b = ma, mb
                if a.widths != b.widths or a.dims != b.dims:
                    raise CertifyError("a sum of states of different layouts")
                if node.op == "-":
                    b = _scale(sympy.Integer(-1), b)
                return Ket(a.widths, a.dims, a.terms + b.terms)
            if node.op == "^@" and isinstance(a, Ket):
                return self.power(a, b)
            if isinstance(a, Ket) or isinstance(b, Ket):
                if node.op == "/" and isinstance(a, Ket):
                    return _scale(1 / b, a)  # type: ignore[operator]
                raise CertifyError("the operator {} on a state", node.op)
            ops: dict[str, Callable[[Any, Any], Any]] = {
                "xor": self.funcs.get("xor", lambda x, y: sympy.Function("xor")(x, y)),
                "+": lambda x, y: x + y,
                "-": lambda x, y: x - y,
                "/": lambda x, y: x / y,
                "^": lambda x, y: x**y,
                "%": sympy.Mod,
                "==": sympy.Eq,
                "!=": sympy.Ne,
                "<": sympy.Lt,
                "<=": sympy.Le,
                ">": sympy.Gt,
                ">=": sympy.Ge,
                "and": sympy.And,
                "or": sympy.Or,
            }
            if node.op not in ops:
                raise CertifyError("the operator {}", node.op)
            return ops[node.op](a, b)
        if isinstance(node, L.Not):
            return sympy.Not(self.scalar(node.arg, loc))
        raise CertifyError("the expression {}", type(node).__name__)

    def power(self, a: Ket, n: sympy.Expr) -> Ket:
        if len(a.widths) != 1 or len(a.terms) != 1 or a.terms[0][1] or a.widths[0] not in (1, None):
            raise CertifyError("a tensor power of a state other than one basis qudit")
        a = Ket((sympy.Integer(1),), a.dims, a.terms)
        amp, _, (v,) = a.terms[0]
        if amp != 1:
            raise CertifyError("a tensor power of a scaled basis state")
        if v == 0:
            return Ket((n,), a.dims, ((sympy.Integer(1), (), (sympy.Integer(0),)),))
        d = a.dims[0] if a.dims[0] is not None else sympy.Integer(2)
        return Ket((n,), a.dims, ((sympy.Integer(1), (), (v * (d**n - 1) / (d - 1),)),))

    def ket(self, node: object, loc: Mapping[str, Slot]) -> Ket:
        from diracula import lang as L

        assert isinstance(node, L.Braket)
        content = node.content.strip()
        dim = None if node.dim is None else self.scalar(self.parse(node.dim), loc)
        if len(content) > 1 and content.endswith("`") and content[:-1].isdigit():
            parts = [
                self.basis(sympy.Integer(int(c)), None, dim, explicit=dim is not None)
                for c in content[:-1]
            ]
            out = parts[0]
            for p in parts[1:]:
                out = _tensor(out, p)
            return out
        if content in _BUILTIN_KETS and dim is None and not (content == "i" and "i" in loc):
            c = _BUILTIN_KETS[content]
            half = 1 / sympy.sqrt(2)
            return Ket(
                (sympy.Integer(1),),
                (sympy.Integer(2),),
                ((half, (), (sympy.Integer(0),)), (c * half, (), (sympy.Integer(1),))),
            )
        ast = self.parse(content)
        value = self.scalar(ast, loc)
        slot = loc.get(ast.id) if isinstance(ast, L.Name) else None
        return self.basis(value, slot, dim, explicit=dim is not None)

    def basis(
        self, value: sympy.Expr, slot: Slot | None, dim: sympy.Expr | None, explicit: bool
    ) -> Ket:
        if dim is None and slot is not None and slot.dim is not None:
            dim = slot.dim
        width: sympy.Expr | None = None
        if slot is not None and slot.width is not None:
            width = slot.width
        elif slot is not None and slot.size is not None:
            d = dim if dim is not None else sympy.Integer(2)
            if sympy.expand(slot.size - d) == 0:
                width = sympy.Integer(1)
        elif explicit:
            width = sympy.Integer(1)
        return Ket((width,), (dim,), ((sympy.Integer(1), (), (value,)),))


def fix_layout(k: Ket, widths: Sequence[sympy.Expr], dims: Sequence[sympy.Expr]) -> Ket:
    """``k`` laid out on ``widths`` and ``dims``; its unresolved registers take them."""
    if len(k.widths) != len(widths):
        raise CertifyError("the registers do not match the engine's layout")
    for w, d, w2, d2 in zip(k.widths, k.dims, widths, dims, strict=True):
        if w is not None and sympy.expand(w - w2) != 0:
            raise CertifyError("a register width does not match the engine's layout")
        if d is not None and sympy.expand(d - d2) != 0:
            raise CertifyError("a register dimension does not match the engine's layout")
    return Ket(tuple(widths), tuple(dims), k.terms)


def P_pop(x: sympy.Expr) -> sympy.Expr:
    """The number of ones in the binary digits of ``x``."""
    from diracula import pathsum as P

    return P.pop(x)


def integer_index(c: sympy.Expr) -> bool:
    """Whether ``c`` is a polynomial with integer coefficients in integer symbols and integer
    functions."""
    c = sympy.expand(c)
    if not c.free_symbols:
        return bool(c.is_Integer)
    try:
        poly = sympy.Poly(c)
    except sympy.PolynomialError:
        return False
    return all(x.is_Integer for x in poly.coeffs()) and all(g.is_integer for g in poly.gens)


def term_atoms(vs: Vars, facs: Sequence[Y.Fac]) -> tuple[Atom, ...]:
    """The atoms the factors read, with the atoms those read, in creation order."""
    need = {v for f in facs for v in Z.ip_vs(f[1]) if v >= AID}
    grew = True
    while grew:
        grew = False
        for a in vs.atoms:
            if a[0] in need:
                for v in Z.at_vs(a):
                    if v >= AID and v not in need:
                        need.add(v)
                        grew = True
    return tuple(a for a in vs.atoms if a[0] in need)


UNROLL = 4096
"""The largest number of terms a concrete sum is written out as."""


def unrolled(vs: Vars, terms: Sequence[Any]) -> list[Any]:
    """The terms, each whose amplitude is outside the amplitude grammar and sums over concrete
    ranges written out term by term."""
    import itertools

    out = []
    for amp, sums, kets in terms:
        probe = copy.deepcopy(vs)
        try:
            for s, n in sums:
                probe.bound(s, n)
            probe.amp(amp)
            out.append((amp, sums, kets))
            continue
        except CertifyError:
            pass
        small = [(s, n) for s, n in sums if n.is_Integer and int(n) <= UNROLL and amp.has(s)]
        if not small or sympy.prod([n for _, n in small]) > UNROLL:
            out.append((amp, sums, kets))
            continue
        keep = tuple(p for p in sums if p not in small)
        for vals in itertools.product(*(range(int(n)) for _, n in small)):
            sub = {s: sympy.Integer(v) for (s, _), v in zip(small, vals, strict=True)}
            out.append(
                (amp.xreplace(sub), keep, tuple(sympy.sympify(x).xreplace(sub) for x in kets))
            )
    return out


def ket_terms(vs: Vars, k: Ket) -> list[ATm]:
    """``Σ amp Π_i [L_i ∣ o_i - v_i]``, output register ``i`` at variable ``i``."""
    lexprs = [d**w for w, d in zip(k.widths, k.dims, strict=True)]
    levels = [vs.dmon(x) for x in lexprs]
    for i, x in enumerate(lexprs):
        vs.ranges[i] = x
    saved = vs.default
    vs.default = lexprs[0] if len(lexprs) == 1 else None
    try:
        return ket_terms_core(vs, k, lexprs, levels)
    finally:
        vs.default = saved


def unfold_user(v: sympy.Expr) -> sympy.Expr:
    """``v`` with each user function whose body is a case split replaced by that body."""
    v = sympy.sympify(v)
    body = getattr(type(v), "_body", None)
    if isinstance(v, sympy.Function) and body is not None:
        u = body.xreplace(dict(zip(type(v)._params, v.args, strict=True)))
        if isinstance(u, sympy.Piecewise):
            return u
    return v


def case_split(vs: Vars, k: Any, lx: Any) -> tuple[Any, Any, Any] | None:
    """``(A, B, y)`` of a ket ``ifelse(y < L - 1, A, B)`` with ``y`` reduced modulo ``L``."""
    v = unfold_user(k)
    if not isinstance(v, sympy.Piecewise) or len(v.args) != 2 or v.args[1][1] != sympy.true:
        return None
    (a, cond), (b, _) = v.args
    if not isinstance(cond, (sympy.StrictLessThan, sympy.StrictGreaterThan)):
        return None
    y = sympy.expand(lx - 1 - (cond.gts - cond.lts))
    reduced = (isinstance(y, sympy.Mod) and sympy.expand(y.args[1] - lx) == 0) or (
        vs.known_range(y) is not None and sympy.expand(vs.known_range(y) - lx) == 0
    )
    return (a, b, y) if reduced else None


def pieces(
    vs: Vars, kets: Sequence[Any], lexprs: Sequence[Any]
) -> list[tuple[int, tuple[Any, ...], list[Y.Fac]]]:
    """The kets with each case split ``ifelse(y < L - 1, A, B)`` on a register of ``L`` levels
    written as ``A - [L ∣ y + 1] A + [L ∣ y + 1] B``: sign, kets and the extra deltas; a user
    function of one argument is read on its argument modulo ``L``."""
    out: list[tuple[int, tuple[Any, ...], list[Y.Fac]]] = [(1, tuple(kets), [])]
    for i, lx in enumerate(lexprs):
        nxt = []
        for sg, ks, extra in out:
            k0 = sympy.sympify(ks[i])
            if not isinstance(unfold_user(k0), sympy.Piecewise):
                nxt.append((sg, ks, extra))
                continue
            c = case_split(vs, k0, lx)
            if c is None and not isinstance(k0, sympy.Piecewise) and len(k0.args) == 1:
                c = case_split(vs, k0.func(sympy.Mod(k0.args[0], lx)), lx)
            if c is None:
                raise CertifyError("the piecewise value {}", unfold_user(k0))
            a, b, y = c
            dc = (vs.dmon(lx), vs.ipoly(y + 1))
            ka = ks[:i] + (a,) + ks[i + 1 :]
            kb = ks[:i] + (b,) + ks[i + 1 :]
            nxt += [(sg, ka, extra), (-sg, ka, extra + [dc]), (sg, kb, extra + [dc])]
        out = nxt
    return out


def ket_terms_core(vs: Vars, k: Ket, lexprs: list[Any], levels: list[Y.DMon]) -> list[ATm]:
    """``ket_terms`` with the registers' levels found."""
    out: list[ATm] = []
    vs.ket_levels = lexprs
    for amp0, sums, kets0 in unrolled(vs, conditions(vs, k.terms)):
        for sg, kets, extra in pieces(vs, kets0, lexprs):
            amp = amp0 if sg == 1 else -amp0
            bound = tuple((vs.bound(s, n), vs.dmon(n)) for s, n in sums)
            dels = list(extra)
            for i, (v, lv, lx) in enumerate(zip(kets, levels, lexprs, strict=True)):
                if isinstance(v, sympy.Mod) and sympy.expand(v.args[1] - lx) == 0:
                    v = v.args[0]
                dels.append((lv, Y.ip_sub(Y.ip_v(i), vs.ipoly(v, lx))))
            for cm, adels, phs, aps in vs.amp(amp):
                facs = dels + adels + phs
                out.append((cm, bound, term_atoms(vs, facs), tuple(dels + adels), tuple(phs), aps))
    return out


def scalar_terms(vs: Vars, v: sympy.Expr) -> list[ATm]:
    """A scalar as constant terms."""
    out: list[ATm] = []
    for amp, sums, _ in conditions(vs, [(v, (), ())]):
        bound = tuple((vs.bound(s, n), vs.dmon(n)) for s, n in sums)
        for cm, dels, phs, aps in vs.amp(amp):
            out.append((cm, bound, term_atoms(vs, dels + phs), tuple(dels), tuple(phs), aps))
    return out


def state_terms(vs: Vars, s: State) -> list[ATm]:
    """A printed state as an expression."""
    terms = []
    for t in s.terms:
        sums = []
        for b in t.bound:
            if b.lo != 0:
                raise CertifyError("a printed sum that does not start at 0")
            sums.append((b.symbol, b.hi + 1))
            vs.bound(b.symbol, b.hi + 1)
        terms.append((t.amp, tuple(sums), t.kets))
    widths = tuple(w for w in s.widths)
    dims = tuple(d for d in s.dims)
    return ket_terms(vs, Ket(widths, dims, tuple(terms)))


# checking


def _lake() -> str | None:
    found = shutil.which("lake")
    home = os.path.expanduser("~/.elan/bin/lake")
    return found or (home if os.path.exists(home) else None)


def lean_project() -> str:
    """The bundled Lean project's directory."""
    return os.path.join(os.path.dirname(__file__), "lean")


def check_file(path: str) -> tuple[bool, str]:
    """``lake env lean path`` inside the bundled Lean project: ``(accepted, output)``."""
    lake = _lake()
    if lake is None:
        return False, "Lean (lake) is not installed"
    done = subprocess.run(
        [lake, "env", "lean", os.path.abspath(path)],
        cwd=lean_project(),
        capture_output=True,
        text=True,
        check=False,
    )
    text = (done.stdout + done.stderr).strip()
    bad = done.returncode != 0 or "error" in text or "sorry" in text
    lines = text.splitlines()
    errors = [i for i, x in enumerate(lines) if "error" in x or "sorry" in x]
    shown = [x for i in errors for x in lines[i : i + 4]][:40]
    return not bad, "\n".join(shown) if bad else text


def _top(v: sympy.Expr, tops: Mapping[sympy.Symbol, sympy.Expr]) -> int | None:
    """An upper bound of ``v`` built from numbers, indices of greatest value ``tops``, sums,
    products, floors of quotients and remainders by numbers; None for the others."""
    if v.is_Integer:
        return int(v) if int(v) >= 0 else None
    if v in tops:
        return int(tops[v]) if tops[v].is_Integer else None
    if isinstance(v, sympy.Mod) and v.args[1].is_Integer and _top(v.args[0], tops) is not None:
        return int(v.args[1]) - 1
    if isinstance(v, sympy.floor):
        num, den = sympy.fraction(sympy.together(v.args[0]))
        top = _top(num, tops)
        return top // int(den) if top is not None and den.is_Integer else None
    if isinstance(v, (sympy.Add, sympy.Mul)):
        parts = [_top(a, tops) for a in v.args]
        if None in parts:
            return None
        known = cast(list[int], parts)
        return sum(known) if isinstance(v, sympy.Add) else math.prod(known)
    return None


def lean_nat(e: sympy.Expr, names: Mapping[sympy.Symbol, str]) -> str:
    """A natural-number expression with floors as Lean text."""
    e = sympy.sympify(e)
    if e.is_Integer and int(e) >= 0:
        return str(int(e))
    if isinstance(e, sympy.Symbol):
        if e not in names:
            raise CertifyError("the outcome expression {}", e)
        return names[e]
    if isinstance(e, sympy.Add):
        return "(" + " + ".join(lean_nat(a, names) for a in e.args) + ")"
    if isinstance(e, sympy.Mul):
        num, den = sympy.fraction(e)
        if den != 1:
            return f"({lean_nat(num, names)} / {lean_nat(den, names)})"
        return "(" + " * ".join(lean_nat(a, names) for a in e.args) + ")"
    if isinstance(e, sympy.Pow) and e.exp.is_Integer and int(e.exp) > 0:
        return f"({lean_nat(e.base, names)} ^ {int(e.exp)})"
    if isinstance(e, sympy.Pow) and isinstance(e.exp, sympy.Symbol) and e.exp in names:
        return f"({lean_nat(e.base, names)} ^ {names[e.exp]})"
    if isinstance(e, sympy.floor):
        num, den = sympy.fraction(sympy.together(e.args[0]))
        return f"({lean_nat(sympy.expand(num), names)} / {lean_nat(den, names)})"
    if isinstance(e, sympy.Mod):
        return f"({lean_nat(e.args[0], names)} % {lean_nat(e.args[1], names)})"
    raise CertifyError("the outcome expression {}", e)


def lean_rat(e: sympy.Expr, names: Mapping[sympy.Symbol, str]) -> str:
    """A rational expression over natural numbers and their floors as Lean text over ``ℚ``."""
    e = sympy.sympify(e)
    if e.is_Integer:
        return f"({int(e)} : ℚ)"
    if e.is_Rational:
        return f"(({e.p} : ℚ) / {e.q})"
    if isinstance(e, sympy.Add):
        return "(" + " + ".join(lean_rat(a, names) for a in e.args) + ")"
    if isinstance(e, sympy.Mul):
        num, den = sympy.fraction(e)
        if den != 1:
            return f"({lean_rat(num, names)} / {lean_rat(den, names)})"
        return "(" + " * ".join(lean_rat(a, names) for a in e.args) + ")"
    return f"(({lean_nat(e, names)} : ℕ) : ℚ)"


def true_div(e: sympy.Expr) -> bool:
    """Whether ``e`` divides outside its floors."""
    e = sympy.sympify(e)
    e = e.xreplace({f: sympy.Dummy("f", integer=True) for f in e.atoms(sympy.floor)})
    return bool(sympy.fraction(sympy.together(e))[1] != 1)


def pos_c(t: ATm) -> bool:
    """Whether a term is a coefficient alone whose value is a positive real (``posC``)."""
    c = t[0]
    return (
        t[1:] == ((), (), (), (), ())
        and c[1] == 0
        and c[4] == ()
        and c[5] == ()
        and c[0] > 0
        and all(x > 0 for x in c[3])
    )


DECIDES = "(by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel)"


MINUS = Prog("leaf", ([(Y.of_q(-1), (), (), (), (), ())],))
ONE = Prog("leaf", ([(Y.of_q(1), (), (), (), (), ())],))


# the certifier


Layout = tuple[tuple[sympy.Expr, ...], tuple[sympy.Expr, ...]]


@dataclass(frozen=True)
class Event:
    """A recorded state update: ``assign`` (``nodes`` is the right side), ``apply``
    (``nodes`` are the operators applied in place, outermost first) or ``opaque`` (``source``
    says what was not recorded); ``value`` is the state after it and ``values`` the variables
    then."""

    kind: str
    name: str
    nodes: tuple[object, ...]
    source: str
    value: object
    values: Mapping[str, object]


@dataclass(frozen=True)
class GateTree:
    """A gate's pattern slots, body syntax tree and source line."""

    slots: tuple[tuple[str, str | None], ...]
    body: object
    source: str


MEASURED = "a measured state"
"""The source of the event a full measurement leaves."""

_BUILTIN_KETS = {"+": sympy.Integer(1), "-": sympy.Integer(-1), "i": sympy.I, "-i": -sympy.I}


_WORD = re.compile(r"[A-Za-z_]\w*")


def identifiers(node: object) -> set[str]:
    """Every name written in the expression tree ``node`` that no sum or matrix in it binds."""
    from diracula import lang as L

    if isinstance(node, GateTree):
        inner = identifiers(node.body) - {q for q, _ in node.slots}
        return inner | {x for _, d in node.slots if d for x in identifiers(d)}
    if isinstance(node, L.SumNode):
        ends = identifiers(node.lo) | identifiers(node.hi)
        return ends | (identifiers(node.body) - {node.var})
    if isinstance(node, L.MatrixFor):
        ends = identifiers(node.lo) | identifiers(node.hi)
        return ends | (identifiers(node.body) - {node.row, node.col})
    if isinstance(node, str):
        return set(_WORD.findall(node))
    if isinstance(node, (list, tuple)):
        return {x for item in node for x in identifiers(item)}
    if isinstance(node, sympy.Basic) or not hasattr(node, "__dataclass_fields__"):
        return set()
    return {x for f in node.__dataclass_fields__ for x in identifiers(getattr(node, f))}


def _clean(name: str) -> str:
    return "".join(c if c.isalnum() or c == "_" else "_" for c in name)


_F = TypeVar("_F", bound=Callable[..., str])


class FloorsMoved(CertifyError):
    """A check raised a floor an earlier check was closed under."""


def _unfolding(method: _F) -> _F:
    """``method``, run again with every dimension at least 2, and with case-split functions read
    by their bodies, when it refuses; and under the floors it ended with when a later check
    raised one."""

    @functools.wraps(method)
    def run(self: Certifier, *args: Any, **kwargs: Any) -> str:
        if self.running:
            return method(self, *args, **kwargs)
        split = any(
            getattr(f, "_body", sympy.S.Zero).has(sympy.Piecewise, sympy.KroneckerDelta)
            for f in self.funcs.values()
        )
        start = dict(self.__dict__)

        def restart() -> None:
            """The state before the first run."""
            self.__dict__ = {
                k: copy.copy(v) if isinstance(v, (list, dict, set)) else v for k, v in start.items()
            }
            self.vs, self.text, self.running = copy.deepcopy(start["vs"]), Text(), True

        first: tuple[CertifyError, dict[str, Any]] | None = None
        loose = False
        for unfold in (False, True) if split else (False,):
            for wide in (False, True):
                if wide and not loose:
                    continue
                held: tuple[dict[sympy.Symbol, int], bool] = ({}, False)
                for _ in range(4):
                    restart()
                    self.vs.unfold, self.vs.wide_dims = unfold, wide
                    self.vs.needs, self.vs.needs_width = dict(held[0]), held[1]
                    try:
                        out = method(self, *args, **kwargs)
                        self.running = False
                        return out
                    except FloorsMoved as exc:
                        held = (dict(self.vs.needs), self.vs.needs_width)
                        error: CertifyError = exc
                    except CertifyError as exc:
                        error = exc
                        break
                loose = any(
                    k == 1
                    for s, k in zip(self.vs.dsyms, self.floors(), strict=True)
                    if s not in self.vs.powers and s not in self.vs.size_dims.values()
                )
                if first is None:
                    first = (error, self.__dict__)
        assert first is not None
        self.__dict__ = first[1]
        self.running = False
        raise first[0]

    return cast(_F, run)


class Certifier:
    """Builds the certificate of one result from an interpreter's recorded trees."""

    def __init__(
        self,
        trees: Mapping[str, GateTree],
        log: Sequence[Event],
        parse: Callable[[str], object],
        script: str,
        funcs: Mapping[str, Callable[..., sympy.Expr]] | None = None,
    ) -> None:
        self.trees = trees
        self.log = list(log)
        self.parse = parse
        self.script = _clean(script) if script[:1].isalpha() else f"s_{_clean(script)}"
        self.funcs = funcs or {}
        self.upto = 0
        self.running = False
        """Whether a certifying method is running."""
        self.floor_seen: dict[sympy.Symbol, set[int]] = {}
        """The floors of each dimension symbol the checks so far used."""
        self.restrictions: list[str] = []
        """The bounds on symbols the certificate needs beyond the program's assumptions."""
        self.assumptions: list[sympy.Basic] = []
        self.real_facts: list[sympy.Basic] = []
        """The assumptions on symbols that are not integers."""
        self.outcome_fn: Callable[[sympy.Expr], sympy.Expr] = lambda v: v
        self.norms: Mapping[int, Sequence[sympy.Expr]] = {}
        self.nrm_obls: list[tuple[Prog, list[Y.DMon], ATm, sympy.Expr]] = []
        self.side_obls: list[tuple[str, Prog, list[ATm]]] = []
        self.side_rgs: dict[int, list[tuple[int, Y.DMon]]] = {}
        self.last_rg: list[tuple[int, Y.DMon]] | None = None
        """Theorems a translation relies on: a title, a program and its value."""
        self.channels: Mapping[str, object] = {}
        self.aliases: Mapping[str, object] = {}
        """Each gate named by an operator expression: that expression's tree."""
        """Each channel's defining syntax tree."""
        self.here: Mapping[str, object] = {}
        """The program's variables when the certificate is asked for."""
        self.hooks: dict[str, Callable[..., Any]] = {}
        """Engine values a translation needs: ``layout`` of an operator tree, ``power`` the state
        ``A^J |s>`` for a symbolic ``J``."""
        self.vs = Vars()
        self.decls: list[tuple[str, Prog]] = []
        self.shrunk: dict[int, tuple[Prog, Prog, str | None]] = {}
        self.reductions: list[tuple[Any, ...]] = []
        self.reduced: tuple[Prog, str] | None = None
        self.rep_rg: tuple[tuple[int, Y.DMon], ...] | None = None
        self.rep_any = False
        self.local: Local | None = None
        self.loc_any = False
        self.loc_order = 1
        self.wl_used: list[tuple[int, Y.DMon, Y.DMon]] = []
        self.ctx_any = False
        self.ctx_used = False
        self.real_rs: list[int] = []
        self.real_any: list[int] = []
        self.real_kind = "real"
        """Whether the atoms of ``real_rs`` are real or of modulus 1."""
        self.unit_any: list[int] = []
        self.gate_layouts: dict[object, Layout] = {}
        self.rounds = 1
        self.nfs2: list[ATm | None] = []
        self.done: dict[object, Prog] = {}
        self.text = Text()

    # names and declarations

    def declare(self, key: object, base: str, comment: str, p: Prog) -> Prog:
        names = {q.name for q in self.done.values()}
        name, k = base, 1
        while name in names:
            k += 1
            name = f"{base}_{k}"
        named = Prog(p.kind, p.args, name)
        self.done[key] = named
        self.decls.append((comment, named))
        return named

    # what a tree reads

    def binding(self, node: object) -> tuple[object, ...]:
        """The values, gates and states the tree ``node`` reads now, through its gates."""
        out: list[object] = []
        todo, seen = sorted(identifiers(node)), set()
        while todo:
            q = todo.pop()
            if q in seen:
                continue
            seen.add(q)
            if q in self.reader.values:
                v = self.reader.values[q]
                out.append((q, v if isinstance(v, sympy.Basic) else id(v)))
            if q in self.trees:
                out.append((q, id(self.trees[q])))
                todo += sorted(identifiers(self.trees[q]))
            if q in self.aliases:
                todo += sorted(identifiers(self.aliases[q]))
            if self.is_state(q):
                out.append((q, self.previous(q, self.upto)))
        return tuple(out)

    def engine(self, hook: str, node: object, *rest: object) -> Any:
        """The engine's ``hook`` of the tree ``node``, which must read now what it read there."""
        for q in identifiers(node):
            now = self.reader.values.get(q)
            if now is not self.here.get(q) and now != self.here.get(q):
                raise CertifyError("an expression over {}, which was assigned again", q)
            if self.is_state(q) and self.previous(q, self.upto) != self.last(q):
                raise CertifyError("an expression over |{}>, which was updated again", q)
        return self.hooks[hook](node, *rest)

    def no_capture(self, name: str, node: object, own: Sequence[str] = ()) -> None:
        """Raises when the definition ``node`` of ``name`` reads a name bound where it is used."""
        now, base = self.reader.values, self.reader.globals
        if now is base:
            return
        for q in identifiers(node) - set(own):
            if now.get(q) is not base.get(q):
                raise CertifyError("{} reads {}, a name bound where it is used", name, q)

    # the left side

    def kind(self, node: object) -> str:
        from diracula import lang as L

        if isinstance(node, (L.MatrixNode, L.MatrixFor)):
            return "op"
        if isinstance(node, L.Name):
            if node.id in self.aliases:
                return "op"
            return "op" if node.id in self.trees or node.id == "I" else "scalar"
        if isinstance(node, L.Braket):
            return "bra" if node.bra else "ket"
        if isinstance(node, L.SumNode):
            return self.kind(node.body)
        if isinstance(node, L.Neg):
            return self.kind(node.arg)
        if isinstance(node, L.Juxt) or (isinstance(node, L.Bin) and node.op in ("*", "/")):
            a, b = self.kind(node.left), self.kind(node.right)
            if a == "scalar":
                return b
            if b == "scalar":
                return a
            if (a, b) == ("bra", "ket"):
                return "scalar"
            if (a, b) in (("op", "op"), ("ket", "bra")):
                return "op"
            return "ket" if b == "ket" else a
        if isinstance(node, L.Bin) and node.op in ("@", "^@", "+", "-"):
            return self.kind(node.left)
        if isinstance(node, L.Call) and node.name == "normalise" and len(node.args) == 1:
            return self.kind(node.args[0])
        if isinstance(node, L.Call) and node.name == "adj" and len(node.args) == 1:
            inner = self.kind(node.args[0])
            return {"ket": "bra", "bra": "ket"}.get(inner, inner)
        if isinstance(node, L.Call) and node.name == "inv" and len(node.args) == 1:
            return self.kind(node.args[0])
        if (
            isinstance(node, L.Call)
            and node.name in ANALYTIC
            and len(node.args) == 1
            and self.kind(node.args[0]) == "op"
        ):
            return "op"
        if isinstance(node, L.Bin) and node.op == "^" and self.kind(node.left) == "op":
            return "op"
        return "scalar"

    def named(self, node: object) -> bool:
        """Whether ``node`` reads a named state, applies an operator or normalises a state."""
        from diracula import lang as L

        if isinstance(node, L.Braket):
            return self.is_state(node.content.strip())
        if isinstance(node, L.Name):
            return self.kind(node) == "op"
        if isinstance(node, L.Call) and node.name == "normalise":
            return True
        if isinstance(node, L.Call) and (node.name in ("adj", "inv") or node.name in ANALYTIC):
            return any(self.named(a) for a in node.args)
        children = [getattr(node, f) for f in ("left", "right", "arg", "body") if hasattr(node, f)]
        return any(self.named(c) for c in children)

    def bra_only(self, node: object) -> bool:
        """Whether ``node`` is a bra or a tensor product or power of bras."""
        from diracula import lang as L

        if isinstance(node, L.Braket):
            return node.bra
        if isinstance(node, L.Bin) and node.op == "@":
            return self.bra_only(node.left) and self.bra_only(node.right)
        return isinstance(node, L.Bin) and node.op == "^@" and self.bra_only(node.left)

    def flip(self, node: object) -> object:
        """The ket of a bra or of a tensor product or power of bras."""
        from diracula import lang as L

        if isinstance(node, L.Braket):
            return L.Braket(node.content, False, node.dim)
        assert isinstance(node, L.Bin)
        if node.op == "^@":
            return L.Bin("^@", self.flip(node.left), node.right)
        return L.Bin("@", self.flip(node.left), self.flip(node.right))

    def has_bra(self, node: object) -> bool:
        """Whether ``node`` contains a bra."""
        from diracula import lang as L

        if isinstance(node, L.Braket):
            return node.bra
        children = [getattr(node, f) for f in ("left", "right", "arg", "body") if hasattr(node, f)]
        return any(self.has_bra(c) for c in children)

    def is_state(self, name: str) -> bool:
        reader = getattr(self, "reader", None)
        if reader is not None and reader.values.get(name) is not reader.globals.get(name):
            return False
        return any(e.name == name for e in self.log[: self.upto])

    def layout_of(self, value: object) -> Layout:
        if not isinstance(value, State):
            raise CertifyError("a density matrix")
        if any(w is None or d is None for w, d in zip(value.widths, value.dims, strict=True)):
            raise CertifyError("an unresolved register")
        return tuple(value.widths), tuple(value.dims)

    def levels(self, lay: Layout) -> list[Y.DMon]:
        return [self.vs.dmon(d**w) for w, d in zip(*lay, strict=True)]

    def state(self, index: int) -> tuple[Prog, Layout]:
        """The program of the state after event ``index``."""
        ev = self.log[index]
        if index in self.done:
            return self.done[index], self.layout_of(ev.value)
        if ev.kind == "opaque":
            raise CertifyError(ev.source)
        saved = self.upto
        saved_reader = getattr(self, "reader", None)
        self.upto = index
        self.reader = Reader(self.parse, ev.values, self.funcs)
        try:
            lay = self.layout_of(ev.value)
            if ev.kind == "assign":
                p, got = self.expr(ev.nodes[0], lay)
            elif ev.kind == "loop":
                p, got = self.loop(ev, index)
            else:
                prev = self.previous(ev.name, index)
                p, got = self.state(prev)
                for pos, op in enumerate(reversed(ev.nodes)):
                    cnt = self.symbolic_count(op)
                    if cnt is not None and pos == 0:
                        p = self.power_loop(op.left, cnt, p, got, self.log[prev].value)  # type: ignore[attr-defined]
                        continue
                    q, out = self.op(op, got)
                    p, got = Prog("app", (self.levels(got), q, p)), out
        finally:
            self.upto = saved
            if saved_reader is not None:
                self.reader = saved_reader
        self.match(got, lay)
        what = ev.source
        if ev.kind == "loop":
            what = (
                f"|{ev.name}> after the loop over {ev.nodes[1]} from {ev.nodes[2]} to {ev.nodes[3]}"
            )
        return self.declare(index, f"state_{_clean(ev.name)}", what, p), lay

    def loop(self, ev: Event, index: int) -> tuple[Prog, Layout]:
        """A loop over a symbolic range whose body updates the state by operators applied to
        it: the loop node with the engine's invariant."""
        from diracula import lang as L

        body, var_sym, lo, hi, invariant = ev.nodes
        if var_sym not in self.vs.loops:
            self.vs.loops.append(cast(sympy.Symbol, var_sym))
        try:
            inv = invariant()  # type: ignore[operator]
        except Exception as exc:
            raise CertifyError("the loop has no closed-form invariant: {}", exc) from exc
        init, lay = self.state(self.previous(ev.name, index))
        self.reader = Reader(self.parse, ev.values, self.funcs)
        ops: list[object] = []
        node = body
        while isinstance(node, L.Juxt):
            ops.append(node.left)
            node = node.right
        if not (
            ops and isinstance(node, L.Braket) and not node.bra and node.content.strip() == ev.name
        ):
            raise CertifyError("a loop body other than operators applied to the updated state")
        step, out = self.op(ops[-1], lay)
        for o in reversed(ops[:-1]):
            q, mid = self.op(o, out)
            step, out = Prog("app", (self.levels(out), q, step)), mid
        self.match(out, lay)
        if not (sympy.sympify(lo).is_Integer):
            raise CertifyError("a loop whose range does not start at an integer")
        lo_e, hi_e = sympy.sympify(lo), sympy.sympify(hi)
        j = self.vs.var(cast(sympy.Basic, var_sym))
        cnt = self.vs.loop_count(sympy.expand(hi_e + 1 - lo_e))
        inv_terms = state_terms(self.vs, self.reduced_params(cast(State, inv), var_sym))
        return Prog(
            "loop", (self.levels(lay), j, int(lo_e), cnt, step, init, inv_terms, (), ())
        ), lay

    def reduced_params(self, inv: State, j: Any) -> State:
        """The invariant with each parameter in a case-split ket read modulo the register's
        levels."""
        from diracula import pathsum as P

        if not any(isinstance(v, sympy.Piecewise) for t in inv.terms for v in t.kets):
            return inv
        terms = []
        for t in inv.terms:
            bound = {b.symbol for b in t.bound}
            kets = []
            for v, w, d in zip(t.kets, inv.widths, inv.dims, strict=True):
                lx = cast(sympy.Expr, d) ** w
                sub = {
                    q: sympy.Mod(q, lx)
                    for q in sympy.sympify(v).free_symbols
                    if isinstance(q, sympy.Symbol)
                    and q.is_integer
                    and q not in bound
                    and q != j
                    and q not in self.vs.dsyms
                    and q not in self.vs.widths
                }
                kets.append(sympy.sympify(v).xreplace(sub) if isinstance(v, sympy.Piecewise) else v)
            terms.append(P.Term(t.amp, t.bound, tuple(kets)))
        return P.State(inv.widths, tuple(terms), inv.bra, inv.dims)

    def previous(self, name: str, index: int) -> int:
        for k in range(index - 1, -1, -1):
            if self.log[k].name == name:
                return k
        raise CertifyError("|{}> is not defined", name)

    @staticmethod
    def match(got: Layout, want: Layout) -> None:
        if len(got[0]) != len(want[0]):
            raise CertifyError("the registers differ from the engine's layout")
        for a, b in zip(got[0] + got[1], want[0] + want[1], strict=True):
            if sympy.expand(a - b) != 0:
                raise CertifyError("the registers differ from the engine's layout")

    def leaf(self, node: object, want: Layout | None) -> tuple[Prog, Layout]:
        from diracula import lang as L
        from diracula import pathsum as P

        k = self.reader.eval(node, {})
        if not isinstance(k, Ket):
            raise CertifyError("a scalar where a state is expected")
        if want is not None and len(want[0]) == 1 and len(k.widths) > 1:
            k = _merge(k) or k
        if want is not None and len(want[0]) == len(k.widths):
            k = fix_layout(k, *want)
        else:
            known: Sequence[Any] = [None] * len(k.widths)
            if any(w is None for w in k.widths) and "value" in self.hooks:
                try:
                    v = self.engine("value", node)
                    if isinstance(v, State) and len(v.widths) == len(known):
                        known = v.widths
                except (P.PathSumError, L.LangError, ValueError, TypeError):
                    pass
            k = fix_layout(
                k,
                [
                    next(x for x in (w, v, sympy.Integer(1)) if x is not None)
                    for w, v in zip(k.widths, known, strict=True)
                ],
                [d if d is not None else sympy.Integer(2) for d in k.dims],
            )
        return Prog("leaf", (ket_terms(self.vs, k),)), (k.widths, k.dims)

    def normalised(self, node: Any, want: Layout | None) -> tuple[Prog, Layout]:
        """``normalise(s)`` as ``k s`` for ``k = 1/norm`` of the run, with the obligation
        ``k² <s|s> = 1`` proved in the same file."""
        norms: list[sympy.Expr] = []
        for x in self.norms.get(id(node), []):
            if not any(sympy.simplify(x - y) == 0 for y in norms):
                norms.append(x)
        p, lay = self.expr(node.args[0], want)
        levels = self.levels(lay)
        found = []
        for x in norms:
            try:
                kt = scalar_terms(self.vs, 1 / x)
            except CertifyError:
                continue
            if len(kt) != 1 or not pos_c(kt[0]):
                continue
            k = Prog("leaf", ([kt[0]],))
            unit = Prog("mul", (Prog("mul", (k, k)), Prog("inn", (levels, p, p))))
            if len(norms) == 1 or self.holds(unit, ONE):
                found.append((x, kt[0]))
        if not found:
            if len(norms) == 1:
                raise CertifyError("the norm {}", norms[0])
            raise CertifyError("normalise of a state whose norm the run does not fix")
        norm, k0 = found[0]
        i = len(self.nrm_obls)
        psi = self.declare(("nrm_s", i), f"nstate_{i}", f"the argument of normalise #{i}", p)
        self.nrm_obls.append((psi, levels, k0, norm))
        return Prog("mul", (Prog("leaf", ([k0],)), psi)), lay

    def scalar_leaf(self, node: object) -> Prog:
        return Prog("leaf", (scalar_terms(self.vs, self.reader.scalar(node, {})),))

    def scalar_prog(self, node: object) -> Prog:
        """A scalar-valued tree."""
        from diracula import lang as L

        if isinstance(node, L.Call) and node.name == "tr" and len(node.args) == 1:
            arg = node.args[0]
            if self.kind(arg) == "op":
                if "layout" not in self.hooks:
                    raise CertifyError("the trace of an operator of unknown registers")
                pairs = self.engine("layout", arg)
                lay = (tuple(w for w, _ in pairs), tuple(d for _, d in pairs))
                q, out = self.op(arg, lay)
                self.match(out, lay)
                return self.op_trace(q, lay)
            if self.mixed_valued(arg):
                v, lay = self.dens(arg)
                return self.diag_sum(v, lay, len(lay[0]))
            p, lay = self.expr(arg)
            return Prog("inn", (self.levels(lay), p, p))

        if isinstance(node, L.Bin) and node.op == "^" and node.right == L.Num(sympy.Integer(2)):
            size = self.inner_size(node.left)
            if size is not None:
                return Prog("mul", (self.scalar_prog(size), self.scalar_conj(size)))
        if not self.named(node) and not self.has_bra(node):
            return self.scalar_leaf(node)
        if isinstance(node, L.Juxt) and self.kind(node.left) == "bra" and self.bra_only(node.left):
            ket = self.flip(node.left)
            pb, lb = self.expr(node.right)
            pa, la = self.expr(ket, lb)
            self.match(la, lb)
            return Prog("inn", (self.levels(la), pa, pb))
        if isinstance(node, L.Juxt) or (isinstance(node, L.Bin) and node.op == "*"):
            return Prog("mul", (self.scalar_prog(node.left), self.scalar_prog(node.right)))
        if isinstance(node, L.Bin) and node.op in ("+", "-"):
            q = self.scalar_prog(node.right)
            if node.op == "-":
                q = Prog("mul", (MINUS, q))
            return Prog("add", (self.scalar_prog(node.left), q))
        if isinstance(node, L.Neg):
            return Prog("mul", (MINUS, self.scalar_prog(node.arg)))
        if isinstance(node, L.Name):
            raise CertifyError(
                "{} is not a scalar; only scalar and state equations are certified", node.id
            )
        raise CertifyError("the scalar expression {}", type(node).__name__)

    def inner_size(self, node: object) -> object | None:
        """The tree ``E`` of ``node`` = ``abs(E)`` where ``E`` holds an inner product."""
        from diracula import lang as L

        single = isinstance(node, L.Call) and node.name == "abs" and len(node.args) == 1
        inner = cast(Any, node).args[0] if single else None
        return inner if single and self.has_bra(inner) else None

    def scalar_conj(self, node: object) -> Prog:
        """The complex conjugate of a scalar-valued tree."""
        from diracula import lang as L

        if not self.named(node) and not self.has_bra(node):
            return self.scalar_leaf(L.Call("conj", (node,)))
        if isinstance(node, L.Juxt) and self.kind(node.left) == "bra" and self.bra_only(node.left):
            q = self.scalar_prog(node)
            levels, pa, pb = q.args
            return Prog("inn", (levels, pb, pa))
        if isinstance(node, L.Juxt) or (isinstance(node, L.Bin) and node.op == "*"):
            return Prog("mul", (self.scalar_conj(node.left), self.scalar_conj(node.right)))
        if isinstance(node, L.Bin) and node.op in ("+", "-"):
            q = self.scalar_conj(node.right)
            if node.op == "-":
                q = Prog("mul", (MINUS, q))
            return Prog("add", (self.scalar_conj(node.left), q))
        if isinstance(node, L.Neg):
            return Prog("mul", (MINUS, self.scalar_conj(node.arg)))
        raise CertifyError("the conjugate of {}", type(node).__name__)

    def squared(self, left: object, right: object) -> tuple[object, object] | None:
        """The squares of the sides of ``abs(E) == c`` for a number ``c >= 0``."""
        from diracula import lang as L

        two = L.Num(sympy.Integer(2))
        for a, b in ((left, right), (right, left)):
            if self.inner_size(a) is None or self.has_bra(b) or self.named(b):
                continue
            if self.reader.scalar(b, {}).is_nonnegative:
                return L.Bin("^", left, two), L.Bin("^", right, two)
        return None

    def expr(self, node: object, want: Layout | None = None) -> tuple[Prog, Layout]:
        """A state-valued tree."""
        from diracula import lang as L

        if isinstance(node, L.Call) and node.name == "normalise" and len(node.args) == 1:
            return self.normalised(node, want)
        if not self.named(node):
            return self.leaf(node, want)
        if isinstance(node, L.Braket) and not node.bra:
            return self.state(self.previous(node.content.strip(), self.upto))
        if isinstance(node, L.Juxt) or (isinstance(node, L.Bin) and node.op in ("*", "/")):
            ka, kb = self.kind(node.left), self.kind(node.right)
            if isinstance(node, L.Juxt) and ka == "op" and kb == "ket":
                p, lay = self.expr(node.right)
                cnt = self.symbolic_count(node.left)
                if cnt is not None:
                    init_value = self.engine("value", node.right) if "value" in self.hooks else None
                    base = cast(Any, node.left).left
                    return self.power_loop(base, cnt, p, lay, init_value), lay
                q, out = self.op(node.left, lay)
                return Prog("app", (self.levels(lay), q, p)), out
            if (
                ka == "scalar" and kb == "ket" and node.op != "/"
                if isinstance(node, L.Bin)
                else ka == "scalar" and kb == "ket"
            ):
                p, lay = self.expr(node.right, want)
                return Prog("mul", (self.scalar_prog(node.left), p)), lay
            if ka == "ket" and kb == "scalar":
                p, lay = self.expr(node.left, want)
                if isinstance(node, L.Bin) and node.op == "/":
                    s = L.Bin("/", L.Num(sympy.Integer(1)), node.right)
                    return Prog("mul", (self.scalar_leaf(s), p)), lay
                return Prog("mul", (self.scalar_prog(node.right), p)), lay
            if ka == "ket" and kb == "ket" and isinstance(node, L.Juxt):
                return self.tensor(node.left, node.right)
            raise CertifyError("juxtaposing a {} and a {}", ka, kb)
        if isinstance(node, L.Bin) and node.op == "@":
            return self.tensor(node.left, node.right)
        if isinstance(node, L.Bin) and node.op in ("+", "-"):
            p, lay = self.expr(node.left, want)
            q, lay2 = self.expr(node.right, lay)
            self.match(lay2, lay)
            if node.op == "-":
                q = Prog("mul", (MINUS, q))
            return Prog("add", (p, q)), lay
        if isinstance(node, L.Neg):
            p, lay = self.expr(node.arg, want)
            return Prog("mul", (MINUS, p)), lay
        if isinstance(node, L.SumNode):
            lo = self.reader.scalar(node.lo, {})
            hi = self.reader.scalar(node.hi, {}) + (1 if node.inclusive else 0)
            if lo != 0:
                raise CertifyError("a sum that does not start at 0")
            s = sympy.Dummy(node.var, integer=True)
            x = self.vs.bound(s, hi)
            saved = self.reader.values
            self.reader.values = {**saved, node.var: s}
            try:
                p, lay = self.expr(node.body, want)
            finally:
                self.reader.values = saved
            return Prog("sum", (self.vs.dmon(hi), x, p)), lay
        raise CertifyError("the state expression {}", type(node).__name__)

    def tensor(self, a: object, b: object) -> tuple[Prog, Layout]:
        p, la = self.expr(a)
        q, lb = self.expr(b)
        return Prog("ten", (len(la[0]), p, q)), (la[0] + lb[0], la[1] + lb[1])

    def op(self, node: object, lay: Layout) -> tuple[Prog, Layout]:
        """An operator-valued tree acting on registers of layout ``lay``."""
        from diracula import lang as L

        if isinstance(node, L.Name) and node.id == "I":
            return self.ident(lay), lay
        if isinstance(node, L.Name) and node.id in self.aliases:
            self.no_capture(node.id, self.aliases[node.id])
            return self.op(self.aliases[node.id], lay)
        if isinstance(node, (L.MatrixNode, L.MatrixFor)):
            self.anon = getattr(self, "anon", 0) + 1
            name = f"matrix_{self.anon}"
            return self.matrix_gate(name, GateTree((), node, name), lay)
        if isinstance(node, L.Name):
            return self.gate(node.id, lay)
        if isinstance(node, L.Bin) and node.op == "@":
            return self.op_tensor(self.factors(node), lay)
        if isinstance(node, L.Juxt) or (isinstance(node, L.Bin) and node.op == "*"):
            ka, kb = self.kind(node.left), self.kind(node.right)
            if ka == "op" and kb == "op":
                q, mid = self.op(node.right, lay)
                p, out = self.op(node.left, mid)
                return Prog("app", (self.levels(mid), p, q)), out
            if ka == "scalar" and kb == "op":
                p, out = self.op(node.right, lay)
                return Prog("mul", (self.scalar_leaf(node.left), p)), out
            if ka == "ket" and kb == "bra":
                return self.outer(node.left, node.right, lay)
        if isinstance(node, L.Bin) and node.op == "^@":
            return self.power(node, lay)
        if isinstance(node, L.Bin) and node.op in ("+", "-"):
            p, out = self.op(node.left, lay)
            q, out2 = self.op(node.right, lay)
            self.match(out2, out)
            if node.op == "-":
                q = Prog("mul", (MINUS, q))
            return Prog("add", (p, q)), out
        if isinstance(node, L.Neg):
            p, out = self.op(node.arg, lay)
            return Prog("mul", (MINUS, p)), out
        if isinstance(node, L.Call) and node.name == "adj" and len(node.args) == 1:
            p, out = self.op(node.args[0], lay)
            self.match(out, lay)
            return Prog("cnj", (Prog("ren", (swap_io(len(lay[0])), p)),)), lay
        if isinstance(node, L.Call) and node.name == "inv" and len(node.args) == 1:
            if isinstance(node.args[0], L.Bin) and node.args[0].op == "@":
                fs = self.factors(node.args[0])
                return self.op_tensor([L.Call("inv", (f,)) for f in fs], lay)
            return self.inverse(node.args[0], lay, _op_label(node.args[0])), lay
        if isinstance(node, L.Call) and node.name in ANALYTIC and len(node.args) == 1:
            return self.op_function(node.name, node.args[0], lay, None), lay
        if isinstance(node, L.Bin) and node.op == "^":
            cnt = self.reader.scalar(node.right, {})
            if cnt.is_integer is not True:
                return self.op_function("pow", node.left, lay, cnt), lay
            if not cnt.is_Integer:
                return self.op_power_loop(node.left, cnt, lay), lay
            n = int(cnt)
            if n < 0:
                q = self.inverse(node.left, lay, _op_label(node.left))
                n = -n
            else:
                q, out = self.op(node.left, lay)
                self.match(out, lay)
            if n == 0:
                return self.ident(lay), lay
            res = q
            for _ in range(n - 1):
                res = Prog("app", (self.levels(lay), q, res))
            return res, lay
        raise CertifyError("the operator expression {}", type(node).__name__)

    def outer(self, ket: object, bra: object, lay: Layout) -> tuple[Prog, Layout]:
        """``|a><b|`` as the kernel ``a(o) conj(b(in))``: ``b`` read on the input registers."""
        from diracula import lang as L

        if not (isinstance(bra, L.Braket) and bra.bra):
            raise CertifyError("an outer product with a bra expression")
        pa, la = self.expr(ket)
        pb, lb = self.expr(L.Braket(bra.content, False, bra.dim), lay)
        self.match(lb, lay)
        return Prog("ten", (IN, pa, Prog("cnj", (pb,)))), la

    def power(self, node: object, lay: Layout) -> tuple[Prog, Layout]:
        """``U^@n`` on one register of width ``n``: the digit-wise kernel
        ``c^n ω_d^(α ddot(x, o))`` of a one-qudit kernel ``c ω_d^(α x o)``."""
        from diracula import lang as L

        assert isinstance(node, L.Bin)
        g = node.left
        if not (isinstance(g, L.Name) and g.id in self.trees and len(self.trees[g.id].slots) == 1):
            raise CertifyError("a tensor power of an operator other than a one-register gate")
        if len(lay[0]) != 1:
            raise CertifyError("a tensor power applied to several registers")
        w, d = lay[0][0], lay[1][0]
        tree = self.trees[g.id]
        q, want = tree.slots[0]
        count = self.reader.scalar(node.right, {})
        bind: dict[str, sympy.Expr] = {}
        if sympy.expand(count - w) != 0:
            if not (isinstance(node.right, L.Name) and self.free_symbol(node.right.id)):
                raise CertifyError("{}^@{} on a register of width {}", g.id, count, w)
            bind[node.right.id] = w
        if want is not None and sympy.expand(self.reader.scalar(self.parse(want), {}) - d) != 0:
            if not self.free_symbol(want):
                raise CertifyError("{}: |{}>_{} on a dimension-{} register", g.id, q, want, d)
            bind[want] = d
        if bind:
            saved = self.reader.values
            self.reader.values = {**saved, **bind}
            try:
                return self.power_core(g, tree, q, lay, w, d, count, bind)
            finally:
                self.reader.values = saved
        return self.power_core(g, tree, q, lay, w, d, count, bind)

    def free_symbol(self, name: str) -> bool:
        """Whether the variable ``name`` is a symbol without a value, bound per application."""
        v = self.reader.values.get(name)
        return isinstance(v, sympy.Symbol) and v.name == name

    def power_core(
        self, g: Any, tree: GateTree, q: str, lay: Layout, w: Any, d: Any, count: Any, bind: Any
    ) -> tuple[Prog, Layout]:
        """The digit-wise kernel of ``g^@count`` on the register ``lay``."""
        self.no_capture(g.id, tree, list(bind))
        key = ("pow", g.id, lay, self.binding(tree))
        if key in self.done:
            return self.done[key], lay
        x = sympy.Dummy(q, integer=True)
        o = sympy.Dummy("o", integer=True)
        self.vs.ids[x], self.vs.ids[o] = IN, 0
        k = self.reader.eval(tree.body, {q: Slot(x, sympy.Integer(1), d)})
        if isinstance(k, Ket) and len(k.terms) == 1 and not k.terms[0][1]:
            return self.diagonal_core(g, tree, k.terms[0], key, (x, o), w, d), lay
        if not (isinstance(k, Ket) and len(k.terms) == 1 and len(k.terms[0][1]) == 1):
            raise CertifyError("{} is not a phase kernel", g.id)
        amp, ((y, size),), (val,) = k.terms[0]
        if isinstance(val, sympy.Mod):
            val = val.args[0]
        if val != y or sympy.expand(size - d) != 0:
            raise CertifyError("{} is not a phase kernel", g.id)
        yid = self.vs.bound(y, d)
        terms = self.vs.amp(amp)
        dm = self.vs.dmon(d)
        if len(terms) != 1 or terms[0][1] or len(terms[0][2]) != 1 or terms[0][3]:
            raise CertifyError("{} is not a phase kernel", g.id)
        cm, _, ((pd, poly),), _ = terms[0]
        mono = tuple(sorted((IN, yid)))
        if pd != dm or len(poly) != 1 or poly[0][0] != mono:
            raise CertifyError("{} is not a phase kernel", g.id)
        alpha = poly[0][1]
        ks = [kk for kk in range(-4, 5) if Y.rt_d(dm, kk) == cm]
        if not ks:
            raise CertifyError("{} has a coefficient other than a power of sqrt({})", g.id, d)
        n_lev = d**w
        self.vs.ranges[IN] = n_lev
        self.vs.ranges[0] = n_lev
        aid = self.vs.atom(0, [], [d, n_lev], [(x, n_lev), (o, n_lev)])
        atom = next(a for a in self.vs.atoms if a[0] == aid)
        term: ATm = (
            Y.rt_d(self.vs.dmon(n_lev), ks[0]),
            (),
            (atom,),
            (),
            ((dm, (((aid,), alpha),)),),
            (),
        )
        p = Prog("leaf", ([term],))
        return self.declare(
            key, f"gate_{_clean(g.id)}_pow", f"gate {tree.source}, to the power @{count}", p
        ), lay

    def diagonal_core(
        self, g: Any, tree: GateTree, term: Any, key: Any, io: Any, w: Any, d: Any
    ) -> Prog:
        """The kernel ``[d^w | o - x] ω_m^(a digitsum(x) + b ddot(x, x))`` of the power of a gate
        ``|x> -> ω_m^(a x + b x^2) |x>``."""
        amp, _, (val,) = term
        x, o = io
        vs = self.vs
        if isinstance(val, sympy.Mod):
            val = val.args[0]
        terms = vs.amp(amp) if val == x else []
        if len(terms) != 1 or terms[0][0] != Y.of_q(1) or terms[0][1] or terms[0][3]:
            raise CertifyError("{} is not a phase kernel", g.id)
        big = d**w
        vs.ranges[IN] = vs.ranges[0] = big
        phs = []
        for m, poly in terms[0][2]:
            out: Y.IPoly = ()
            for mon, c in poly:
                if mon == (IN,):
                    a = vs.atom(6, [], [d, big], [(x, big)])
                elif mon == (IN, IN):
                    a = vs.atom(0, [], [d, big], [(x, big), (x, big)])
                else:
                    raise CertifyError("{} is not a phase kernel", g.id)
                out = Y.ip_add(out, ((((a,), c)),))
            phs.append((m, out))
        dels = ((vs.dmon(big), Y.ip_sub(vs.ipoly(o), vs.ipoly(x))),)
        body: ATm = (Y.of_q(1), (), term_atoms(vs, phs), dels, tuple(phs), ())
        return self.declare(
            key,
            f"gate_{_clean(g.id)}_pow",
            f"gate {tree.source}, to the power @{w}",
            Prog("leaf", ([body],)),
        )

    def factors(self, node: object) -> list[object]:
        from diracula import lang as L

        if isinstance(node, L.Bin) and node.op == "@":
            return self.factors(node.left) + self.factors(node.right)
        return [node]

    def span(self, node: object) -> int | None:
        """The number of registers a tensor factor acts on; a matrix without a pattern acts on
        one."""
        from diracula import lang as L

        if isinstance(node, (L.MatrixNode, L.MatrixFor)):
            return 1
        if isinstance(node, L.Name) and node.id in self.aliases:
            return self.span(self.aliases[node.id])
        if isinstance(node, L.Name) and node.id in self.trees:
            tree = self.trees[node.id]
            if isinstance(tree.body, (L.MatrixNode, L.MatrixFor)):
                return len(tree.slots) or 1
            return len(tree.slots)
        if isinstance(node, L.Call) and node.name in ("adj", "inv", *ANALYTIC):
            return self.span(node.args[0])
        if isinstance(node, L.Neg):
            return self.span(node.arg)
        if isinstance(node, L.Bin) and node.op == "^":
            return self.span(node.left)
        if isinstance(node, L.Bin) and node.op in ("+", "-"):
            return self.span(node.left) or self.span(node.right)
        if isinstance(node, L.Bin) and node.op == "*":
            return self.span(node.right) or self.span(node.left)
        if isinstance(node, L.Braket):
            return 1
        if isinstance(node, L.Bin) and node.op == "^@":
            return 1
        if isinstance(node, L.Juxt):
            return self.span(node.right) or self.span(node.left)
        if isinstance(node, L.Bin) and node.op == "@":
            parts = [self.span(f) for f in self.factors(node)]
            return None if any(x is None for x in parts) else sum(x for x in parts if x is not None)
        return None

    def op_tensor(self, fs: list[object], lay: Layout) -> tuple[Prog, Layout]:
        from diracula import lang as L

        n = len(lay[0])
        if len(fs) == 1:
            return self.op(fs[0], lay)
        f = fs[0]
        k = self.span(f)
        if k is None:
            if isinstance(f, L.Name) and f.id == "I":
                k = 1
            else:
                raise CertifyError("an operator factor of unknown span")
        if k >= n:
            raise CertifyError("the operator does not cover the registers")
        head = (lay[0][:k], lay[1][:k])
        tail = (lay[0][k:], lay[1][k:])
        p, ph = self.op(f, head)
        if len(ph[0]) != k:
            raise CertifyError("a tensor factor that changes the number of registers")
        q, pt = self.op_tensor(fs[1:], tail)
        return Prog("ten", (k, p, q)), (ph[0] + pt[0], ph[1] + pt[1])

    def ident(self, lay: Layout) -> Prog:
        key = ("I", lay)
        if key in self.done:
            return self.done[key]
        dels = tuple(
            (lv, Y.ip_sub(Y.ip_v(i), Y.ip_v(IN + i))) for i, lv in enumerate(self.levels(lay))
        )
        p = Prog("leaf", ([(Y.of_q(1), (), (), dels, (), ())],))
        return self.declare(key, "ident", f"I on {len(lay[0])} register(s)", p)

    def gate(self, name: str, lay: Layout) -> tuple[Prog, Layout]:
        from diracula import lang as L

        if name not in self.trees:
            raise CertifyError("{} is not a gate", name)
        tree = self.trees[name]
        if isinstance(tree.body, (L.MatrixNode, L.MatrixFor)):
            return self.matrix_gate(name, tree, lay)
        if len(tree.slots) != len(lay[0]):
            raise CertifyError(
                "{} acts on {} register(s), got {}", name, len(tree.slots), len(lay[0])
            )
        if not name.startswith("_"):
            self.no_capture(name, tree)
        key: Any = ("gate", name, lay, self.binding(tree))
        if name.startswith("_"):
            bound = tuple(
                sorted((k, v) for k, v in self.reader.values.items() if isinstance(v, sympy.Dummy))
            )
            key = (*key, bound)
        loc = {}
        for i, ((q, want), w, d) in enumerate(zip(tree.slots, *lay, strict=True)):
            if want is not None and sympy.expand(self.reader.scalar(self.parse(want), {}) - d) != 0:
                raise CertifyError("{}: |{}>_{} on a dimension-{} register", name, q, want, d)
            s = sympy.Dummy(q, integer=True)
            self.vs.ids[s] = IN + i
            self.vs.ranges[IN + i] = d**w
            loc[q] = Slot(s, w, d)
        try:
            k = self.reader.eval(tree.body, loc)
        except CertifyError:
            if not self.named(tree.body) and not self.has_bra(tree.body):
                raise
            return self.gate_prog(name, tree, lay, loc, key)
        if not isinstance(k, Ket):
            raise CertifyError("the body of {} is not a ket", name)
        if len(k.widths) == len(lay[0]):
            widths = [w if w is not None else lw for w, lw in zip(k.widths, lay[0], strict=True)]
            dims = [d if d is not None else ld for d, ld in zip(k.dims, lay[1], strict=True)]
        else:
            widths = [w if w is not None else sympy.Integer(1) for w in k.widths]
            dims = [d if d is not None else sympy.Integer(2) for d in k.dims]
        k = fix_layout(k, widths, dims)
        out: Layout = (k.widths, k.dims)
        if key in self.done:
            return self.done[key], out
        p = Prog("leaf", (ket_terms(self.vs, k),))
        return self.declare(key, f"gate_{_clean(name)}", f"gate {tree.source}", p), out

    def gate_prog(
        self, name: str, tree: GateTree, lay: Layout, loc: Mapping[str, Slot], key: object
    ) -> tuple[Prog, Layout]:
        """A gate whose body reads named states, its kernel built as a program with the pattern
        variables on the input registers."""
        if key in self.done:
            return self.done[key], self.gate_layouts[key]
        saved = self.reader.values
        self.reader.values = {**saved, **{q: sl.symbol for q, sl in loc.items()}}
        try:
            p, out = self.expr(tree.body)
        finally:
            self.reader.values = saved
        self.gate_layouts[key] = out
        return self.declare(key, f"gate_{_clean(name)}", f"gate {tree.source}", p), out

    def matrix_registers(
        self, name: str, tree: GateTree, lay: Layout
    ) -> tuple[Layout, list[sympy.Dummy], sympy.Expr]:
        """The output layout of a matrix on the registers ``lay``, its input variables and the
        column they number: the registers of its pattern, or one register joining them all."""
        slots = tree.slots
        if slots and len(slots) != len(lay[0]):
            raise CertifyError("{} acts on {} register(s), got {}", name, len(slots), len(lay[0]))
        for (q, want), d in zip(slots, lay[1], strict=False):
            if want is not None and sympy.expand(self.reader.scalar(self.parse(want), {}) - d) != 0:
                raise CertifyError("{}: |{}>_{} on a dimension-{} register", name, q, want, d)
        out = lay
        if not slots and len(lay[0]) > 1:
            if any(sympy.expand(d - lay[1][0]) != 0 for d in lay[1]):
                raise CertifyError("the matrix {} on registers of different dimensions", name)
            out = ((sympy.Add(*lay[0]),), (lay[1][0],))
        col: sympy.Expr = sympy.Integer(0)
        xs = []
        for i, (w, d) in enumerate(zip(*lay, strict=True)):
            x = sympy.Dummy("in", integer=True)
            self.vs.ids[x] = IN + i
            self.vs.ranges[IN + i] = d**w
            col = col * d**w + x
            xs.append(x)
        return out, xs, col

    def matrix_gate(self, name: str, tree: GateTree, lay: Layout) -> tuple[Prog, Layout]:
        """A matrix as the kernel ``Σ_{i,j} M_ij Π_r [o_r = i_r] Π_r [in_r = j_r]``, ``i_r`` and
        ``j_r`` the digits of the row and the column on the registers."""
        from diracula import lang as L

        if isinstance(tree.body, L.MatrixFor):
            return self.matrix_for(name, tree, lay)
        rows = [[self.reader.scalar(e, {}) for e in row] for row in tree.body.rows]  # type: ignore[attr-defined]
        total = sympy.Mul(*(d**w for w, d in zip(*lay, strict=True)))
        if sympy.expand(total - len(rows)) != 0:
            raise CertifyError("the matrix gate {} on a register of {} levels", name, total)
        out, xs, _ = self.matrix_registers(name, tree, lay)
        key = ("gate", name, lay, tuple(map(tuple, rows)))
        if key in self.done:
            return self.done[key], out

        def digits(k: int, on: Layout) -> tuple[sympy.Expr, ...]:
            ds: list[sympy.Expr] = []
            for w, d in reversed(list(zip(*on, strict=True))):
                k, r = divmod(k, int(d**w))
                ds.append(sympy.Integer(r))
            return tuple(reversed(ds))

        terms = tuple(
            (
                sympy.Mul(
                    a,
                    *(sympy.KroneckerDelta(x, v) for x, v in zip(xs, digits(j, lay), strict=True)),
                ),
                (),
                digits(i, out),
            )
            for i, row in enumerate(rows)
            for j, a in enumerate(row)
            if a != 0
        )
        zero = (sympy.Integer(0), (), tuple(sympy.Integer(0) for _ in out[0]))
        p = Prog("leaf", (ket_terms(self.vs, Ket(out[0], out[1], terms or (zero,))),))
        return self.declare(key, f"gate_{_clean(name)}", f"gate {name} = {tree.source}", p), out

    def matrix_for(self, name: str, tree: GateTree, lay: Layout) -> tuple[Prog, Layout]:
        """A matrix comprehension as the kernel ``Σ_r body(r, in) Π_i [o_i = r_i]``, ``r`` and
        ``in`` numbered by the digits on the registers."""
        node = cast(Any, tree.body)
        lo = self.reader.scalar(node.lo, {})
        hi = self.reader.scalar(node.hi, {}) + (1 if node.inclusive else 0)
        total = sympy.Mul(*(d**w for w, d in zip(*lay, strict=True)))
        if lo != 0 or sympy.expand(sympy.powsimp(total) - hi) != 0:
            raise CertifyError("the matrix {} on a register of {} levels", name, total)
        out, _, col = self.matrix_registers(name, tree, lay)
        key = ("gate", name, lay, self.binding(node))
        if key in self.done:
            return self.done[key], out
        row: sympy.Expr = sympy.Integer(0)
        rs = []
        for w, d in zip(*out, strict=True):
            r = sympy.Dummy(node.row, integer=True)
            row = row * d**w + r
            rs.append((r, d**w))
        saved = self.reader.values
        self.reader.values = {**saved, node.row: row, node.col: col}
        try:
            amp = self.reader.scalar(node.body, {})
        finally:
            self.reader.values = saved
        k = Ket(out[0], out[1], ((amp, tuple(rs), tuple(r for r, _ in rs)),))
        p = Prog("leaf", (ket_terms(self.vs, k),))
        return self.declare(key, f"gate_{_clean(name)}", f"gate {name} = {tree.source}", p), out

    # the theorem

    def split_scalar(self, node: object) -> tuple[sympy.Expr, object]:
        """``(c, A)`` for the tree ``c A`` of a scalar ``c`` and an operator ``A``."""
        from diracula import lang as L

        c: sympy.Expr = sympy.Integer(1)
        while True:
            if (
                (isinstance(node, L.Juxt) or (isinstance(node, L.Bin) and node.op == "*"))
                and self.kind(node.left) == "scalar"
                and self.kind(node.right) == "op"
            ):
                c, node = c * self.reader.scalar(node.left, {}), node.right
                continue
            if isinstance(node, L.Neg) and self.kind(node.arg) == "op":
                c, node = -c, node.arg
                continue
            return c, node

    def holds(self, p: Prog, q: Prog) -> bool:
        """Whether the mirror predicts that the normaliser proves ``p = q``."""
        rhs = prog_sym(q, self.floors(), self.vs.pw)
        self.note_floors()
        return rhs is not None and cert_check(self.floors(), self.vs.pw, p, rhs)

    def holds_rg(self, p: Prog, q: Prog, rg: Sequence[tuple[int, Y.DMon]]) -> bool:
        """Whether the mirror predicts that the normaliser proves ``p = q`` at every valuation
        whose variables of ``rg`` lie in their ranges."""
        fl, pw = self.floors(), self.vs.pw
        e, r = prog_sym(p, fl, pw), prog_sym(q, fl, pw)
        if e is None or r is None:
            return False
        return not Z.nf_a(fl, pw, [Z.rg_t(rg, t) for t in e + Z.ax_neg(r)])

    def scalar_value(self, v: sympy.Expr) -> Prog:
        return Prog("leaf", (scalar_terms(self.vs, p_tidy(v)),))

    def op_function(self, name: str, arg: object, lay: Layout, t: sympy.Expr | None) -> Prog:
        """``f(c A)`` read as its interpolation ``sum_j f(c l_j) E_j`` on the eigenvalues of
        ``A``, the minimal polynomial that gives it proved as a side obligation; a diagonal
        ``A`` on one register of at most 4 levels as ``sum_v f(c a(v)) [o = v][x = v]``."""
        from diracula import operators as O

        c, a_node = self.split_scalar(arg)
        f = O.scalar_function(name, t)
        base = _op_label(a_node)
        label = f"{base}^{t}" if name == "pow" else f"{name}({base})"
        if name == "exp":
            local = self.local_exp(c, a_node, lay, label)
            if local is not None:
                return local
            shift = self.shift_exp(c, a_node, lay, label)
            if shift is not None:
                return shift
        a, out = self.op(a_node, lay)
        self.match(out, lay)
        levels = self.levels(lay)
        ident = self.ident(lay)

        def mul(x: Prog, y: Prog) -> Prog:
            return Prog("app", (levels, x, y))

        def lin(coef: sympy.Expr, x: Prog) -> Prog:
            return Prog("mul", (self.scalar_value(coef), x))

        def side(title: str, p: Prog, q: Prog) -> None:
            self.side_obls.append((f"{title}, which gives {label}", p, prog_sym(q) or []))

        mat = self.gate_matrix(a_node)
        eye = sympy.eye(mat.rows) if mat is not None else None

        def maybe(power: int, target: str) -> bool:
            if mat is None:
                return True
            got = (mat**power).applyfunc(sympy.expand)
            return bool(got == (eye if target == "I" else mat))

        square = mul(a, a)
        if maybe(2, "I") and self.holds(square, ident):
            side(f"{base}^2 = I", square, ident)
            plus = Prog("add", (ident, a))
            minus = Prog("add", (ident, Prog("mul", (MINUS, a))))
            return Prog("add", (lin(f(c) / 2, plus), lin(f(-c) / 2, minus)))  # type: ignore[operator]
        if maybe(2, "A") and self.holds(square, a):
            side(f"{base}^2 = {base}", square, a)
            rest = Prog("add", (ident, Prog("mul", (MINUS, a))))
            return Prog("add", (lin(f(sympy.Integer(0)), rest), lin(f(c), a)))  # type: ignore[operator]
        pw = [ident, a, square]
        for m in range(3, O.MAX_ORDER + 1):
            pw.append(mul(a, pw[-1]))
            if maybe(m, "I") and self.holds(pw[m], ident):
                side(f"{base}^{m} = I", pw[m], ident)
                om = sympy.exp(2 * sympy.pi * sympy.I / m)
                total: Prog | None = None
                for j in range(m):
                    proj: Prog | None = None
                    for r in range(m):
                        term = lin(om ** (-j * r) / m, pw[r])
                        proj = term if proj is None else Prog("add", (proj, term))
                    assert proj is not None
                    part = lin(f(c * om**j), proj)  # type: ignore[operator]
                    total = part if total is None else Prog("add", (total, part))
                assert total is not None
                return total
        diag = self.diagonal_kernel(a_node, lay)
        if diag is not None:
            vals, leaf_a = diag
            side(f"{base} is diagonal", a, leaf_a)
            return self.diag_leaf([f(c * v) for v in vals], lay)  # type: ignore[operator]
        mat0 = self.gate_matrix(a_node)
        full = O.matrix_spectrum(mat0) if mat0 is not None else None
        if mat0 is not None and full is not None:
            xv = sympy.Dummy("x")
            if full[0] == "roots":
                q = full[1]
                assert isinstance(q, sympy.Poly)
                char = [sympy.Integer(v) for v in reversed(q.all_coeffs())]
                lams = O.root_symbols(q)
                coef = [sympy.Integer(0)] * len(lams)
                for j, lj in enumerate(lams):
                    others = sympy.Mul(*(xv - lk for k, lk in enumerate(lams) if k != j))
                    cs = sympy.Poly(others, xv).all_coeffs()[::-1]
                    for m, cm in enumerate(cs):
                        coef[m] += f(c * lj) * O.WEIGHTS[lj] * cm  # type: ignore[operator]
                title = f"q({base}) = 0 for its characteristic polynomial q"
            elif full[0] == "mixed":
                eigs, facs = cast(tuple[list[Any], list[Any]], full[1])
                mu = sympy.Mul(*(qp.as_expr().subs(qp.gen, xv) ** e for qp, e in facs))
                char = [sympy.Integer(v) for v in reversed(sympy.Poly(mu, xv).all_coeffs())]
                self.vs.prime_angles(
                    [sympy.expand(c * lv) for lv, _ in eigs if sympy.sympify(lv).is_number]
                )
                coef = O.hermite_atoms(f, c, eigs)
                title = f"the minimal polynomial of {base}"
            else:
                spec = cast(list[Any], full[1])
                mu = sympy.Mul(*((xv - lv) ** idx for lv, idx, _ in spec))
                char = [sympy.expand(v) for v in reversed(sympy.Poly(mu, xv).all_coeffs())]
                self.vs.prime_angles([sympy.expand(c * lv) for lv, _, _ in spec])
                coef = O.hermite(f, c, [(lv, idx) for lv, idx, _ in spec])
                title = f"the minimal polynomial of {base}"
            pws = self.matrix_powers(a_node, a, lay, mat0, len(char) - 1, base, label)
            if pws is not None:
                zero = Prog("leaf", ([],))
                qa: Prog | None = None
                for k, ck in enumerate(char):
                    if ck != 0:
                        part = lin(ck, pws[k])
                        qa = part if qa is None else Prog("add", (qa, part))
                assert qa is not None
                if self.side_holds(title, qa, zero, label):
                    total = None
                    for m, cm in enumerate(coef):
                        cm = sympy.expand(cm)
                        if cm == 0:
                            continue
                        part = lin(cm, pws[m])
                        total = part if total is None else Prog("add", (total, part))
                    if total is None:
                        total = Prog("mul", (Prog("leaf", ([],)), pws[0]))
                    return total
        raise CertifyError("{}: no certified spectral form", label)

    def side_holds(self, title: str, p: Prog, q: Prog, label: str) -> bool:
        """Records ``p = q`` as a side theorem when the mirror predicts the normaliser proves
        it, plainly or at every input in range."""
        lay_rg = self.last_rg
        if self.holds(p, q):
            plain = True
        elif lay_rg is not None and self.holds_rg(p, q, lay_rg):
            plain = False
        else:
            return False
        if not plain:
            self.side_rgs[len(self.side_obls)] = list(lay_rg or [])
        self.side_obls.append((f"{title}, which gives {label}", p, prog_sym(q) or []))
        return True

    def matrix_powers(
        self,
        node: object,
        a: Prog,
        lay: Layout,
        mat: sympy.Matrix,
        n: int,
        base: str,
        label: str,
    ) -> list[Prog] | None:
        """``[A^0, ..., A^n]`` for the matrix gate ``node``: ``A^0`` and ``A^k``, ``k >= 2``,
        explicit matrices, each ``A^k = A A^(k-1)`` a side theorem; None where one fails."""
        levels = self.levels(lay)
        self.last_rg = [(i, m) for i, m in enumerate(levels)] + [
            (IN + i, m) for i, m in enumerate(levels)
        ]
        out = [self.matrix_leaf(node, lay, sympy.eye(mat.rows), "id"), a]
        pw = mat
        for k in range(2, n + 1):
            pw = (mat * pw).applyfunc(sympy.expand)
            leaf = self.matrix_leaf(node, lay, pw, f"pow{k}")
            prod = Prog("app", (levels, a, out[-1]))
            if not self.side_holds(f"{base}^{k} = {base} {base}^{k - 1}", prod, leaf, label):
                return None
            out.append(leaf)
        return out[: n + 1]

    def matrix_leaf(self, node: object, lay: Layout, mat: sympy.Matrix, suffix: str) -> Prog:
        """The explicit matrix ``mat`` on the registers of the matrix gate ``node``."""
        from diracula import lang as L

        rows = tuple(tuple(L.Num(mat[r, cc]) for cc in range(mat.cols)) for r in range(mat.rows))
        name = f"{_op_label(node)}_{suffix}"
        tree = GateTree(
            getattr(self.trees.get(_op_label(node)), "slots", ()), L.MatrixNode(rows), name
        )
        prog, out = self.matrix_gate(name, tree, lay)
        self.match(out, lay)
        return prog

    def matrix_ident(self, node: object, lay: Layout, size: int) -> Prog:
        """The identity on the registers of the matrix gate ``node`` as an explicit matrix."""
        from diracula import lang as L

        rows = tuple(
            tuple(L.Num(sympy.Integer(1 if r == c else 0)) for c in range(size))
            for r in range(size)
        )
        name = f"{_op_label(node)}_id"
        tree = GateTree(
            getattr(self.trees.get(_op_label(node)), "slots", ()), L.MatrixNode(rows), name
        )
        prog, out = self.matrix_gate(name, tree, lay)
        self.match(out, lay)
        return prog

    def gate_matrix(self, node: object) -> sympy.Matrix | None:
        """The matrix of an operator given by a matrix of concrete size, or None."""
        from diracula import lang as L
        from diracula import pathsum as P

        if "value" not in self.hooks:
            return None
        try:
            g = self.engine("value", node)
        except (L.LangError, CertifyError, ValueError, TypeError, AttributeError):
            return None
        matrix = getattr(g, "matrix", None) if isinstance(g, P.Gate) else None
        return None if matrix is None else sympy.Matrix(matrix())

    def local_exp(self, c: sympy.Expr, node: object, lay: Layout, label: str) -> Prog | None:
        """``exp(c sum_{j<n} I^@j @ G @ I^@(n-1-j))`` on one register of ``n`` qubits, ``G``
        diagonal with values ``l0, l1`` (a side obligation), as the kernel
        ``[o = x] e^(c (l0 (n - pop(o)) + l1 pop(o)))``; None for another operator."""
        from diracula import lang as L

        if not (isinstance(node, L.SumNode) and len(lay[0]) == 1 and lay[1][0] == 2):
            return None
        w = lay[0][0]
        lo = self.reader.scalar(node.lo, {})
        hi = self.reader.scalar(node.hi, {}) + (1 if node.inclusive else 0)
        if lo != 0 or sympy.expand(hi - w) != 0 or w.is_Integer:
            return None
        fs = self.factors(node.body)
        j = sympy.Symbol(node.var, integer=True)
        if len(fs) != 3:
            return None

        def ident_power(f: object, k: sympy.Expr) -> bool:
            if not (isinstance(f, L.Bin) and f.op == "^@"):
                return False
            if not (isinstance(f.left, L.Name) and f.left.id == "I"):
                return False
            saved = self.reader.values
            self.reader.values = {**saved, node.var: j}
            try:
                cnt = self.reader.scalar(f.right, {})
            finally:
                self.reader.values = saved
            return bool(sympy.expand(cnt - k) == 0)

        if not (ident_power(fs[0], j) and ident_power(fs[2], w - 1 - j)):
            return None
        vals = self.qubit_diagonal(fs[1])
        if vals is None:
            return None
        o = sympy.Dummy("o", integer=True)
        n_lev = sympy.Integer(2) ** w
        self.vs.ids[o] = 0
        self.vs.ranges[0] = n_lev
        amp = sympy.exp(sympy.expand(c * (vals[0] * (w - P_pop(o)) + vals[1] * P_pop(o))))
        lv = self.levels(lay)[0]
        dels = [(lv, Y.ip_sub(Y.ip_v(0), Y.ip_v(IN)))]
        terms: list[ATm] = []
        for cm, d2, phs, aps in self.vs.amp(amp):
            facs = dels + list(d2)
            terms.append(
                (cm, (), term_atoms(self.vs, facs + list(phs)), tuple(facs), tuple(phs), aps)
            )
        return Prog("leaf", (terms,))

    def shift_exp(self, c: sympy.Expr, node: object, lay: Layout, label: str) -> Prog | None:
        """``exp(c A)`` of a gate ``A |y>_d = |(y + s) % d>_d``, ``s = ±1``, as
        ``sum_k e^(c w^(-k s)) E_k``, ``E_k = (1/d) w^(k (o - x))``; the side theorems
        ``A = sum_k w^(-k s) E_k``, ``sum_k E_k = I`` and ``E_k E_l = [k = l] E_k``."""
        from diracula import lang as L

        if not (isinstance(node, L.Name) and node.id in self.trees and len(lay[0]) == 1):
            return None
        tree = self.trees[node.id]
        if len(tree.slots) != 1 or lay[0][0] != 1:
            return None
        d = lay[1][0]
        q = tree.slots[0][0]
        y = sympy.Dummy(q, integer=True)
        try:
            k = self.reader.eval(tree.body, {q: Slot(y, sympy.Integer(1), d)})
        except CertifyError:
            return None
        if not (isinstance(k, Ket) and len(k.terms) == 1 and not k.terms[0][1]):
            return None
        amp, _, kets = k.terms[0]
        if amp != 1 or len(kets) != 1:
            return None
        v = kets[0]
        if isinstance(v, sympy.Mod) and sympy.expand(v.args[1] - d) == 0:
            v = v.args[0]
        sh = sympy.expand(v - y)
        if sh not in (1, -1):
            return None
        s = int(sh)
        a, out = self.op(node, lay)
        self.match(out, lay)
        dm = self.vs.dmon(d)
        lv = self.levels(lay)[0]
        ksym = sympy.Dummy("k", integer=True)
        kid = self.vs.bound(ksym, d)
        oi = Y.ip_sub(Y.ip_v(0), Y.ip_v(IN))
        rd = Y.rt_d(dm, -2)

        def proj(kv: int, extra: Y.IPoly = ()) -> Y.Fac:
            return (dm, Y.ip_add(Y.ip_mul(Y.ip_v(kv), oi), extra))

        spec = (rd, ((kid, dm),), (), (), (proj(kid, Y.ip_smul(-s, Y.ip_v(kid))),), ())
        res = (rd, ((kid, dm),), (), (), (proj(kid),), ())
        k1, l1 = self.low_var(), self.low_var()
        e_k = Prog("leaf", ([(rd, (), (), (), (proj(k1),), ())],))
        e_l = Prog("leaf", ([(rd, (), (), (), (proj(l1),), ())],))
        e_kl = Prog(
            "leaf", ([(rd, (), (), ((lv, Y.ip_sub(Y.ip_v(k1), Y.ip_v(l1))),), (proj(k1),), ())],)
        )
        obls = [
            (f"{node.id} = sum_k w^(-k s) E_k", a, Prog("leaf", ([spec],))),
            ("sum_k E_k = I", Prog("leaf", ([res],)), self.ident(lay)),
            ("E_k E_l = [k = l] E_k", Prog("app", (self.levels(lay), e_k, e_l)), e_kl),
        ]
        for title, p, r in obls:
            if not self.holds(p, r):
                raise CertifyError("{}: the spectral form of {} ({})", label, node.id, title)
        for title, p, r in obls:
            self.side_obls.append((f"{title}, which gives {label}", p, prog_sym(r) or []))
        arg = sympy.expand(c * sympy.exp(-2 * sympy.pi * sympy.I * ksym * s / d))
        fi = self.vs.cfunc(arg, ksym)
        term = (rd, ((kid, dm),), (), (), (proj(kid),), ((FB + 2 * fi, Y.ip_v(kid), ()),))
        return Prog("leaf", ([term],))

    def qubit_diagonal(self, node: object) -> list[sympy.Expr] | None:
        """The values ``a(0), a(1)`` of a one-qubit gate defined as ``|y> -> a(y) |y>``."""
        from diracula import lang as L

        if not (isinstance(node, L.Name) and node.id in self.trees):
            return None
        tree = self.trees[node.id]
        if len(tree.slots) != 1:
            return None
        q, want = tree.slots[0]
        if want is not None and sympy.expand(self.reader.scalar(self.parse(want), {}) - 2) != 0:
            return None
        vals = []
        for v in (0, 1):
            k = self.reader.eval(tree.body, {q: Slot(sympy.Integer(v), sympy.Integer(1), 2)})
            if not (isinstance(k, Ket) and len(k.terms) == 1 and not k.terms[0][1]):
                return None
            amp, _, kets = k.terms[0]
            if len(kets) != 1 or sympy.expand(sympy.Mod(kets[0], 2) - v) != 0:
                return None
            vals.append(sympy.sympify(amp))
        return vals

    def diag_leaf(self, values: Sequence[sympy.Expr], lay: Layout) -> Prog:
        """The kernel ``sum_v values[v] [o = v][x = v]`` on one register."""
        lv = self.levels(lay)[0]
        terms: list[ATm] = []
        for v, val in enumerate(values):
            dels = [(lv, Y.ip_sub(Y.ip_v(0), Y.ip_c(v))), (lv, Y.ip_sub(Y.ip_v(IN), Y.ip_c(v)))]
            for cm, d2, phs, aps in self.vs.amp(p_tidy(val)):
                facs = dels + list(d2)
                terms.append(
                    (cm, (), term_atoms(self.vs, facs + list(phs)), tuple(facs), tuple(phs), aps)
                )
        return Prog("leaf", (terms,))

    def diagonal_kernel(self, a_node: object, lay: Layout) -> tuple[list[sympy.Expr], Prog] | None:
        """The diagonal values ``a(v)`` of an operator on one register of at most 4 levels and
        its kernel ``sum_v a(v) [o = v][x = v]``; None for another operator."""
        from diracula import pathsum as P

        if len(lay[0]) != 1 or "value" not in self.hooks:
            return None
        n = sympy.sympify(lay[1][0] ** lay[0][0])
        if not (n.is_Integer and int(n) <= 4):
            return None
        op = self.engine("value", a_node)
        vals = []
        for v in range(int(n)):
            img = P.apply(op, P.basis(sympy.Integer(v), lay[0][0], lay[1][0]))
            if len(img.terms) != 1 or img.terms[0].bound or img.terms[0].kets != (v,):
                return None
            vals.append(img.terms[0].amp)
        return vals, self.diag_leaf(vals, lay)

    def symbolic_count(self, node: object) -> sympy.Expr | None:
        """The exponent of ``A^k`` for a symbolic ``k``, or None."""
        from diracula import lang as L

        if isinstance(node, L.Bin) and node.op == "^" and self.kind(node.left) == "op":
            cnt = self.reader.scalar(node.right, {})
            if not cnt.is_Integer and cnt.is_integer:
                return cnt
        return None

    @_unfolding
    def certify_density(
        self, label: str, node: object, values: Mapping[str, object], value: Any
    ) -> str:
        """The Lean source certifying the printed density matrix of the shown tree ``node``,
        vectorised."""
        self.setup(len(self.log))
        self.reader = Reader(self.parse, values, self.funcs)
        v, lay = self.dens(node)
        self.match(lay, self.mixed_layout(value))
        p = self.declare(("dexpr", label), "shown", f"show({label})", v)
        return self.density_source(label, f"{self.script}_show_{_clean(label)}", p, value)

    @_unfolding
    def certify_dstate(self, name: str, value: Any) -> str:
        """The Lean source certifying the density matrix ``|name>``, vectorised."""
        index = self.last(name)
        self.setup(len(self.log))
        p, _ = self.dens_event(index)
        return self.density_source(f"|{name}>", f"{self.script}_{_clean(name)}", p, value)

    def density_source(self, what: str, thm: str, p: Prog, value: Any) -> str:
        rhs = state_terms(self.vs, value.vec)
        self.check(p, rhs, True)
        head = f"/-- The printed density matrix of {what}, vectorised. -/\n"
        extra = [
            head + f"def printed : List ATm :=\n  {self.text.ex(rhs)}\n",
            *self.hint_decls(),
        ]
        return self.source(
            what, thm, self.lit_stmt(p, "printed"), self.lit_proof(p, "printed", ""), extra, []
        )

    @_unfolding
    def certify_pdist(
        self, name: str, label: str, index: int, values: Mapping[str, object], raw: Any
    ) -> str:
        """The Lean source certifying the distribution of the partial measurement at event
        ``index`` of ``|label>``: each branch's probability is the diagonal of the reduced
        density matrix, the probabilities sum to 1 and ``tr rho = 1``."""
        ev = self.log[index]
        self.setup(index + 1)
        self.reader = Reader(self.parse, ev.values, self.funcs)
        self.upto = index
        rho, lay = self.dens_event(self.previous(label, index))
        k = len(lay[0])
        regs_node, basis = ev.nodes
        regs = self.regs(regs_node, k)
        v = rho
        if basis is not None:
            v = self.conj_by(self.adjoint(self.on_regs(basis, lay, regs), lay), v, lay)
        red, rlay = self.partial(v, lay, regs)
        kk = len(rlay[0])
        self.outcomes(name, raw, rlay)
        decls: list[str] = []
        parts: list[tuple[str, str, str, str]] = []
        total: list[ATm] = []
        for b_i, br in enumerate(raw.branches, 1):
            rg: list[tuple[int, Y.DMon]] = []
            for b in br.free:
                if b.lo != 0:
                    raise CertifyError("a branch index that does not start at 0")
                self.vs.ids.setdefault(b.symbol, PAR + 500 + len(self.vs.ids))
                self.vs.params.append(b.symbol.name)
            q = red
            if len(br.registers) != kk:
                raise CertifyError("a branch whose registers differ from the measured ones")
            for i, val in enumerate(br.registers):
                ip = self.vs.ipoly(sympy.sympify(val))
                q = Prog("sub", (i, ip, Prog("sub", (kk + i, ip, q))))
            prob = self.declare(("pprob", b_i), f"prob_{b_i}", f"branch {b_i}: <k|rho_R|k>", q)
            try:
                shown = scalar_terms(self.vs, br.prob)
            except CertifyError:
                for b in br.free:
                    self.vs.ranges[self.vs.ids[b.symbol]] = b.hi + 1
                shown = scalar_terms(self.vs, br.prob)
            d, pr = self.lit(
                prob,
                shown,
                f"_{b_i}",
                f"The probability of branch {b_i}.",
                rg,
            )
            decls.append(d)
            parts.append(
                (
                    f"branch {b_i} of the measurement of |{label}>: probability {br.prob}",
                    f"{self.script}_{_clean(name)}_branch_{b_i}",
                    self.lit_stmt(prob, f"R_{b_i}", f"_{b_i}"),
                    pr,
                )
            )
            sums = []
            for b in br.free:
                sid = self.vs.bound(sympy.Dummy(b.symbol.name, integer=True), b.hi + 1)
                sums.append((sid, self.vs.dmon(b.hi + 1)))
            for t in scalar_terms(self.vs, br.prob):
                total.append((t[0], tuple(sums) + t[1], t[2], t[3], t[4], t[5]))
        tot = self.declare(
            ("ptotal",),
            "total",
            f"the probabilities of measuring |{label}>",
            Prog("leaf", (total,)),
        )
        d, pr = self.lit(
            tot, scalar_terms(self.vs, sympy.Integer(1)), "_total", "The total probability."
        )
        decls.append(d)
        parts.append(
            (
                "the probabilities sum to 1",
                f"{self.script}_{_clean(name)}_total",
                self.lit_stmt(tot, "R_total"),
                pr,
            )
        )
        tr = self.declare(("ptr",), "trace", f"tr rho of |{label}>", self.diag_sum(rho, lay, k))
        d, pr = self.lit(tr, scalar_terms(self.vs, sympy.Integer(1)), "_norm", "One.")
        decls.append(d)
        parts.append(
            (
                f"tr rho of |{label}> = 1",
                f"{self.script}_{_clean(name)}_norm",
                self.lit_stmt(tr, "R_norm"),
                pr,
            )
        )
        parts.append(self.outcomes(name, raw, rlay))
        first = parts[0]
        return self.source(first[0], first[1], first[2], first[3], decls, parts[1:])

    def low_var(self) -> int:
        """A variable no state or kernel reads, below the parameters: ``LOW + j``."""
        self.lows = getattr(self, "lows", 0) + 1
        return LOW + self.lows

    def vec(self, p: Prog, lay: Layout) -> Prog:
        """The vectorised density matrix ``psi(o) conj(psi(o'))`` of a state program."""
        return Prog("ten", (len(lay[0]), p, Prog("cnj", (p,))))

    def conj_by(self, k_prog: Prog, v: Prog, lay: Layout) -> Prog:
        """``K rho K^dagger`` vectorised: ``rho`` contracted with the kernel ``K (x) conj(K)``."""
        k = len(lay[0])
        levels = self.levels(lay)
        return Prog("app", (levels + levels, Prog("ten", (k, k_prog, Prog("cnj", (k_prog,)))), v))

    def adjoint(self, k_prog: Prog, lay: Layout) -> Prog:
        """The kernel ``conj(K(x, o))``."""
        return Prog("cnj", (Prog("ren", (swap_io(len(lay[0])), k_prog)),))

    @staticmethod
    def mixed_layout(value: Any) -> Layout:
        k = len(value.vec.widths) // 2
        return tuple(value.vec.widths[:k]), tuple(value.vec.dims[:k])

    def mixed_valued(self, node: object) -> bool:
        """Whether ``node`` denotes a density matrix built by a channel, a partial trace or a
        partial measurement."""
        from diracula import lang as L
        from diracula import pathsum as P

        if isinstance(node, L.Braket) and not node.bra:
            name = node.content.strip()
            if not self.is_state(name):
                return False
            return isinstance(self.log[self.previous(name, self.upto)].value, P.Mixed)
        if isinstance(node, L.Call) and node.name in ("tr", "keep") and len(node.args) == 2:
            return True
        if isinstance(node, L.Juxt):
            return self.is_channel(node.left) or self.mixed_valued(node.right)
        return False

    def is_channel(self, node: object) -> bool:
        from diracula import lang as L

        if isinstance(node, L.Name):
            return node.id in self.channels
        if isinstance(node, L.Call):
            return node.name in ("depolarize", "dephase", "amp_damp")
        if isinstance(node, L.Juxt):
            return self.is_channel(node.left) or self.is_channel(node.right)
        return False

    def regs(self, node: object, k: int) -> list[int]:
        from diracula import lang as L

        items = node.items if isinstance(node, L.SetNode) else (node,)
        out = []
        for item in items:
            v = self.reader.scalar(item, {})
            if not (v.is_Integer and 0 <= v < k):
                raise CertifyError("the register position {}", v)
            out.append(int(v))
        return out

    def dens_event(self, index: int) -> tuple[Prog, Layout]:
        """The vectorised density matrix of the state after event ``index``."""
        from diracula import pathsum as P

        ev = self.log[index]
        if not isinstance(ev.value, P.Mixed):
            p, lay = self.state(index)
            return self.vec(p, lay), lay
        key = ("dens", index)
        if key in self.done:
            return self.done[key], self.mixed_layout(ev.value)
        saved = self.upto
        saved_reader = getattr(self, "reader", None)
        self.upto = index
        self.reader = Reader(self.parse, ev.values, self.funcs)
        try:
            if ev.kind == "dapply":
                v, lay = self.dens_event(self.previous(ev.name, index))
                for node in reversed(ev.nodes):
                    v, lay = self.dmap(node, v, lay)
            elif ev.kind == "pmeasure":
                v, lay = self.dens_event(self.previous(ev.name, index))
                v = self.dephase(v, lay, ev.nodes[0], ev.nodes[1])
            elif ev.kind == "dassign":
                v, lay = self.dens(ev.nodes[0])
            else:
                raise CertifyError(
                    ev.source if ev.kind == "opaque" else "an unrecorded density matrix"
                )
        finally:
            self.upto = saved
            if saved_reader is not None:
                self.reader = saved_reader
        self.match(lay, self.mixed_layout(ev.value))
        return self.declare(key, f"rho_{_clean(ev.name)}", ev.source, v), lay

    def dens(self, node: object) -> tuple[Prog, Layout]:
        """A density-valued tree, vectorised."""
        from diracula import lang as L

        if isinstance(node, L.Braket) and not node.bra:
            return self.dens_event(self.previous(node.content.strip(), self.upto))
        if isinstance(node, L.Call) and node.name in ("tr", "keep") and len(node.args) == 2:
            v, lay = self.dens_or_vec(node.args[0])
            k = len(lay[0])
            regs = self.regs(node.args[1], k)
            kept = sorted(regs) if node.name == "keep" else [r for r in range(k) if r not in regs]
            if not kept:
                raise CertifyError("a partial trace over every register")
            return self.partial(v, lay, kept)
        if isinstance(node, L.Juxt):
            v, lay = self.dens_or_vec(node.right)
            return self.dmap(node.left, v, lay)
        raise CertifyError("the density expression {}", type(node).__name__)

    def dens_or_vec(self, node: object) -> tuple[Prog, Layout]:
        if self.mixed_valued(node):
            return self.dens(node)
        p, lay = self.expr(node)
        return self.vec(p, lay), lay

    def partial(self, v: Prog, lay: Layout, kept: Sequence[int]) -> tuple[Prog, Layout]:
        """``tr_R rho`` of the vectorised ``v``, keeping the registers ``kept`` in that order: each
        traced pair read as one summed variable, the kept registers renumbered."""
        k = len(lay[0])
        levels = self.levels(lay)
        q = v
        sums: list[tuple[Y.DMon, int]] = []
        for r in range(k):
            if r in kept:
                continue
            x = self.low_var()
            q = Prog("sub", (r, Y.ip_v(x), Prog("sub", (k + r, Y.ip_v(x), q))))
            sums.append((levels[r], x))
        kk = len(kept)
        pairs = tuple((kept[i], i) for i in range(kk)) + tuple(
            (k + kept[i], kk + i) for i in range(kk)
        )
        pairs = tuple(pr for pr in pairs if pr[0] != pr[1])
        if pairs:
            q = Prog("ren", (pairs, q))
        for lv, x in reversed(sums):
            q = Prog("sum", (lv, x, q))
        return q, (tuple(lay[0][r] for r in kept), tuple(lay[1][r] for r in kept))

    def diag_sum(self, q: Prog, lay: Layout, second: int) -> Prog:
        """``sum_x q`` with output register ``i`` and register ``second + i`` read as one summed
        variable each."""
        levels = self.levels(lay)
        sums: list[tuple[Y.DMon, int]] = []
        for i in range(len(lay[0])):
            x = self.low_var()
            q = Prog("sub", (i, Y.ip_v(x), Prog("sub", (second + i, Y.ip_v(x), q))))
            sums.append((levels[i], x))
        for lv, x in reversed(sums):
            q = Prog("sum", (lv, x, q))
        return q

    def on_regs(self, node: object, lay: Layout, regs: Sequence[int]) -> Prog:
        """The kernel of the operator ``node`` on the consecutive registers ``regs``, the
        identity on the others."""
        k = len(lay[0])
        lo, hi = min(regs), max(regs) + 1
        if sorted(regs) != list(range(lo, hi)):
            raise CertifyError("a measurement basis on registers that are not consecutive")
        mid = (lay[0][lo:hi], lay[1][lo:hi])
        q, out = self.op(node, mid)
        self.match(out, mid)
        if hi < k:
            q = Prog("ten", (hi - lo, q, self.ident((lay[0][hi:], lay[1][hi:]))))
        if lo > 0:
            q = Prog("ten", (lo, self.ident((lay[0][:lo], lay[1][:lo])), q))
        return q

    def dephase(self, v: Prog, lay: Layout, regs_node: object, basis: object) -> Prog:
        """``sum_k P_k rho P_k``, ``P_k = B|k><k|B^dagger`` on the registers ``regs_node``."""
        k = len(lay[0])
        regs = self.regs(regs_node, k)
        levels = self.levels(lay)
        b = None
        if basis is not None:
            b = self.on_regs(basis, lay, regs)
            v = self.conj_by(self.adjoint(b, lay), v, lay)
        dels = tuple((levels[r], Y.ip_sub(Y.ip_v(r), Y.ip_v(k + r))) for r in regs)
        v = Prog("mul", (Prog("leaf", ([(Y.of_q(1), (), (), dels, (), ())],)), v))
        if b is not None:
            v = self.conj_by(b, v, lay)
        return v

    def dmap(self, node: object, v: Prog, lay: Layout) -> tuple[Prog, Layout]:
        """A channel or an operator applied to the vectorised ``v``."""
        from diracula import lang as L

        if isinstance(node, L.Juxt) and self.is_channel(node):
            v, lay = self.dmap(node.right, v, lay)
            return self.dmap(node.left, v, lay)
        if isinstance(node, L.Name) and node.id in self.channels:
            self.no_capture(node.id, self.channels[node.id])
            self.trace_preserving(node.id, self.channels[node.id], lay)
            return self.kraus(self.channels[node.id], v, lay), lay
        if isinstance(node, L.Call) and node.name in ("depolarize", "dephase", "amp_damp"):
            tree = self.builtin_kraus(node, lay)
            self.trace_preserving(node.name, tree, lay)
            return self.kraus(tree, v, lay), lay
        kq, kout = self.op(node, lay)
        self.match(kout, lay)
        return self.conj_by(kq, v, lay), lay

    def builtin_kraus(self, node: Any, lay: Layout) -> object:
        """The Kraus operators of a built-in channel as a tree, for a concrete parameter."""
        par = self.reader.scalar(node.args[0], {})
        if par.free_symbols and not (isinstance(par, sympy.Symbol) and par in self.vs.unit_params):
            raise CertifyError(
                "{}({}): the Kraus amplitude sqrt(1 - {}) of a parameter not assumed in 0..1",
                node.name,
                par,
                par,
            )
        if len(lay[0]) != 1:
            raise CertifyError("{} on several registers", node.name)
        for x in (par * lay[1][0] ** lay[0][0]).free_symbols:
            if x.name in ("a", "b", "j", "k", "x") or self.reader.values.get(x.name) != x:
                raise CertifyError("{} over the symbol {}", node.name, x)
        d = f"({sympy.sstr(lay[1][0] ** lay[0][0])})"
        q = f"({sympy.sstr(par)})"
        if node.name == "depolarize":
            dim = sympy.sstr(lay[1][0])
            body = self.parse(f"e^(2*pi*i*b*x/{d}) |(x + a) % {d}>_{d}")
            self.trees = {**self.trees, "_pauli": GateTree((("x", dim),), body, "X^a Z^b")}
            text = (
                f"{{sqrt(1 - {q}) I, sum(a in 0..{d}){{ sum(b in 0..{d}){{ "
                f"sqrt({q})/{d} _pauli }} }} }}"
            )
        elif node.name == "dephase":
            text = f"{{sqrt(1 - {q}) I, sum(k in 0..{d}){{ sqrt({q}) |k>_{d}<k|_{d} }}}}"
        else:
            text = (
                f"{{sqrt(1 - {q}) I + (1 - sqrt(1 - {q})) |0>_{d}<0|_{d}, "
                f"sum(j in 0..{d} - 1){{ sqrt({q}) |0>_{d}<j + 1|_{d} }}}}"
            )
        return self.parse(text)

    def trace_preserving(self, name: str, tree: object, lay: Layout) -> None:
        """The theorem ``sum_k K_k^dagger K_k = I`` of a channel, as a side obligation when the
        mirror predicts its proof."""
        try:
            tp = self.kraus_tp(tree, lay)
        except CertifyError:
            return
        for unit in (self.ident(lay), self.concrete_ident(lay)):
            if unit is not None and self.holds(tp, unit):
                rhs = prog_sym(unit, self.floors(), self.vs.pw) or []
                self.side_obls.append((f"the channel {name} is trace preserving", tp, rhs))
                return

    def kraus_tp(self, node: object, lay: Layout) -> Prog:
        """``sum_k K_k^dagger K_k`` over the Kraus operators of the tree ``node``."""
        from diracula import lang as L

        if isinstance(node, L.Call) and node.name in ("depolarize", "dephase", "amp_damp"):
            return self.kraus_tp(self.builtin_kraus(node, lay), lay)
        if isinstance(node, L.Name) and node.id in self.channels:
            return self.kraus_tp(self.channels[node.id], lay)
        if isinstance(node, L.SetNode):
            parts = [self.kraus_tp(item, lay) for item in node.items]
            out = parts[0]
            for q in parts[1:]:
                out = Prog("add", (out, q))
            return out
        if isinstance(node, L.SumNode):
            lo = self.reader.scalar(node.lo, {})
            hi = self.reader.scalar(node.hi, {}) + (1 if node.inclusive else 0)
            if lo != 0:
                raise CertifyError("a Kraus family that does not start at 0")
            sym = sympy.Dummy(node.var, integer=True)
            x = self.low_var()
            self.vs.ids[sym] = x
            self.vs.ranges[x] = hi
            saved = self.reader.values
            self.reader.values = {**saved, node.var: sym}
            try:
                body = self.kraus_tp(node.body, lay)
            finally:
                self.reader.values = saved
            return Prog("sum", (self.vs.dmon(hi), x, body))
        kq, kout = self.op(node, lay)
        self.match(kout, lay)
        return Prog("app", (self.levels(lay), self.adjoint(kq, lay), kq))

    def kraus(self, node: object, v: Prog, lay: Layout) -> Prog:
        """``sum_k K_k rho K_k^dagger`` over the Kraus operators of the tree ``node``."""
        from diracula import lang as L

        if isinstance(node, L.Call) and node.name in ("depolarize", "dephase", "amp_damp"):
            return self.kraus(self.builtin_kraus(node, lay), v, lay)
        if isinstance(node, L.Name) and node.id in self.channels:
            return self.kraus(self.channels[node.id], v, lay)
        if isinstance(node, L.SetNode):
            parts = [self.kraus(item, v, lay) for item in node.items]
            out = parts[0]
            for q in parts[1:]:
                out = Prog("add", (out, q))
            return out
        if isinstance(node, L.SumNode):
            lo = self.reader.scalar(node.lo, {})
            hi = self.reader.scalar(node.hi, {}) + (1 if node.inclusive else 0)
            if lo != 0:
                raise CertifyError("a Kraus family that does not start at 0")
            sym = sympy.Dummy(node.var, integer=True)
            x = self.low_var()
            self.vs.ids[sym] = x
            self.vs.ranges[x] = hi
            saved = self.reader.values
            self.reader.values = {**saved, node.var: sym}
            try:
                body = self.kraus(node.body, v, lay)
            finally:
                self.reader.values = saved
            return Prog("sum", (self.vs.dmon(hi), x, body))
        kq, kout = self.op(node, lay)
        self.match(kout, lay)
        return self.conj_by(kq, v, lay)

    def op_trace(self, q: Prog, lay: Layout) -> Prog:
        """``sum_x A(x, x)`` of an operator kernel."""
        return self.diag_sum(q, lay, IN)

    def inverse(self, node: object, lay: Layout, label: str) -> Prog:
        """The inverse of an operator ``U``: its adjoint when ``U^dagger U = I``, else the
        transpose of a monomial kernel with its coefficient inverted, else the exact inverse of
        an explicit matrix; ``V U = I`` is a side obligation."""
        q, out = self.op(node, lay)
        self.match(out, lay)
        ident = self.ident(lay)
        levels = self.levels(lay)
        title = f"{label}^-1 {label} = I"
        cands: list[tuple[str, Callable[[], Prog | None]]] = [
            ("its adjoint", lambda: self.adjoint(q, lay))
        ]
        cands.append(
            (
                "the transpose of its kernel, coefficients inverted",
                lambda: self.monomial_inverse(q, lay),
            )
        )
        cands.append(("the inverse of its matrix", lambda: self.matrix_inverse(node, lay)))
        for how, make in cands:
            try:
                v = make()
            except CertifyError:
                continue
            if v is None:
                continue
            left = Prog("app", (levels, v, q))
            for unit in (ident, self.concrete_ident(lay)):
                if unit is not None and self.holds(left, unit):
                    rhs = prog_sym(unit, self.floors(), self.vs.pw) or []
                    self.side_obls.append((f"{title}: the inverse of {label} is {how}", left, rhs))
                    return v
        raise CertifyError("the inverse of {}: no certified left inverse", label)

    def concrete_ident(self, lay: Layout) -> Prog | None:
        """``sum_v [o = v][x = v]`` on one register of at most 16 levels."""
        if len(lay[0]) != 1:
            return None
        n = sympy.sympify(lay[1][0] ** lay[0][0])
        if not (n.is_Integer and int(n) <= 16):
            return None
        return self.diag_leaf([sympy.Integer(1)] * int(n), lay)

    def monomial_inverse(self, q: Prog, lay: Layout) -> Prog | None:
        """``V(o, x) = [x = g(o)] / c(o)`` for the kernel ``U(o, x) = c(x) [o = g(x)]``."""
        e = prog_sym(q, self.floors(), self.vs.pw)
        if e is None or len(e) != 1 or e[0][1]:
            return None
        t = e[0]
        cm = cm_inverse(t[0])
        if cm is None:
            return None
        phs = tuple((dm, Y.ip_smul(-1, poly)) for dm, poly in t[4])
        leaf = Prog("leaf", ([(cm, t[1], t[2], t[3], phs, t[5])],))
        return Prog("ren", (swap_io(len(lay[0])), leaf))

    def matrix_inverse(self, node: object, lay: Layout) -> Prog | None:
        """The kernel of the exact inverse of a gate given by a matrix of concrete size."""
        from diracula import lang as L

        if "value" not in self.hooks:
            return None
        g = self.engine("value", node)
        if getattr(g, "matrix", None) is None:
            return None
        m = sympy.Matrix(g.matrix())
        det = p_tidy(m.det())
        if det == 0:
            return None
        inv = (m.adjugate() / det).applyfunc(p_tidy)
        rows = tuple(tuple(L.Num(inv[r, c]) for c in range(inv.cols)) for r in range(inv.rows))
        name = f"{_op_label(node)}_inv"
        tree = GateTree(
            getattr(self.trees.get(_op_label(node)), "slots", ()), L.MatrixNode(rows), name
        )
        prog, out = self.matrix_gate(name, tree, lay)
        self.match(out, lay)
        return prog

    def op_power_loop(self, op_node: object, cnt: sympy.Expr, lay: Layout) -> Prog:
        """``A^k`` for a symbolic ``k`` as the loop of ``k`` steps of ``A`` from the identity
        kernel, its invariant the engine's ``A^J`` on a basis ket of the input variables."""
        from diracula import pathsum as P

        xs = [sympy.Dummy(f"x{i}", integer=True, nonnegative=True) for i in range(len(lay[0]))]
        for i, x in enumerate(xs):
            self.vs.ids[x] = IN + i
            self.vs.ranges[IN + i] = lay[1][i] ** lay[0][i]
        ranges = {x: (sympy.S.Zero, d**w - 1) for x, w, d in zip(xs, lay[0], lay[1], strict=True)}
        with P.ranged(ranges):
            probe = P.basis_kets(xs, list(lay[0]), list(lay[1]))
            return self.power_loop(op_node, cnt, self.ident(lay), lay, probe)

    def power_loop(
        self, op_node: object, cnt: sympy.Expr, init: Prog, lay: Layout, init_value: Any
    ) -> Prog:
        """``A^k |s>`` for a symbolic ``k`` as the loop of ``k`` steps of ``A`` from ``|s>``, its
        invariant the engine's ``A^J |s>``."""
        step, out = self.op(op_node, lay)
        self.match(out, lay)
        if "power" not in self.hooks:
            raise CertifyError("a symbolic power without the engine's iterate")
        j_sym = sympy.Symbol(f"J{len(self.vs.loops)}", integer=True, nonnegative=True)
        try:
            inv = self.engine("power", op_node, j_sym, init_value)
        except Exception as exc:
            raise CertifyError("the power has no closed-form iterate: {}", exc) from exc
        self.vs.loops.append(j_sym)
        j = self.vs.var(j_sym)
        inv_terms = state_terms(self.vs, self.reduced_params(inv, j_sym))
        k0: list[tuple[ATm, int, int]] = []
        k1: list[tuple[ATm, int, int]] = []
        if any(a[0] >= GB for t in inv_terms for a in t[5]):
            k0, k1 = self.loop_cofactors(self.levels(lay), j, step, init, inv_terms)
        return Prog(
            "loop",
            (
                self.levels(lay),
                j,
                0,
                self.vs.loop_count(cnt),
                step,
                init,
                inv_terms,
                tuple(k0),
                tuple(k1),
            ),
        )

    def loop_cofactors(
        self, levels: Any, j: int, step: Prog, init: Prog, inv: list[ATm]
    ) -> tuple[list[tuple[ATm, int, int]], list[tuple[ATm, int, int]]]:
        """The relation cofactors of the two checks of a loop from ``J = 0``."""
        fl, pw = self.floors(), self.vs.pw
        x0, y0 = prog_sym(step, fl, pw), prog_sym(init, fl, pw)
        if x0 is None or y0 is None:
            raise CertifyError("a loop step or start without an expression")
        v0, v1 = Y.ip_c(0), Y.ip_add(Y.ip_v(j), Y.ip_c(1))
        e0 = list(y0) + Z.ax_neg([t_sub(j, v0, t) for t in inv])
        e1 = app_sym(levels, apart(fresh(x0, inv), x0), inv)
        if e1 is None:
            raise CertifyError("a loop step that does not apply to the invariant")
        e1 = e1 + Z.ax_neg(j_pass(0, j, [t_sub(j, v1, t) for t in inv]))
        k0, k1 = rel_cofactors(fl, pw, e0), rel_cofactors(fl, pw, e1)
        if k0 is None or k1 is None:
            raise CertifyError("the invariant's angle relations have no cofactors")
        self.note_floors()
        return k0, k1

    def anchor(self, base: Any, k: Any) -> None:
        """Lowers the anchor offset of ``base^(n + c)`` for an exponent ``k = n + c``."""
        k = sympy.sympify(k)
        if base is None or len(k.free_symbols) != 1:
            return
        (n,) = k.free_symbols
        p = k.as_poly(n)
        if p is None or p.degree() != 1 or not all(x.is_Integer for x in p.all_coeffs()):
            return
        a, b = (int(x) for x in p.all_coeffs())
        if a == 1 and b < self.vs.anchors.get((base, n), 0):
            self.vs.anchors[(base, n)] = b

    def setup(self, upto: int) -> None:
        self.upto = upto
        facts = [*self.assumptions, *self.real_facts]
        self.assumptions = [a for a in facts if all(x.is_integer for x in a.free_symbols)]
        self.real_facts = [a for a in facts if a not in self.assumptions]
        self.vs.unit_params = self.unit_ranged()
        self.vs.limits = self.bounded()
        for x in {y for a in self.assumptions for y in a.free_symbols}:
            low = self.width_low(cast(sympy.Symbol, x))
            if low is not None:
                self.vs.width_lows[cast(sympy.Symbol, x)] = low
        for ev in self.log:
            if isinstance(ev.value, State):
                for w, d in zip(ev.value.widths, ev.value.dims, strict=True):
                    if w is not None:
                        self.anchor(d, w)
                    if d is not None:
                        for f in sympy.preorder_traversal(sympy.sympify(d)):
                            if isinstance(f, sympy.Pow):
                                self.anchor(f.base, f.exp)
        self.vs.divs = []
        for a in self.assumptions:
            if isinstance(a, sympy.Eq) and a.rhs == 0 and isinstance(a.lhs, sympy.Mod):
                self.vs.divs.append((a.lhs.args[0], a.lhs.args[1]))
        for ev in self.log[:upto]:
            if isinstance(ev.value, State):
                for d in ev.value.dims:
                    ex: set[sympy.Basic] = set()
                    for f in sympy.preorder_traversal(sympy.sympify(d)) if d is not None else ():
                        if isinstance(f, sympy.Pow):
                            ex |= f.exp.free_symbols
                    for s in sympy.sympify(d).free_symbols if d is not None else ():
                        if s in ex:
                            if s not in self.vs.widths:
                                self.vs.widths.append(s)
                        else:
                            self.vs.dim(s)
                for w in ev.value.widths:
                    for s in sympy.sympify(w).free_symbols if w is not None else ():
                        if s not in self.vs.widths:
                            self.vs.widths.append(s)

    def bounded(self) -> dict[sympy.Symbol, sympy.Expr]:
        """The greatest value of each nonnegative integer parameter an assumption bounds."""
        out: dict[sympy.Symbol, sympy.Expr] = {}
        facts = [a for f in self.assumptions for a in (f.args if isinstance(f, sympy.And) else [f])]
        for f in facts:
            if not isinstance(
                f,
                (sympy.StrictLessThan, sympy.LessThan, sympy.StrictGreaterThan, sympy.GreaterThan),
            ):
                continue
            x, top = f.lts, f.gts
            if isinstance(x, sympy.Symbol) and x.is_integer and x.is_nonnegative and x not in out:
                strict = isinstance(f, (sympy.StrictLessThan, sympy.StrictGreaterThan))
                out[x] = top - 1 if strict else top
        return out

    def last(self, name: str) -> int:
        for k in range(len(self.log) - 1, -1, -1):
            if self.log[k].name == name:
                return k
        raise CertifyError("|{}> has no recorded definition", name)

    def floors(self) -> list[int]:
        wide = self.vs.needs_width
        return [
            max(
                self.vs.needs.get(s, 0),
                (
                    2
                    if (wide and isinstance(self.vs.powers[s][1], sympy.Symbol))
                    or self.offset_low(self.vs.powers[s][1]) is not None
                    else 0
                )
                if s in self.vs.powers
                else (1 if s in self.vs.size_dims.values() else self.vs.dim_low(s)),
            )
            for s in self.vs.dsyms
        ]

    def note_floors(self) -> None:
        """Records the floors a finished check used."""
        for s, k in zip(self.vs.dsyms, self.floors(), strict=True):
            self.floor_seen.setdefault(s, set()).add(k)

    def width_floor(self, n: sympy.Symbol) -> int:
        """The least width ``n`` at which every power ``b^n`` reaches the floor conditions need."""
        out = 1
        for a, (base, k) in self.vs.powers.items():
            if k == n:
                b = int(base) if base.is_Integer else 2
                while b**out < self.vs.needs.get(a, 0):
                    out += 1
        return out

    def unit_ranged(self) -> set[sympy.Symbol]:
        """The real parameters assumed at least 0 and at most 1."""
        lo: set[sympy.Symbol] = set()
        hi: set[sympy.Symbol] = set()
        for fact in (*self.assumptions, *self.real_facts):
            for rel in (fact, getattr(fact, "reversed", fact)):
                x = getattr(rel, "lhs", None)
                if not (isinstance(x, sympy.Symbol) and x.is_real and not x.is_integer):
                    continue
                if isinstance(rel, sympy.GreaterThan) and rel.rhs == 0:
                    lo.add(x)
                if isinstance(rel, sympy.LessThan) and rel.rhs == 1:
                    hi.add(x)
        return lo & hi

    def width_low(self, n: sympy.Symbol) -> int | None:
        """The greatest lower bound ``L`` of the width ``n`` an assumption states, or None."""
        best = None
        for fact in self.assumptions:
            for rel in (fact, getattr(fact, "reversed", fact)):
                if isinstance(rel, (sympy.GreaterThan, sympy.StrictGreaterThan)) and rel.lhs == n:
                    b = rel.rhs
                    if b.is_Integer:
                        lo = int(b) + (1 if isinstance(rel, sympy.StrictGreaterThan) else 0)
                        best = lo if best is None else max(best, lo)
        return best

    def offset_low(self, e: sympy.Expr) -> tuple[sympy.Symbol, int] | None:
        """``(n, L)`` for an exponent ``n + c``, ``c < 0``, of a width ``n`` assumed at least
        ``L`` with ``L + c >= 1``; None otherwise."""
        e = sympy.sympify(e)
        if isinstance(e, sympy.Symbol) or len(e.free_symbols) != 1:
            return None
        (n,) = e.free_symbols
        c = sympy.expand(e - n)
        if not (c.is_Integer and c < 0 and n in self.vs.widths):
            return None
        lo = self.width_low(n)
        if lo is None or lo + int(c) < 1:
            return None
        return n, lo

    def wl(self) -> list[tuple[int, Y.DMon, Y.DMon]]:
        """The width links: ``(ν k, d, N)`` for each power ``N = d^n`` whose width ``n`` is the
        parameter ``ν k`` (a loop count)."""
        out = []
        for a, (base, n) in self.vs.powers.items():
            if isinstance(n, sympy.Symbol) and n.name in self.vs.params:
                out.append(
                    (PAR + self.vs.params.index(n.name), self.vs.dmon(base), self.vs.dmon(a))
                )
        return out

    def dv(self) -> list[tuple[Y.DMon, Y.DMon]]:
        """``(D1, D2)`` for each assumption ``D2 % D1 == 0`` between dimension monomials."""
        out = []
        for a, b in self.vs.divs:
            try:
                out.append((self.vs.dmon(b), self.vs.dmon(a)))
            except CertifyError:
                continue
        return out

    def ctx(self) -> Z.Ctx:
        """The context of the closing pass: the width links and divisibilities."""
        return ((), tuple(self.wl()), tuple(self.dv()))

    def shrink(self, p: Prog, top: bool = False) -> tuple[Prog, str | None]:
        """``p`` with every part read as its normal form where that halves its terms, and the
        proof that the values agree."""
        if p.kind in ("leaf", "loop") or counts(p):
            return p, None
        if id(p) in self.shrunk:
            return self.shrunk[id(p)][1:]
        got = {i: self.shrink(q) for i, q in enumerate(p.args) if isinstance(q, Prog)}
        out: Prog = p
        proof: str | None = None
        if any(pr is not None for _, pr in got.values()):
            out = Prog(p.kind, tuple(got[i][0] if i in got else q for i, q in enumerate(p.args)))
            subs = " ".join("rfl" if pr is None else f"({pr})" for _, pr in got.values())
            proof = f"DiracULA.LRed.{p.kind}_eq {subs}"
        fl, pw = self.floors(), self.vs.pw
        e = None if top else prog_sym(out, fl, pw)
        if e is not None and len(e) >= SHORT:
            nf = Z.nf_a(fl, pw, e)
            if nf and 2 * len(nf) <= len(e):
                k = len(self.reductions) + 1
                whole = p
                if p.name is None:
                    whole = self.declare(("piece", k), f"piece_{k}", "a part of the program", p)
                src = whole
                if proof is not None:
                    src = self.declare(
                        ("part", k), f"part_{k}", f"{whole.name} with reduced parts", out
                    )
                red = self.declare(
                    ("reduced", k),
                    f"reduced_{k}",
                    f"the normal form of {whole.name}",
                    Prog("leaf", (list(nf),)),
                )
                ns = [Z.norm_a(fl, pw, Z.AROUNDS, t) for t in e + Z.ax_neg(nf)]
                self.reductions.append((whole, src, red, proof, list(nf), e, ns))
                out, proof = red, f"RED{k}⟨⟩"
        self.shrunk[id(p)] = (p, out, proof)
        return out, proof

    def close_rep(
        self, p: Prog, rhs: Sequence[ATm], rg: Sequence[tuple[int, Y.DMon]]
    ) -> tuple[list[ATm], list[Any], list[Any]] | None:
        """The hints of a closing check by the rules of repeated digits and powers."""
        fl, pw = self.floors(), self.vs.pw
        e = None if counts(p) else prog_sym(p, fl, pw)
        if e is None:
            return None
        d = [Z.rg_t(rg, t) for t in e + Z.ax_neg(rhs)]
        mid = Z.rep_a(pw, self.wd(), REP, Z.nf_a(fl, pw, d))
        if Z.nf_a(fl, pw, mid):
            return None
        return (
            e,
            [Z.norm_a(fl, pw, Z.AROUNDS, t) for t in d],
            [Z.norm_a(fl, pw, Z.AROUNDS, t) for t in mid],
        )

    def close_loc(self, p: Prog, rhs: Sequence[ATm]) -> tuple[list[ATm], list[Any], Local] | None:
        """The hints of a closing check by the functions of one digit of the terms."""
        fl, pw, vs = self.floors(), self.vs.pw, self.vs
        e = None if counts(p) else prog_sym(p, fl, pw)
        if e is None:
            return None
        d0 = e + Z.ax_neg(rhs)
        nf = Z.nf_a(fl, pw, d0)
        orders = [b[0] for b in vs.bases.values()]
        orders += [f[0][0] for t in nf for f in t[4] if f[0][0] and not f[0][1]]
        m = math.lcm(2, *orders)
        bases = [
            b
            for k, c in enumerate(vs.catoms)
            if c in vs.bases
            for b in ((2 * k, *self.lifted(c, m)), (2 * k + 1, *self.lifted(c, m, True)))
        ]
        for base, big in pw:
            if base[1] or big[0] != 1 or sum(big[1]) != 1:
                continue
            ix = len(big[1]) - 1
            got = Z.local_zero(m, base[0], ix, bases, nf)
            if got is not None:
                ns = [Z.norm_a(fl, pw, Z.AROUNDS, t) for t in d0]
                return e, ns, (m, base[0], big, *got)
        return None

    def lifted(self, c: sympy.Symbol, m: int, conj: bool = False) -> tuple[Z.Cyc, Z.Cyc]:
        """The value and the inverse of a cyclotomic atom, or of its conjugate, by ``ω_m``."""
        r, a, b = self.vs.bases[c]
        sg = -(m // r) if conj else m // r
        return {j * sg % m: q for j, q in a.items()}, {j * sg % m: q for j, q in b.items()}

    def wd(self) -> list[Z.Width]:
        """``(d, N, D)`` for each power ``N = d^n`` whose width ``n`` is the dimension ``D``."""
        vs = self.vs
        return [
            (vs.dmon(b), vs.dmon(a), vs.dmon(vs.size_dims[n]))
            for a, (b, n) in vs.powers.items()
            if n in vs.size_dims
        ]

    def close_far(self, p: Prog, rhs: Sequence[ATm], rg: Sequence[tuple[int, Y.DMon]]) -> bool:
        """Whether the rules of repeated digits or the functions of one digit close the check;
        sets its hints."""
        for r in ((), tuple(rg)) if rg else ((),):
            got = self.close_rep(p, rhs, r)
            if got is not None:
                self.sym, self.nfs, self.nfs2 = got
                self.ctx_used, self.rounds, self.rep_rg = False, 2, r
                self.rep_any = True
                return True
        loc = self.close_loc(p, rhs)
        if loc is None:
            return False
        self.sym, self.nfs, self.local = loc
        self.nfs2, self.ctx_used, self.rounds = [], False, 1
        self.loc_any = True
        self.loc_order = math.lcm(self.loc_order, self.local[0])
        return True

    def check(
        self,
        p: Prog,
        rhs: Sequence[ATm],
        reduce: bool = False,
        rg: Sequence[tuple[int, Y.DMon]] = (),
    ) -> list[str]:
        """The translation and normal-form declarations of a closing check, under the least
        floors that close it."""
        out = self.close(p, rhs, reduce, rg)
        self.note_floors()
        return out

    def close(
        self,
        p: Prog,
        rhs: Sequence[ATm],
        reduce: bool = False,
        rg: Sequence[tuple[int, Y.DMon]] = (),
    ) -> list[str]:
        """``check`` under the floors held; with ``reduce``, of
        a long program with reduced parts, and by every closing rule, the variables of ``rg`` in
        their ranges when needed."""
        self.reduced = None
        if reduce and not counts(p):
            e = prog_sym(p, self.floors(), self.vs.pw)
            if e is not None and len(e) > LONG:
                q, proof = self.shrink(p, True)
                if proof is not None:
                    if q.name is None:
                        q = self.declare(
                            ("short", p.name), f"short_{p.name}", f"{p.name} with reduced parts", q
                        )
                    self.reduced = (q, proof)
                    p = q
        self.wl_used = []
        self.ctx_used = False
        ok = cert_check(self.floors(), self.vs.pw, p, rhs)
        low = not self.vs.sized or all(self.vs.width_lows.get(n, 0) > 0 for n in self.vs.widths)
        forced = not ok and bool(self.vs.powers) and not self.vs.needs_width and low
        if forced:
            self.vs.needs_width = True
            ok = cert_check(self.floors(), self.vs.pw, p, rhs)
        self.rounds = 1
        if not ok and (self.wl() or self.dv()):
            ok = cert_check(self.floors(), self.vs.pw, p, rhs, self.ctx())
            if not ok:
                ok = cert_check(self.floors(), self.vs.pw, p, rhs, self.ctx(), 2)
                self.rounds = 2 if ok else 1
            self.wl_used = self.wl() if ok else []
            self.ctx_used = ok
            self.ctx_any = self.ctx_any or ok
        self.real_rs = []
        self.real_kind = "real"
        rs = [k for k, c in enumerate(self.vs.catoms) if c.is_integer]
        if not ok and rs:
            e0 = prog_sym(p, self.floors(), self.vs.pw)
            if e0 is not None and not Z.nf_a(
                self.floors(), self.vs.pw, [Z.real_t(rs, t) for t in e0 + Z.ax_neg(rhs)]
            ):
                ok, self.real_rs, self.ctx_used, self.rounds = True, rs, False, 1
                self.real_any = sorted(set(self.real_any) | set(rs))
        us = [k for k, c in enumerate(self.vs.catoms) if c in self.vs.angle_atoms.values()]
        if not ok and us:
            e0 = prog_sym(p, self.floors(), self.vs.pw)
            if e0 is not None and not Z.nf_a(
                self.floors(), self.vs.pw, [Z.unit_t(us, t) for t in e0 + Z.ax_neg(rhs)]
            ):
                ok, self.real_rs, self.ctx_used, self.rounds = True, us, False, 1
                self.real_kind = "unit"
                self.unit_any = sorted(set(self.unit_any) | set(us))
        self.gauss_used = False
        if not ok:
            e0 = prog_sym(p, self.floors(), self.vs.pw)
            if e0 is not None:
                nf1 = Z.nf_a(self.floors(), self.vs.pw, e0 + Z.ax_neg(rhs))
                if nf1 and not Z.nf_a(self.floors(), self.vs.pw, Z.gauss_a(nf1)):
                    ok, self.ctx_used, self.rounds, self.gauss_used = True, False, 2, True
                    self.gauss_any = True
        self.rep_rg = self.local = None
        if not ok and reduce:
            for wide in (False, True) if forced else (self.vs.needs_width,):
                self.vs.needs_width = wide
                if self.close_far(p, rhs, rg):
                    return []
        if not ok:
            raise CertifyError("the normaliser does not close the difference")
        e = prog_sym(p, self.floors(), self.vs.pw)
        assert e is not None
        fl, pw = self.floors(), self.vs.pw
        if self.real_rs:
            conj_t = Z.unit_t if self.real_kind == "unit" else Z.real_t
            ns0 = [conj_t(self.real_rs, t) for t in e + Z.ax_neg(rhs)]
            self.sym, self.nfs, self.nfs2 = e, [Z.norm_a(fl, pw, Z.AROUNDS, t) for t in ns0], []
            return []
        e2 = Z.x_pass(self.ctx(), e) if self.ctx_used else e
        ns = [Z.norm_a(fl, pw, Z.AROUNDS, t) for t in e2 + Z.ax_neg(rhs)]
        self.nfs2 = []
        if self.gauss_used:
            nf1 = Z.nf_a(fl, pw, e + Z.ax_neg(rhs))
            self.nfs2 = [Z.norm_a(fl, pw, Z.AROUNDS, t) for t in Z.gauss_a(nf1)]
        elif self.rounds == 2:
            nf1 = Z.nf_a(fl, pw, e2 + Z.ax_neg(rhs))
            self.nfs2 = [Z.norm_a(fl, pw, Z.AROUNDS, t) for t in Z.x_pass(self.ctx(), nf1)]
        self.sym, self.nfs = e, ns
        return []

    def hint_decls(self, k: str = "") -> list[str]:
        nfs = ",\n   ".join("none" if t is None else f"some {self.text.tm(t)}" for t in self.nfs)
        second = []
        if self.local is not None:
            pairs = ",\n   ".join(
                "(" + ", ".join(f"({self.text.tm(t)}, {lean_ints(sg)})" for t, sg in x) + ")"
                for x in self.local[4]
            )
            second = [
                (
                    f"/-- The free variables of the difference. -/\n"
                    f"def FREE{k} : List ℕ := {lean_nats(self.local[3])}\n"
                ),
                (
                    f"/-- The terms of the difference that cancel, each with the signs of its "
                    f"counts. -/\ndef PAIRS{k} : List ((ATm × List ℤ) × (ATm × List ℤ)) :=\n"
                    f"  [{pairs}]\n"
                ),
            ]
        if self.rounds == 2:
            nfs2 = ",\n   ".join(
                "none" if t is None else f"some {self.text.tm(t)}" for t in self.nfs2
            )
            second = [
                (
                    f"/-- The normal form of each term of the second round. -/\n"
                    f"def NF2{k} : List (Option ATm) :=\n  [{nfs2}]\n"
                )
            ]
        return [
            *second,
            (
                f"/-- The program as one expression. -/\ndef SYM{k} : List ATm :=\n  "
                f"{self.text.ex(self.sym)}\n"
            ),
            (
                f"/-- The normal form of each term of the difference. -/\n"
                f"def NF{k} : List (Option ATm) :=\n  [{nfs}]\n"
            ),
        ]

    def lit(
        self,
        p: Prog,
        rhs: Sequence[ATm],
        k: str,
        label: str,
        rg: Sequence[tuple[int, Y.DMon]] = (),
    ) -> tuple[str, str]:
        """The declarations and proof of ``p.sem V = fun ν => axDen V ν R``."""
        self.check(p, rhs, True, rg)
        decls = [
            *([self.rg_decl(self.rep_rg, f"RG{k}")] if self.rep_rg else []),
            f"/-- {label} -/\ndef R{k} : List ATm :=\n  {self.text.ex(rhs)}\n",
            *self.hint_decls(k),
        ]
        return "\n".join(decls), self.lit_proof(p, f"R{k}", k)

    def wl_hyps(self) -> list[tuple[int, str]]:
        """``(ν k, n)`` for each width link the last check used."""
        out: list[tuple[int, str]] = []
        for v, _, _ in self.wl_used:
            if (v, self.vs.params[v - PAR]) not in out:
                out.append((v, self.vs.params[v - PAR]))
        return out

    def wl_intro(self) -> tuple[str, str]:
        """The hypotheses ``ν k = n`` of the last check's width links and their names."""
        hyps = self.wl_hyps()
        return (
            "".join(f"ν {v} = ({n} : ℤ) → " for v, n in hyps),
            " ".join(f"h_ν{v}" for v, _ in hyps),
        )

    def rs_names(self) -> str:
        return "US USOK" if self.real_kind == "unit" else "RS RSOK"

    def lit_proof(self, p: Prog, r: str, k: str) -> str:
        if self.reduced is None:
            return self.closing(p, r, k)
        q, eq = self.reduced
        close = self.closing(q, r, k)
        if self.rep_rg:
            return (
                f"fun ν h => (congrFun ({eq} : {p.name}.sem V = {q.name}.sem V) ν).trans "
                f"(({close}) ν h)"
            )
        if self.ctx_used or self.real_rs or self.gauss_used:
            names = self.wl_intro()[1] if self.ctx_used else ""
            return (
                f"fun ν {names} _ => (congrFun ({eq} : {p.name}.sem V = {q.name}.sem V) ν).trans "
                f"(({close}) ν {names} (DiracULA.LRed.no_counts (by decide +kernel) ν))"
            )
        return f"({eq} : {p.name}.sem V = {q.name}.sem V).trans ({close})"

    def closing(self, p: Prog, r: str, k: str) -> str:
        if self.local is not None:
            _, d, big, _, _ = self.local
            return (
                f"funext fun ν => DiracULA.LLoc.certify_loc V {self.text.dm(big)} hρ FL FLOK PW "
                f"PWOK LOCM {d} {len(big[1]) - 1} (by decide +kernel) LOCP "
                f"(DiracULA.LLoc.withC LOCM BS) (DiracULA.LLoc.bases_ok V hρ LOCM (by norm_num) "
                f"BS BSOK) FREE{k} PAIRS{k} [] {p.name} {r} SYM{k} NF{k} {DECIDES} "
                f"ν (by intro p hp; cases hp)"
            )
        if self.rep_rg is not None:
            core = (
                f"DiracULA.LRep.certify_rep V hρ FL FLOK PW PWOK WD WDOK {REP} "
                f"{f'RG{k}' if self.rep_rg else '[]'} {p.name} {r} SYM{k} NF{k} NF2{k} "
                f"(by decide +kernel) {DECIDES}"
            )
            if self.rep_rg:
                return core
            return f"funext fun ν => {core} ν (by intro p hp; cases hp)"
        if getattr(self, "gauss_used", False):
            return (
                f"DiracULA.LGauss.certify_gauss_c V hρ FL FLOK PW PWOK {p.name} {r} SYM{k} NF{k} "
                f"NF2{k} {DECIDES} (by decide +kernel)"
            )
        if self.real_rs:
            return (
                f"certify_{self.real_kind}_c V hρ FL FLOK PW PWOK {self.rs_names()} {p.name} {r} "
                f"SYM{k} NF{k} " + DECIDES
            )
        if self.ctx_used:
            _, names = self.wl_intro()
            if self.rounds == 2:
                return (
                    f"fun ν {names} => certify_w2_c V hρ FL FLOK PW PWOK CTX {p.name} {r} SYM{k} "
                    f"NF{k} NF2{k} {DECIDES} (by decide +kernel) ν (CTXOK ν ⟪ASM⟫ {names})"
                )
            return (
                f"fun ν {names} => certify_w_c V hρ FL FLOK PW PWOK CTX {p.name} {r} SYM{k} "
                f"NF{k} {DECIDES} ν (CTXOK ν ⟪ASM⟫ {names})"
            )
        if counts(p):
            return f"certify_lit_c V hρ FL FLOK PW PWOK {p.name} {r} SYM{k} NF{k} " + DECIDES
        return f"certify_lit V hρ FL FLOK PW PWOK {p.name} {r} SYM{k} NF{k} " + DECIDES

    def lit_stmt(self, p: Prog, r: str, k: str = "") -> str:
        if self.rep_rg:
            return f"∀ ν : ℕ → ℤ, RgOK V RG{k} ν → {p.name}.sem V ν = axDen V ν {r}"
        if self.real_rs or getattr(self, "gauss_used", False):
            return (
                f"∀ ν : ℕ → ℤ, (∀ c ∈ {p.name}.counts, 0 ≤ ipDen ν c) → "
                f"{p.name}.sem V ν = axDen V ν {r}"
            )
        if self.ctx_used:
            hyps, _ = self.wl_intro()
            return (
                f"∀ ν : ℕ → ℤ, {hyps}(∀ c ∈ {p.name}.counts, 0 ≤ ipDen ν c) → "
                f"{p.name}.sem V ν = axDen V ν {r}"
            )
        if counts(p):
            return (
                f"∀ ν : ℕ → ℤ, (∀ c ∈ {p.name}.counts, 0 ≤ ipDen ν c) → "
                f"{p.name}.sem V ν = axDen V ν {r}"
            )
        return f"{p.name}.sem V = fun ν => axDen V ν {r}"

    @_unfolding
    def certify_state(self, name: str, value: State) -> str:
        """The Lean source certifying the printed value of ``|name>``."""
        index = self.last(name)
        self.setup(len(self.log))
        p, _ = self.state(index)
        rhs = state_terms(self.vs, value)
        self.check(p, rhs, True)
        printed = f"printed_{_clean(name)}"
        extra = [
            (
                f"/-- The printed value of |{name}>. -/\ndef {printed} : List ATm :=\n  "
                f"{self.text.ex(rhs)}\n"
            ),
            *self.hint_decls(),
        ]
        return self.source(
            f"|{name}>",
            f"{self.script}_{_clean(name)}",
            self.lit_stmt(p, printed),
            self.lit_proof(p, printed, ""),
            extra,
            [],
        )

    @_unfolding
    def certify_expr(
        self, label: str, node: object, values: Mapping[str, object], value: State
    ) -> str:
        """The Lean source certifying the printed value of the shown state expression
        ``node``."""
        self.setup(len(self.log))
        for tree in self.trees.values():
            for _, dim in tree.slots:
                v = values.get(dim) if dim else None
                if isinstance(v, sympy.Basic):
                    for sym in v.free_symbols:
                        if isinstance(sym, sympy.Symbol) and sym not in self.vs.widths:
                            self.vs.dim(sym)
        self.reader = Reader(self.parse, values, self.funcs)
        lay = self.layout_of(value)
        p0, got = self.expr(node, lay)
        self.match(got, lay)
        p = self.declare(("expr", label), "shown", f"show({label})", p0)
        rhs = state_terms(self.vs, value)
        self.check(p, rhs, True)
        extra = [
            (
                f"/-- The printed value of {label}. -/\ndef printed : List ATm :=\n  "
                f"{self.text.ex(rhs)}\n"
            ),
            *self.hint_decls(),
        ]
        return self.source(
            label,
            f"{self.script}_show_{_clean(label)}",
            self.lit_stmt(p, "printed"),
            self.lit_proof(p, "printed", ""),
            extra,
            [],
        )

    def lit_use(self, p: Prog, proof: str, hc: str) -> tuple[list[tuple[str, str]], str]:
        """The hypotheses of the last ``lit`` check of ``p`` and its proof applied at ``ν``."""
        cnt = (hc, f"∀ c ∈ {p.name}.counts, 0 ≤ ipDen ν c")
        if self.ctx_used:
            hyps = [(f"h_ν{v}", f"ν {v} = ({n} : ℤ)") for v, n in self.wl_hyps()]
            names = " ".join(a for a, _ in hyps)
            return [*hyps, cnt], f"(({proof}) ν {names} {hc})"
        if counts(p) or self.real_rs:
            return [cnt], f"(({proof}) ν {hc})"
        return [], f"(congrFun ({proof}) ν)"

    @staticmethod
    def binders(hyps: Sequence[tuple[str, str]]) -> tuple[str, str]:
        """``(a : T) → ...`` text of distinct hypotheses and their names."""
        seen: dict[str, str] = {}
        for a, t in hyps:
            seen.setdefault(a, t)
        return "".join(f"({t}) → " for t in seen.values()), " ".join(seen)

    @_unfolding
    def certify_norm(
        self, label: str, node: Any, values: Mapping[str, object], value: State, norm: sympy.Expr
    ) -> str:
        """The Lean source certifying ``normalise(s)``: ``k s`` is the printed value and
        ``k² <s|s> = 1`` for the positive real ``k = 1/norm``."""
        self.setup(len(self.log))
        self.reader = Reader(self.parse, values, self.funcs)
        lay = self.layout_of(value)
        p0, got = self.expr(node.args[0], lay)
        self.match(got, lay)
        psi = self.declare(("expr", label), "state", f"the state normalised in {label}", p0)
        kt = scalar_terms(self.vs, 1 / norm)
        if len(kt) != 1 or not pos_c(kt[0]):
            raise CertifyError("the norm {}", norm)
        kleaf = Prog("leaf", ([kt[0]],))
        inn = self.declare(
            ("nrm_in",), "inner", f"<s|s> of {label}", Prog("inn", (self.levels(lay), psi, psi))
        )
        sa = self.declare(("nrm_a",), "scaled", f"k s of {label}", Prog("mul", (kleaf, psi)))
        da, pa = self.lit(sa, state_terms(self.vs, value), "_a", f"The printed value of {label}.")
        ha, ua = self.lit_use(sa, pa, "hc_a")
        sb = self.declare(
            ("nrm_b",),
            "unit",
            f"k² <s|s> of {label}",
            Prog("mul", (Prog("mul", (kleaf, kleaf)), inn)),
        )
        db, pb = self.lit(sb, scalar_terms(self.vs, sympy.Integer(1)), "_b", "One.")
        hb, ub = self.lit_use(sb, pb, "hc_b")
        bind, names = self.binders(ha + hb)
        kdecl = (
            f"/-- The coefficient k = 1/({norm}). -/\ndef KT : ATm :=\n  {self.text.tm(kt[0])}\n"
        )
        stmt = (
            f"∀ ν : ℕ → ℤ, {bind}axDen V ν R_a = "
            f"((Real.sqrt ({inn.name}.sem V ν).re : ℝ) : ℂ)⁻¹ * {psi.name}.sem V ν"
        )
        proof = (
            f"fun ν {names} => nrm_cert V hρ _ {psi.name} R_a KT (by decide +kernel) ν {ua} {ub}"
        )
        return self.source(
            label, f"{self.script}_show_{_clean(label)}", stmt, proof, [kdecl, da, db], []
        )

    def printed_op(self, v: Any, lay: Layout) -> Prog:
        """A printed operator as a program: outer products of printed states, scaled sums and
        identities."""
        from diracula import pathsum as P

        if isinstance(v, P.Outer):
            ket = Prog("leaf", (state_terms(self.vs, v.ket),))
            bra = Prog(
                "leaf",
                (state_terms(self.vs, P.State(v.bra.widths, v.bra.terms, False, v.bra.dims)),),
            )
            return Prog("ten", (IN, ket, bra))
        if isinstance(v, P.Scaled):
            return Prog(
                "mul",
                (Prog("leaf", (scalar_terms(self.vs, v.factor),)), self.printed_op(v.op, lay)),
            )
        if isinstance(v, P.OpSum):
            out = self.printed_op(v.ops[0], lay)
            for o in v.ops[1:]:
                out = Prog("add", (out, self.printed_op(o, lay)))
            return out
        if isinstance(v, P.Identity):
            return self.ident(lay)
        raise CertifyError("the printed operator {}", type(v).__name__)

    def op_layout(self, v: Any) -> Layout:
        """The input layout of a printed operator."""
        from diracula import pathsum as P

        if isinstance(v, P.Outer):
            return tuple(v.bra.widths), tuple(v.bra.dims)
        if isinstance(v, P.Scaled):
            return self.op_layout(v.op)
        if isinstance(v, P.OpSum):
            for o in v.ops:
                try:
                    return self.op_layout(o)
                except CertifyError:
                    continue
        raise CertifyError("an operator of unknown layout")

    def check_rg(self, p: Prog, rhs: Sequence[ATm], rg: Sequence[tuple[int, Y.DMon]]) -> None:
        """The hints of a closing check with the variables of ``rg`` in their ranges."""
        fl, pw = self.floors(), self.vs.pw
        e = prog_sym(p, fl, pw)
        if e is None:
            raise CertifyError("the program does not translate")
        d = [Z.rg_t(rg, t) for t in e + Z.ax_neg(rhs)]
        if Z.nf_a(fl, pw, d):
            raise CertifyError("the normaliser does not close the difference")
        self.sym, self.nfs, self.nfs2, self.rounds = (
            e,
            [Z.norm_a(fl, pw, Z.AROUNDS, t) for t in d],
            [],
            1,
        )
        self.ctx_used, self.real_rs = False, []

    def rg_decl(self, rg: Sequence[tuple[int, Y.DMon]], name: str = "RG") -> str:
        items = ", ".join(f"({v}, {self.text.dm(d)})" for v, d in rg)
        return (
            "/-- The output and input variables with their ranges `0 ≤ ν v < D`. -/\n"
            f"def {name} : List (ℕ × DMon) := [{items}]\n"
        )

    @_unfolding
    def certify_op(self, label: str, node: object, values: Mapping[str, object], value: Any) -> str:
        """The Lean source certifying that the shown operator ``node`` equals its printed form."""
        self.setup(len(self.log))
        self.reader = Reader(self.parse, values, self.funcs)
        lay = self.op_layout(value)
        q, _ = self.op(node, lay)
        pl = self.declare(("opl", label), "shown", f"show({label})", q)
        pr = self.declare(
            ("opr", label), "printed", f"the printed value of {label}", self.printed_op(value, lay)
        )
        er = prog_sym(pr, self.floors(), self.vs.pw)
        if er is None:
            raise CertifyError("the printed operator does not translate")
        if counts(pl) or counts(pr):
            self.check(pl, er)
            if self.real_rs or self.ctx_used or getattr(self, "gauss_used", False):
                raise CertifyError("an operator with loops and facts about its parameters")
            stmt = (
                f"∀ ν : ℕ → ℤ, (∀ c ∈ {pl.name}.counts ++ {pr.name}.counts, 0 ≤ ipDen ν c) "
                f"→ {pl.name}.sem V ν = {pr.name}.sem V ν"
            )
            proof = (
                f"certify_eq_lit_c V hρ FL FLOK PW PWOK {pl.name} {pr.name} SYM RSYM NF "
                + DECIDES
                + " (by decide +kernel) (by decide +kernel)"
            )
            extra = [
                "/-- The printed operator as one expression. -/\ndef RSYM : List ATm :=\n  "
                + f"{self.text.ex(er)}\n",
                *self.hint_decls(),
            ]
            return self.source(label, f"{self.script}_show_{_clean(label)}", stmt, proof, extra, [])
        rgd: list[str] = []
        try:
            self.check(pl, er)
            if self.real_rs or self.ctx_used:
                raise CertifyError("an operator with facts about its parameters")
            stmt = f"{pl.name}.sem V = {pr.name}.sem V"
            proof = f"certify_eq_lit V hρ FL FLOK PW PWOK {pl.name} {pr.name} SYM RSYM NF "
        except CertifyError:
            levels = self.levels(lay)
            rg = [(i, m) for i, m in enumerate(levels)] + [
                (IN + i, m) for i, m in enumerate(levels)
            ]
            self.check_rg(pl, er, rg)
            rgd = [self.rg_decl(rg)]
            stmt = f"∀ ν : ℕ → ℤ, RgOK V RG ν → {pl.name}.sem V ν = {pr.name}.sem V ν"
            proof = f"certify_eq_rg V hρ FL FLOK PW PWOK RG {pl.name} {pr.name} SYM RSYM NF "
        proof += DECIDES + " (by decide +kernel) (by decide +kernel)"
        extra = [
            *rgd,
            "/-- The printed operator as one expression. -/\ndef RSYM : List ATm :=\n  "
            + f"{self.text.ex(er)}\n",
            *self.hint_decls(),
        ]
        return self.source(label, f"{self.script}_show_{_clean(label)}", stmt, proof, extra, [])

    @_unfolding
    def certify_action(
        self, label: str, node: object, values: Mapping[str, object], probe: State, image: State
    ) -> str:
        """The Lean source certifying that the shown operator ``node`` maps the basis ket
        ``probe`` of free value to the printed ``image``."""
        self.setup(len(self.log))
        self.reader = Reader(self.parse, values, self.funcs)
        for t in probe.terms:
            for v in t.kets:
                for x in sympy.sympify(v).free_symbols:
                    if x not in self.vs.ids:
                        self.vs.ids[x] = PAR + 500 + len(self.vs.ids)
                        self.vs.params.append(x.name)
        for v, w, d in zip(probe.terms[0].kets, probe.widths, probe.dims, strict=True):
            if v in self.vs.ids:
                self.vs.ranges[self.vs.ids[v]] = cast(sympy.Expr, d) ** w
        lay = (tuple(probe.widths), tuple(probe.dims))
        q, _ = self.op(node, lay)
        pin = Prog("leaf", (state_terms(self.vs, probe),))
        pl = self.declare(
            ("act", label),
            "shown",
            f"show({label}) on a basis ket",
            Prog("app", (self.levels(lay), q, pin)),
        )
        rhs = state_terms(self.vs, image)
        rgd: list[str] = []
        try:
            self.check(pl, rhs, True)
            if self.real_rs:
                raise CertifyError("an operator with real parameters under conjugation")
            stmt, proof = self.lit_stmt(pl, "printed"), self.lit_proof(pl, "printed", "")
        except CertifyError:
            if counts(pl):
                raise
            levels = self.levels(lay)
            ins = []
            for i, v in enumerate(probe.terms[0].kets):
                for x in sympy.sympify(v).free_symbols:
                    ins.append((self.vs.ids[x], levels[i]))
            rg = [(i, m) for i, m in enumerate(levels)] + ins
            self.check_rg(pl, rhs, rg)
            rgd = [self.rg_decl(rg)]
            stmt = f"∀ ν : ℕ → ℤ, RgOK V RG ν → {pl.name}.sem V ν = axDen V ν printed"
            proof = f"certify_rg V hρ FL FLOK PW PWOK RG {pl.name} printed SYM NF " + DECIDES
        extra = [
            *rgd,
            (
                f"/-- The printed image of the basis ket under {label}. -/\n"
                "def printed : List ATm :=\n  "
                f"{self.text.ex(rhs)}\n"
            ),
            *self.hint_decls(),
        ]
        return self.source(label, f"{self.script}_show_{_clean(label)}", stmt, proof, extra, [])

    @_unfolding
    def certify_scalar(
        self, name: str, node: object, upto: int, values: Mapping[str, object], value: sympy.Expr
    ) -> str:
        """The Lean source certifying the printed value of the scalar ``name``."""
        self.setup(upto)
        self.reader = Reader(self.parse, values, self.funcs)
        p = self.declare(
            ("scalar", name), f"value_{_clean(name)}", f"var {name} = ...", self.scalar_prog(node)
        )
        rhs = scalar_terms(self.vs, value)
        self.check(p, rhs, True)
        printed = f"printed_{_clean(name)}"
        extra = [
            (
                f"/-- The printed value of {name}. -/\ndef {printed} : List ATm :=\n  "
                f"{self.text.ex(rhs)}\n"
            ),
            *self.hint_decls(),
        ]
        return self.source(
            name,
            f"{self.script}_{_clean(name)}",
            self.lit_stmt(p, printed),
            self.lit_proof(p, printed, ""),
            extra,
            [],
        )

    @_unfolding
    def certify_assert(
        self,
        label: str,
        left: object,
        right: object,
        upto: int,
        values: Mapping[str, object],
        source: str,
    ) -> str:
        """The Lean source certifying the assertion ``left == right``."""
        self.setup(upto)
        self.reader = Reader(self.parse, values, self.funcs)
        kind = self.kind(left)
        if kind == "op":
            return self.certify_assert_op(label, left, right, source)
        if kind == "ket":
            ql, la = self.expr(left)
            qr, lb = self.expr(right, la)
            self.match(la, lb)
        else:
            both = self.squared(left, right)
            if both is not None:
                left, right = both
                source += ", both sides squared"
            ql, qr = self.scalar_prog(left), self.scalar_prog(right)
        pl = self.declare(("lhs", label), "lhs", f"assert {source}", ql)
        pr = self.declare(("rhs", label), "rhs", f"assert {source}", qr)
        er = prog_sym(pr, self.floors(), self.vs.pw)
        if er is None:
            raise CertifyError("the right side does not translate")
        self.check(pl, er)
        extra = [
            (
                f"/-- The right side as one expression. -/\ndef RSYM : List ATm :=\n  "
                f"{self.text.ex(er)}\n"
            ),
            *self.hint_decls(),
        ]
        if self.real_rs:
            stmt = (
                f"∀ ν : ℕ → ℤ, (∀ c ∈ {pl.name}.counts ++ {pr.name}.counts, 0 ≤ ipDen ν c) "
                f"→ {pl.name}.sem V ν = {pr.name}.sem V ν"
            )
            proof = (
                f"certify_eq_{self.real_kind}_c V hρ FL FLOK PW PWOK {self.rs_names()} "
                f"{pl.name} {pr.name} SYM RSYM NF "
                + DECIDES
                + " (by decide +kernel) (by decide +kernel)"
            )
        elif self.ctx_used:
            hyps, names = self.wl_intro()
            stmt = (
                f"∀ ν : ℕ → ℤ, {hyps}(∀ c ∈ {pl.name}.counts ++ {pr.name}.counts, "
                f"0 ≤ ipDen ν c) → {pl.name}.sem V ν = {pr.name}.sem V ν"
            )
            two = self.rounds == 2
            proof = (
                f"fun ν {names} => certify_eq_w{'2' if two else ''}_c V hρ FL FLOK PW PWOK CTX "
                f"{pl.name} {pr.name} SYM RSYM NF {'NF2 ' if two else ''}{DECIDES} "
                f"{'(by decide +kernel) ' if two else ''}(by decide +kernel) (by decide +kernel) ν "
                f"(CTXOK ν ⟪ASM⟫ {names})"
            )
        elif counts(pl) or counts(pr):
            stmt = (
                f"∀ ν : ℕ → ℤ, (∀ c ∈ {pl.name}.counts ++ {pr.name}.counts, 0 ≤ ipDen ν c) "
                f"→ {pl.name}.sem V ν = {pr.name}.sem V ν"
            )
            proof = (
                f"certify_eq_lit_c V hρ FL FLOK PW PWOK {pl.name} {pr.name} SYM RSYM NF "
                + DECIDES
                + " (by decide +kernel) (by decide +kernel)"
            )
        else:
            stmt = f"{pl.name}.sem V = {pr.name}.sem V"
            proof = (
                f"certify_eq_lit V hρ FL FLOK PW PWOK {pl.name} {pr.name} SYM RSYM NF "
                + DECIDES
                + " (by decide +kernel) (by decide +kernel)"
            )
        return self.source(
            f"assert {source}", f"{self.script}_{_clean(label)}", stmt, proof, extra, []
        )

    @_unfolding
    def certify_assert_op(self, label: str, left: object, right: object, source: str) -> str:
        """The Lean source certifying the operator equation ``left == right`` as the equality
        of the kernels, at every input in range where the plain check does not close."""
        if "layout" not in self.hooks:
            raise CertifyError("an operator of unknown registers")
        pairs = self.engine("layout", left)
        lay = (tuple(w for w, _ in pairs), tuple(d for _, d in pairs))
        ql, out = self.op(left, lay)
        self.match(out, lay)
        qr, out2 = self.op(right, lay)
        self.match(out2, lay)
        pl = self.declare(("lhs", label), "lhs", f"assert {source}", ql)
        pr = self.declare(("rhs", label), "rhs", f"assert {source}", qr)
        er = prog_sym(pr, self.floors(), self.vs.pw)
        if er is None:
            raise CertifyError("the right side does not translate")
        if counts(pl) or counts(pr):
            raise CertifyError("an operator with loops")
        rgd: list[str] = []
        try:
            self.check(pl, er)
            if self.real_rs or self.ctx_used or getattr(self, "gauss_used", False):
                raise CertifyError("an operator with facts about its parameters")
            stmt = f"{pl.name}.sem V = {pr.name}.sem V"
            proof = f"certify_eq_lit V hρ FL FLOK PW PWOK {pl.name} {pr.name} SYM RSYM NF "
        except CertifyError:
            levels = self.levels(lay)
            rg = [(i, m) for i, m in enumerate(levels)] + [
                (IN + i, m) for i, m in enumerate(levels)
            ]
            self.check_rg(pl, er, rg)
            rgd = [self.rg_decl(rg)]
            stmt = f"∀ ν : ℕ → ℤ, RgOK V RG ν → {pl.name}.sem V ν = {pr.name}.sem V ν"
            proof = f"certify_eq_rg V hρ FL FLOK PW PWOK RG {pl.name} {pr.name} SYM RSYM NF "
        proof += DECIDES + " (by decide +kernel) (by decide +kernel)"
        extra = [
            *rgd,
            "/-- The right side as one expression. -/\ndef RSYM : List ATm :=\n  "
            + f"{self.text.ex(er)}\n",
            *self.hint_decls(),
        ]
        return self.source(
            f"assert {source}", f"{self.script}_{_clean(label)}", stmt, proof, extra, []
        )

    @_unfolding
    def certify_dist(
        self, name: str, label: str, upto: int, values: Mapping[str, object], raw: Any, mapped: Any
    ) -> str:
        """The Lean source certifying the measured distribution of ``|label>``: each branch's
        probability is ``|<value|psi>|^2``, the probabilities sum to 1 and ``<psi|psi> = 1``;
        with ``mapped``, every outcome maps to its printed value."""
        index = None
        for k in range(upto - 1, -1, -1):
            ev = self.log[k]
            if ev.name == label and not (ev.kind == "opaque" and ev.source == MEASURED):
                index = k
                break
        if index is None:
            raise CertifyError("|{}> has no recorded definition before the measurement", label)
        self.setup(upto)
        psi, lay = self.state(index)
        levels = self.levels(lay)
        decls: list[str] = []
        parts: list[tuple[str, str, str, str]] = []
        total: list[ATm] = []
        self.outcomes(name, raw, lay)
        for b_i, br in enumerate(raw.branches, 1):
            if len(br.registers) != len(lay[0]):
                raise CertifyError("a distribution printed over the joined value of the registers")
            rg: list[tuple[int, Y.DMon]] = []
            for b in br.free:
                if b.lo != 0:
                    raise CertifyError("a branch index that does not start at 0")
                self.vs.ids.setdefault(b.symbol, PAR + 500 + len(self.vs.ids))
                self.vs.params.append(b.symbol.name)
                rg.append((self.vs.ids[b.symbol], self.vs.dmon(b.hi + 1)))
            ket = Ket(lay[0], lay[1], ((sympy.Integer(1), (), tuple(br.registers)),))
            leaf = Prog("leaf", (ket_terms(self.vs, ket),))
            amp = Prog("inn", (levels, leaf, psi))
            prob = self.declare(
                ("prob", b_i),
                f"prob_{b_i}",
                f"branch {b_i}: |<value|{label}>|^2",
                Prog("mul", (Prog("cnj", (amp,)), amp)),
            )
            try:
                shown = scalar_terms(self.vs, br.prob)
            except CertifyError:
                for b in br.free:
                    self.vs.ranges[self.vs.ids[b.symbol]] = b.hi + 1
                shown = scalar_terms(self.vs, br.prob)
            d, pr = self.lit(
                prob,
                shown,
                f"_{b_i}",
                f"The probability of branch {b_i}.",
                rg,
            )
            decls.append(d)
            parts.append(
                (
                    f"branch {b_i} of measure|{label}>: probability {br.prob}",
                    f"{self.script}_{_clean(name)}_branch_{b_i}",
                    self.lit_stmt(prob, f"R_{b_i}", f"_{b_i}"),
                    pr,
                )
            )
            sums = []
            inner: dict[sympy.Basic, sympy.Basic] = {}
            for b in br.free:
                inner[b.symbol] = x = sympy.Dummy(b.symbol.name, integer=True)
                sums.append((self.vs.bound(x, b.hi + 1), self.vs.dmon(b.hi + 1)))
            for t in scalar_terms(self.vs, br.prob.xreplace(inner)):
                total.append((t[0], tuple(sums) + t[1], t[2], t[3], t[4], t[5]))
        tot = self.declare(
            ("total",), "total", f"the probabilities of measure|{label}>", Prog("leaf", (total,))
        )
        d, pr = self.lit(
            tot, scalar_terms(self.vs, sympy.Integer(1)), "_total", "The total probability."
        )
        decls.append(d)
        parts.append(
            (
                f"the probabilities of measure|{label}> sum to 1",
                f"{self.script}_{_clean(name)}_total",
                self.lit_stmt(tot, "R_total"),
                pr,
            )
        )
        norm = self.declare(
            ("norm",), "norm", f"<{label}|{label}>", Prog("inn", (levels, psi, psi))
        )
        d, pr = self.lit(norm, scalar_terms(self.vs, sympy.Integer(1)), "_norm", "One.")
        decls.append(d)
        parts.append(
            (
                f"<{label}|{label}> = 1",
                f"{self.script}_{_clean(name)}_norm",
                self.lit_stmt(norm, "R_norm"),
                pr,
            )
        )
        parts.append(self.outcomes(name, raw, lay))
        if mapped is not None:
            if self.gathers(raw, mapped):
                ds, ps = self.gathered(name, raw, mapped)
                decls += ds
                parts += ps
            else:
                parts.append(self.pushforward(name, raw, mapped))
        first = parts[0]
        return self.source(first[0], first[1], first[2], first[3], decls, parts[1:])

    @_unfolding
    def certify_mixed(self, name: str, upto: int, value: Any) -> str:
        """The Lean source certifying the density matrix a full measurement of ``|name>``
        leaves: vectorised, ``[o = o'] psi(o) conj(psi(o'))``."""
        index = None
        for k in range(upto - 1, -1, -1):
            ev = self.log[k]
            if ev.name == name and not (ev.kind == "opaque" and ev.source == MEASURED):
                index = k
                break
        if index is None:
            raise CertifyError("|{}> has no recorded definition before the measurement", name)
        self.setup(upto)
        psi, lay = self.state(index)
        k = len(lay[0])
        levels = self.levels(lay)
        diag = tuple((lv, Y.ip_sub(Y.ip_v(i), Y.ip_v(k + i))) for i, lv in enumerate(levels))
        rho = self.declare(
            ("mixed", name),
            f"rho_{_clean(name)}",
            f"measure|{name}>: the mixture of the outcomes, vectorised",
            Prog(
                "mul",
                (
                    Prog("leaf", ([(Y.of_q(1), (), (), diag, (), ())],)),
                    Prog("ten", (k, psi, Prog("cnj", (psi,)))),
                ),
            ),
        )
        rhs = state_terms(self.vs, value.vec)
        d, pr = self.lit(rho, rhs, "", f"The printed density matrix of |{name}>, vectorised.")
        return self.source(
            f"the density matrix of |{name}> after measuring it",
            f"{self.script}_{_clean(name)}",
            self.lit_stmt(rho, "R"),
            pr,
            [d],
            [],
        )

    def outcomes(self, name: str, raw: Any, lay: Layout) -> tuple[str, str, str, str]:
        """The theorem that every register of every outcome holds one of its levels, and that
        the outcome of several registers joins their values."""
        sizes = [d**w for w, d in zip(*lay, strict=True)]
        base = self.size_names()
        claims, proofs = [], []
        for br in raw.branches:
            if len(br.registers) != len(sizes):
                raise CertifyError("a distribution printed over the joined value of the registers")
            names = {**base, **{b.symbol: f"k{j}" for j, b in enumerate(br.free)}}
            whole: sympy.Expr = sympy.S.Zero
            facts, terms = [], []
            for v, size in zip(br.registers, sizes, strict=True):
                v = sympy.sympify(v)
                proof = self.below(v, size, br.free)
                if proof is None:
                    raise CertifyError("the outcome {} of a register of {} levels", v, size)
                facts.append(f"{lean_nat(v, names)} < {lean_nat(size, names)}")
                terms.append(proof)
                whole = whole * size + v
            if len(sizes) > 1:
                if sympy.expand(whole - br.value) != 0:
                    raise CertifyError("the outcome {} of several registers", br.value)
                facts.append(f"{lean_nat(br.value, names)} = {lean_nat(whole, names)}")
                terms.append("by first | omega | ring")
            binders = "".join(
                f"∀ k{j} : ℕ, k{j} < {lean_nat(b.hi + 1, names)} → " for j, b in enumerate(br.free)
            )
            claims.append(f"({binders}{' ∧ '.join(facts)})")
            body = terms[0] if len(terms) == 1 else f"⟨{', '.join(terms)}⟩"
            intro = " ".join(f"k{j} hk{j}" for j in range(len(br.free)))
            proofs.append(f"fun {intro} => {body}" if intro else body)
        stmt = " ∧ ".join(claims)
        done = proofs[0] if len(proofs) == 1 else f"⟨{', '.join(f'({p})' for p in proofs)}⟩"
        if self.assumptions:
            props = " → ".join(f"({self.lean_prop(a)})" for a in self.assumptions)
            under = " ".join(f"h_a{i}" for i in range(len(self.assumptions)))
            stmt, done = f"∀ ν : ℕ → ℤ, {props} → {stmt}", f"fun ν {under} => {done}"
        return (
            "every outcome is a value its registers hold",
            f"{self.script}_{_clean(name)}_outcomes",
            stmt,
            done,
        )

    def positive(self, size: sympy.Expr) -> str | None:
        """A proof of ``0 < size`` for a number or a power of a number or a dimension."""
        b, e = size.as_base_exp()
        if size.is_Integer:
            return "by norm_num"
        if not (b.is_Integer or b in self.vs.dsyms):
            return None
        at = "by norm_num" if b.is_Integer else f"hρ.dpos {self.vs.dsyms.index(b)}"
        return at if e == 1 else f"Nat.pow_pos ({at})"

    def below(self, v: sympy.Expr, size: sympy.Expr, free: Sequence[Any]) -> str | None:
        """A proof of ``v < size`` from the ranges ``hk j`` of the indices ``free`` and the
        assumptions; None when no case fits."""
        tops = {b.symbol: b.hi for b in free}
        at = {b.symbol: f"hk{j}" for j, b in enumerate(free)}
        b, e = size.as_base_exp()
        pos = self.positive(size)
        if v in tops and sympy.expand(tops[v] + 1 - size) == 0:
            return at[v]
        if size.is_Integer:
            top = _top(v, tops)
            return "by omega" if top is not None and top < int(size) else None
        if pos is None:
            return None
        if v == 0:
            return pos
        if isinstance(v, sympy.Mod) and sympy.expand(v.args[1] - size) == 0:
            return f"Nat.mod_lt _ ({pos})"
        if v.is_Integer and int(v) > 0:
            c, low = int(v), 1 if e == 1 else self.width_low(e) if e.is_Symbol else None
            if e.is_Integer:
                low = int(e)
            if low is None or low < 1:
                return None
            if b.is_Integer:
                if int(b) ** low <= c:
                    return None
                return (
                    f"lt_of_lt_of_le (by norm_num : {c} < {b} ^ {low}) "
                    "(Nat.pow_le_pow_right (by norm_num) (by omega))"
                )
            if self.vs.dim_low(b) <= c:
                self.vs.needs[b] = max(self.vs.needs.get(b, 0), c + 1)
            if e == 1:
                return "by omega"
            k = self.vs.dsyms.index(b)
            return f"lt_of_lt_of_le (by omega : {c} < V.ρ.dv {k}) (Nat.le_self_pow (by omega) _)"
        power = v.is_Pow and v.base == b and b.is_Integer and v.exp in tops
        if power and sympy.expand(tops[v.exp] + 1 - e) == 0:
            return f"Nat.pow_lt_pow_right (by norm_num) {at[v.exp]}"
        whole = v.args[0] if isinstance(v, sympy.floor) else v
        num, den = sympy.fraction(sympy.together(whole))
        for x, top in tops.items():
            if sympy.expand(num - size * x) == 0 and sympy.expand(den - top - 1) == 0:
                levels = lean_nat(size, self.size_names())
                return (
                    "Nat.div_lt_of_lt_mul (lt_of_lt_of_eq "
                    f"((Nat.mul_lt_mul_left ({pos} : 0 < {levels})).2 {at[x]}) (Nat.mul_comm _ _))"
                )
        return None

    def gathers(self, raw: Any, mapped: Any) -> bool:
        """Whether printed values without a free index collect outcomes of several branches or
        of a free index."""
        if any(m.free for m in mapped.branches) or len(mapped.branches) == 1:
            return False
        return len(raw.branches) != len(mapped.branches) or any(b.free for b in raw.branches)

    def gathered(
        self, name: str, raw: Any, mapped: Any
    ) -> tuple[list[str], list[tuple[str, str, str, str]]]:
        """For each printed value, the sum of ``[image = value]`` times the branch probabilities
        over all outcomes; the images' formulas and the values distinct."""
        decls: list[str] = []
        parts: list[tuple[str, str, str, str]] = []
        images = [sympy.simplify(self.outcome_fn(b.value)) for b in raw.branches]
        for i, mb in enumerate(mapped.branches, 1):
            terms: list[ATm] = []
            for br, image in zip(raw.branches, images, strict=True):
                sub = {b.symbol: sympy.Dummy(b.symbol.name, integer=True) for b in br.free}
                rng = {sub[b.symbol]: b.hi + 1 for b in br.free}
                sums = tuple((self.vs.bound(x, m), self.vs.dmon(m)) for x, m in rng.items())
                ind = self.vs.indicator(sympy.Eq(image.xreplace(sub), mb.value), rng)
                if ind != 0:
                    terms += [
                        (t[0], sums + t[1], *t[2:])
                        for t in scalar_terms(self.vs, br.prob.xreplace(sub) * ind)
                    ]
            p = self.declare(
                ("gather", i),
                f"gather_{i}",
                f"the probabilities of the outcomes with value {mb.value}",
                Prog("leaf", (terms,)),
            )
            d, pr = self.lit(
                p, scalar_terms(self.vs, mb.prob), f"_g{i}", f"The probability of {mb.value}."
            )
            decls.append(d)
            parts.append(
                (
                    f"the outcomes with value {mb.value}: probability {mb.prob}",
                    f"{self.script}_{_clean(name)}_value_{i}",
                    self.lit_stmt(p, f"R_g{i}"),
                    pr,
                )
            )
        claims = []
        for br, image in zip(raw.branches, images, strict=True):
            names = {**self.size_names(), **{b.symbol: f"k{j}" for j, b in enumerate(br.free)}}
            binders = " ".join(
                f"∀ {names[b.symbol]} : ℕ, {names[b.symbol]} < {lean_nat(b.hi + 1, names)} →"
                for b in br.free
            )
            claims.append(
                f"{binders} {lean_nat(self.outcome_fn(br.value), names)} = "
                f"{lean_nat(image, names)}".strip()
            )
        vals = [lean_nat(m.value, self.size_names()) for m in mapped.branches]
        claims += [f"{a} ≠ {b}" for i, a in enumerate(vals) for b in vals[i + 1 :]]
        parts.append(
            (
                "the value of each outcome of the measurement, the printed values distinct",
                f"{self.script}_{_clean(name)}_values",
                " ∧ ".join(f"({c})" for c in claims),
                "⟨" + ", ".join("by omega" for _ in claims) + "⟩",
            )
        )
        return decls, parts

    def pushforward(self, name: str, raw: Any, mapped: Any) -> tuple[str, str, str, str]:
        """Every outcome of ``raw`` maps to the value of a branch of ``mapped`` of the same
        probability, the branches' values distinct."""
        fn = self.outcome_fn
        if len(mapped.branches) == 1 and not mapped.branches[0].free:
            return self.pushforward_one(name, raw, mapped)
        for m in mapped.branches:
            for r in sympy.sympify(m.value).atoms(sympy.Mod):
                if r.free_symbols & {b.symbol for b in m.free}:
                    raise CertifyError("a printed value {} that several outcomes share", m.value)
        used: list[int] = []
        claims = []
        for br in raw.branches:
            image = sympy.simplify(fn(br.value))
            match = None
            for m_i, mb in enumerate(mapped.branches):
                if m_i in used or len(mb.free) != len(br.free):
                    continue
                sub = {f.symbol: g.symbol for f, g in zip(mb.free, br.free, strict=True)}
                same_range = all(
                    sympy.expand(f.hi - g.hi) == 0 for f, g in zip(mb.free, br.free, strict=True)
                )
                if (
                    same_range
                    and self.same_value(sympy.sympify(mb.value).xreplace(sub), image, br.free)
                    and sympy.simplify(sympy.sympify(mb.prob).xreplace(sub) - br.prob) == 0
                ):
                    match = m_i
                    break
            if match is None:
                raise CertifyError("an outcome whose image is no printed branch of its probability")
            used.append(match)
            names = {**self.size_names(), **{b.symbol: f"k{j}" for j, b in enumerate(br.free)}}
            binders = " ".join(
                f"∀ {names[b.symbol]} : ℕ, {names[b.symbol]} < {lean_nat(b.hi + 1, names)} →"
                for b in br.free
            )
            target = sympy.sympify(mapped.branches[match].value).xreplace(
                {
                    f.symbol: g.symbol
                    for f, g in zip(mapped.branches[match].free, br.free, strict=True)
                }
            )
            claims.append(
                f"{binders} {lean_nat(fn(br.value), names)} = {lean_nat(target, names)}".strip()
            )
        if len(used) != len(mapped.branches):
            raise CertifyError("a printed branch that is no image")
        if any(true_div(fn(br.value)) for br in raw.branches):
            return self.pushforward_rat(name, raw, mapped, used)
        distinct = []
        for a_i, ma in enumerate(mapped.branches):
            for b_i, mb in enumerate(mapped.branches):
                if b_i < a_i:
                    continue
                na = {**self.size_names(), **{f.symbol: f"a{j}" for j, f in enumerate(ma.free)}}
                nb = {**self.size_names(), **{f.symbol: f"b{j}" for j, f in enumerate(mb.free)}}
                bind = " ".join(
                    [
                        f"∀ {na[f.symbol]} : ℕ, {na[f.symbol]} < {lean_nat(f.hi + 1, na)} →"
                        for f in ma.free
                    ]
                    + [
                        f"∀ {nb[f.symbol]} : ℕ, {nb[f.symbol]} < {lean_nat(f.hi + 1, nb)} →"
                        for f in mb.free
                    ]
                )
                va, vb = lean_nat(ma.value, na), lean_nat(mb.value, nb)
                if a_i == b_i:
                    if not ma.free:
                        continue
                    eqs = " ∧ ".join(
                        f"{na[f.symbol]} = {nb[g.symbol]}"
                        for f, g in zip(ma.free, mb.free, strict=True)
                    )
                    distinct.append(f"{bind} {va} = {vb} → {eqs}")
                else:
                    distinct.append(f"{bind} {va} ≠ {vb}")
        allc = claims + distinct
        hyps, haves = self.div_facts()
        tac = (
            "first | omega "
            "| (intro k hk; rw [Nat.add_div_of_dvd_right (dvd_mul_of_dvd_left HD _), "
            "Nat.div_eq_of_lt hk, add_zero]) "
            "| (intro k hk; rw [Nat.add_div_of_dvd_right (Dvd.dvd.mul_left HD _), "
            "Nat.div_eq_of_lt hk, add_zero]) "
            "| (intro a ha b hb h; obtain ⟨q, hq⟩ := HD; "
            "have hq0 : 0 < q := Nat.pos_of_ne_zero (by rintro rfl; simp at hq; omega); "
            "rw [hq, Nat.mul_assoc, Nat.mul_assoc, Nat.mul_div_cancel_left _ HR, "
            "Nat.mul_div_cancel_left _ HR] at h; exact Nat.eq_of_mul_eq_mul_left hq0 h)"
        )
        body = (
            f"by ({tac})" if len(allc) == 1 else "⟨" + ", ".join(f"by ({tac})" for _ in allc) + "⟩"
        )
        stmt = " ∧ ".join(f"({c})" for c in allc)
        if hyps:
            stmt = " → ".join(hyps) + " → " + stmt
            intros = " ".join(f"h_a{i}" for i in range(len(hyps)))
            body = f"by\n  intro {intros}\n{haves}  exact {body}"
        return (
            (
                "every outcome of the measurement maps to a printed value of its probability, the "
                "printed values distinct"
            ),
            f"{self.script}_{_clean(name)}_values",
            stmt,
            body,
        )

    def pushforward_rat(
        self, name: str, raw: Any, mapped: Any, used: Sequence[int]
    ) -> tuple[str, str, str, str]:
        """``pushforward`` over ``ℚ``: each floor of an image read as its quotient under the
        assumed divisibility ``D2 = D1 q``."""
        fn = self.outcome_fn
        hyps, haves = self.div_facts()
        div = next(
            (
                x.lhs.args
                for x in self.assumptions
                if isinstance(x, sympy.Eq) and x.rhs == 0 and isinstance(x.lhs, sympy.Mod)
            ),
            None,
        )
        if div is None:
            raise CertifyError("a rational outcome without an assumed divisibility")
        d2, d1 = div
        qs = sympy.Symbol("q_", integer=True, positive=True)
        nz = (
            "first | exact Nat.cast_ne_zero.2 (by omega) "
            "| exact Nat.cast_ne_zero.2 (pow_ne_zero _ (by omega)) "
            "| exact Nat.cast_ne_zero.2 (Nat.mul_ne_zero (by omega) (by omega))"
        )
        q0 = (
            "obtain ⟨q, hq⟩ := HD; have hq0 : 0 < q := Nat.pos_of_ne_zero "
            "(by rintro rfl; simp at hq <;> omega); "
            "have h2 : (q : ℚ) ≠ 0 := (by exact_mod_cast hq0.ne'); "
        )
        claims: list[tuple[str, str]] = []
        for br, m_i in zip(raw.branches, used, strict=True):
            names = {**self.size_names(), **{b.symbol: f"k{j}" for j, b in enumerate(br.free)}}
            nq = {**names, qs: "q"}
            image = fn(br.value)
            mb = mapped.branches[m_i]
            target = sympy.sympify(mb.value).xreplace(
                {f.symbol: g.symbol for f, g in zip(mb.free, br.free, strict=True)}
            )
            binders = " ".join(
                f"∀ {names[b.symbol]} : ℕ, {names[b.symbol]} < {lean_nat(b.hi + 1, names)} →"
                for b in br.free
            )
            intro = " ".join(f"k{j} hk{j}" for j in range(len(br.free)))
            hks = ", ".join(f"hk{j}" for j in range(len(br.free)))
            hfl, rws = [], []
            for i, fl in enumerate(sorted(sympy.sympify(image).atoms(sympy.floor), key=str)):
                num, den = sympy.fraction(sympy.together(fl.args[0]))
                w, _ = sympy.div(
                    sympy.expand(num.subs(d2, d1 * qs)), sympy.expand(den.subs(d2, d1 * qs))
                )
                hfl.append(
                    f"have hfl{i} : {lean_nat(fl, names)} = {lean_nat(w, nq)} := "
                    f"Nat.div_eq_of_lt_le (by (try rw [hq]) <;> nlinarith [{hks}]) "
                    f"(by (try rw [hq]) <;> nlinarith [{hks}]); "
                )
                rws.append(f"hfl{i}")
            den_t = lean_rat(sympy.fraction(sympy.together(target))[1], names)
            tac = (
                f"intro {intro}; {q0}{''.join(hfl)}"
                + (f"rw [{', '.join(rws)}]; " if rws else "")
                + f"have h1 : {den_t} ≠ 0 := (by {nz}); "
                + "(try rw [hq]); first | (push_cast; field_simp; done) "
                + "| (push_cast; field_simp; ring)"
            )
            claims.append(
                (f"{binders} {lean_rat(image, names)} = {lean_rat(target, names)}".strip(), tac)
            )
        for a_i, ma in enumerate(mapped.branches):
            for b_i, mb in enumerate(mapped.branches):
                if b_i < a_i or (a_i == b_i and not ma.free):
                    continue
                na = {**self.size_names(), **{f.symbol: f"a{j}" for j, f in enumerate(ma.free)}}
                nb = {**self.size_names(), **{f.symbol: f"b{j}" for j, f in enumerate(mb.free)}}
                bind = " ".join(
                    [
                        f"∀ {na[f.symbol]} : ℕ, {na[f.symbol]} < {lean_nat(f.hi + 1, na)} →"
                        for f in ma.free
                    ]
                    + [
                        f"∀ {nb[f.symbol]} : ℕ, {nb[f.symbol]} < {lean_nat(f.hi + 1, nb)} →"
                        for f in mb.free
                    ]
                )
                va, vb = lean_rat(ma.value, na), lean_rat(mb.value, nb)
                ia = " ".join(f"a{j} ha{j}" for j in range(len(ma.free)))
                ib = " ".join(f"b{j} hb{j}" for j in range(len(mb.free)))
                den_t = lean_rat(sympy.fraction(sympy.together(ma.value))[1], na)
                if a_i == b_i:
                    eqs = " ∧ ".join(
                        f"{na[f.symbol]} = {nb[g.symbol]}"
                        for f, g in zip(ma.free, mb.free, strict=True)
                    )
                    tac = (
                        f"intro {ia} {ib} h; have h1 : {den_t} ≠ 0 := (by {nz}); "
                        "first | (rw [div_left_inj' h1] at h; exact_mod_cast h) "
                        "| (field_simp at h; exact_mod_cast h)"
                    )
                    claims.append((f"{bind} {va} = {vb} → {eqs}", tac))
                else:
                    claims.append((f"{bind} {va} ≠ {vb}", f"intro {ia} {ib}; norm_num"))
        stmt = " ∧ ".join(f"({c})" for c, _ in claims)
        parts = [f"by\n    {t}" for _, t in claims]
        body = parts[0] if len(parts) == 1 else "⟨" + ",\n  ".join(f"({p})" for p in parts) + "⟩"
        if hyps:
            stmt = " → ".join(hyps) + " → " + stmt
            intros = " ".join(f"h_a{i}" for i in range(len(hyps)))
            body = f"by\n  intro {intros}\n{haves}  exact {body}"
        return (
            (
                "every outcome of the measurement maps to a printed value of its probability, the "
                "printed values distinct"
            ),
            f"{self.script}_{_clean(name)}_values",
            stmt,
            body,
        )

    def same_value(self, a: sympy.Expr, b: sympy.Expr, free: Sequence[Any]) -> bool:
        """Whether ``a = b`` given the assumed divisibilities and the indices' ranges."""
        if sympy.simplify(a - b) == 0:
            return True
        subs = {}
        for x in self.assumptions:
            if isinstance(x, sympy.Eq) and x.rhs == 0 and isinstance(x.lhs, sympy.Mod):
                d2, d1 = x.lhs.args
                subs[d2] = d1 * sympy.Dummy("q", integer=True, positive=True)
        if not subs:
            return False
        a2, b2 = sympy.sympify(a).subs(subs), sympy.sympify(b).subs(subs)
        a2, b2 = sympy.simplify(a2), sympy.simplify(b2)
        zero = {}
        for f in free:
            for fl in a2.atoms(sympy.floor) | b2.atoms(sympy.floor):
                num, den = sympy.fraction(sympy.together(fl.args[0]))
                if num == f.symbol and sympy.expand(den - (f.hi + 1)) == 0:
                    zero[fl] = sympy.Integer(0)
        return bool(sympy.simplify(a2.xreplace(zero) - b2.xreplace(zero)) == 0)

    def size_names(self) -> dict[sympy.Symbol, str]:
        """Lean names of the dimension and width symbols as natural numbers."""
        out: dict[sympy.Symbol, str] = {}
        for i, s in enumerate(self.vs.dsyms):
            out[s] = f"(V.ρ.dv {i})"
        for w in self.vs.widths:
            out[w] = w.name
        return out

    def div_facts(self) -> tuple[list[str], str]:
        """The assumptions as hypotheses, and ``HD : D1 ∣ D2``, ``HR : 0 < D1`` over ``ℕ`` for
        the first assumed divisibility."""
        props = [f"({self.lean_prop(a)})" for a in self.assumptions]
        for i, a in enumerate(self.assumptions):
            if isinstance(a, sympy.Eq) and a.rhs == 0 and isinstance(a.lhs, sympy.Mod):
                names = self.size_names()
                d2, d1 = (lean_nat(x, names) for x in a.lhs.args)
                haves = (
                    f"  have HD : {d1} ∣ {d2} := Int.natCast_dvd_natCast.1 (by push_cast; "
                    f"exact Int.dvd_of_emod_eq_zero h_a{i})\n"
                    f"  have HR : 0 < {d1} := by first | omega | positivity\n"
                )
                return props, haves
        return props, ""

    def pushforward_one(self, name: str, raw: Any, mapped: Any) -> tuple[str, str, str, str]:
        """Every outcome of ``raw`` maps to the value of the single branch of ``mapped``."""
        target = mapped.branches[0].value
        claims = []
        for br in raw.branches:
            names = {
                **self.size_names(),
                **{b.symbol: f"k{j}_{b.symbol.name.strip('_')}" for j, b in enumerate(br.free)},
            }
            image = self.outcome_fn(br.value)
            binders = "".join(
                f"∀ {names[b.symbol]} : ℕ, {names[b.symbol]} < {lean_nat(b.hi + 1, names)} → "
                for b in br.free
            )
            claims.append(f"{binders}{lean_nat(image, names)} = {lean_nat(target, names)}")
        stmt = " ∧ ".join(f"({c})" for c in claims)
        return (
            f"every outcome of the measurement maps to {shown([target])[0]}",
            f"{self.script}_{_clean(name)}_values",
            stmt,
            "by omega" if len(claims) == 1 else "⟨" + ", ".join("by omega" for _ in claims) + "⟩",
        )

    def lean_int(self, e: sympy.Basic) -> str:
        """An integer expression over dimension and width symbols and parameters as Lean
        text."""
        vs = self.vs
        if isinstance(e, sympy.Integer):
            return f"({int(e)} : ℤ)"
        if isinstance(e, sympy.Symbol):
            if e in vs.dsyms:
                return f"(V.ρ.dv {vs.dsyms.index(e)} : ℤ)"
            if e in vs.widths:
                return f"({e.name} : ℤ)"
            return f"ν {vs.var(e)}"
        if isinstance(e, sympy.Add):
            return "(" + " + ".join(self.lean_int(a) for a in e.args) + ")"
        if isinstance(e, sympy.Mul):
            return "(" + " * ".join(self.lean_int(a) for a in e.args) + ")"
        if isinstance(e, sympy.Pow) and e.exp.is_Integer and int(e.exp) >= 0:
            return f"({self.lean_int(e.base)} ^ {int(e.exp)})"
        if isinstance(e, sympy.Pow) and isinstance(e.exp, sympy.Symbol):
            if e.exp not in vs.widths and (
                e.exp in vs.dsyms or e.exp in vs.ids or e.exp.name in vs.params
            ):
                raise CertifyError("the assumption term {}", e)
            if e.exp not in vs.widths:
                vs.widths.append(e.exp)
            return f"({self.lean_int(e.base)} ^ {e.exp.name})"
        if isinstance(e, sympy.Mod):
            return f"({self.lean_int(e.args[0])} % {self.lean_int(e.args[1])})"
        raise CertifyError("the assumption term {}", e)

    def lean_prop(self, a: sympy.Basic) -> str:
        """An assumption as a Lean proposition."""
        ops = {
            sympy.Eq: "=",
            sympy.Ne: "≠",
            sympy.Lt: "<",
            sympy.Le: "≤",
            sympy.Gt: ">",
            sympy.Ge: "≥",
        }
        for cls, op in ops.items():
            if isinstance(a, cls):
                return f"{self.lean_int(a.lhs)} {op} {self.lean_int(a.rhs)}"
        if isinstance(a, sympy.And):
            return " ∧ ".join(f"({self.lean_prop(x)})" for x in a.args)
        raise CertifyError("the assumption {}", a)

    def assumed(self, stmt: str, proof: str) -> tuple[str, str]:
        """The statement and proof with every assumption a hypothesis on each valuation."""
        if not self.assumptions:
            return stmt, proof
        props = [self.lean_prop(a) for a in self.assumptions]
        proof = proof.replace("⟪ASM⟫", " ".join(f"h_a{i}" for i in range(len(props))))
        hyp = " → ".join(f"({p})" for p in props)
        under = " ".join(f"h_a{i}" for i in range(len(props)))
        if stmt.startswith(f"∀ ν : ℕ → ℤ, {hyp} → "):
            return stmt, proof
        if stmt.startswith("∀ ν : ℕ → ℤ, "):
            return (
                f"∀ ν : ℕ → ℤ, {hyp} → {stmt[len('∀ ν : ℕ → ℤ, ') :]}",
                f"fun ν {under} => ({proof}) ν",
            )
        if " = fun ν => " in stmt:
            lhs, rhs = stmt.split(" = fun ν => ", 1)
            body = f"{lhs} ν = {rhs}"
        else:
            lhs, rhs = stmt.split(" = ", 1)
            body = f"{lhs} ν = {rhs} ν"
        return (f"∀ ν : ℕ → ℤ, {hyp} → {body}", f"fun ν {under} => congrFun ({proof}) ν")

    def bounds_needed(self, used: Sequence[sympy.Expr]) -> list[str]:
        """The bounds on symbols the hypotheses add to the program's assumptions; ``used`` the
        loop counts."""
        vs, fl = self.vs, self.floors()
        out = []
        for s, k in zip(vs.dsyms, fl, strict=True):
            if s in vs.powers or s in vs.size_dims.values() or k < 2:
                continue
            if (self.width_low(s) or 0) < k:
                out.append(f"{s} >= {k}")
        for n in vs.widths:
            k = self.width_floor(n) if vs.needs_width else 1 if n in vs.size_dims else 0
            if k and (self.width_low(n) or 0) < k:
                out.append(f"{n} >= {k}")
        for e in used:
            if not e.is_nonnegative and not (
                isinstance(e, sympy.Symbol) and (self.width_low(e) or -1) >= 0
            ):
                out.append(f"{e} >= 0")
        return out

    def witness(
        self,
        thm: str,
        hyps: Sequence[tuple[str, str]],
        statements: Sequence[str],
        rows: Sequence[tuple[int, str, str]],
    ) -> list[str]:
        """The theorem that some values meet every hypothesis of ``statements`` together."""
        vs = self.vs
        text = " ".join(statements)
        counted = list(dict.fromkeys(re.findall(r"∀ c ∈ [^,]*\.counts, 0 ≤ ipDen ν c", text)))
        ranges = list(dict.fromkeys(re.findall(r"RgOK V \w+ ν", text)))
        links = [
            (int(v), n)
            for v, n in dict.fromkeys(re.findall(r"ν (\d+) = \(([^\W\d]\w*) : ℤ\) →", text))
        ]
        counts_used = [c for _, p in self.decls for c in counts(p)] if counted else []
        dims, widths, nus = self.witness_values(links, counts_used)
        props = [self.lean_prop(a) for a in self.assumptions]
        order = str(self.loc_order)
        nat = [(a, t) for a, t in hyps if t == "ℕ"]
        rest = [(a, t) for a, t in hyps if t != "ℕ"]
        num = "by norm_num [WV, WN, DiracULA.LWit.wit_dv, DiracULA.LWit.wnu]"
        goals = [("DiracULA.LWit.wit_ok _ _ LOCP _ (by norm_num) (by decide) (by decide +kernel)")]
        goals += [str(widths[a]) for a, _ in nat]
        shown = ["V.ρ.OK"]
        for a, t in rest:
            shown.append(f"({t})")
            atom = re.search(r"V\.ρ\.atom (\d+)", t)
            at = f"{lean_nats(dims)} {order} WB {int(atom[1]) // 2 if atom else 0}"
            if a.startswith("h_re_"):
                goals.append(f"DiracULA.LWit.wit_real {at} (by decide +kernel)")
            elif a.startswith("h_un_"):
                goals.append(f"DiracULA.LWit.wit_unit {at} (by decide +kernel)")
            elif a.startswith("h_val_"):
                goals.append(f"DiracULA.LWit.wit_val {at} _ (by decide +kernel)")
            else:
                goals.append(num)
        for t in [*props, *(f"ν {v} = ({n} : ℤ)" for v, n in links)]:
            shown.append(f"({t})")
            goals.append(num)
        for t in counted:
            shown.append(f"({t})")
            goals.append("by decide +kernel")
        for t in ranges:
            shown.append(f"({t})")
            goals.append("DiracULA.LWit.rg_ok _ _ _ _ _ (by decide +kernel)")
        exists = "".join(f"∃ {a} : ℕ, " for a, _ in nat)
        head, tail = shown[0], shown[1:]
        stmt = f"∃ (V : LV) (ν : ℕ → ℤ), {head}"
        if nat or tail:
            stmt += f" ∧ {exists}{' ∧ '.join(tail) or 'True'}"
        if nat and not tail:
            goals.append("trivial")
        used = [e for e in vs.count_exprs if counts_used]
        self.restrictions = self.bounds_needed(used)
        val = ", ".join(f"({k}, {a}, {b})" for k, a, b in rows)
        nu_text = ", ".join(f"({k}, {v})" for k, v in sorted(nus.items()))
        name = f"{thm}_hyps"
        return [
            f"def WB : List (ℕ × DiracULA.LLoc.Cyc × DiracULA.LLoc.Cyc) := [{val}]\n",
            (
                "/-- Values that meet the hypotheses. -/\nnoncomputable def WV : LV := "
                f"DiracULA.LWit.wit {lean_nats(dims)} {order} WB\n"
            ),
            f"def WN : ℕ → ℤ := DiracULA.LWit.wnu [{nu_text}]\n",
            "/-- The hypotheses of every theorem below hold together at some values. -/",
            f"theorem {name} :",
            f"    {stmt} :=",
            f"  ⟨WV, WN, {', '.join(goals)}⟩".replace("LOCP", lean_nats(Z.primes(self.loc_order))),
            "",
            f"#print axioms {name}",
            "",
        ]

    def witness_values(
        self, links: Sequence[tuple[int, str]], counted: Sequence[Y.IPoly]
    ) -> tuple[list[int], dict[str, int], dict[int, int]]:
        """Dimensions, widths and index variables that meet the floors, the assumptions, the
        links ``ν v = n`` and ``0 <= c`` for the loop counts ``counted``."""
        vs, fl = self.vs, self.floors()
        width = {n.name: n for n in vs.widths}
        linked = {v: width[n] for v, n in links}
        low: dict[Any, int] = {}
        for s, k in zip(vs.dsyms, fl, strict=True):
            if s not in vs.powers and s not in vs.size_dims.values():
                low[s] = max(k, 1)
        for n in vs.widths:
            k = self.width_floor(n) if vs.needs_width else 1 if n in vs.size_dims else 0
            low[n] = max(k, low.get(n, 0))
        key: dict[sympy.Symbol, Any] = {}
        tests: list[tuple[set[Any], Callable[[Mapping[Any, int]], bool]]] = []
        marks = {0, 1, 2, 3}
        for a in self.assumptions:
            for x in cast(set[sympy.Symbol], a.free_symbols):
                if x not in low:
                    v = vs.var(x)
                    key[x] = linked.get(v, v)
                    low.setdefault(key[x], 0 if x.is_nonnegative else -3)
            for c in a.atoms(sympy.Integer):
                marks |= {int(c) - 1, int(c), int(c) + 1}

            def holds(got: Mapping[Any, int], a: sympy.Basic = a) -> bool:
                sub = {x: sympy.Integer(got[key.get(x, x)]) for x in a.free_symbols}
                return bool(a.xreplace(sub) == sympy.true)

            tests.append(({key.get(x, x) for x in a.free_symbols}, holds))
        for p in counted:
            for v in {v for m, _ in p for v in m}:
                low.setdefault(linked.get(v, v), 0)

            def nonneg(got: Mapping[Any, int], p: Y.IPoly = p) -> bool:
                return sum(c * math.prod(got[linked.get(v, v)] for v in m) for m, c in p) >= 0

            tests.append(({linked.get(v, v) for m, _ in p for v in m}, nonneg))
        order = sorted(low, key=lambda x: -sum(x in q for q, _ in tests))
        got: dict[Any, int] = {}
        left = [20000]

        def search(i: int) -> bool:
            if i == len(order):
                return True
            x = order[i]
            free = [low[x] + j for j in range(4)] + [m for m in sorted(marks) if m > low[x] + 3]
            due = [f for q, f in tests if x in q and q <= {*got, x}]
            for v in sorted(free, key=lambda v: (v < 0, abs(v))):
                left[0] -= 1
                if left[0] < 0:
                    return False
                got[x] = v
                try:
                    if all(f(got) for f in due) and search(i + 1):
                        return True
                except (TypeError, ValueError, ZeroDivisionError):
                    pass
                del got[x]
            return False

        if not search(0) or any(got[n] > 2000 for n in vs.widths):
            raise CertifyError("no values that meet the assumptions together were found")
        sizes: dict[sympy.Basic, int] = {}
        for s in vs.dsyms:
            if s in vs.powers:
                base, e = vs.powers[s]
                at = {n: sympy.Integer(got[n]) for n in e.free_symbols}
                b = int(base) if base.is_Integer else got[base]
                sizes[s] = b ** int(sympy.sympify(e).xreplace(at))
            elif s in vs.size_dims.values():
                sizes[s] = next(got[n] for n, z in vs.size_dims.items() if z == s)
            else:
                sizes[s] = got[s]
        nus = {v: got[linked.get(v, v)] for v in [*linked, *(x for x in got if type(x) is int)]}
        return [sizes[s] for s in vs.dsyms], {n.name: got[n] for n in vs.widths}, nus

    def source(
        self,
        what: str,
        thm: str,
        stmt: str,
        proof: str,
        extra: Sequence[str],
        more: Sequence[tuple[str, str, str, str]],
    ) -> str:
        vs = self.vs
        extra, more = list(extra), list(more)
        for i, (psi, levels, kt, norm) in enumerate(self.nrm_obls):
            inn = self.declare(
                ("nrm_in", i),
                f"ninner_{i}",
                f"<s|s> of normalise #{i}",
                Prog("inn", (levels, psi, psi)),
            )
            kleaf = Prog("leaf", ([kt],))
            sb = self.declare(
                ("nrm_b", i),
                f"nunit_{i}",
                f"k² <s|s> of normalise #{i}",
                Prog("mul", (Prog("mul", (kleaf, kleaf)), inn)),
            )
            db, pb = self.lit(sb, scalar_terms(self.vs, sympy.Integer(1)), f"_n{i}", "One.")
            hyb, ub = self.lit_use(sb, pb, "hc")
            bind, hnames = self.binders(hyb)
            extra += [
                f"/-- The coefficient 1/({norm}). -/\ndef KT_n{i} : ATm :=\n  {self.text.tm(kt)}\n",
                db,
            ]
            more.append(
                (
                    f"normalise #{i} is its argument over the root of its norm",
                    f"{thm}_nrm_{i}",
                    (
                        f"∀ ν : ℕ → ℤ, {bind}(Prog.mul (.leaf [KT_n{i}]) {psi.name}).sem V ν = "
                        f"((Real.sqrt ({inn.name}.sem V ν).re : ℝ) : ℂ)⁻¹ * {psi.name}.sem V ν"
                    ),
                    (
                        f"fun ν {hnames} => nrm_scale V hρ _ {psi.name} KT_n{i} "
                        f"(by decide +kernel) ν {ub}"
                    ),
                )
            )
        self.nrm_obls = []
        for i, (title, prog, value) in enumerate(self.side_obls):
            prog = self.declare(("side", i, title), f"side_{i}", title, prog)
            if i in self.side_rgs:
                rg = self.side_rgs[i]
                self.check_rg(prog, value, rg)
                d = "\n".join(
                    [
                        self.rg_decl(rg, f"RG_s{i}"),
                        f"/-- {title} -/\ndef R_s{i} : List ATm :=\n  {self.text.ex(value)}\n",
                        *self.hint_decls(f"_s{i}"),
                    ]
                )
                st = f"∀ ν : ℕ → ℤ, RgOK V RG_s{i} ν → {prog.name}.sem V ν = axDen V ν R_s{i}"
                pr = (
                    f"certify_rg V hρ FL FLOK PW PWOK RG_s{i} {prog.name} R_s{i} SYM_s{i} "
                    f"NF_s{i} " + DECIDES
                )
                extra.append(d)
                more.append((title, f"{thm}_side_{i}", st, pr))
                continue
            d, pr = self.lit(prog, value, f"_s{i}", title)
            extra.append(d)
            more.append((title, f"{thm}_side_{i}", self.lit_stmt(prog, f"R_s{i}"), pr))
        self.side_obls = []
        self.side_rgs = {}
        stmt, proof = self.assumed(stmt, proof)
        more = [
            (w, t, *self.assumed(st, pr))
            if " = " in st and not st.startswith("(")
            else (w, t, st, pr)
            for w, t, st, pr in more
        ]
        fl = self.floors()
        if any(self.floor_seen.get(s, {k}) != {k} for s, k in zip(vs.dsyms, fl, strict=True)):
            raise FloorsMoved("the bounds of the sizes")
        for i, s in enumerate(vs.dsyms):
            self.text.dms[(1, tuple([0] * i + [1]))] = f"dim_{_clean(s.name)}"
        dims = []
        for i, s in enumerate(vs.dsyms):
            shown = f"{vs.powers[s][0]}^{vs.powers[s][1]}" if s in vs.powers else s.name
            shown = next((f"of value {n}" for n, z in vs.size_dims.items() if z == s), shown)
            dims.append(
                f"/-- The dimension {shown}, `V.ρ.dv {i}`. -/\n"
                f"def dim_{_clean(s.name)} : DMon := ⟨1, {lean_nats([0] * i + [1])}⟩"
            )
        hyps = []
        for i, s in enumerate(vs.dsyms):
            if s not in vs.powers:
                hyps.append((f"h_{_clean(s.name)}", f"{fl[i]} ≤ V.ρ.dv {i}"))
        for n in vs.widths:
            hyps.append((n.name, "ℕ"))
            if vs.needs_width:
                hyps.append((f"h_{n.name}", f"{self.width_floor(n)} ≤ {n.name}"))
            if n in vs.size_dims:
                j = vs.dsyms.index(vs.size_dims[n])
                hyps.append((f"h_{n.name}_size", f"V.ρ.dv {j} = {n.name}"))
        lows = {}
        for s in vs.dsyms:
            if s in vs.powers:
                got = self.offset_low(vs.powers[s][1])
                if got is not None:
                    lows[got[0]] = got[1]
        for n, lo in lows.items():
            hyps.append((f"h_{n.name}_lo", f"{lo} ≤ {n.name}"))
        pw_cases = []
        for s, (base, n) in vs.powers.items():
            j = vs.dsyms.index(s)
            ex = exp_text(n)
            rhs = f"V.ρ.dv {vs.dsyms.index(base)} ^ {ex}" if base in vs.dsyms else f"{base} ^ {ex}"
            hname = f"h_{_clean(s.name)}"
            hyps.append((hname, f"V.ρ.dv {j} = {rhs}"))
            dnames = f"dim_{_clean(s.name)}" + (
                f", dim_{_clean(base.name)}" if base in vs.dsyms else ""
            )
            pw_cases.append(
                f"  · exact ⟨by simp [{dnames}, DMon.den, npow] <;> omega, {ex}, "
                f"by simp [{dnames}, DMon.den, npow, {hname}]⟩"
            )
        rs_lines: list[str] = []
        rsok = ""
        if self.real_any:
            for k in self.real_any:
                c = f"V.ρ.atom {2 * k}"
                hyps.append((f"h_re_{_clean(vs.catoms[k].name)}", f"starRingEnd ℂ ({c}) = {c}"))
            pats = " | ".join(["rfl"] * len(self.real_any))
            rs_lines = [
                (
                    "/-- The coefficient atoms of integer parameters, real. -/\n"
                    f"def RS : List ℕ := {lean_nats(self.real_any)}\n"
                )
            ]
            rsok = (
                "(fun j hj => by simp only [RS, List.mem_cons, List.not_mem_nil, or_false] at hj; "
                f"rcases hj with {pats} <;> assumption)"
            )
        usok = ""
        if self.unit_any:
            for k in self.unit_any:
                c = f"V.ρ.atom {2 * k}"
                hyps.append((f"h_un_{_clean(vs.catoms[k].name)}", f"{c} * starRingEnd ℂ ({c}) = 1"))
            pats = " | ".join(["rfl"] * len(self.unit_any))
            rs_lines.append(
                "/-- The coefficient atoms of angles, of modulus 1. -/\n"
                f"def US : List ℕ := {lean_nats(self.unit_any)}\n"
            )
            usok = (
                "(fun j hj => by simp only [US, List.mem_cons, List.not_mem_nil, or_false] at hj; "
                f"rcases hj with {pats} <;> assumption)"
            )
        bs_lines: list[str] = []
        locm = str(self.loc_order)
        if self.loc_any:
            rows = []
            for k, c in enumerate(vs.catoms):
                if c in vs.bases:
                    val, inv = (cyc_text(a) for a in self.lifted(c, self.loc_order))
                    rows.append((k, val, inv))
                    hyps.append(
                        (f"h_val_{k}", f"V.ρ.atom {2 * k} = DiracULA.LLoc.cyD {locm} {val}")
                    )
            bs_lines = [
                (
                    "/-- `(k, a, a')` for each coefficient atom `2 k` that is a number: its value "
                    f"`Σ q ω_{locm}^j` over `(j, q)` in `a`, its inverse `a'`. -/\n"
                    "def BS : List (ℕ × DiracULA.LLoc.Cyc × DiracULA.LLoc.Cyc) := "
                    f"[{', '.join(f'({k}, {a}, {b})' for k, a, b in rows)}]\n"
                )
            ]
            n_bs = len(rows)
        hyp_text = " ".join(f"({a} : {b})" for a, b in hyps)
        args_text = " ".join(a for a, _ in hyps)
        parts = []
        for k, (whole, src, red, eq, nf, e, ns) in enumerate(self.reductions, 1):
            self.sym, self.nfs, self.rounds = e, ns, 1
            extra += [
                (
                    f"/-- The normal form of {whole.name}. -/\ndef R_r{k} : List ATm :=\n  "
                    f"{self.text.ex(nf)}\n"
                ),
                *self.hint_decls(f"_r{k}"),
            ]
            pr = f"certify_lit V hρ FL FLOK PW PWOK {src.name} R_r{k} SYM_r{k} NF_r{k} {DECIDES}"
            if eq is not None:
                pr = f"({eq} : {whole.name}.sem V = {src.name}.sem V).trans ({pr})"
            parts.append(
                (
                    f"{whole.name} equals its normal form",
                    f"{thm}_red_{k}",
                    f"{whole.name}.sem V = {red.name}.sem V",
                    pr,
                )
            )
        fl_cases = []
        for i, s in enumerate(vs.dsyms):
            if s in vs.powers and fl[i] >= 2:
                base, n = vs.powers[s]
                hb = f"h_{_clean(base.name)}" if base in vs.dsyms else "(by norm_num)"
                if fl[i] > 2 or (base in vs.dsyms and fl[vs.dsyms.index(base)] > 2):
                    pw = f"{int(base) if base.is_Integer else 2} ^ {self.width_floor(n)}"
                    if base in vs.dsyms:
                        hb = f"(le_trans (by norm_num) {hb})"
                    fl_cases.append(
                        f"  · simp only [flv, FL, List.getD_cons_succ, List.getD_cons_zero]\n"
                        f"    rw [h_{_clean(s.name)}]\n"
                        f"    exact le_trans (by norm_num : {fl[i]} ≤ {pw}) "
                        f"((Nat.pow_le_pow_left {hb} _).trans "
                        f"(Nat.pow_le_pow_right (by omega) h_{n.name}))"
                    )
                    continue
                hn = f"h_{n.name}" if isinstance(n, sympy.Symbol) else "(by omega)"
                fl_cases.append(
                    f"  · simp only [flv, FL, List.getD_cons_succ, List.getD_cons_zero]\n"
                    f"    exact pow_floor _ _ _ h_{_clean(s.name)} {hb} {hn}"
                )
            else:
                fl_cases.append("  · simp [flv, FL] <;> omega")
        fl_cases.append("  · simp [flv, FL]")
        fl_proof = (
            "fun i => by\n  rcases i with "
            + " | ".join(["_"] * len(vs.dsyms) + ["i"])
            + "\n"
            + "\n".join(fl_cases)
        )
        pw_text = "[" + ", ".join(f"({self.text.dm(a)}, {self.text.dm(b)})" for a, b in vs.pw) + "]"
        if vs.pw:
            pw_proof = (
                "by\n  intro p hp\n  simp only [PW, List.mem_cons, List.not_mem_nil, "
                "or_false] at hp\n  rcases hp with "
                + " | ".join(["rfl"] * len(vs.pw))
                + "\n"
                + "\n".join(pw_cases)
            )
        else:
            pw_proof = "by intro p hp; simp [PW] at hp"
        ctx_lines: list[str] = []
        ctxok = ""
        if self.ctx_any:
            wl, dv = self.wl(), self.dv()
            wl_text = ", ".join(f"({v}, {self.text.dm(d)}, {self.text.dm(n)})" for v, d, n in wl)
            dv_text = ", ".join(f"({self.text.dm(a)}, {self.text.dm(b)})" for a, b in dv)
            vs_used: list[tuple[int, str]] = []
            for v, _, _ in wl:
                if (v, vs.params[v - PAR]) not in vs_used:
                    vs_used.append((v, vs.params[v - PAR]))
            props = [self.lean_prop(a) for a in self.assumptions]
            hyp_a = " ".join(f"(h_a{i} : {q})" for i, q in enumerate(props))
            hyp_nu = " ".join(f"(h_ν{v} : ν {v} = ({n} : ℤ))" for v, n in vs_used)
            nus = [f"h_ν{v}" for v, _ in vs_used]

            def names(*ms: Y.DMon) -> list[str]:
                return [self.text.dms[m] for m in ms if m in self.text.dms]

            def power_h(m: Y.DMon) -> list[str]:
                return [f"h_{_clean(a.name)}" for a in vs.powers if vs.dmon(a) == m]

            def wl_case(d: Y.DMon, n: Y.DMon) -> str:
                simps = ", ".join([*names(d, n), "DMon.den", "npow", *nus, *power_h(n)])
                return f"    · exact ⟨by simp [{', '.join(nus)}], by simp [{simps}]⟩"

            wl_cases = [wl_case(d, n) for _, d, n in wl]
            dv_cases = []
            for (a, b), asm in zip(
                dv,
                [
                    k
                    for k, x in enumerate(self.assumptions)
                    if isinstance(x, sympy.Eq) and isinstance(x.lhs, sympy.Mod)
                ],
            ):
                simps = ", ".join([*names(a, b), "DMon.den", "npow", *power_h(a), *power_h(b)])
                pos = (
                    f"by simp only [{simps}, pow_zero, pow_one, one_mul, mul_one]; "
                    f"first | omega | exact Nat.pow_pos (by omega) | positivity"
                )
                dv_cases.append(
                    f"    · refine ⟨{pos}, {pos}, ?_⟩\n"
                    f"      simp only [{simps}, pow_zero, pow_one, one_mul, mul_one]\n"
                    "      exact Int.natCast_dvd_natCast.1 (by push_cast; "
                    f"exact Int.dvd_of_emod_eq_zero h_a{asm})"
                )

            def part(cases: list[str], n: int) -> str:
                if n == 0:
                    return "  · simp [CTX] at hw"
                return (
                    "  · simp only [CTX, List.mem_cons, List.not_mem_nil, or_false] at hw\n"
                    f"    rcases hw with {' | '.join(['rfl'] * n)}\n" + "\n".join(cases)
                )

            hyp_bind = " ".join(f"({a} : {b})" for a, b in hyps)
            ctx_lines = [
                (
                    f"/-- The context of the closing pass: loop counts that equal widths, assumed "
                    f"divisibilities. -/\n"
                    f"def CTX : Ctx := ⟨[], [{wl_text}], [{dv_text}]⟩\n"
                ),
                f"theorem ctxOK (V : LV){' ' if hyps else ''}{hyp_bind} "
                f"(ν : ℕ → ℤ) {hyp_a} {hyp_nu} : CtxOK V CTX ν := by\n"
                f"  refine ⟨fun j hj => by simp [CTX] at hj, fun w hw => ?_, fun w hw => ?_⟩\n"
                + part(wl_cases, len(wl))
                + "\n"
                + part(dv_cases, len(dv))
                + "\n",
            ]
            ctxok = f"(ctxOK V{' ' if hyps else ''}{' '.join(a for a, _ in hyps)})"
        params = ", ".join(
            [f"{n} is ν {PAR + k}" for k, n in enumerate(vs.params)]
            + [f"{c} is V.ρ.atom {2 * k}" for k, c in enumerate(vs.catoms)]
        )
        funcs = ", ".join(
            [f"{n} is V.fa {k}" for k, n in enumerate(vs.funcs)]
            + [
                f"k ↦ e^({sympy.sstr(e)}) at k = {kk} is V.fc {k}"
                for k, (kk, e) in enumerate(vs.cfuncs)
            ]
        )
        wd_lines: list[str] = []
        wdok = "(by intro w hw; cases hw)"
        wd_cases = []
        for a, (base, n) in vs.powers.items():
            if n in vs.size_dims:
                ds = [f"dim_{_clean(x.name)}" for x in (a, vs.size_dims[n])]
                ds += [f"dim_{_clean(base.name)}"] if base in vs.dsyms else []
                simps = f"{', '.join(ds)}, DMon.den, npow"
                wd_cases.append(
                    f"  · exact ⟨by simp [{simps}] <;> omega, "
                    f"by simp [{simps}, h_{_clean(a.name)}, h_{n.name}_size]⟩"
                )
        if wd_cases:
            wdok = f"(wdOK V{' ' if hyp_text else ''}{args_text})"
        if self.rep_any:
            wd_text = ", ".join(
                "(" + ", ".join(self.text.dm(m) for m in w) + ")" for w in self.wd()
            )
            wd_lines = [
                (
                    "/-- `(d, N, D)` for each power `N = d^D` of a width that is a dimension. -/\n"
                    f"def WD : List (DMon × DMon × DMon) := [{wd_text}]\n"
                )
            ]
            if wd_cases:
                wd_lines.append(
                    f"theorem wdOK (V : LV) {hyp_text} : DiracULA.LRep.WidthOK WD V.ρ := by\n"
                    "  intro w hw\n"
                    "  simp only [WD, List.mem_cons, List.not_mem_nil, or_false] at hw\n"
                    f"  rcases hw with {' | '.join(['rfl'] * len(wd_cases))}\n"
                    + "\n".join(wd_cases)
                    + "\n"
                )
        statements = [st for _, t, st, _ in [*parts, (what, thm, stmt, proof), *more] if t]
        wit_lines = self.witness(thm, hyps, statements, rows if self.loc_any else [])
        decls = [f"-- {c}\ndef {p.name} : Prog :=\n  {self.text.prog(p)}\n" for c, p in self.decls]
        sep = " " if hyp_text else ""
        flok = f"(flOK V{sep}{args_text})"
        pwok = f"(pwOK V{sep}{args_text})"
        lines = [
            "/-",
            f"  DiracULA certificate: {what} of {self.script}.ula",
            "  The program's meaning (Prog.sem) equals the stated value for every value of the",
            "  dimension and width symbols, parameters, functions and output registers"
            + (f", with {', '.join(self.restrictions)}." if self.restrictions else "."),
            *(
                [f"  Under the assumptions: {', '.join(map(sympy.sstr, self.assumptions))}."]
                if self.assumptions
                else []
            ),
            *(
                [f"  Not among the hypotheses: {', '.join(map(sympy.sstr, self.real_facts))}."]
                if self.real_facts
                else []
            ),
            f"  {thm}_hyps gives values that meet every hypothesis.",
            "  Variables: output register i is ν i, gate input register i is ν (IN + i)"
            + (f"; {params}" if params else "")
            + (f"; {funcs}" if funcs else "")
            + ".",
            *(
                [
                    (
                        "  Built-in values (DiracULA.LSym.gfn): for N = V.ρ.dv i, "
                        "u_N = e^(i asin(N^(-1/2))) is apF V (GB + 4 i) and q_N = 1/(u_N + 1/u_N) "
                        "is apF V (GB + 4 i + 2); acos(1 - 2/N) = 2 asin(N^(-1/2)) and "
                        "sqrt(N - 1) = sqrt(N)/(2 q_N)."
                    )
                ]
                if vs.gsyms
                else []
            ),
            *(
                [
                    (
                        "  Eigenvalue atoms: λ_j, w_j, h_a_r_m and each function value at "
                        "λ_j are coefficient atoms, so the theorem holds for all their values, in "
                        "particular for λ_j the roots of the matrix's characteristic polynomial q "
                        "(proved q(A) = 0, or the minimal polynomial of A is 0) "
                        "and w_j = 1/q'(λ_j)."
                    )
                ]
                if any(str(c).startswith(("λ_", "w_", "h_")) for c in vs.catoms)
                else []
            ),
            "-/",
            "import DiracULA.LGauss"
            if getattr(self, "gauss_any", False)
            else "import DiracULA.Lang",
            *(["import DiracULA.LRed"] if self.reductions else []),
            *(["import DiracULA.LRep"] if self.rep_any else []),
            *(["import DiracULA.LLocal"] if self.loc_any else []),
            "import DiracULA.LWit",
            "",
            "open DiracULA.Sym DiracULA.LSym DiracULA.Lang",
            "",
            "set_option linter.unusedVariables false",
            "set_option linter.unusedTactic false",
            "set_option linter.unnecessarySeqFocus false",
            "set_option maxHeartbeats 0",
            "set_option maxRecDepth 100000",
            "",
            *(d + "\n" for d in dims),
            *decls,
            *extra,
            f"/-- The dimension floors. -/\ndef FL : List ℕ := {lean_nats(list(fl))}\n",
            f"/-- The dimensions that are powers. -/\ndef PW : List (DMon × DMon) := {pw_text}\n",
            f"theorem flOK (V : LV){sep}{hyp_text} : FloorOK FL V.ρ :=",
            f"  {fl_proof}\n",
            f"theorem pwOK (V : LV){sep}{hyp_text} : PowOK PW V.ρ := {pw_proof}\n",
            *ctx_lines,
            *rs_lines,
            *wd_lines,
            *bs_lines,
        ]
        lines += wit_lines
        red_args = f"V hρ{sep}{args_text}"
        bsok = "(fun b hb => by cases hb)"
        if self.loc_any and n_bs:
            bsok = (
                "(fun b hb => by simp only [BS, List.mem_cons, List.not_mem_nil, or_false] at hb; "
                f"rcases hb with {' | '.join(['rfl'] * n_bs)} <;> assumption)"
            )
        for w, t, st, pr in [*parts, (what, thm, stmt, proof), *more]:
            if not t:
                continue
            pr = re.sub(r"RED(\d+)⟨⟩", rf"{thm}_red_\1 {red_args}", pr)
            lines += [
                "set_option maxHeartbeats 0 in",
                "set_option maxRecDepth 100000 in",
                f"/-- {w} -/",
                f"theorem {t} (V : LV) (hρ : V.ρ.OK){sep}{hyp_text} :",
                f"    {st} :=",
                "  "
                + pr.replace("BSOK", bsok)
                .replace("LOCM", locm)
                .replace("LOCP", lean_nats(Z.primes(self.loc_order)))
                .replace("RSOK", rsok)
                .replace("USOK", usok)
                .replace("WDOK", wdok)
                .replace("FLOK", flok)
                .replace("PWOK", pwok)
                .replace("CTXOK", ctxok)
                .replace("⟪ASM⟫", ""),
                "",
                f"#print axioms {t}",
                "",
            ]
        return "\n".join(lines)
