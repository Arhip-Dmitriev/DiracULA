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

"""Symbolic path-sum states and operators over qudit registers.

A :class:`State` is a tuple of registers and a sum of :class:`Term` s; a term is
``amp * sum_{bound} |k_1>|k_2>...`` with sympy expressions for the amplitude, the register
values and the bound ranges. Register r holds ``widths[r]`` qudits of dimension ``dims[r]``
(2 by default); its value is a big-endian base-``dims[r]`` integer in ``0..d^w-1``. Widths,
dimensions and values may be symbolic.

Operators (:class:`Gate`, :class:`Identity`, :class:`Power`, :class:`Tensor`,
:class:`Compose`, :class:`Outer`, :class:`Scaled`, :class:`OpSum`) act through
:func:`apply`. A gate is a callable from register values, widths and dimensions to a state,
so applying it is substitution. The tensor power of a one-qudit gate or state factors its
amplitude digit by digit: exponents linear in the input digit a, the output digit y and
``a*y`` become :class:`dsum` and :class:`ddot` (``pop`` and ``bitdot`` for qubits).

While :func:`apply` runs, a free symbol of an operator that meets a register of another
width or dimension is bound to that value (:func:`bind`), and the bound values are substituted
into the operator's output.

:func:`distribution` gives the Born distribution of measuring every register, derived from
the path sum by substitution and closed-form sums (never by enumerating paths); a
:class:`Mixed` state holds a density matrix as its vectorisation. :func:`inner` contracts a
bra with a ket.
"""

from __future__ import annotations

import functools
import itertools
import math
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, TypeAlias, cast

import numpy as np
import sympy  # type: ignore[import-untyped]  # sympy ships no py.typed marker

from diracula import circular

Expr: TypeAlias = sympy.Expr
GateFn: TypeAlias = Callable[[tuple[Expr, ...], tuple[Expr, ...], tuple[Expr, ...]], "State"]


def expand(e: object) -> Expr:
    """``sympy.expand`` keeping logarithms, power sums and power bases intact."""
    return sympy.expand(e, log=False, power_exp=False, power_base=False)


class PathSumError(Exception):
    """A path-sum operation that is undefined on its inputs."""


def _bit_count(v: int) -> int:
    return int(v).bit_count()


def _digits(v: int, d: int) -> Iterator[int]:
    v = int(v)
    while v:
        v, r = divmod(v, d)
        yield r


def _ints(*args: Expr) -> bool:
    return all(a.is_Integer for a in args)


class _IntFunction(sympy.Function):  # type: ignore[misc]
    """An integer-valued function."""

    def _eval_is_integer(self) -> bool:
        return True


class xor(_IntFunction):
    """Bitwise exclusive or of two non-negative integers."""

    nargs = 2

    @classmethod
    def eval(cls, a: Expr, b: Expr) -> Expr | None:
        if _ints(a, b):
            return sympy.Integer(int(a) ^ int(b))
        if a == 0:
            return b
        if b == 0:
            return a
        if a == b:
            return sympy.S.Zero
        if expand(a + b) == 1:
            return sympy.S.One
        if isinstance(a, xor) or isinstance(b, xor):
            leaves = _xor_leaves(a) + _xor_leaves(b)
            kept: list[Expr] = []
            for leaf in leaves:
                if leaf in kept:
                    kept.remove(leaf)
                else:
                    kept.append(leaf)
            if len(kept) < len(leaves):
                return _xor_of(kept)
        if isinstance(a, (xorladder, xor)) or isinstance(b, (xorladder, xor)):
            cleared = _clear_ladder(_xor_leaves(a) + _xor_leaves(b), None)
            if cleared is not None:
                return cleared
        for c, v in ((a, b), (b, a)):
            top = expand(c + 1)
            if top.is_Pow and top.base == 2 and expand(c - v).is_nonnegative:
                return expand(c - v)
        return None


class pop(_IntFunction):
    """Population count of a non-negative integer."""

    nargs = 1

    @classmethod
    def eval(cls, v: Expr) -> Expr | None:
        if v.is_Integer:
            return sympy.Integer(_bit_count(int(v)))
        top = expand(v + 1)
        if top.is_Pow and top.base == 2 and top.exp.is_nonnegative and top.exp.is_integer:
            return top.exp
        return None


class bitdot(_IntFunction):
    """Population count of the bitwise and of two non-negative integers."""

    nargs = 2

    @classmethod
    def eval(cls, a: Expr, b: Expr) -> Expr | None:
        if _ints(a, b):
            return sympy.Integer(_bit_count(int(a) & int(b)))
        if a == 0 or b == 0:
            return sympy.S.Zero
        return None


class dsum(_IntFunction):
    """``dsum(v, d)``: the sum of the base-d digits of v; :class:`pop` for d = 2."""

    nargs = 2

    @classmethod
    def eval(cls, v: Expr, d: Expr) -> Expr | None:
        if d == 2:
            return pop(v)
        if _ints(v, d):
            return sympy.Integer(sum(_digits(int(v), int(d))))
        return sympy.S.Zero if v == 0 else None


class ddot(_IntFunction):
    """``ddot(a, b, d)``: the sum of products of aligned base-d digits; :class:`bitdot` for
    d = 2."""

    nargs = 3

    @classmethod
    def eval(cls, a: Expr, b: Expr, d: Expr) -> Expr | None:
        if d == 2:
            return bitdot(a, b)
        if _ints(a, b, d):
            pairs = itertools.zip_longest(
                _digits(int(a), int(d)), _digits(int(b), int(d)), fillvalue=0
            )
            return sympy.Integer(sum(x * y for x, y in pairs))
        return sympy.S.Zero if a == 0 or b == 0 else None


class bits(_IntFunction):
    """``bits(z, lo, hi, w)``: bits ``lo..hi-1`` of the width-``w`` big-endian bitstring z."""

    nargs = 4

    @classmethod
    def eval(cls, z: Expr, lo: Expr, hi: Expr, w: Expr) -> Expr | None:
        if lo == 0 and expand(hi - w) == 0:
            return z
        if _ints(z, lo, hi, w):
            return sympy.Integer((int(z) >> (int(w) - int(hi))) & ((1 << (int(hi) - int(lo))) - 1))
        return None


class digits(_IntFunction):
    """``digits(z, lo, hi, w, d)``: digits ``lo..hi-1`` of the width-``w`` base-d string z;
    :class:`bits` for d = 2."""

    nargs = 5

    @classmethod
    def eval(cls, z: Expr, lo: Expr, hi: Expr, w: Expr, d: Expr) -> Expr | None:
        if d == 2:
            return bits(z, lo, hi, w)
        if lo == 0 and expand(hi - w) == 0:
            return z
        if _ints(z, lo, hi, w, d):
            base = int(d)
            return sympy.Integer(
                (int(z) // base ** (int(w) - int(hi))) % base ** (int(hi) - int(lo))
            )
        return None


class part(_IntFunction):
    """``part(z, k, below, levels)``: register k of a mixed-radix outcome z."""

    nargs = 4

    @classmethod
    def eval(cls, z: Expr, k: Expr, below: Expr, levels: Expr) -> Expr | None:
        if _ints(z, below, levels):
            return sympy.Integer((int(z) // int(below)) % int(levels))
        return None


class shr(_IntFunction):
    """``shr(v, k, d)``: v with its k lowest base-d digits dropped."""

    nargs = 3

    @classmethod
    def eval(cls, v: Expr, k: Expr, d: Expr) -> Expr | None:
        if _ints(v, k, d):
            return sympy.Integer(int(v) // int(d) ** int(k))
        if v == 0 or k == 0:
            return v
        return None


class dshift(_IntFunction):
    """``dshift(v, k, d, w)``: every base-d digit of the w-digit v increased by k mod d."""

    nargs = 4

    @classmethod
    def eval(cls, v: Expr, k: Expr, d: Expr, w: Expr) -> Expr | None:
        if k == 0:
            return v
        small = k.is_Integer and int(k) > 0 and (int(k) == 1 or (d.is_Integer and int(k) < int(d)))
        if v == 0 and small and not _ints(d, w):
            return k * (d**w - 1) / (d - 1)
        if _ints(v, k, d, w):
            base, out = int(d), 0
            for pos in range(int(w)):
                digit = (int(v) // base**pos) % base
                out += ((digit + int(k)) % base) * base**pos
            return sympy.Integer(out)
        return None


class bit(_IntFunction):
    """``bit(x, j)``: bit j of x, counted from the least significant bit."""

    nargs = 2

    @classmethod
    def eval(cls, x: Expr, j: Expr) -> Expr | None:
        if _ints(x, j):
            return sympy.Integer((int(x) >> int(j)) & 1)
        return sympy.S.Zero if x == 0 else None


class xorladder(_IntFunction):
    """``xorladder(v, k, lo, hi)``: v with each bit t of ``lo..hi-1`` replaced by the parity of its
    bits t, t - k, t - 2k, ... in ``lo..hi-1``, for a nonzero integer k."""

    nargs = 4

    @classmethod
    def eval(cls, v: Expr, k: Expr, lo: Expr, hi: Expr) -> Expr | None:
        if v == 0 or expand(hi - lo - sympy.Abs(k)).is_nonpositive:
            return v
        if _ints(v, k, lo, hi) and k != 0 and lo >= 0:
            out, step = int(v), int(k)
            order = (
                range(int(lo) + step, int(hi))
                if step > 0
                else range(int(hi) - 1 + step, int(lo) - 1, -1)
            )
            for t in order:
                out ^= (out >> (t - step) & 1) << t
            return sympy.Integer(out)
        return _undo_ladder(v, k, lo, hi, None) if isinstance(v, xor) else None


class powmod(_IntFunction):
    """``powmod(b, e, m)``: ``b**e % m`` by modular exponentiation."""

    nargs = 3

    @classmethod
    def eval(cls, b: Expr, e: Expr, m: Expr) -> Expr | None:
        if _ints(b, e, m) and int(e) >= 0 and int(m) != 0:
            return sympy.Integer(pow(int(b), int(e), int(m)))
        return None


class igcd(_IntFunction):
    """Greatest common divisor of integers; unevaluated on symbolic arguments."""

    nargs = 2

    @classmethod
    def eval(cls, a: Expr, b: Expr) -> Expr | None:
        if _ints(a, b):
            return sympy.Integer(sympy.igcd(int(a), int(b)))
        if a == b:
            return a
        return None


class denom(_IntFunction):
    """``denom(x, limit)``: the denominator of the best approximation of x with denominator at
    most limit (continued fractions)."""

    nargs = 2

    @classmethod
    def eval(cls, x: Expr, limit: Expr) -> Expr | None:
        if x.is_Rational and limit.is_Integer and int(limit) >= 1:
            frac = Fraction(int(x.p), int(x.q)).limit_denominator(int(limit))
            return sympy.Integer(frac.denominator)
        return None


class kdelta(sympy.Function):  # type: ignore[misc]
    """Unevaluated Kronecker delta for numpy lambdify."""

    nargs = 2


class cpow(sympy.Function):  # type: ignore[misc]
    """Unevaluated power of a numeric base for numpy lambdify."""

    nargs = 2


def _cpow(base: complex, exp: object) -> np.ndarray:
    """``base ** exp`` elementwise, exact for base -1."""
    e = np.asarray(exp)
    if complex(base) == -1 and e.dtype.kind in "iu":
        return np.asarray(1 - 2 * (e % 2))
    return np.asarray(np.power(complex(base), e))


def _to_cpow(expr: Expr) -> Expr:
    """Powers of numeric bases with symbolic exponents rewritten as :class:`cpow`."""
    return expr.replace(
        lambda e: e.is_Pow and e.base.is_number and not e.exp.is_number,
        lambda e: cpow(e.base, e.exp),
    )


def _to_kdelta(expr: Expr) -> Expr:
    """``KroneckerDelta`` subterms rewritten as :class:`kdelta`."""
    return expr.replace(sympy.KroneckerDelta, kdelta)


def to_powmod(expr: Expr) -> Expr:
    """``Mod(b**e, m)`` subterms rewritten as :class:`powmod`."""
    return expr.replace(
        lambda e: isinstance(e, sympy.Mod) and e.args[0].is_Pow,
        lambda e: powmod(e.args[0].base, e.args[0].exp, e.args[1]),
    )


def _obj(x: object) -> np.ndarray:
    return np.asarray(x, dtype=object)


_IMPLS: dict[str, object] = {
    "xor": lambda a, b: np.bitwise_xor(_obj(a), _obj(b)),
    "pop": np.frompyfunc(_bit_count, 1, 1),
    "bitdot": np.frompyfunc(lambda a, b: _bit_count(int(a) & int(b)), 2, 1),
    "dsum": np.frompyfunc(
        lambda v, d: int(dsum(sympy.Integer(int(v)), sympy.Integer(int(d)))), 2, 1
    ),
    "ddot": np.frompyfunc(
        lambda a, b, d: int(
            ddot(sympy.Integer(int(a)), sympy.Integer(int(b)), sympy.Integer(int(d)))
        ),
        3,
        1,
    ),
    "bits": lambda z, lo, hi, w: (_obj(z) >> (w - hi)) & ((1 << (hi - lo)) - 1),
    "digits": lambda z, lo, hi, w, d: (_obj(z) // d ** (w - hi)) % d ** (hi - lo),
    "part": lambda z, k, below, levels: (_obj(z) // below) % levels,
    "shr": lambda v, k, d: _obj(v) // _obj(d) ** k,
    "dshift": np.frompyfunc(
        lambda v, k, d, w: int(dshift(*(sympy.Integer(int(x)) for x in (v, k, d, w)))), 4, 1
    ),
    "powmod": np.frompyfunc(lambda b, e, m: pow(int(b), int(e), int(m)), 3, 1),
    "bit": lambda x, j: (_obj(x) >> j) & 1,
    "xorladder": np.frompyfunc(
        lambda v, k, lo, hi: int(xorladder(*(sympy.Integer(int(x)) for x in (v, k, lo, hi)))), 4, 1
    ),
    "kdelta": lambda a, b: np.equal(_obj(a), _obj(b)).astype(np.int64),
}


def _scalar_of(cls: type) -> Callable[..., int]:
    def run(*args: object) -> int:
        return int(cls(*(sympy.Integer(int(a)) for a in args)))  # type: ignore[call-overload]

    return run


_SCALAR: dict[str, object] = {
    "xor": lambda a, b: int(a) ^ int(b),
    "pop": _bit_count,
    "bitdot": lambda a, b: _bit_count(int(a) & int(b)),
    "dsum": _scalar_of(dsum),
    "ddot": _scalar_of(ddot),
    "bits": lambda z, lo, hi, w: (int(z) >> (int(w) - int(hi))) & ((1 << (int(hi) - int(lo))) - 1),
    "digits": _scalar_of(digits),
    "part": lambda z, k, below, levels: (int(z) // int(below)) % int(levels),
    "shr": lambda v, k, d: int(v) // int(d) ** int(k),
    "dshift": _scalar_of(dshift),
    "powmod": lambda b, e, m: pow(int(b), int(e), int(m)),
    "bit": lambda x, j: (int(x) >> int(j)) & 1,
    "xorladder": _scalar_of(xorladder),
}


def scalar_impls(expr: Expr) -> dict[str, object]:
    """Python-int lambdify namespace for the integer functions in ``expr``."""
    names = dict(_SCALAR)
    for app in expr.atoms(sympy.Function):
        impl = getattr(type(app), "_scalar", None)
        if impl is not None:
            names[type(app).__name__] = impl
    return names


def numeric_impls(expr: Expr) -> dict[str, object]:
    """Lambdify namespace for the integer functions in ``expr``, user functions included,
    each returning machine integers (floats beyond them) for numpy arithmetic."""
    names = dict(_IMPLS)
    for app in expr.atoms(sympy.Function):
        impl = getattr(type(app), "_numeric", None)
        if impl is not None:
            names[type(app).__name__] = impl
    return {k: _machine(v) for k, v in names.items()}


def _machine(fn: Any) -> Callable[..., np.ndarray]:
    def run(*args: object) -> np.ndarray:
        out = np.asarray(fn(*args), dtype=object)
        flat = out.reshape(-1)
        if flat.size and max(abs(int(x)) for x in flat) < 2**62:
            return out.astype(np.int64)
        return out.astype(float)

    return run


@dataclass(frozen=True)
class Bound:
    """A summation index ``symbol`` over ``lo..hi`` inclusive."""

    symbol: sympy.Symbol
    lo: Expr
    hi: Expr


@dataclass(frozen=True)
class Term:
    """``amp * sum_{bound} |kets>``."""

    amp: Expr
    bound: tuple[Bound, ...]
    kets: tuple[Expr, ...]


TWO = sympy.Integer(2)


@dataclass(frozen=True)
class State:
    """Register widths and dimensions (``None`` while unresolved) and a sum of terms; a bra
    when ``bra``. Omitted dimensions are 2."""

    widths: tuple[Expr | None, ...]
    terms: tuple[Term, ...]
    bra: bool = False
    dims: tuple[Expr | None, ...] = ()

    def __post_init__(self) -> None:
        if not self.dims and self.widths:
            object.__setattr__(self, "dims", (TWO,) * len(self.widths))
        if len(self.dims) != len(self.widths):
            raise PathSumError("one dimension per register")

    @property
    def total_width(self) -> Expr:
        if any(w is None for w in self.widths):
            raise PathSumError("a register width is unresolved")
        return sympy.Add(*self.widths) if self.widths else sympy.S.Zero

    def levels(self, k: int) -> Expr:
        """``d^w`` of register k."""
        d, w = self.dims[k], self.widths[k]
        if d is None or w is None:
            raise PathSumError("a register width or dimension is unresolved")
        return d**w

    def uniform_dim(self) -> Expr | None:
        """The common dimension of every register, or None when they differ."""
        if not self.dims:
            return TWO
        first = self.dims[0]
        return first if all(same(d, first) for d in self.dims) else None


def _with(
    s: State,
    widths: tuple[Expr | None, ...] | None = None,
    terms: Sequence[Term] | None = None,
    bra: bool | None = None,
    dims: tuple[Expr | None, ...] | None = None,
) -> State:
    return State(
        s.widths if widths is None else widths,
        s.terms if terms is None else tuple(terms),
        s.bra if bra is None else bra,
        s.dims if dims is None else dims,
    )


def new_bound(name: str, lo: Expr, hi: Expr) -> Bound:
    """A bound index with a fresh integer dummy named ``name``."""
    return Bound(sympy.Dummy(name, integer=True), sympy.sympify(lo), sympy.sympify(hi))


def same(a: Expr | None, b: Expr | None) -> bool:
    """Symbolic equality of two widths, dimensions or values."""
    if a is None or b is None:
        return False
    diff = expand(sympy.sympify(a) - sympy.sympify(b))
    if diff == 0:
        return True
    return not _is_polynomial(diff) and bool(sympy.simplify(diff) == 0)


def _is_polynomial(e: Expr) -> bool:
    """Whether ``e`` is built from rationals and symbols by sums, products and powers with
    natural exponents."""
    return all(
        x.is_Rational
        or x.is_Symbol
        or x.is_Add
        or x.is_Mul
        or (x.is_Pow and x.exp.is_Integer and x.exp > 0)
        for x in sympy.preorder_traversal(e)
    )


def _no_less(a: Expr, b: Expr) -> bool:
    """Whether the sign of ``a - b`` is known and not negative."""
    gap = expand(a - b)
    if gap.is_nonnegative is None and not _is_polynomial(gap):
        gap = sympy.simplify(gap)
    return bool(gap.is_nonnegative)


@dataclass
class Params:
    """Values bound to free symbols during one :func:`apply`; ``fixed`` symbols never bind."""

    fixed: frozenset[sympy.Symbol] = frozenset()
    values: dict[sympy.Symbol, Expr] = field(default_factory=dict)

    def resolve(self, e: Expr) -> Expr:
        """``e`` with the bound values substituted."""
        return sympy.sympify(e).xreplace(self.values)

    def unify(self, want: Expr, have: Expr) -> bool:
        """Whether ``want`` equals ``have``, binding the one free symbol of ``want`` if needed."""
        want, have = self.resolve(want), sympy.sympify(have)
        if same(want, have):
            return True
        free = [x for x in want.free_symbols if not isinstance(x, sympy.Dummy)]
        if len(free) != 1 or free[0] in self.fixed or free[0] in have.free_symbols:
            return False
        sols = sympy.solve(sympy.Eq(want, have), free[0])
        if len(sols) != 1 or any(isinstance(x, sympy.Dummy) for x in sols[0].free_symbols):
            return False
        self.values[free[0]] = sols[0]
        return True


_SCOPE: ContextVar[Params | None] = ContextVar("pathsum_params", default=None)
_RANGES: ContextVar[dict[sympy.Symbol, tuple[Expr, Expr]] | None] = ContextVar(
    "pathsum_ranges", default=None
)
_DIVISIBLE: ContextVar[tuple[tuple[Expr, Expr], ...]] = ContextVar("pathsum_divisible", default=())


@contextmanager
def divisible(facts: Sequence[tuple[Expr, Expr]]) -> Iterator[None]:
    """A scope in which each ``(a, b)`` of ``facts`` has b dividing a."""
    token = _DIVISIBLE.set((*_DIVISIBLE.get(), *facts))
    try:
        yield
    finally:
        _DIVISIBLE.reset(token)


@contextmanager
def ranged(ranges: dict[sympy.Symbol, tuple[Expr, Expr]]) -> Iterator[None]:
    """A scope in which each symbol of ``ranges`` lies in its inclusive ``(lo, hi)``."""
    token = _RANGES.set({**(_RANGES.get() or {}), **ranges})
    try:
        yield
    finally:
        _RANGES.reset(token)


_REGISTERS: ContextVar[dict[sympy.Symbol, tuple[Expr, Expr]] | None] = ContextVar(
    "pathsum_registers", default=None
)


@contextmanager
def registers(known: dict[sympy.Symbol, tuple[Expr, Expr]]) -> Iterator[None]:
    """A scope that collects in ``known`` the inclusive range of each free symbol that is the
    whole value of a register."""
    token = _REGISTERS.set(known)
    try:
        yield
    finally:
        _REGISTERS.reset(token)


def _collect_registers(s: State) -> None:
    """The free symbols that are whole kets of ``s`` added to the running :func:`registers`."""
    known = _REGISTERS.get()
    if known is None:
        return
    for t in s.terms:
        for v, w, d in zip(t.kets, s.widths, s.dims, strict=True):
            if v.is_Symbol and not v.is_Dummy and v.is_integer and w is not None and d is not None:
                known.setdefault(v, (sympy.S.Zero, d**w - 1))


def _known_range(val: Expr) -> tuple[Expr, Expr] | None:
    """The inclusive range of a symbol in the running :func:`ranged` or :func:`registers`
    scope."""
    span = (_RANGES.get() or {}).get(val)
    held = (_REGISTERS.get() or {}).get(val)
    return held if held is not None and (span is None or not span[1].is_finite) else span


def _in_known_range(val: Expr, b: Bound) -> bool:
    """Whether ``val`` is a symbol of the running :func:`ranged` or :func:`registers` scope
    within ``b``'s range."""
    span = _known_range(val)
    if span is None:
        return False
    return _no_less(span[0], b.lo) and _no_less(b.hi, span[1])


_APART: dict[tuple[object, ...], bool] = {}


def _apart(a: Expr, b: Expr) -> bool:
    """Whether ``a - b`` has a known sign other than 0 over the running :func:`ranged` scope."""
    gap = sympy.sympify(a - b)
    ranges = _RANGES.get() or {}
    lows = tuple(
        sorted(
            ((x, ranges[x][0]) for x in gap.free_symbols if x in ranges and ranges[x][0].is_finite),
            key=lambda xl: sympy.default_sort_key(xl[0]),
        )
    )
    if not lows:
        return False
    canon = {x: sympy.Symbol(f"_apart{k}", **x.assumptions0) for k, (x, _) in enumerate(lows)}
    gap = gap.xreplace(canon)
    key = (gap, tuple((canon[x], lo) for x, lo in lows))
    if key not in _APART:
        shift = {
            canon[x]: lo + sympy.Dummy(str(x), integer=True, nonnegative=True) for x, lo in lows
        }
        diff = expand(gap.xreplace(shift))
        if not (diff.is_positive or diff.is_negative):
            diff = sympy.simplify(diff)
        if len(_APART) > 4096:
            _APART.clear()
        _APART[key] = bool(diff.is_positive or diff.is_negative)
    return _APART[key]


_LEVELS: ContextVar[frozenset[sympy.Symbol]] = ContextVar("pathsum_levels", default=frozenset())


@contextmanager
def dimensional(dims: Sequence[Expr | None]) -> Iterator[None]:
    """A scope in which each symbol of ``dims`` is a register dimension, at least 2 unless its
    range states a positive lower or a smaller upper bound."""
    token = _LEVELS.set(_LEVELS.get() | {d for d in dims if isinstance(d, sympy.Symbol)})
    try:
        yield
    finally:
        _LEVELS.reset(token)


def _lower(e: Expr) -> Expr | None:
    """A number ``e`` is never below, from the lower bounds of its symbols; None without one."""
    if e.is_number:
        return e if e.is_real else None
    if e.is_Symbol:
        lo, hi = (_RANGES.get() or {}).get(e, (None, sympy.oo))
        known = _lower(lo) if lo is not None and lo.is_finite else None
        stated = (known is not None and known > 0) or (hi.is_number and hi < 2)
        least = TWO if e in _LEVELS.get() and not stated else None
        if least is None and e.is_nonnegative:
            least = sympy.S.One if e.is_integer and e.is_positive else sympy.S.Zero
        return max((x for x in (known, least) if x is not None), default=None)
    c, x = e.as_coeff_Mul()
    if c.is_negative and x.is_Symbol:
        top = (_RANGES.get() or {}).get(x, (None, sympy.oo))[1]
        return c * top if top.is_number and top.is_finite else None
    if e.is_Add or e.is_Mul:
        lows = [x for a in e.args if (x := _lower(a)) is not None]
        if len(lows) < len(e.args):
            return None
        if e.is_Add:
            return sympy.Add(*lows)
        return sympy.Mul(*lows) if all(x >= 0 for x in lows) else None
    if e.is_Pow:
        base, exponent = _lower(e.base), _lower(e.exp)
        if base is not None and exponent is not None and base >= 1 and exponent >= 0:
            return base**exponent
    return None


def lower(e: Expr) -> Expr | None:
    """:func:`_lower` of an expanded ``e``."""
    return _lower(expand(e))


def _zero_part(c: Expr) -> Expr:
    """The factors of the numerator of ``c`` not proved nonzero over the running scopes; 1 when
    ``c`` is nonzero wherever it is defined."""
    out = sympy.S.One
    for f in sympy.Mul.make_args(sympy.factor(sympy.together(c))):
        base = f
        if f.is_Pow and f.exp.is_Rational:
            if f.exp < 0:
                continue
            base = f.base
        lows = (_lower(expand(base)), _lower(expand(-base)))
        if base.is_nonzero or any(x is not None and x > 0 for x in lows):
            continue
        out *= base
    return out


def _nonnegative(e: Expr) -> bool:
    """Whether ``e`` is known non-negative, its symbols shifted to the lower bounds of the
    running :func:`ranged` scope."""
    shift = {
        x: lo + sympy.Dummy(str(x), integer=True, nonnegative=True)
        for x, (lo, _) in (_RANGES.get() or {}).items()
        if lo.is_finite and x in sympy.sympify(e).free_symbols
    }
    return bool(sympy.simplify(sympy.sympify(e).xreplace(shift)).is_nonnegative)


def bind(want: Expr | None, have: Expr | None) -> bool:
    """``same(want, have)``, binding a free symbol of ``want`` inside a running :func:`apply`."""
    params = _SCOPE.get()
    if params is None or want is None or have is None:
        return same(want, have)
    return params.unify(want, have)


def resolve(e: Expr) -> Expr:
    """``e`` with the values bound in the running :func:`apply` substituted."""
    params = _SCOPE.get()
    return sympy.sympify(e) if params is None else params.resolve(e)


def free_symbols(s: State) -> frozenset[sympy.Symbol]:
    """The non-dummy symbols of every width, dimension, range, amplitude and value of ``s``."""
    exprs: list[Expr] = [x for x in (*s.widths, *s.dims) if x is not None]
    for t in s.terms:
        exprs.extend((t.amp, *t.kets, *(b.lo for b in t.bound), *(b.hi for b in t.bound)))
    return frozenset(
        x
        for e in exprs
        for x in sympy.sympify(e).free_symbols
        if isinstance(x, sympy.Symbol) and not isinstance(x, sympy.Dummy)
    )


def substitute(s: State, mapping: dict[sympy.Symbol, Expr]) -> State:
    """``s`` with ``mapping`` applied to its widths, dimensions and terms."""
    if not mapping:
        return s

    def sub(x: Expr | None) -> Expr | None:
        return None if x is None else sympy.sympify(x).xreplace(mapping)

    return State(
        tuple(map(sub, s.widths)),
        tuple(_subs_term(t, mapping) for t in s.terms),
        s.bra,
        tuple(map(sub, s.dims)),
    )


def _resolved(s: State) -> State:
    params = _SCOPE.get()
    return s if params is None else substitute(s, params.values)


def _same_layout(a: State, b: State) -> bool:
    return (
        len(a.widths) == len(b.widths)
        and all(map(same, a.widths, b.widths))
        and all(map(same, a.dims, b.dims))
    )


def _subs_term(term: Term, mapping: dict[sympy.Basic, Expr]) -> Term:
    return Term(
        term.amp.xreplace(mapping),
        tuple(
            Bound(b.symbol, b.lo.xreplace(mapping), b.hi.xreplace(mapping))
            for b in term.bound
            if b.symbol not in mapping
        ),
        tuple(k.xreplace(mapping) for k in term.kets),
    )


def fresh(term: Term) -> Term:
    """``term`` with new dummies for its bound indices."""
    if not term.bound:
        return term
    mapping = {b.symbol: sympy.Dummy(b.symbol.name, integer=True) for b in term.bound}
    return Term(
        term.amp.xreplace(mapping),
        tuple(
            Bound(mapping[b.symbol], b.lo.xreplace(mapping), b.hi.xreplace(mapping))
            for b in term.bound
        ),
        tuple(k.xreplace(mapping) for k in term.kets),
    )


def basis(value: Expr, width: Expr | None, dim: Expr | None = TWO) -> State:
    """The basis ket ``|value>`` on one register."""
    return State((width,), (Term(sympy.S.One, (), (sympy.sympify(value),)),), False, (dim,))


def basis_kets(
    values: Sequence[Expr], widths: Sequence[Expr | None], dims: Sequence[Expr | None] = ()
) -> State:
    """The basis ket with one register per value."""
    return State(tuple(widths), (Term(sympy.S.One, (), tuple(values)),), False, tuple(dims))


EMPTY = State((), (Term(sympy.S.One, (), ()),))
"""The zero-register state ``1``."""


def tensor(a: State, b: State) -> State:
    """``a (x) b``; both kets or both bras."""
    if a.bra != b.bra:
        raise PathSumError("cannot tensor a ket with a bra")
    right = [fresh(t) for t in b.terms]
    terms = tuple(
        Term(ta.amp * tb.amp, ta.bound + tb.bound, ta.kets + tb.kets)
        for ta in a.terms
        for tb in right
    )
    return State(a.widths + b.widths, terms, a.bra, a.dims + b.dims)


def scale(c: Expr, s: State) -> State:
    """``c * s``."""
    return _with(s, terms=[Term(c * t.amp, t.bound, t.kets) for t in s.terms])


def _relabel(a: State, b: State) -> tuple[State, State]:
    """``a`` and ``b`` with a lone one-digit register of ``d^w`` levels relabelled as the
    ``w`` digits of base ``d`` of the other side's single uniform register."""
    for one, other in ((a, b), (b, a)):
        if len(one.widths) != 1 or not same(one.widths[0], 1) or one.dims[0] is None:
            continue
        if _same_layout(one, other):
            continue
        d, w = other.uniform_dim(), other.total_width
        if d is None or w is None or not same(d**w, one.dims[0]):
            continue
        merged = merge(other, 0, len(other.widths)) if len(other.widths) > 1 else other
        moved = State(merged.widths, one.terms, one.bra, merged.dims)
        return (moved, merged) if one is a else (merged, moved)
    return a, b


def add(a: State, b: State) -> State:
    """``a + b``; register layouts must agree or join into one register of one dimension."""
    if a.bra != b.bra:
        raise PathSumError("cannot add a ket and a bra")
    a, b = _relabel(a, b)
    if not _same_layout(a, b):
        da, db = a.uniform_dim(), b.uniform_dim()
        if not (same(a.total_width, b.total_width) and same(da, db)):
            raise PathSumError("cannot add states of different widths or dimensions")
        a, b = merge(a, 0, len(a.widths)), merge(b, 0, len(b.widths))
    return _with(a, terms=a.terms + b.terms)


def conjugate(expr: Expr) -> Expr:
    """The complex conjugate; deltas, conditions, signs and powers of 0 are read as real."""
    held: dict[sympy.Basic, Expr] = {}

    def hold(x: Expr) -> Expr:
        if isinstance(x, sympy.Piecewise):
            value = x.func(*((conjugate(v), c) for v, c in x.args))
        else:
            value = x
        d = sympy.Dummy("h", integer=True) if x.is_integer else sympy.Dummy("h", real=True)
        held[d] = value
        return d

    reals = (sympy.KroneckerDelta, sympy.Piecewise, sympy.sign, sympy.Heaviside)
    expr = sympy.sympify(expr)
    if expr.has(*reals) or any(x.base == 0 for x in expr.atoms(sympy.Pow)):
        expr = expr.replace(
            lambda x: isinstance(x, reals) or (x.is_Pow and x.base == 0), hold, simultaneous=False
        )
    reps = {
        x: sympy.Dummy(x.name, positive=True, integer=x.is_integer)
        for x in expr.free_symbols
        if x.is_nonnegative and not isinstance(x, sympy.Dummy)
    }
    out = sympy.conjugate(expr.xreplace(reps)).xreplace({v: k for k, v in reps.items()})
    while any(d in out.free_symbols for d in held):
        out = out.xreplace(held)
    return out


def dagger(s: State) -> State:
    """The conjugate transpose: ket to bra and bra to ket."""
    terms = [Term(conjugate(t.amp), t.bound, t.kets) for t in s.terms]
    return _with(s, terms=terms, bra=not s.bra)


def merge(s: State, i: int, j: int) -> State:
    """Registers ``i..j-1``, of one dimension, joined into one big-endian register."""
    if j - i <= 1:
        return s
    widths, dims = s.widths[i:j], s.dims[i:j]
    if any(w is None for w in widths) or any(d is None for d in dims):
        raise PathSumError("a register width or dimension is unresolved")
    d = dims[0]
    if not all(same(x, d) for x in dims):
        raise PathSumError("cannot join registers of different dimensions")
    shifts = [sympy.Add(*widths[k + 1 :]) for k in range(len(widths))]
    terms = []
    for t in s.terms:
        value = sympy.Add(*(v * d**sh for v, sh in zip(t.kets[i:j], shifts, strict=True)))
        terms.append(Term(t.amp, t.bound, t.kets[:i] + (value,) + t.kets[j:]))
    return _with(
        s,
        widths=s.widths[:i] + (sympy.Add(*widths),) + s.widths[j:],
        terms=terms,
        dims=s.dims[:i] + (d,) + s.dims[j:],
    )


def _full_range(b: Bound, width: Expr | None, dim: Expr | None) -> bool:
    return width is not None and dim is not None and b.lo == 0 and same(b.hi, dim**width - 1)


def split(s: State, i: int, high: Expr) -> State:
    """Register ``i`` split into a ``high``-qudit register and the remaining low qudits."""
    width, d = s.widths[i], s.dims[i]
    if width is None or d is None:
        raise PathSumError("a register width or dimension is unresolved")
    low = expand(width - high)
    terms = []
    for t in s.terms:
        v = t.kets[i]
        bound = next((b for b in t.bound if b.symbol == v), None)
        if bound is not None and _full_range(bound, width, d):
            hb, lb = new_bound(v.name, 0, d**high - 1), new_bound(v.name, 0, d**low - 1)
            t = _subs_term(t, {v: hb.symbol * d**low + lb.symbol})
            t = Term(t.amp, t.bound + (hb, lb), t.kets)
            parts: tuple[Expr, ...] = (hb.symbol, lb.symbol)
        else:
            parts = (shr(v, low, d), sympy.Mod(v, d**low))
        terms.append(Term(t.amp, t.bound, t.kets[:i] + parts + t.kets[i + 1 :]))
    return _with(
        s,
        widths=s.widths[:i] + (high, low) + s.widths[i + 1 :],
        terms=terms,
        dims=s.dims[:i] + (d, d) + s.dims[i + 1 :],
    )


def _ranges(term: Term) -> list[range]:
    out = []
    for b in term.bound:
        if not (b.lo.is_Integer and b.hi.is_Integer):
            raise PathSumError("a bound range is symbolic")
        out.append(range(int(b.lo), int(b.hi) + 1))
    return out


def expand_terms(s: State) -> Iterator[tuple[Expr, tuple[Expr, ...]]]:
    """Every ``(amp, kets)`` of ``s`` with its bound indices enumerated; ranges concrete."""
    for t in s.terms:
        syms = [b.symbol for b in t.bound]
        for point in itertools.product(*_ranges(t)):
            mapping = {sym: sympy.Integer(v) for sym, v in zip(syms, point, strict=True)}
            yield t.amp.xreplace(mapping), tuple(k.xreplace(mapping) for k in t.kets)


def _prime_powers(b: Expr) -> dict[int, Expr] | None:
    """``b`` as ``{prime: exponent}`` when it is a positive product of rational powers."""
    out: dict[int, Expr] = {}
    for factor in sympy.Mul.make_args(b):
        base, e = factor.as_base_exp()
        if not (base.is_Rational and base > 0 and e.is_Rational):
            return None
        for p, k in sympy.factorint(base.p).items():
            out[p] = out.get(p, 0) + k * e
        for p, k in sympy.factorint(base.q).items():
            out[p] = out.get(p, 0) - k * e
    return out


def denest(expr: Expr) -> Expr:
    """``(b^e1)^e2`` as ``b^(e1 e2)`` when b is non-negative or e2 is an integer."""

    def ok(p: sympy.Basic) -> bool:
        return bool(p.is_Pow and p.base.is_Pow and (p.base.base.is_nonnegative or p.exp.is_integer))

    return expr.replace(ok, lambda p: p.base.base ** expand(p.base.exp * p.exp))


def _i_power(f: sympy.Basic, base: Expr) -> bool:
    return bool(f.is_Pow and f.base == base and not f.exp.is_number and f.exp.is_integer)


def _sign_exp(e: sympy.Basic) -> bool:
    """An ``exp(i pi k)`` with k a symbolic integer."""
    if not isinstance(e, sympy.exp):
        return False
    k = expand(e.exp / (sympy.I * sympy.pi))
    return bool(not k.is_number and k.is_integer)


def _exp_as_sign(e: sympy.exp) -> Expr:
    """``exp(i pi k)`` as ``(-1)^k``, k negated when it leads with a minus."""
    k = expand(e.exp / (sympy.I * sympy.pi))
    return sympy.Integer(-1) ** (-k if k.could_extract_minus_sign() else k)


def _mixed_i_powers(e: sympy.Basic) -> bool:
    """A product with both an ``I**a`` and a ``(-I)**b`` factor, a and b integer."""
    return bool(
        e.is_Mul
        and any(_i_power(f, sympy.I) for f in e.args)
        and any(_i_power(f, -sympy.I) for f in e.args)
    )


def _merge_i_powers(e: sympy.Mul) -> Expr:
    """``I**a * (-I)**b`` factors of ``e`` joined as ``I**(a - b)``."""
    rest, power = [], sympy.S.Zero
    for f in e.args:
        if _i_power(f, sympy.I):
            power += f.exp
        elif _i_power(f, -sympy.I):
            power -= f.exp
        else:
            rest.append(f)
    return sympy.Mul(*rest) * sympy.I ** expand(power)


def _circular(expr: Expr) -> Expr | None:
    """:func:`diracula.circular.canonical` of an ``expr`` that is large or has a long sum in a
    product; None for the others."""
    large = circular.heavy(expr) or circular.tangled(expr)
    return circular.canonical(expr) if large else None


def tidy(expr: Expr) -> Expr:
    """``expr`` with numeric bases of symbolic powers split into prime powers."""

    def rewrite(p: sympy.Pow) -> Expr:
        primes = _prime_powers(p.base)
        if primes is None:
            return p
        return sympy.Mul(*(sympy.Integer(q) ** expand(k * p.exp) for q, k in primes.items()))

    expr = sympy.sympify(expr)
    short = _circular(expr)
    if short is not None:
        return short
    if expr.has(sympy.exp):
        expr = expr.replace(
            lambda e: isinstance(e, sympy.exp) and e.exp == 0, lambda e: sympy.S.One
        )
    if expr.has(sympy.Piecewise):
        expr = expr.replace(lambda e: isinstance(e, sympy.Piecewise), piecewise_delta)
    expr = sympy.powsimp(denest(expr), combine="exp")
    if expr.has(sympy.KroneckerDelta):
        expr = expr.replace(_delta_power, _split_delta_power)
    expr = expr.replace(lambda e: isinstance(e, sympy.exp) and e.has(sympy.Mod), _unmod_phase)
    expr = expr.replace(_mixed_i_powers, _merge_i_powers)
    expr = expr.replace(_sign_exp, _exp_as_sign)
    expr = expr.replace(
        lambda e: e.is_Pow and e.base.is_number and not e.exp.is_number and e.base != -1,
        rewrite,
    )
    expr = expr.replace(
        lambda e: (
            e.is_Pow
            and e.base in (sympy.I, -sympy.I)
            and not e.exp.is_number
            and (e.exp / 2).is_integer
        ),
        lambda e: sympy.Integer(-1) ** expand(e.exp / 2),
    )
    return expr.replace(
        lambda e: e.is_Pow and e.base == -1 and not e.exp.is_number and _fraction(e.exp) != 0,
        lambda e: (
            sympy.Pow(-1, _fraction(e.exp), evaluate=True) * (-1) ** (e.exp - _fraction(e.exp))
        ),
    )


def _unit_phase(a: Expr, b: Expr) -> Expr | None:
    """``[q r = 0 mod q]`` for ``exp(2 pi i r) = 1``, r an integer expression over the
    denominator q of its coefficients; else None."""
    if b != 1:
        a, b = b, a
    if b != 1 or not isinstance(a, sympy.exp):
        return None
    r = expand(a.exp / (2 * sympy.pi * sympy.I))
    coeffs = r.as_coefficients_dict().values()
    if not all(x.is_Rational for x in coeffs):
        return None
    q = math.lcm(*(int(x.q) for x in coeffs))
    top = expand(q * r)
    if not top.is_integer:
        return None
    return sympy.KroneckerDelta(sympy.Mod(top, q), 0)


def _indicator(c: sympy.Basic) -> Expr | None:
    """``[c]`` as a delta expression for an equation or inequation of integers, or of a phase
    ``exp(2 pi i r)`` with 1; else None."""
    if isinstance(c, (sympy.Eq, sympy.Ne)):
        phase = _unit_phase(c.lhs, c.rhs)
        if phase is not None:
            return phase if isinstance(c, sympy.Eq) else 1 - phase
    if isinstance(c, (sympy.Eq, sympy.Ne)) and expand(c.lhs - c.rhs).is_integer:
        delta = sympy.KroneckerDelta(c.lhs, c.rhs)
        return delta if isinstance(c, sympy.Eq) else 1 - delta
    if isinstance(c, (sympy.And, sympy.Or, sympy.Not)):
        found = [_indicator(a) for a in c.args]
        parts = [p for p in found if p is not None]
        if len(parts) != len(found):
            return None
        if isinstance(c, sympy.Not):
            return 1 - parts[0]
        if isinstance(c, sympy.And):
            return sympy.Mul(*parts)
        return 1 - sympy.Mul(*(1 - p for p in parts))
    return None


def _inverts(x: sympy.Pow) -> bool:
    """Whether the exponent of ``x`` is a negative number."""
    return bool(x.exp.is_number and x.exp.is_negative)


def piecewise_delta(p: sympy.Piecewise) -> Expr:
    """A Piecewise whose conditions are integer (in)equations as a sum of delta terms; itself
    when a value divides by an expression in the symbols of an earlier condition."""
    out: Expr = sympy.S.Zero
    rest: Expr = sympy.S.One
    seen: set[sympy.Basic] = set()
    for value, cond in p.args:
        if seen and any(seen & x.base.free_symbols for x in value.atoms(sympy.Pow) if _inverts(x)):
            return p
        seen |= cond.free_symbols
        if cond is sympy.true:
            return expand(out + rest * value)
        ind = _indicator(cond)
        if ind is None:
            return p
        out += rest * ind * value
        rest *= 1 - ind
    return p


def _delta_power(e: sympy.Basic) -> bool:
    ex = e.args[0] if isinstance(e, sympy.exp) else e.exp if e.is_Pow else None
    return ex is not None and any(
        isinstance(t.as_independent(sympy.KroneckerDelta, as_Add=False)[1], sympy.KroneckerDelta)
        for t in sympy.Add.make_args(expand(ex))
    )


def _split_delta_power(e: sympy.Basic) -> Expr:
    """``b^(c [p] + r)`` as ``b^r (1 + (b^c - 1) [p])``."""
    base, ex = (sympy.E, e.args[0]) if isinstance(e, sympy.exp) else (e.base, e.exp)
    rest: Expr = sympy.S.Zero
    out: Expr = sympy.S.One
    for t in sympy.Add.make_args(expand(ex)):
        c, f = t.as_independent(sympy.KroneckerDelta, as_Add=False)
        if isinstance(f, sympy.KroneckerDelta):
            out *= 1 + (base**c - 1) * f
        else:
            rest += t
    return base**rest * out


def _unmod_phase(f: sympy.exp) -> Expr:
    """``e^{2 pi i c Mod(a, D)}`` as ``e^{2 pi i c a}`` for integer a and integer c D."""
    turns = expand(f.args[0] / (2 * sympy.pi * sympy.I))
    out: Expr = sympy.S.Zero
    for term in sympy.Add.make_args(turns):
        mods = [m for m in sympy.Mul.make_args(term) if isinstance(m, sympy.Mod)]
        if len(mods) == 1:
            m = mods[0]
            c = term / m
            if m.args[0].is_integer and (c * m.args[1]).is_integer:
                term = expand(c * m.args[0])
        out += term
    return sympy.exp(2 * sympy.pi * sympy.I * out)


def _fraction(e: Expr) -> Expr:
    """The non-integer numeric part of an additive exponent."""
    c = sympy.Add(*(x for x in sympy.Add.make_args(e) if x.is_number))
    return c - sympy.floor(c) if c.is_Rational else (c if c.is_number else sympy.S.Zero)


def _digitwise(
    expr: Expr, n: Expr, a: sympy.Symbol | None, v: Expr, y: sympy.Symbol | None, yv: Expr, d: Expr
) -> Expr | None:
    """``prod_j expr(a = v_j, y = Y_j)`` over n base-d digits; None without a closed form."""
    syms = {s for s in (a, y) if s is not None}
    out = sympy.S.One
    for f in sympy.Mul.make_args(sympy.powsimp(expr)):
        if not f.free_symbols & syms:
            out *= f**n
            continue
        if isinstance(f, sympy.exp):
            base, e = sympy.E, f.args[0]
        elif f.is_Pow and not f.base.free_symbols & syms:
            base, e = f.base, f.exp
        else:
            return None
        gens = [s for s in (a, y) if s is not None]
        try:
            poly = sympy.Poly(expand(e), *gens)
        except sympy.PolynomialError:
            return None
        coeffs = {
            (0, 0): sympy.S.Zero,
            (1, 0): sympy.S.Zero,
            (0, 1): sympy.S.Zero,
            (1, 1): sympy.S.Zero,
        }
        for monom, c in poly.terms():
            key = (monom[0], monom[1] if len(monom) > 1 else 0) if a is not None else (0, monom[0])
            if key not in coeffs or any(m > 1 for m in monom):
                return None
            coeffs[key] = c
        integral = all(coeffs[k].is_integer for k in ((1, 0), (0, 1), (1, 1)))
        if base != sympy.E and not base.is_positive and not integral:
            return None
        exponent = (
            coeffs[(1, 0)] * dsum(v, d)
            + coeffs[(0, 1)] * dsum(yv, d)
            + coeffs[(1, 1)] * ddot(v, yv, d)
        )
        if coeffs[(0, 0)] != 0:
            out *= (base ** coeffs[(0, 0)]) ** n
        out *= base**exponent
    return out


def _repeat_digit(k: Expr, d: Expr, n: Expr) -> Expr:
    if k == 0:
        return sympy.S.Zero
    return sympy.factor(k * (d**n - 1) / (d - 1)) if d != 2 else k * (2**n - 1)


def power_state(s: State, n: Expr, hint: str = "x") -> State:
    """``s^(x)n``; closed form for one-qudit states, repeated tensor for concrete n."""
    n = sympy.sympify(n)
    if len(s.widths) == 1 and same(s.widths[0], 1):
        out = _power_one(simplify(s), n, hint)
        if out is not None:
            return out
    if n.is_Integer and n >= 0:
        acc = State((), (Term(sympy.S.One, (), ()),), s.bra)
        for _ in range(int(n)):
            acc = tensor(acc, s)
        return acc
    raise PathSumError("a symbolic tensor power needs a one-qudit state with a closed form")


def _power_one(s: State, n: Expr, hint: str) -> State | None:
    d = s.dims[0]
    assert d is not None
    if len(s.terms) == 1:
        t = s.terms[0]
        if not t.bound:
            value = _repeat_digit(t.kets[0], d, n)
            return State((n,), (Term(tidy(t.amp**n), (), (value,)),), s.bra, (d,))
        if len(t.bound) == 1 and t.kets[0] == t.bound[0].symbol and _full_range(t.bound[0], 1, d):
            y = new_bound(hint, 0, d**n - 1)
            amp = _digitwise(t.amp, n, None, sympy.S.Zero, t.bound[0].symbol, y.symbol, d)
            if amp is not None:
                return State((n,), (Term(tidy(amp), (y,), (y.symbol,)),), s.bra, (d,))
        return None
    if not (d.is_Integer and is_concrete(s)):
        return None
    row = [sympy.S.Zero] * int(d)
    for amp, kets in expand_terms(s):
        row[int(kets[0])] += amp
    row = [sympy.simplify(x) for x in row]
    nonzero = [k for k, x in enumerate(row) if x != 0]
    if len(nonzero) == 1:
        k = nonzero[0]
        return State(
            (n,),
            (Term(tidy(row[k] ** n), (), (_repeat_digit(sympy.Integer(k), d, n),)),),
            s.bra,
            (d,),
        )
    if len(nonzero) != len(row):
        return None
    r = sympy.simplify(row[1] / row[0])
    if any(sympy.simplify(row[k] - row[0] * r**k) != 0 for k in range(len(row))):
        return None
    y = new_bound(hint, 0, d**n - 1)
    amp = tidy(row[0] ** n * r ** dsum(y.symbol, d))
    return State((n,), (Term(amp, (y,), (y.symbol,)),), s.bra, (d,))


class Operator:
    """A linear map on registers; see :func:`apply`."""


@dataclass(frozen=True, eq=False)
class Gate(Operator):
    """``fn(values, widths, dims) -> State`` on ``arity`` registers; ``qubit`` gates take single
    qubits; an ``oracle`` gate that maps basis states to basis states is checked reversible."""

    name: str
    arity: int
    fn: GateFn
    qubit: bool = False
    oracle: bool = False
    source: str = ""
    checked: set[tuple[int, ...]] = field(default_factory=set)
    base: Gate | None = None
    """The gate this one is the adjoint, inverse or power of; it acts on the same registers."""
    matrix: Callable[[], list[list[Expr]]] | None = None
    """The entries, row by row, of a gate given by a matrix of concrete size."""


@dataclass(frozen=True)
class Identity(Operator):
    """The identity on ``width`` qudits, or on whatever it is aligned with."""

    width: Expr | None = None


@dataclass(frozen=True)
class Power(Operator):
    """``op^(x)count``."""

    op: Operator
    count: Expr


@dataclass(frozen=True)
class Tensor(Operator):
    """``f_1 (x) f_2 (x) ...``."""

    factors: tuple[Operator, ...]


@dataclass(frozen=True)
class Compose(Operator):
    """``ops[0] ops[1] ...``, applied right to left."""

    ops: tuple[Operator, ...]


@dataclass(frozen=True)
class Outer(Operator):
    """``|ket><bra|``."""

    ket: State
    bra: State


@dataclass(frozen=True)
class Scaled(Operator):
    """``factor * op``."""

    factor: Expr
    op: Operator


@dataclass(frozen=True)
class OpSum(Operator):
    """``ops[0] + ops[1] + ...``."""

    ops: tuple[Operator, ...]


@dataclass(frozen=True)
class Family(Operator):
    """``sum_bounds op``: ``op`` reads the index symbols of ``bounds``."""

    op: Operator
    bounds: tuple[Bound, ...]


DerivedFn: TypeAlias = Callable[[tuple[Expr, ...], tuple[Expr, ...]], Operator]


@dataclass(frozen=True, eq=False)
class Derived(Operator):
    """The operator ``build(widths, dims)`` on the registers it is applied to, which it covers
    as ``like`` does; built once per layout."""

    name: str
    like: Operator
    build: DerivedFn
    cache: dict[tuple[tuple[Expr, ...], tuple[Expr, ...]], Operator] = field(default_factory=dict)
    collect: bool = False
    """Whether terms equal up to their summation indices are joined after each application."""

    def at(self, widths: Sequence[Expr], dims: Sequence[Expr]) -> Operator:
        """The operator on registers of ``widths`` and ``dims``."""
        key = (tuple(widths), tuple(dims))
        if key not in self.cache:
            self.cache[key] = self.build(*key)
        return self.cache[key]


def apply(op: Operator, s: State) -> State:
    """``op |s>`` over all registers of the ket ``s``."""
    if s.bra:
        raise PathSumError("operators act on kets; apply to |psi>, not <psi|")
    token = _SCOPE.set(Params(free_symbols(s))) if _SCOPE.get() is None else None
    try:
        out = _resolved(_apply(op, s, 0, len(s.widths)))
        _collect_registers(_resolved(s))
        return simplify(out)
    finally:
        if token is not None:
            _SCOPE.reset(token)


def apply_on(op: Operator, s: State, i: int, j: int) -> State:
    """``op`` on registers ``i..j-1`` of the ket ``s``."""
    if s.bra:
        raise PathSumError("operators act on kets; apply to |psi>, not <psi|")
    token = _SCOPE.set(Params(free_symbols(s))) if _SCOPE.get() is None else None
    try:
        out = _resolved(_apply(op, s, i, j))
        _collect_registers(_resolved(s))
        return simplify(out)
    finally:
        if token is not None:
            _SCOPE.reset(token)


SliceFn: TypeAlias = Callable[[tuple[Expr, ...], tuple[Expr, ...], tuple[Expr, ...]], State]


def _apply_map(s: State, i: int, j: int, fn: SliceFn) -> State:
    out: State | None = None
    terms: list[Term] = []
    for t in map(fresh, s.terms):
        res = fn(t.kets[i:j], s.widths[i:j], s.dims[i:j])
        if out is None:
            out = res
        elif not _same_layout(res, out):
            raise PathSumError("an operator gave different output registers on different terms")
        for r in (fresh(x) for x in res.terms):
            terms.append(Term(t.amp * r.amp, t.bound + r.bound, t.kets[:i] + r.kets + t.kets[j:]))
    assert out is not None
    return _with(
        s,
        widths=s.widths[:i] + out.widths + s.widths[j:],
        terms=terms,
        dims=s.dims[:i] + out.dims + s.dims[j:],
    )


def _apply(op: Operator, s: State, i: int, j: int) -> State:
    if isinstance(op, Gate):
        return _apply_gate(op, s, i, j)
    if isinstance(op, Identity):
        if op.width is not None and not bind(op.width, sympy.Add(*s.widths[i:j])):
            raise PathSumError(f"I^@{op.width} does not match the register width")
        return s
    if isinstance(op, Power):
        return _apply_power(op, s, i, j)
    if isinstance(op, Tensor):
        s, segments = _align(op.factors, s, i, j)
        for f, a, b in reversed(segments):
            s = _apply(f, s, a, b)
        return s
    if isinstance(op, Compose):
        for o in reversed(op.ops):
            before = len(s.widths)
            s = _apply(o, s, i, j)
            j += len(s.widths) - before
        return s
    if isinstance(op, Outer):
        bra = op.bra
        return _apply_map(
            s, i, j, lambda vals, ws, ds: scale(inner(bra, basis_kets(vals, ws, ds)), op.ket)
        )
    if isinstance(op, Scaled):
        return scale(op.factor, _apply(op.op, s, i, j))
    if isinstance(op, OpSum):
        results = [_apply(o, s, i, j) for o in op.ops]
        out = results[0]
        for r in results[1:]:
            out = add(out, r)
        return out
    if isinstance(op, Family):
        with ranged({b.symbol: (b.lo, b.hi) for b in op.bounds}):
            out = _apply(op.op, s, i, j)
        return _with(
            out, terms=[fresh(Term(t.amp, op.bounds + t.bound, t.kets)) for t in out.terms]
        )
    if isinstance(op, Derived):
        if isinstance(op.like, Gate):
            s, j = _gate_registers(op.like, s, i, j)
        if any(w is None for w in s.widths[i:j]) or any(d is None for d in s.dims[i:j]):
            raise PathSumError(f"{op.name}: a register width or dimension is unresolved")
        ws = tuple(resolve(w) for w in s.widths[i:j])
        ds = tuple(resolve(d) for d in s.dims[i:j])
        out = _apply(op.at(ws, ds), s, i, j)
        return collect(simplify(_resolved(out))) if op.collect else out
    raise PathSumError(f"not an operator: {op!r}")


def _gate_registers(g: Gate, s: State, i: int, j: int) -> tuple[State, int]:
    """``s`` and the new end of ``i..j`` with those registers merged or split to the arity of
    ``g``."""
    if g.arity == 1 and j - i > 1:
        s, j = merge(s, i, j), i + 1
    if j - i < g.arity and same(sympy.Add(*s.widths[i:j]), g.arity):
        r = i
        while r < j:
            if same(s.widths[r], 1):
                r += 1
                continue
            s, j = split(s, r, sympy.S.One), j + 1
    if j - i != g.arity:
        raise PathSumError(f"{g.name} acts on {g.arity} register(s), got {j - i}")
    return s, j


def _apply_gate(g: Gate, s: State, i: int, j: int) -> State:
    s, j = _gate_registers(g, s, i, j)
    if g.qubit and not all(
        same(w, 1) and same(d, 2) for w, d in zip(s.widths[i:j], s.dims[i:j], strict=True)
    ):
        raise PathSumError(f"{g.name} acts on single qubits; use {g.name}^@w for a register")

    classical = [True]

    def run(vals: tuple[Expr, ...], ws: tuple[Expr, ...], ds: tuple[Expr, ...]) -> State:
        res = _resolved(g.fn(vals, ws, ds))
        if g.oracle and classical[0]:
            classical[0] = (
                len(res.terms) == 1
                and not res.terms[0].bound
                and sympy.simplify(res.terms[0].amp) == 1
            )
        return res

    out = _apply_map(s, i, j, run)
    if g.oracle and classical[0]:
        _check_oracle(g, s.widths[i:j], s.dims[i:j], run)
    return out


def _check_oracle(
    g: Gate, widths: Sequence[Expr | None], dims: Sequence[Expr | None], run: SliceFn
) -> None:
    """Raises unless the oracle permutes basis states; concrete widths and dimensions only."""
    pairs = list(zip(widths, dims, strict=True))
    if not all(w is not None and w.is_Integer and d is not None and d.is_Integer for w, d in pairs):
        return
    key = tuple(int(x) for pair in pairs for x in pair)  # type: ignore[arg-type]
    if key in g.checked:
        return
    bounds = [new_bound("x", 0, d**w - 1) for w, d in pairs]  # type: ignore[operator]
    probe = State(
        tuple(widths),
        (Term(sympy.S.One, tuple(bounds), tuple(b.symbol for b in bounds)),),
        False,
        tuple(dims),
    )
    out = _apply_map(probe, 0, len(pairs), run)
    if not is_concrete(out):
        return
    keys, _ = enumerate_state(out)
    if len(np.unique(keys)) != len(keys):
        raise PathSumError(f"oracle {g.name} is not reversible on widths {tuple(widths)}")
    g.checked.add(key)


def _shift_amount(val: Expr, a: sympy.Symbol, d: Expr) -> Expr | None:
    if isinstance(val, sympy.Mod) and same(val.args[1], d):
        k = expand(val.args[0] - a)
        if a not in k.free_symbols:
            return k
    return None


def _power_gate(g: Gate, v: Expr, w: Expr, d: Expr, hint: str) -> State | None:
    """``g^(x)w |v>`` in closed form, or None."""
    a = sympy.Dummy("a", integer=True, nonnegative=True)
    res = simplify(_resolved(g.fn((a,), (sympy.S.One,), (d,))))
    if len(res.terms) != 1 or len(res.widths) != 1:
        return None
    t = res.terms[0]
    if not t.bound:
        amp = _digitwise(t.amp, w, a, v, None, sympy.S.Zero, d)
        val = t.kets[0]
        if amp is None:
            return None
        if val == a:
            out = v
        elif same(val, d - 1 - a):
            out = d**w - 1 - v
        elif (k := _shift_amount(val, a, d)) is not None:
            out = dshift(v, k, d, w)
        else:
            return None
        return State((w,), (Term(tidy(amp), (), (out,)),), False, (d,))
    if len(t.bound) == 1 and t.kets[0] == t.bound[0].symbol and _full_range(t.bound[0], 1, d):
        y = new_bound(hint, 0, d**w - 1)
        amp = _digitwise(t.amp, w, a, v, t.bound[0].symbol, y.symbol, d)
        if amp is not None:
            return State((w,), (Term(tidy(amp), (y,), (y.symbol,)),), False, (d,))
    return None


def _apply_power(p: Power, s: State, i: int, j: int) -> State:
    inner_op = p.op
    if isinstance(inner_op, Identity):
        return s
    count = sympy.sympify(p.count)
    if isinstance(inner_op, Derived):
        d0 = s.dims[i]
        if d0 is not None:
            one = inner_op.at((sympy.S.One,), (resolve(d0),))
            if isinstance(one, Gate) and one.arity == 1:
                inner_op = one
    if isinstance(inner_op, Gate) and inner_op.arity == 1:
        s = merge(s, i, j)
        width, d = s.widths[i], s.dims[i]
        if not bind(count, width):
            raise PathSumError(f"{inner_op.name}^@{count} does not match register width {width}")
        count = resolve(count)
        if inner_op.qubit and not same(d, 2):
            raise PathSumError(f"{inner_op.name} acts on qubits, not dimension {d}")
        assert d is not None
        probe = _power_gate(inner_op, sympy.Dummy("v", integer=True), count, d, "x")
        if probe is not None:

            def closed(vals: tuple[Expr, ...], ws: tuple[Expr, ...], ds: tuple[Expr, ...]) -> State:
                out = _power_gate(inner_op, vals[0], ws[0], ds[0], "x")
                assert out is not None
                return out

            return _apply_map(s, i, i + 1, closed)
        if count.is_Integer and count >= 0:
            return _apply(Tensor((inner_op,) * int(count)), s, i, i + 1)
        raise PathSumError(f"no closed form for the symbolic tensor power of {inner_op.name}")
    if count.is_Integer and count >= 0:
        return _apply(Tensor((inner_op,) * int(count)), s, i, j)
    raise PathSumError("a symbolic tensor power needs a one-register gate")


def _span_width(op: Operator) -> Expr | None:
    if isinstance(op, Power):
        if isinstance(op.op, Gate) and op.op.arity == 1:
            return sympy.sympify(op.count)
        inner_w = _span_width(op.op)
        return None if inner_w is None else expand(inner_w * op.count)
    if isinstance(op, Identity):
        return op.width
    if isinstance(op, Gate) and op.qubit:
        return sympy.Integer(op.arity)
    if isinstance(op, Outer):
        return op.bra.total_width
    if isinstance(op, Scaled):
        return _span_width(op.op)
    if isinstance(op, Compose):
        return _span_width(op.ops[-1])
    if isinstance(op, OpSum):
        return _span_width(op.ops[0])
    if isinstance(op, Tensor):
        parts = [_span_width(f) for f in op.factors]
        return None if any(w is None for w in parts) else sympy.Add(*parts)
    if isinstance(op, (Derived, Family)):
        return _span_width(op.like if isinstance(op, Derived) else op.op)
    return None


def _align(
    factors: Sequence[Operator], s: State, i: int, j: int
) -> tuple[State, list[tuple[Operator, int, int]]]:
    """Register segments ``(factor, start, end)`` covering ``i..j``, splitting as needed."""
    flat: list[Operator] = []
    stack = list(reversed(factors))
    while stack:
        f = stack.pop()
        if isinstance(f, Tensor):
            stack.extend(reversed(f.factors))
        else:
            flat.append(f)
    segments: list[tuple[Operator, int, int]] = []
    k = i
    for idx, f in enumerate(flat):
        last = idx == len(flat) - 1
        width = _span_width(f)
        if width is None:
            if isinstance(f, Identity) and last:
                end = j
            elif isinstance(f, Gate):
                end = k + f.arity
            elif isinstance(f, Derived) and isinstance(f.like, Gate):
                end = k + f.like.arity
            elif isinstance(f, Family) and isinstance(f.op, Gate):
                end = k + f.op.arity
            else:
                end = k + 1
        else:
            s, end, j = _consume(s, k, j, width)
        if end > j or (end == k and not (isinstance(f, Identity) and last)):
            raise PathSumError("the operator does not cover the state's registers")
        segments.append((f, k, end))
        k = end
    if k != j:
        raise PathSumError(f"the operator covers {k - i} of {j - i} registers")
    return s, segments


def _consume(s: State, k: int, j: int, width: Expr) -> tuple[State, int, int]:
    acc: Expr = sympy.S.Zero
    r = k
    while r < j:
        w = s.widths[r]
        if w is None:
            raise PathSumError("a register width is unresolved")
        acc = expand(acc + w)
        r += 1
        if same(acc, width):
            return s, r, j
        over = expand(acc - width)
        if (over.is_Integer and over > 0) or (not over.is_Integer and _nonnegative(over)):
            s = split(s, r - 1, expand(w - over))
            return s, r, j + 1
    hint = (
        f"; assume each register width is at least {width}"
        if any(not sympy.sympify(x).is_Integer for x in s.widths[k:j] if x is not None)
        else ""
    )
    raise PathSumError(f"no registers of total width {width} to act on{hint}")


def _bound_ok(sym: Expr, other: Expr, bound: list[Bound], width: Expr, dim: Expr) -> bool:
    b = next((x for x in bound if x.symbol == sym), None)
    return b is not None and _full_range(b, width, dim) and sym not in other.free_symbols


def inner(a: State, b: State) -> Expr:
    """``<a|b>`` for a bra ``a`` and a ket ``b``."""
    if not a.bra or b.bra:
        raise PathSumError("an inner product needs a bra then a ket")
    a, b = _relabel(a, b)
    if not _same_layout(a, b):
        if not (same(a.total_width, b.total_width) and same(a.uniform_dim(), b.uniform_dim())):
            raise PathSumError("cannot contract states of different widths or dimensions")
        a, b = merge(a, 0, len(a.widths)), merge(b, 0, len(b.widths))
    total: Expr = sympy.S.Zero
    with dimensional(a.dims):
        for ta in (_folded(fresh(t)) for t in a.terms):
            for tb in (_folded(fresh(t)) for t in b.terms):
                total += _contract(ta, tb, a.widths, a.dims)
        return _join_deltas(real_form(_simp(_delta_tidy(total))))


def _join_deltas(e: Expr) -> Expr:
    """A sum with the terms that share a delta joined, their coefficient factored."""
    terms = sympy.Add.make_args(e)
    deltas = [
        f for t in terms for f in sympy.Mul.make_args(t) if isinstance(f, sympy.KroneckerDelta)
    ]
    shared = [f for f in dict.fromkeys(deltas) if deltas.count(f) > 1]
    return sympy.collect(e, shared, sympy.factor) if shared and not e.has(sympy.Sum) else e


def _is_width(w: Expr) -> bool:
    """Whether ``w >= 0`` for register widths of at least 1 and symbols above their running
    lower bounds."""
    if _reaches(w, sympy.S.Zero) or _at_least(w, sympy.S.Zero):
        return True
    for x, (lo, _) in (_RANGES.get() or {}).items():
        slope = w.coeff(x)
        if slope.is_positive and lo.is_finite and x not in expand(w - slope * x).free_symbols:
            return _reaches(expand(w.xreplace({x: lo})), sympy.S.Zero)
    return False


def _cut(e: Expr, x: sympy.Symbol) -> Expr:
    """``e`` with ``x xor 2^k floor(x/2^k)`` as ``x mod 2^k``, ``x xor (x mod 2^k)`` as
    ``2^k floor(x/2^k)`` and ``c x mod p^n`` as ``c (x mod p^(n-s))`` for ``c = p^s``."""

    def level(v: Expr) -> tuple[Expr, bool] | None:
        """``(2^k, low)`` for v the part of x below (low) or from bit k on."""
        if isinstance(v, sympy.Mod) and v.args[0] == x and _exponent(v.args[1]) is not None:
            return v.args[1], True
        for f in v.atoms(sympy.floor):
            c = sympy.cancel(v / f)
            if _exponent(c) is not None and expand(f.args[0] * c - x) == 0:
                return c, False
        return None

    def mask(v: xor) -> Expr:
        leaves = _xor_leaves(v)
        for n, leaf in enumerate(leaves):
            at = level(leaf) if x in leaves else None
            if at is not None:
                size, low = at
                rest = [w for k, w in enumerate(leaves) if k != n]
                rest.remove(x)
                other = size * sympy.floor(x / size) if low else sympy.Mod(x, size)
                return _xor_of([*rest, other])
        return v

    def scaled(v: sympy.Mod) -> Expr:
        c, u = v.args[0].as_coeff_Mul()
        base = next((q for q in sympy.factorint(c) if c.is_Integer and c > 1), None)
        w = None if base is None or u != x else _digit_width(v.args[1], base)
        k = None if w is None else sympy.multiplicity(base, int(c))
        if k is None or c != base**k or not _is_width(expand(w - k)):
            return v
        return c * sympy.Mod(x, base ** expand(w - k))

    e = e.replace(lambda v: isinstance(v, xor), mask)
    return e.replace(lambda v: isinstance(v, sympy.Mod) and x in v.free_symbols, scaled)


def _folded(t: Term) -> Term:
    """``t`` with an index over ``0..M E - 1`` that it reads only mod M, or only through its
    quotient by M, replaced by an index over the values read, their count a factor."""
    for b in t.bound:
        x, size = b.symbol, b.hi + 1
        if b.lo != 0 or _binds(t, b) or not any(k.has(sympy.floor, sympy.Mod) for k in t.kets):
            continue
        amp, kets = _cut(t.amp, x), [_cut(k, x) for k in t.kets]
        parts = {f for e in (amp, *kets) for f in e.atoms(sympy.floor, sympy.Mod) if f.has(x)}
        if len(parts) != 1:
            continue
        (f,) = parts
        y = sympy.Dummy(x.name, integer=True)
        amp, kets = amp.xreplace({f: y}), [k.xreplace({f: y}) for k in kets]
        low = isinstance(f, sympy.Mod)
        step = f.args[1] if low else sympy.cancel(x / f.args[0])
        if any(e.has(x) for e in (amp, *kets)) or (low and f.args[0] != x) or step.has(x):
            continue
        count = _quotient(size, step)
        if count is None:
            continue
        top, times = (step, count) if low else (count, step)
        bound = tuple(Bound(y, sympy.S.Zero, top - 1) if v is b else v for v in t.bound)
        return _folded(Term(amp * times, bound, tuple(kets)))
    return t


def _quotient(size: Expr, step: Expr) -> Expr | None:
    """``size / step`` where it is known to be a positive integer."""
    if size.is_Integer and step.is_Integer:
        return size / step if step > 0 and size % step == 0 else None
    ratio = sympy.powsimp(size / step)
    if ratio.is_Integer:
        return ratio if ratio > 0 else None
    if step.is_Integer and step > 1 and len(sympy.factorint(step)) == 1:
        ((base, k),) = sympy.factorint(step).items()
        w = _digit_width(size, sympy.Integer(base))
        fits = w is not None and _is_width(expand(w - k))
        return sympy.Integer(base) ** expand(w - k) if fits else None
    if ratio.is_Pow and ratio.base.is_integer and ratio.exp.is_integer:
        return ratio if _is_width(expand(ratio.exp)) else None
    return None


def _contract(
    ta: Term, tb: Term, widths: Sequence[Expr | None], dims: Sequence[Expr | None]
) -> Expr:
    amp, bound = _pinned(ta, tb, widths, dims)
    if amp == 0:
        return amp
    return _close(_signs(amp, [b.symbol for b in bound]), bound, {})


def _quotient_symbol(a: Expr, d: Expr) -> sympy.Dummy:
    """An integer for ``a/d``, d a divisor of a, with the sign known for a when d is not
    negative."""
    known, least = d.is_nonnegative, _lower(a)
    return sympy.Dummy(
        "q",
        integer=True,
        positive=True if known and least is not None and least > 0 else None,
        nonnegative=True if known and a.is_nonnegative else None,
    )


def _geometric(amp: Expr, b: Bound, others: Sequence[Bound] = ()) -> Expr | None:
    """``sum_b amp`` for ``amp = C e^{2 pi i b L / R}`` over ``0..R-1``; else None. An index
    of ``others`` over ``0..R-1`` with unit weight in L is pinned to the rest of L mod R.
    Under :func:`divisible`, a dividend a of b | a is read as ``b q`` with q an integer."""
    done = _geometric_core(amp, b, others)
    if done is not None or b.symbol not in amp.free_symbols:
        return done
    for a, d in _DIVISIBLE.get():
        if not a.free_symbols <= amp.free_symbols:
            continue
        q = _quotient_symbol(a, d)
        to, back = {a: d * q}, {q: a / d}
        done = _geometric_core(
            expand(amp.subs(to)),
            Bound(b.symbol, b.lo, expand(b.hi.subs(to))),
            [Bound(x.symbol, x.lo, expand(x.hi.subs(to))) for x in others],
        )
        if done is not None:
            return done.xreplace(back)
    return None


def _fits_below(v: Expr, size: Expr, bounds: Sequence[Bound] = ()) -> bool:
    """Whether ``v`` provably lies in ``0..size-1`` over the ranges of ``bounds``."""
    if v.is_Integer:
        top = size - 1
        return v == 0 or bool(v > 0 and (_reaches(top, v) or _at_least(top, v)))
    full = Bound(sympy.Dummy("x", integer=True), sympy.S.Zero, size - 1)
    return _inside(v, full, bounds) or _in_known_range(v, full)


def _low_part(v: Expr, size: Expr, bounds: Sequence[Bound] = ()) -> Expr:
    """``v mod size``: v itself where it provably lies in ``0..size-1``."""
    return v if _fits_below(v, size, bounds) else sympy.Mod(v, size)


def _full_sum(size: Expr, v: Expr, bounds: Sequence[Bound] = ()) -> Expr:
    """``size [v = 0 mod size]``: ``[size = 1]`` for ``size = p^w`` and an integer v prime to
    p, and for v = 1 or -1."""
    if v.is_Integer and v != 0 and not size.is_Integer:
        base = size.as_base_exp()[0]
        prime = base.is_Integer and base > 1 and math.gcd(int(base), int(v)) == 1
        if prime or (abs(v) == 1 and size.is_positive):
            return sympy.KroneckerDelta(size, 1)
    return size * sympy.KroneckerDelta(_low_part(v, size, bounds), 0)


def _geometric_core(amp: Expr, b: Bound, others: Sequence[Bound]) -> Expr | None:
    if b.lo != 0:
        return None
    sym = b.symbol
    exps = [f for f in sympy.Mul.make_args(amp) if isinstance(f, sympy.exp)]
    rest = sympy.Mul(*(f for f in sympy.Mul.make_args(amp) if not isinstance(f, sympy.exp)))
    if sym in rest.free_symbols or not exps:
        return None
    arg = expand(sympy.Add(*(e.args[0] for e in exps)) / (2 * sympy.pi * sympy.I))
    coeff = expand(sympy.diff(arg, sym))
    if sym in coeff.free_symbols or coeff.has(sympy.Derivative):
        return None
    count = b.hi + 1
    if coeff == 0:
        return rest * sympy.exp(2 * sympy.pi * sympy.I * arg) * count
    level = expand(coeff * count)
    if not level.is_integer:
        return None
    level = sympy.Add(*(p for p in sympy.Add.make_args(level) if not (p / count).is_integer))
    other = sympy.exp(2 * sympy.pi * sympy.I * expand(arg - coeff * sym))
    parts = sympy.Add.make_args(level)
    signs = [p.as_coeff_Mul() for p in parts]
    for p, (c, u) in zip(parts, signs, strict=True):
        partner = next((x for x in others if x.symbol == u and x.symbol != sym), None)
        if partner is None or abs(c) != 1 or partner.lo != 0 or not same(partner.hi + 1, count):
            continue
        residue = expand(-c * (level - p))
        if u in residue.free_symbols or not residue.is_integer:
            continue
        return rest * other * count * sympy.KroneckerDelta(u, sympy.Mod(residue, count))
    if not level.is_Integer and len(parts) <= 2 and all(abs(c) == 1 for c, _ in signs):
        pos = [x for c, x in signs if c == 1]
        neg = [x for c, x in signs if c == -1]
        if len(parts) == 1:
            return rest * other * _full_sum(count, signs[0][1], others)
        if len(pos) == 1 and len(neg) == 1:
            if all(_fits_below(x, count, others) for x in (*pos, *neg)):
                return rest * other * count * sympy.KroneckerDelta(pos[0], neg[0])
            return rest * other * count * sympy.KroneckerDelta(sympy.Mod(level, count), 0)
    terms = [p for p in parts if not p.is_Integer]
    const = sympy.Add(*(p for p in parts if p.is_Integer))
    if len(terms) == 1 and const != 0 and abs(terms[0].as_coeff_Mul()[0]) == 1:
        c, u = terms[0].as_coeff_Mul()
        target = -c * const
        if target.is_negative:
            target = expand(count + target)
        if not (_fits_below(u, count, others) and _fits_below(target, count, others)):
            return rest * other * count * sympy.KroneckerDelta(sympy.Mod(level, count), 0)
        return rest * other * count * sympy.KroneckerDelta(u, target)
    if level.is_Integer and count.is_Integer:
        return rest * other * (count if int(level) % int(count) == 0 else 0)
    return None


def _geometric_any(amp: Expr, b: Bound, pair: bool = False) -> Expr | None:
    """``sum_b amp`` for ``amp = C r^b`` with r free of b: ``C (1 + r)`` over two values,
    ``C (r^N - 1)/(r - 1)`` (N where r = 1) over N unless ``pair``; else None."""
    sym = b.symbol
    if sym not in amp.free_symbols or amp.has(sympy.Sum):
        return None
    if pair and not same(expand(b.hi - b.lo + 1), 2):
        return None
    r: Expr = sympy.S.One
    for f in sympy.Mul.make_args(amp):
        if sym not in f.free_symbols:
            continue
        if isinstance(f, sympy.exp):
            base, e = sympy.E, expand(f.args[0])
        elif f.is_Pow and sym not in f.base.free_symbols:
            base, e = f.base, expand(f.exp)
            if base == -1:
                e = e.xreplace({bitdot(1, sym): sym})
        else:
            return None
        slope = sympy.diff(e, sym)
        if sym in slope.free_symbols or not e.is_polynomial(sym):
            return None
        r *= sympy.exp(slope) if base == sympy.E else base**slope
    r = tidy(r).replace(
        lambda f: f.is_Pow and f.base == -1 and f.exp.is_Rational and not f.exp.is_integer,
        lambda f: sympy.exp(sympy.pi * sympy.I * f.exp),
    )
    first = amp.xreplace({sym: b.lo})
    if first == 0 or sym in r.free_symbols:
        return None
    count = expand(b.hi - b.lo + 1)
    if same(count, 2):
        return expand(first * (1 + r))
    if r == 1:
        return first * count
    closed = (r**count - 1) / (r - 1)
    if sympy.Eq(r, 1) is sympy.false:
        return first * closed
    return first * sympy.Piecewise((count, sympy.Eq(r, 1)), (closed, True))


def _character(f: Expr, sym: sympy.Symbol) -> tuple[Expr, Expr] | None:
    """``(v, d)`` for a factor ``(-1)^bitdot(sym, v)`` (d = 2) or
    ``e^{+-2 pi i ddot(sym, v, d)/d}``."""
    if f.is_Pow and f.base == -1 and isinstance(f.exp, bitdot) and sym in f.exp.args:
        return next((x for x in f.exp.args if x != sym), sym), TWO
    if isinstance(f, sympy.exp):
        hits = [x for x in f.args[0].atoms(ddot) if sym in x.args[:2]]
        if len(hits) == 1:
            dd = hits[0]
            c = sympy.simplify(f.args[0] / dd * dd.args[2] / (2 * sympy.pi * sympy.I))
            if c in (1, -1):
                return next((x for x in dd.args[:2] if x != sym), sym), dd.args[2]
    return None


def _split_characters(amp: Expr, sym: sympy.Symbol) -> Expr:
    """``amp`` with each exponential's ``ddot`` terms in ``sym`` split off into a factor of
    their own."""
    out = sympy.S.One
    for f in sympy.Mul.make_args(amp):
        if not isinstance(f, sympy.exp):
            out *= f
            continue
        terms = sympy.Add.make_args(expand(f.args[0]))
        hit = sympy.Add(*(x for x in terms if any(sym in dd.args[:2] for dd in x.atoms(ddot))))
        if hit == 0 or hit == f.args[0]:
            out *= f
            continue
        out *= sympy.Mul(sympy.exp(hit, evaluate=False), sympy.exp(f.args[0] - hit), evaluate=False)
    return out


def _parity(amp: Expr, b: Bound, bound: Sequence[Bound]) -> Expr | None:
    """``sum_b C chi(b, v)`` over a full ``d^w`` range, for a digit character chi, as
    ``d^w C [v = 0]``; else None."""
    sym = b.symbol
    if b.lo != 0:
        return None
    factors = sympy.Mul.make_args(_split_characters(amp, sym))
    hits = [(f, v) for f in factors if (v := _character(f, sym)) is not None]
    if len(hits) != 1:
        return None
    hit, (v, d) = hits[0]
    if _digit_width(b.hi + 1, d) is None:
        return None
    rest = sympy.Mul(*(f for f in factors if f is not hit))
    if sym in rest.free_symbols or v == sym:
        return None
    partner = next((x for x in bound if x.symbol == v), None)
    alike = partner is not None and partner.lo == 0 and same(partner.hi, b.hi)
    if not (alike or v.is_Integer):
        return None
    return rest * ((b.hi + 1) * sympy.KroneckerDelta(v, 0) if alike else _full_sum(b.hi + 1, v))


def _eliminate_deltas(t: Term, limits: dict[sympy.Symbol, Expr] | None = None) -> Term:
    """``[i = c]`` factors with ``i`` a bound index and ``c`` in its range substituted; zero
    over an empty range. ``limits`` bounds free values (exclusive)."""
    changed = True
    while changed:
        changed = False
        if any(_size(b).is_nonpositive for b in t.bound):
            return Term(sympy.S.Zero, (), (sympy.S.Zero,) * len(t.kets))
        for f in sympy.Mul.make_args(t.amp):
            if not isinstance(f, sympy.KroneckerDelta):
                continue
            for sym, val in (f.args, f.args[::-1]):
                b = next((x for x in t.bound if x.symbol == sym), None)
                if b is None or sym in val.free_symbols or _circles(t, sym, val):
                    continue
                other = next((x for x in t.bound if x.symbol == val), None)
                end = val == b.lo or same(val, b.hi)
                inside = (
                    _inside(val, b, t.bound)
                    or _in_known_range(val, b)
                    or (
                        val.is_Integer
                        and b.lo.is_Integer
                        and b.hi.is_Integer
                        and b.lo <= val <= b.hi
                    )
                    or (val.is_Integer and b.lo.is_Integer and b.lo <= val and _at_least(b.hi, val))
                    or (end and _filled(b, t.bound, limits or {}))
                    or (val.is_Integer and b.lo.is_Integer and b.lo <= val and _reaches(b.hi, val))
                    or (other is not None and same(other.lo, b.lo) and same(other.hi, b.hi))
                )
                if inside:
                    t = _subs_term(t, {sym: val})
                    changed = True
                    break
            if not changed:
                solved = (
                    _solve_shift_delta(f, t.bound)
                    or _solve_xor_delta(f, t.bound)
                    or _solve_affine_delta(f, t.bound)
                )
                if solved is not None and not any(_circles(t, x, v) for x, v in solved.items()):
                    t = _subs_term(t, solved)
                    changed = True
            if changed:
                break
        if not changed:
            amp = _joint_deltas(t.amp, {b.symbol for b in t.bound})
            if amp is not None:
                t, changed = Term(amp, t.bound, t.kets), True
    return t


def _clipped(t: Term, limits: dict[sympy.Symbol, Expr]) -> Term | None:
    """``t`` with a factor ``[i = c]`` summed out for an integer c in ``0..p-1`` and an index i
    over ``0..N-1``, N a natural symbol (c = 0) or ``p^w`` with a natural symbol w, times
    ``1 - [N = 0]`` or, for c > 0, ``1 - [p^w = 1]``; None without one."""
    for f in sympy.Mul.make_args(t.amp):
        if not isinstance(f, sympy.KroneckerDelta):
            continue
        for sym, val in (f.args, f.args[::-1]):
            b = next((x for x in t.bound if x.symbol == sym), None)
            if b is None or b.lo != 0 or not val.is_Integer or val < 0 or _binds(t, b):
                continue
            size = _size(b)
            base, w = size.as_base_exp()
            if val == 0 and size.is_Symbol:
                w = size
            elif not (base.is_Integer and w.is_Symbol and val < base):
                continue
            if w.is_Dummy or w in limits or not (w.is_integer and w.is_nonnegative):
                continue
            t = _subs_term(t, {sym: val})
            empty = sympy.KroneckerDelta(size, 0 if val == 0 else 1)
            return Term(t.amp * (1 - empty), t.bound, t.kets)
    return None


def _joint_deltas(amp: Expr, syms: set[sympy.Symbol]) -> Expr | None:
    """``amp`` with x replaced by y in the first delta that holds both, next to a factor
    ``[x = y]`` of two indices of ``syms``; None without one."""
    factors = list(sympy.Mul.make_args(amp))
    deltas = [f for f in factors if isinstance(f, sympy.KroneckerDelta)]
    for f in deltas:
        x, y = f.args
        if x not in syms or y not in syms:
            continue
        for g in deltas:
            if g is not f and {x, y} <= g.free_symbols:
                gap = expand((g.args[0] - g.args[1]).xreplace({x: y}))
                up = sympy.Add(*(v for v in sympy.Add.make_args(gap) if v.as_coeff_Mul()[0] > 0))
                return sympy.Mul(
                    *(h for h in factors if h is not g), sympy.KroneckerDelta(up, expand(up - gap))
                )
    return None


def _circles(t: Term, sym: Expr, val: Expr) -> bool:
    """Whether an index of ``val`` has a range that depends on ``sym``."""
    return any(b.symbol in val.free_symbols and _holds(b, sym) for b in t.bound)


def _solve_xor_delta(f: sympy.KroneckerDelta, bound: Sequence[Bound]) -> dict[Expr, Expr] | None:
    """``{u: xor of the other leaves}`` for ``[a = b]`` whose xor ``a ^ b`` has a lone leaf u, a
    bound index over ``0..2^w - 1``, with every other leaf provably in that range."""
    leaves = _xor_leaves(f.args[0]) + _xor_leaves(f.args[1])
    if len(leaves) < 3 and not any(isinstance(a, xor) for a in f.args):
        return None
    for k, u in enumerate(leaves):
        b = next((x for x in bound if x.symbol == u), None)
        if b is None or b.lo != 0 or leaves.count(u) != 1:
            continue
        top = expand(b.hi + 1)
        if not (
            (top.is_Pow and top.base == 2) or (top.is_Integer and int(top) & (int(top) - 1) == 0)
        ):
            continue
        rest = leaves[:k] + leaves[k + 1 :]
        if any(u in r.free_symbols for r in rest):
            continue
        if all(_fits_below(r, top, bound) for r in rest):
            return {u: _xor_of(rest)}
    return None


def _solve_affine_delta(
    f: sympy.KroneckerDelta, bound: Sequence[Bound]
) -> dict[sympy.Basic, Expr] | None:
    """``{b: v}`` for ``[a = c]`` with ``a - c = ±(b - v)``, b a bound index and v in its range."""
    diff = expand(f.args[0] - f.args[1])
    for b in bound:
        coeff = diff.coeff(b.symbol)
        if coeff not in (1, -1):
            continue
        val = expand(b.symbol - diff / coeff)
        if b.symbol in val.free_symbols:
            continue
        if (
            (val.is_Integer and b.lo.is_Integer and b.hi.is_Integer and b.lo <= val <= b.hi)
            or _inside(val, b, bound)
            or _in_known_range(val, b)
        ):
            return {b.symbol: val}
    return None


def _solve_shift_delta(
    f: sympy.KroneckerDelta, bound: Sequence[Bound]
) -> dict[sympy.Basic, Expr] | None:
    """``{b: Mod(a^-1 (v - s), D)}`` for ``[v = Mod(a b + s, D)]``, b a bound index over
    ``0..D-1``, a = 1 or an integer unit mod an integer D, and v known to lie in that range."""
    for val, m in (f.args, f.args[::-1]):
        if not isinstance(m, sympy.Mod):
            continue
        top, modulus = m.args
        for b in bound:
            top = expand(top)
            unit = top.coeff(b.symbol)
            if unit == 1:
                inverse = sympy.S.One
            elif unit.is_Integer and modulus.is_Integer and math.gcd(int(unit), int(modulus)) == 1:
                inverse = sympy.Integer(pow(int(unit), -1, int(modulus)))
            else:
                continue
            shift = expand(top - unit * b.symbol)
            if (
                b.lo == 0
                and same(b.hi + 1, modulus)
                and b.symbol not in shift.free_symbols
                and b.symbol not in val.free_symbols
                and (_in_known_range(val, b) or _inside(val, b, bound))
            ):
                return {b.symbol: sympy.Mod(inverse * (val - shift), modulus)}
    return None


def _span(e: Expr, bounds: Sequence[Bound]) -> tuple[Expr, Expr] | None:
    """``(lo, hi)`` of ``e`` over the ranges of ``bounds``: sums, constant multiples and
    ``Mod(u, m)`` (in ``0..m-1``, m non-negative and so non-zero) of bound indices."""
    table = {b.symbol: b for b in bounds}
    if not e.free_symbols:
        return e, e
    if e in table:
        return table[e].lo, table[e].hi
    known = _known_range(e)
    if known is not None:
        return known
    if (
        isinstance(e, sympy.Mod)
        and e.args[1].is_nonnegative
        and not e.args[1].free_symbols & set(table)
    ):
        return sympy.S.Zero, e.args[1] - 1
    if e.is_Pow and not e.free_symbols & (set(table) | set(_RANGES.get() or {})):
        return e, e
    if isinstance(e, sympy.Add):
        lo = hi = sympy.S.Zero
        for a in e.args:
            part = _span(a, bounds)
            if part is None:
                return None
            lo, hi = lo + part[0], hi + part[1]
        return lo, hi
    if isinstance(e, sympy.Mul):
        coeff, rest = e.as_independent(*table, *(_RANGES.get() or {}), as_Add=False)
        part = _span(rest, bounds) if rest != e else None
        if part is None or not (coeff.is_nonnegative or coeff.is_nonpositive):
            return None
        lo, hi = coeff * part[0], coeff * part[1]
        return (lo, hi) if coeff.is_nonnegative else (hi, lo)
    return None


def _inside(val: Expr, b: Bound, bounds: Sequence[Bound]) -> bool:
    """Whether ``val`` provably stays in the range of ``b`` over the other ``bounds``, also
    with a dividend a of each :func:`divisible` fact b | a read as ``b q``."""
    if _inside_plain(val, b, bounds):
        return True
    for a, d in _DIVISIBLE.get():
        q = _quotient_symbol(a, d)
        to = {a: d * q}

        def sub(x: Bound, to: dict[Expr, Expr] = to) -> Bound:
            return Bound(x.symbol, expand(x.lo.subs(to)), expand(x.hi.subs(to)))

        if _inside_plain(expand(val.subs(to)), sub(b), [sub(x) for x in bounds]):
            return True
    return False


def _inside_plain(val: Expr, b: Bound, bounds: Sequence[Bound]) -> bool:
    span = _span(val, [x for x in bounds if x.symbol != b.symbol])
    if span is None:
        return False
    return _no_less(span[0], b.lo) and _no_less(b.hi, span[1])


def _at_least(hi: Expr, v: Expr) -> bool:
    """Whether ``hi >= v`` for every value of its symbols from their lower bounds on, ``hi``
    being ``d^w - 1``-like and growing in each symbol."""
    syms = [x for x in hi.free_symbols if not isinstance(x, sympy.Dummy)]
    least = {x: _lower(x) for x in syms}
    if hi.has(sympy.Mod) or not syms or not all(x is not None and x >= 0 for x in least.values()):
        return False
    low = hi.xreplace(least)
    if not low.is_Integer or low < v:
        return False
    above = {x: v + sympy.Dummy(integer=True, nonnegative=True) for x, v in least.items()}
    return all(sympy.diff(hi, x).xreplace(above).is_nonnegative for x in syms)


def _reaches(hi: Expr, v: Expr) -> bool:
    """Whether ``hi >= v`` by the lower bounds of the symbols of ``hi``."""
    low = _lower(expand(hi - v))
    return low is not None and bool(low >= 0)


def _inner_first(bound: Sequence[Bound]) -> list[Bound]:
    """``bound`` in an order where no range holds the index of an earlier one."""
    rest, out = list(bound), []
    while rest:
        k = next(
            k
            for k, b in enumerate(rest)
            if not any(b.symbol in (x.lo + x.hi).free_symbols for x in rest if x is not b)
        )
        out.append(rest.pop(k))
    return out


def _holds(b: Bound, x: sympy.Symbol) -> bool:
    """Whether the range of ``b`` depends on ``x``."""
    return x in b.lo.free_symbols or x in b.hi.free_symbols


def _binds(t: Term, b: Bound) -> bool:
    """Whether the range of another index of ``t`` depends on ``b``."""
    return any(_holds(x, b.symbol) for x in t.bound)


def _size(b: Bound) -> Expr:
    """The number of values in the range of ``b``."""
    return expand(b.hi - b.lo + 1)


def _filled(b: Bound, others: Sequence[Bound], limits: dict[sympy.Symbol, Expr]) -> bool:
    """Whether the range of ``b`` provably has a value."""
    size = _size(b)
    return bool(size > 0) if size.is_Integer else _never_below(size, 1, others, limits)


def _never_below(
    v: Expr, least: int, others: Sequence[Bound], limits: dict[sympy.Symbol, Expr]
) -> bool:
    """Whether ``v >= least`` over the ranges of ``others`` and the values below ``limits``."""
    held = [x for x in others if x.symbol not in limits]
    held += [Bound(x, sympy.S.Zero, top - 1) for x, top in limits.items()]
    with ranged({x.symbol: (x.lo, x.hi) for x in held}):
        if _reaches(v, sympy.Integer(least)):
            return True
        ends = _extremes(v, _inner_first(held))
        return ends is not None and _reaches(ends[1], sympy.Integer(least))


def _summable(
    b: Bound, bound: Sequence[Bound], limits: dict[sympy.Symbol, Expr] | None = None
) -> bool:
    """Whether no other range of ``bound`` depends on ``b``, and the length of its own range is
    never negative over the ranges of ``bound`` and the values below ``limits``."""
    others = [x for x in bound if x.symbol != b.symbol]
    size, tops = _size(b), {k: v for k, v in (limits or {}).items() if k != b.symbol}
    if any(_holds(x, b.symbol) for x in others):
        return False
    if size.is_Integer:
        return bool(size >= 0)
    return _never_below(size, 0, others, tops)


def _counted(b: Bound, bound: Sequence[Bound], limits: dict[sympy.Symbol, Expr]) -> Expr | None:
    """The number of values of ``b``, ``max(0, size)`` where the size may be negative; None when
    another range of ``bound`` depends on ``b``."""
    if any(_holds(x, b.symbol) for x in bound if x is not b):
        return None
    return _size(b) if _summable(b, bound, limits) else sympy.Max(0, _size(b))


def _power_sum(amp: Expr, b: Bound) -> Expr | None:
    """``sum_b amp`` for a polynomial in ``b``; None for the others."""
    if not amp.is_polynomial(b.symbol):
        return None
    done = sympy.S.Zero
    for (k,), c in sympy.Poly(amp, b.symbol).terms():
        x = sympy.Dummy("m", integer=True)
        done += c * sympy.summation(x**k, (x, b.lo, b.hi))
    return sympy.factor(done)


def _extremes(v: Expr, bound: Sequence[Bound]) -> tuple[Expr, Expr] | None:
    """The largest and the least value of ``v`` over the indices ``bound``, inner first, when
    ``v`` is monotone in each; None otherwise."""
    low = v
    for b in bound:
        x = b.symbol
        ends = []
        for e, up in ((v, True), (low, False)):
            step = expand(e.xreplace({x: x + 1}) - e)
            if not _reaches(step, sympy.S.Zero):
                if not _reaches(-step, sympy.S.Zero):
                    return None
                up = not up
            ends.append(expand(e.xreplace({x: b.hi if up else b.lo})))
        v, low = ends
    return v, low


def _greatest(v: Expr, bound: Sequence[Bound]) -> Expr | None:
    """The largest value of ``v`` over the indices ``bound``, inner first, when ``v`` is
    monotone in each and never negative; None otherwise."""
    ends = _extremes(v, bound)
    return ends[0] if ends is not None and _reaches(ends[1], sympy.S.Zero) else None


def _least_values(bound: Sequence[Bound]) -> dict[sympy.Symbol, tuple[Expr, Expr]]:
    """The indices ``bound``, inner first, and the symbols of their ends in the inclusive ranges
    where no index range is empty."""
    floors = {b.symbol: (b.lo, b.hi) for b in bound}
    for b in bound:
        c, rest = expand(b.hi - floors[b.symbol][0]).as_coeff_Add()
        if rest.is_Symbol and c.is_Integer:
            lo, hi = floors.get(rest, (sympy.S.Zero, sympy.oo))
            floors[rest] = (sympy.Max(lo, -c), hi)
    return floors


def nested_top(b: Bound, others: Sequence[Bound]) -> Expr | None:
    """The largest value of the index ``b`` whose range depends on the indices ``others``; None
    when it is not known."""
    inner = _inner_first(others)
    with ranged(_least_values(inner)):
        ends = _extremes(b.hi, inner)
    return None if ends is None else ends[0]


def holds_values(d: Expr, top: Expr) -> bool:
    """Whether one digit of base ``d`` provably holds every value up to ``top``."""
    return _reaches(d - 1, top)


def overflows(v: Expr, size: Expr) -> bool:
    """Whether ``v >= size`` provably holds."""
    gap = expand(v - size)
    return _reaches(gap, sympy.S.Zero) or _at_least(gap, sympy.S.Zero)


def filled_width(s: State, k: int, d: Expr) -> Expr | None:
    """The fewest base-d digits holding every value of register k of a sum over indices; None
    when no width is provably the least."""
    if not d.is_Integer or not any(t.bound for t in s.terms):
        return None
    tops = []
    for t in s.terms:
        inner = _inner_first(t.bound)
        floors = _least_values(inner)
        with ranged(floors):
            top = _greatest(t.kets[k], inner)
        if top is None:
            return None
        tops.append((top, floors))
    if all(v.is_Integer for v, _ in tops):
        return sympy.Integer(sum(1 for _ in _digits(max(1, *(int(v) for v, _ in tops)), int(d))))
    widths = set()
    for part in (p for v, _ in tops for p in sympy.Add.make_args(v)):
        c, power = part.as_coeff_Mul()
        if power.is_Pow and power.base == d and c.is_positive:
            size = sympy.ceiling(sympy.log(c, d))
            widths |= {expand(power.exp + size + x) for x in (-1, 0, 1)}
    for w in sorted(widths, key=sympy.default_sort_key):
        fits, tight = True, False
        for v, floors in tops:
            with ranged(floors):
                fits = fits and _reaches(d**w - 1, v)
                tight = tight or _reaches(v, d ** (w - 1)) or same(v, d**w - 1)
        if fits and tight:
            return w
    return None


def _reduce_mods(t: Term) -> Term:
    """``Mod(b, D)`` with b a bound index over ``0..D-1`` replaced by b, and ``bitdot(c, b)``
    with b over ``0..1`` by ``(c mod 2) b``."""
    ranges = {b.symbol: b for b in t.bound if b.lo == 0}

    def below(v: Expr, top: Expr) -> bool:
        b = ranges.get(v)
        if b is None:
            span = (_RANGES.get() or {}).get(v)
            return span is not None and span[0] == 0 and same(span[1] + 1, top)
        return same(b.hi + 1, top)

    def one_bit(x: bitdot) -> Expr | None:
        for c, v in (x.args, x.args[::-1]):
            if below(v, TWO):
                if c.is_Integer:
                    return (int(c) & 1) * v
                if below(c, TWO):
                    return c * v
        return None

    def rewrite(e: Expr) -> Expr:
        e = e.replace(
            lambda x: isinstance(x, sympy.Mod) and below(x.args[0], x.args[1]),
            lambda x: x.args[0],
        )
        return e.replace(lambda x: isinstance(x, bitdot) and one_bit(x) is not None, one_bit)

    return Term(rewrite(t.amp), t.bound, tuple(rewrite(k) for k in t.kets))


def _reindex_shifts(t: Term) -> Term:
    """A ket ``Mod(b + s, D)``, b a bound index over ``0..D-1`` in no other ket, re-indexed to
    b when the amplitude at ``Mod(b - s, D)`` is free of Mod in b."""
    for r, k in enumerate(t.kets):
        if not isinstance(k, sympy.Mod):
            continue
        top, modulus = k.args
        for b in t.bound:
            shift = expand(top - b.symbol)
            if not (
                b.lo == 0
                and same(b.hi + 1, modulus)
                and b.symbol not in shift.free_symbols
                and not _binds(t, b)
                and shift.is_integer
                and not any(b.symbol in x.free_symbols for j, x in enumerate(t.kets) if j != r)
            ):
                continue
            amp = t.amp.xreplace({b.symbol: sympy.Mod(b.symbol - shift, modulus)})
            amp = tidy(_reduce_mods(Term(amp, t.bound, ())).amp)
            if any(b.symbol in m.free_symbols for m in amp.atoms(sympy.Mod)):
                continue
            kets = t.kets[:r] + (b.symbol,) + t.kets[r + 1 :]
            return _reindex_shifts(Term(amp, t.bound, kets))
    return t


def _reindex_digit_shifts(t: Term) -> Term:
    """A ket ``dshift(b, k, d, w)``, b a bound index over ``0..d^w-1`` in no other ket and not
    in the amplitude, replaced by b."""
    kets = list(t.kets)
    for r, k in enumerate(kets):
        if not isinstance(k, dshift):
            continue
        v, _, d, w = k.args
        b = next((x for x in t.bound if x.symbol == v), None)
        if (
            b is not None
            and b.lo == 0
            and same(b.hi + 1, d**w)
            and not _binds(t, b)
            and v not in t.amp.free_symbols
            and not any(v in x.free_symbols for j, x in enumerate(kets) if j != r)
        ):
            kets[r] = v
    return Term(t.amp, t.bound, tuple(kets))


def _reindex_ladders(t: Term, s: State) -> Term:
    """A qubit ket that is a :func:`_linear_inverse` image of a full-range bound index b, b in
    no other ket and not in the amplitude, replaced by b."""
    kets = list(t.kets)
    for r, k in enumerate(kets):
        bits = _qubit_count(s.widths[r], s.dims[r])
        if bits is None or not isinstance(k, (xorladder, xor)):
            continue
        for b in t.bound:
            if (
                b.symbol in k.free_symbols
                and not _binds(t, b)
                and _full_range(b, s.widths[r], s.dims[r])
                and b.symbol not in t.amp.free_symbols
                and not any(b.symbol in x.free_symbols for j, x in enumerate(kets) if j != r)
                and _linear_inverse(k, b.symbol, bits) is not None
            ):
                kets[r] = b.symbol
                break
    return Term(t.amp, t.bound, tuple(kets))


def _shift_pair(x: sympy.KroneckerDelta) -> Expr | None:
    """``[a = b]`` for ``[dshift(a, k, d, w) = dshift(b, k, d, w)]`` with a and b in
    ``0..d^w-1`` over the running :func:`ranged` scope."""
    left, right = x.args
    if not (isinstance(left, dshift) and isinstance(right, dshift)):
        return None
    if left.args[1:] != right.args[1:]:
        return None
    _, _, d, w = left.args
    for v in (left.args[0], right.args[0]):
        span = (_RANGES.get() or {}).get(v)
        if span is None or span[0] != 0 or not same(span[1] + 1, d**w):
            return None
    return sympy.KroneckerDelta(left.args[0], right.args[0])


def _reindex_reflections(t: Term) -> Term:
    """Each bound index b over ``lo..hi`` replaced by ``lo + hi - b`` where that gives fewer
    operations in the amplitude and kets."""
    for b in t.bound:
        mirror = {b.symbol: b.lo + b.hi - b.symbol}
        if not any(b.symbol in e.free_symbols for e in (t.amp, *t.kets)) or _binds(t, b):
            continue
        amp = expand(t.amp.xreplace(mirror))
        kets = tuple(expand(k.xreplace(mirror)) for k in t.kets)
        before = sympy.count_ops(t.amp) + sum(sympy.count_ops(k) for k in t.kets)
        after = sympy.count_ops(amp) + sum(sympy.count_ops(k) for k in kets)
        if after < before:
            t = Term(amp, t.bound, kets)
    return t


def _listed(s: State) -> list[Term] | None:
    """The terms of a sum of literal basis states whose amplitudes are large together and fit
    :mod:`diracula.circular`: one per basis state, in order, each amplitude in the shorter of
    its canonical and its tidied form; None for the others."""
    if any(t.bound or not all(k.is_Integer for k in t.kets) for t in s.terms):
        return None
    amps = [t.amp for t in s.terms]
    large = circular.heavy(*amps) or any(map(circular.tangled, amps))
    if not large or not all(map(circular.fits, amps)):
        return None
    joined: dict[tuple[Expr, ...], list[Expr]] = {}
    for t in s.terms:
        joined.setdefault(t.kets, []).append(t.amp)
    terms = []
    for kets in sorted(joined, key=lambda v: tuple(map(int, v))):
        amp = sympy.Add(*joined[kets])
        short = circular.canonical(amp)
        if short is None:
            return None
        if not circular.heavy(amp) and not circular.tangled(amp):
            plain = tidy(amp)
            if circular.nodes(plain) < circular.nodes(short) and short != 0:
                short = plain
        if short != 0:
            terms.append(Term(short, (), kets))
    return terms


def simplify(s: State) -> State:
    """Terms tidied, zero terms dropped, and bound indices outside every ket summed out."""
    with dimensional(s.dims):
        return _simplified(s)


def _simplified(s: State) -> State:
    _collect_registers(s)
    listed = _listed(s)
    if listed:
        return _with(s, terms=listed)
    terms = []
    for part in (p for t in s.terms for p in _delta_parts(t)):
        t = _reindex_digit_shifts(_reindex_reflections(_reindex_shifts(_reduce_mods(part))))
        t = _reindex_ladders(t, s)
        amp = tidy(t.amp)
        bound = list(t.bound)
        for b in _inner_first(bound):
            if any(b.symbol in k.free_symbols for k in t.kets):
                continue
            count = None if b.symbol in amp.free_symbols else _counted(b, bound, {})
            if count is not None:
                amp = amp * count
                bound.remove(b)
                continue
            if not _summable(b, bound):
                continue
            geo = _geometric(amp, b, bound)
            if geo is None:
                geo = _parity(amp, b, bound)
            if geo is None:
                limits = {x.symbol: x.hi + 1 for x in bound if x.lo == 0}
                geo = _bit_character(amp, b, limits)
            if geo is None:
                geo = _digit_character(amp, b, bound)
            if geo is None:
                geo = _geometric_any(amp, b, pair=True)
            if geo is not None:
                amp = _delta_tidy(tidy(geo))
                bound.remove(b)
        inner_bounds = [
            b
            for b in bound
            if not any(b.symbol in k.free_symbols for k in t.kets) and _summable(b, bound)
        ]
        while inner_bounds:
            found = _digit_product(
                amp, inner_bounds, {x.symbol: x.hi + 1 for x in bound if x.lo == 0}
            )
            if found is None:
                break
            amp = _delta_tidy(tidy(found[0]))
            bound = [b for b in bound if b not in inner_bounds or b in found[1]]
            inner_bounds = found[1]
        t = _reduce_mods(_eliminate_deltas(Term(amp, tuple(bound), t.kets)))
        amp = tidy(t.amp)
        if amp == 0:
            continue
        terms.append(_pin_digits(Term(amp, t.bound, t.kets), s))
    terms = [t for t in _merge_terms(terms, s) if t.amp != 0]
    if terms and all(not t.bound and all(k.is_Integer for k in t.kets) for t in terms):
        terms.sort(key=lambda t: tuple(int(k) for k in t.kets))
    if not terms:
        terms = [_nothing(s.terms)]
    return _with(s, terms=terms)


def _nothing(terms: Sequence[Term]) -> Term:
    """The zero term on the registers of ``terms``, at the first kets where no index is bound."""
    if not terms:
        return Term(sympy.S.Zero, (), ())
    kets, held = terms[0].kets, {b.symbol for b in terms[0].bound}
    if any(held & k.free_symbols for k in kets):
        kets = (sympy.S.Zero,) * len(kets)
    return Term(sympy.S.Zero, (), kets)


def _delta_parts(t: Term) -> list[Term]:
    """``t`` split into one term per additive part of its amplitude when a delta on a bound
    index occurs in it."""
    syms = {b.symbol for b in t.bound}
    amp = tidy(t.amp)
    if not any(syms & d.free_symbols for d in amp.atoms(sympy.KroneckerDelta)):
        return [t]
    parts = sympy.Add.make_args(expand(amp))
    return [Term(p, t.bound, t.kets) for p in parts] if len(parts) > 1 else [t]


_CANON = [sympy.Symbol(f"_canon{k}", integer=True) for k in range(64)]


def _merge_terms(terms: Sequence[Term], s: State) -> list[Term]:
    """Terms equal up to the names of their summation indices joined, amplitudes added, when
    the joined term is simpler: a digit it fixes or an amplitude that is no longer a sum."""
    out: list[Term] = []
    keys: dict[tuple[object, ...], int] = {}
    for t in terms:
        if len(t.bound) > len(_CANON):
            out.append(t)
            continue
        names = {b.symbol: _CANON[k] for k, b in enumerate(t.bound)}
        key = _merge_key(t)
        if key not in keys:
            keys[key] = len(out)
            out.append(t)
            continue
        first = out[keys[key]]
        back = {_CANON[k]: b.symbol for k, b in enumerate(first.bound)}
        amp = tidy(first.amp + t.amp.xreplace(names).xreplace(back))
        joined = _pin_digits(Term(amp, first.bound, first.kets), s)
        if not first.bound or len(joined.bound) < len(first.bound) or not amp.is_Add:
            at = keys.pop(key)
            out[at] = joined
            keys.setdefault(_merge_key(joined), at)
            continue
        out.append(t)
    return out


def collect(s: State) -> State:
    """``s`` with every set of terms equal up to the names of their summation indices joined,
    amplitudes added and simplified; zero terms dropped."""
    out: list[Term] = []
    keys: dict[tuple[object, ...], int] = {}
    for t in s.terms:
        if len(t.bound) > len(_CANON):
            out.append(t)
            continue
        key = _merge_key(t)
        if key not in keys:
            keys[key] = len(out)
            out.append(t)
            continue
        first = out[keys[key]]
        names = {b.symbol: _CANON[k] for k, b in enumerate(t.bound)}
        back = {_CANON[k]: b.symbol for k, b in enumerate(first.bound)}
        out[keys[key]] = Term(
            first.amp + t.amp.xreplace(names).xreplace(back), first.bound, first.kets
        )
    terms = []
    for t in out:
        amp = tidy(sympy.simplify(t.amp)) if t.amp.is_Add else t.amp
        if amp != 0:
            terms.append(Term(amp, t.bound, t.kets))
    if not terms:
        terms = [_nothing(s.terms)]
    return _with(s, terms=terms)


def _merge_key(t: Term) -> tuple[object, ...]:
    """The ranges and kets of ``t`` with its summation indices renamed in order."""
    names = {b.symbol: _CANON[k] for k, b in enumerate(t.bound)}
    return (
        tuple((b.lo.xreplace(names), b.hi.xreplace(names)) for b in t.bound),
        tuple(sympy.sympify(k).xreplace(names) for k in t.kets),
    )


def _pin_digits(t: Term, s: State) -> Term:
    """A summation index that is the whole value of a one-digit register of concrete
    dimension, with an amplitude vanishing at every digit value but one, fixed to that
    value."""
    for b in t.bound:
        if not (b.lo.is_Integer and b.hi.is_Integer):
            continue
        regs = [
            r
            for r, k in enumerate(t.kets)
            if k == b.symbol
            and same(s.widths[r], 1)
            and s.dims[r] is not None
            and same(s.dims[r], b.hi - b.lo + 1)
        ]
        if not regs or b.symbol not in t.amp.free_symbols:
            continue
        v = _pinned_digit(t.amp, b.symbol, b.lo, int(b.hi - b.lo) + 1)
        if v is not None:
            t = _subs_term(t, {b.symbol: v})
            return _pin_digits(Term(tidy(_plain_simplify(t.amp)), t.bound, t.kets), s)
    return t


def _plain_simplify(e: Expr) -> Expr:
    """``sympy.simplify``, or :func:`diracula.circular.canonical` where it applies to an
    :func:`diracula.circular.knotty` ``e``."""
    short = circular.canonical(e) if circular.knotty(e) else None
    return sympy.simplify(e) if short is None else short


def _is_wave(e: Expr) -> bool:
    """Whether ``e`` holds a sine or cosine and :func:`diracula.circular.canonical` reads it."""
    return bool(e.has(sympy.sin, sympy.cos)) and circular.fits(e)


def _vanishes(e: Expr) -> bool:
    """Whether the canonical or simplified form of ``e`` is 0."""
    short = circular.canonical(e) if _is_wave(e) else None
    return bool((_plain_simplify(e) if short is None else short) == 0)


def _pinned_digit(amp: Expr, sym: sympy.Symbol, lo: Expr, size: int) -> Expr | None:
    """The one value of ``sym`` in ``lo .. lo + size - 1`` where ``amp`` does not vanish, when
    ``amp`` is a character sum ``sum_j c_j w^(j (sym - lo))``, ``w = e^(2 pi i / size)``, with
    ``c_j = c_0 w^(-j k)`` for every ``j``."""
    coeffs: dict[int, Expr] = {}
    for term in sympy.Add.make_args(sympy.expand(amp)):
        c, dep = term.as_independent(sym, as_Add=False)
        dep = sympy.powsimp(dep.rewrite(sympy.exp), combine="exp")
        if dep == 1:
            j, phase = 0, sympy.S.Zero
        elif isinstance(dep, sympy.exp):
            turns = sympy.expand(dep.args[0] / (2 * sympy.pi * sympy.I))
            a = turns.coeff(sym, 1)
            phase = sympy.expand(turns - a * sym)
            j_val = sympy.nsimplify(a * size)
            if phase.has(sym) or not j_val.is_Integer:
                return None
            phase += a * lo
            j = int(j_val) % size
        else:
            return None
        coeffs[j] = coeffs.get(j, sympy.S.Zero) + c * sympy.exp(2 * sympy.pi * sympy.I * phase)
    if len(coeffs) < size or any(_vanishes(c) for c in coeffs.values()):
        return None
    if any(_is_wave(c) for c in coeffs.values()):
        for k in range(size):
            w = sympy.exp(-2 * sympy.pi * sympy.I * k / size)
            gaps = (coeffs[j] - coeffs[0] * w**j for j in range(1, size))
            if all(_vanishes(x) for x in gaps):
                return lo + k
        return None
    ratio = sympy.simplify(coeffs[1] / coeffs[0]) if size > 1 else sympy.S.One
    turns = sympy.nsimplify(sympy.arg(ratio) / (2 * sympy.pi))
    if not turns.is_Rational or sympy.simplify(sympy.Abs(ratio) - 1) != 0:
        return None
    shift = -turns * size
    if not shift.is_Integer:
        return None
    k = int(shift) % size
    w = sympy.exp(-2 * sympy.pi * sympy.I * k / size)
    if any(sympy.simplify(coeffs[j] - coeffs[0] * w**j) != 0 for j in range(size)):
        return None
    return lo + k


def is_concrete(s: State) -> bool:
    """Every width, dimension, range, amplitude and value is a number once bound indices are
    fixed."""
    for x in (*s.widths, *s.dims):
        if x is None or not sympy.sympify(x).is_Integer:
            return False
    for t in s.terms:
        syms = {b.symbol for b in t.bound}
        for b in t.bound:
            if not (b.lo.is_Integer and b.hi.is_Integer):
                return False
        for e in (t.amp, *t.kets):
            if not e.free_symbols <= syms:
                return False
            for app in e.atoms(sympy.Function):
                if getattr(type(app), "_free", None):
                    return False
    return True


def paths(s: State) -> int:
    """The number of basis paths of ``s``; its bound ranges are concrete."""
    return sum(math.prod(max(0, int(b.hi) - int(b.lo) + 1) for b in t.bound) for t in s.terms)


def _grid(term: Term) -> tuple[list[np.ndarray], int]:
    ranges = _ranges(term)
    if not ranges:
        return [], 1
    axes = [np.arange(r.start, r.stop, dtype=object) for r in ranges]
    mesh = np.meshgrid(*axes, indexing="ij")
    size = int(np.prod([len(r) for r in ranges]))
    return [m.reshape(-1) for m in mesh], size


def _evaluate(
    expr: Expr, syms: list[sympy.Symbol], grid: list[np.ndarray], size: int, dtype: object
) -> np.ndarray:
    expr = to_powmod(expr)
    if dtype is object:
        exact = sympy.lambdify(syms, expr, modules=[scalar_impls(expr), "math"])
        if not syms:
            return np.full(size, int(exact()), dtype=object)
        out = np.frompyfunc(exact, len(syms), 1)(*grid)
        return np.broadcast_to(out, (size,)).copy() if np.shape(out) != (size,) else out
    expr = _to_kdelta(expr)
    names = numeric_impls(expr)
    if dtype is complex:
        names["sqrt"] = np.emath.sqrt
        names["cpow"] = _cpow
        expr = _to_cpow(expr)
    fn = sympy.lambdify(syms, expr, modules=[names, "numpy"])
    out = np.asarray(fn(*[_as_numeric(g) for g in grid]), dtype=dtype)  # type: ignore[call-overload]
    return np.broadcast_to(out, (size,)).copy() if out.shape != (size,) else out


def _as_numeric(g: np.ndarray) -> np.ndarray:
    if g.size and max(abs(int(g.max())), abs(int(g.min()))) < 2**62:
        return g.astype(np.int64)
    return g.astype(float)


def _suffixes(levels: Sequence[int]) -> list[int]:
    out, acc = [], 1
    for lv in reversed(levels):
        out.append(acc)
        acc *= lv
    return out[::-1]


def concrete_levels(s: State) -> list[int]:
    """``d^w`` per register of a concrete state."""
    return [int(s.levels(k)) for k in range(len(s.widths))]


def enumerate_state(s: State) -> tuple[np.ndarray, np.ndarray]:
    """``(keys, amps)`` for every basis path of a concrete state; keys are mixed-radix
    concatenations of the registers."""
    shifts = _suffixes(concrete_levels(s))
    all_keys, all_amps = [], []
    for t in s.terms:
        syms = [b.symbol for b in t.bound]
        grid, size = _grid(t)
        key = np.zeros(size, dtype=object)
        for k, sh in zip(t.kets, shifts, strict=True):
            key = key + _evaluate(k, syms, grid, size, object) * sh
        all_keys.append(key)
        all_amps.append(_evaluate(t.amp, syms, grid, size, complex))
    keys = np.concatenate(all_keys) if all_keys else np.zeros(0, dtype=object)
    amps = np.concatenate(all_amps) if all_amps else np.zeros(0, dtype=complex)
    return keys, amps


def decode(key: int, levels: Sequence[int]) -> tuple[sympy.Integer, ...]:
    """Register values of a mixed-radix key."""
    return tuple(
        sympy.Integer((key // sh) % lv) for lv, sh in zip(levels, _suffixes(levels), strict=True)
    )


@dataclass(frozen=True)
class Branch:
    """Outcomes ``value`` with probability ``prob`` for every value of the indices ``free``;
    ``registers`` holds the value of each measured register."""

    value: Expr
    prob: Expr
    free: tuple[Bound, ...] = ()
    registers: tuple[Expr, ...] = ()


@dataclass(frozen=True)
class Distribution:
    """A Born distribution as branches of outcomes."""

    branches: tuple[Branch, ...]


@dataclass(frozen=True)
class Mixed:
    """A density matrix ``sum rho_kb |k><b|`` held as its vectorisation ``vec``: the ket
    registers, then as many bra registers, with amplitudes ``rho_kb``; ``factors`` holds
    ``(k, b)`` when ``vec`` is the product of a ket part and a bra part."""

    vec: State
    factors: tuple[State, State] | None = None

    @property
    def count(self) -> int:
        """The number of ket registers."""
        return len(self.vec.widths) // 2

    def uniform_dim(self) -> Expr | None:
        """The common dimension of every register, or None when they differ."""
        return self.layout().uniform_dim()

    def layout(self) -> State:
        """A ket with the registers of the density matrix and no terms of interest."""
        k = self.count
        return State(
            self.vec.widths[:k],
            (Term(sympy.S.One, (), (sympy.S.Zero,) * k),),
            False,
            self.vec.dims[:k],
        )


def density_of(op: Operator) -> Mixed | None:
    """The density matrix of a sum of scaled outer products ``c |k><b|``; None for any other
    operator."""
    if isinstance(op, Outer):
        if op.ket.bra or not op.bra.bra:
            return None
        bra = State(op.bra.widths, op.bra.terms, False, op.bra.dims)
        return _product(simplify(op.ket), simplify(bra))
    if isinstance(op, Scaled):
        inner_m = density_of(op.op)
        if inner_m is None:
            return None
        if inner_m.factors is not None:
            a, b = inner_m.factors
            return _product(scale(op.factor, a), b)
        return Mixed(scale(op.factor, inner_m.vec))
    if isinstance(op, Compose) and isinstance(op.ops[-1], Outer):
        last = op.ops[-1]
        left = op.ops[0] if len(op.ops) == 2 else Compose(op.ops[:-1])
        if last.ket.bra:
            return None
        return density_of(Outer(simplify(apply(left, last.ket)), last.bra))
    if isinstance(op, OpSum):
        parts = [density_of(o) for o in op.ops]
        if any(m is None for m in parts):
            return None
        vec = parts[0].vec  # type: ignore[union-attr]
        for m in parts[1:]:
            vec = add(vec, m.vec)  # type: ignore[union-attr]
        return Mixed(simplify(vec))
    return None


def conj(s: State) -> State:
    """``s`` with complex-conjugated amplitudes, still a ket."""
    return _with(s, terms=[Term(conjugate(t.amp), t.bound, t.kets) for t in s.terms])


def density(s: State) -> Mixed:
    """``|s><s|`` of a ket."""
    if s.bra:
        raise PathSumError("a density matrix is made from a ket")
    s = simplify(s)
    return _product(s, conj(s))


def _product(a: State, b: State) -> Mixed:
    """The density matrix with ket part ``a`` and bra part ``b``."""
    return Mixed(simplify(tensor(a, b)), (a, b))


def apply_mixed(op: Operator, m: Mixed) -> Mixed:
    """``op rho op^dagger``."""
    vec = m.vec
    token = _SCOPE.set(Params(free_symbols(vec))) if _SCOPE.get() is None else None
    try:
        if m.factors is not None:
            a, b = m.factors
            a = simplify(_resolved(_apply(op, a, 0, len(a.widths))))
            b = conj(simplify(_resolved(_apply(op, conj(b), 0, len(b.widths)))))
            return _product(a, b)
        k = m.count
        v = _apply(op, vec, 0, k)
        start = len(v.widths) - k
        v = conj(_apply(op, conj(v), start, len(v.widths)))
        return Mixed(simplify(_resolved(v)))
    finally:
        if token is not None:
            _SCOPE.reset(token)


def trace(m: Mixed) -> Expr:
    """``tr rho`` by symbolic contraction."""
    layout = m.layout()
    bounds = [new_bound("z", 0, layout.levels(k) - 1) for k in range(m.count)]
    zs = [b.symbol for b in bounds]
    total: Expr = sympy.S.Zero
    for t in m.vec.terms:
        bra = Term(sympy.S.One, tuple(bounds), tuple(zs + zs))
        amp, bound = _pinned(bra, fresh(t), m.vec.widths, m.vec.dims)
        if amp != 0:
            total += _close(_signs(amp, [b.symbol for b in bound]), bound, {})
    return _delta_tidy(tidy(total))


def collapse(d: Distribution, layout: State) -> Mixed:
    """The mixture ``sum p |v><v|`` of the outcomes of ``d`` on the registers of ``layout``."""
    terms = [Term(b.prob, b.free, tuple(b.registers) + tuple(b.registers)) for b in d.branches]
    vec = State(layout.widths * 2, tuple(terms), False, layout.dims * 2)
    return Mixed(simplify(vec))


def _simp(e: Expr) -> Expr:
    """``sympy.simplify`` of an expression without unevaluated sums; others unchanged, since
    simplify evaluates a sum over a concrete range term by term."""
    if e.has(sympy.Sum):
        e = e.replace(
            lambda x: isinstance(x, sympy.Sum),
            lambda x: _close(x.function, [Bound(v, lo, hi) for v, lo, hi in x.limits], {}),
        )
    if e.has(sympy.Sum):
        return e
    short = circular.canonical(e) if circular.knotty(e) else _circular(e)
    if short is not None:
        return short
    out = sympy.simplify(e).replace(lambda x: isinstance(x, sympy.Piecewise), _sign_cases)
    cancelled = _cancel_powers(out)
    return cancelled if sympy.count_ops(cancelled) < sympy.count_ops(out) else out


def _sign_case(cond: sympy.Basic) -> tuple[sympy.Symbol, int] | None:
    """``(w, r)`` for a condition on the sign of ``(-1)^(w + c)`` that holds where ``w`` is r
    mod 2, for an integer symbol w and an integer c."""
    if not isinstance(cond, sympy.Eq):
        return None
    for left, right in (cond.args, cond.args[::-1]):
        k, power = left.as_coeff_Mul()
        if not (abs(k) == 1 and abs(right) == 1 and power.is_Pow and power.base == -1):
            continue
        c, w = power.exp.as_coeff_Add()
        if w.is_Symbol and w.is_integer and c.is_Integer:
            return w, (int(c) + (0 if k == right else 1)) % 2
    return None


def _even(t: Expr) -> bool:
    """Whether the product ``t`` is provably even: half of it is an integer, or it has a factor
    ``p^w`` with p even and w at least 1 beside integers."""
    if (t / 2).is_integer:
        return True
    for f in sympy.Mul.make_args(t):
        if f.is_Pow and f.base.is_even and (t / f).is_integer:
            least = _lower(f.exp)
            if f.exp.is_integer and least is not None and least >= 1:
                return True
    return False


def _at_parity(v: Expr, w: sympy.Symbol, r: int) -> Expr:
    """``v`` with its signs evaluated for ``w`` equal to r mod 2."""
    half = sympy.Dummy("h", integer=True, nonnegative=True)

    def sign(f: Expr) -> Expr:
        odd = [t for t in sympy.Add.make_args(expand(f.exp)) if not _even(t)]
        return (-1) ** sympy.Add(*odd)

    v = v.xreplace({w: 2 * half + r})
    v = v.replace(lambda x: x.is_Pow and x.base == -1 and x.exp.is_integer, sign)
    return sympy.simplify(v.xreplace({half: (w - r) / 2}))


def _sign_cases(p: sympy.Piecewise) -> Expr:
    """``p`` with conditions on the sign of ``(-1)^w``, each value at its parity of w and the
    values of no parity dropped; itself for other conditions."""
    cases: dict[int, Expr] = {}
    held: sympy.Symbol | None = None
    for value, cond in p.args:
        if cond is sympy.true:
            rest = [k for k in (0, 1) if k not in cases]
        else:
            found = _sign_case(cond)
            if found is None or held not in (None, found[0]):
                return p
            held, rest = found[0], [k for k in found[1:] if k not in cases]
        if held is None:
            return p
        cases.update({k: _at_parity(value, held, k) for k in rest})
    if held is None or len(cases) < 2:
        return p
    if cases[0] == cases[1]:
        return cases[0]
    return sympy.Piecewise((cases[0], sympy.Eq((-1) ** held, 1)), (cases[1], True))


def _cancel_powers(e: Expr) -> Expr:
    """``e`` as a cancelled rational function of ``p^(g n)`` for each prime p and symbol n
    of its powers ``p^(c n + b)``, g the step of the coefficients c."""
    e = tidy(e)
    pows = [
        x
        for x in e.atoms(sympy.Pow)
        if x.base.is_Integer and x.base > 1 and sympy.isprime(int(x.base)) and x.exp.free_symbols
    ]
    if not pows:
        return e
    steps: dict[tuple[sympy.Integer, sympy.Symbol], list[sympy.Rational]] = {}
    for x in pows:
        terms = sympy.Add.make_args(expand(x.exp))
        syms = x.exp.free_symbols
        if len(syms) != 1:
            return e
        (n,) = syms
        for t in terms:
            c = t.coeff(n) if t.has(n) else None
            if c is not None and not c.is_Rational:
                return e
        c = expand(x.exp).coeff(n)
        if not c.is_Rational or expand(x.exp - c * n).has(n):
            return e
        steps.setdefault((x.base, n), []).append(c)
    mapping: dict[sympy.Basic, Expr] = {}
    back: dict[sympy.Symbol, Expr] = {}
    for (q, n), cs in steps.items():
        g = sympy.Rational(sympy.gcd([c.p for c in cs]), sympy.lcm([c.q for c in cs]))
        t = sympy.Dummy(f"{q}_{n}", positive=True)
        back[t] = q ** (g * n)
        for x in pows:
            if x.base == q and n in x.exp.free_symbols:
                c = expand(x.exp).coeff(n)
                mapping[x] = q ** expand(x.exp - c * n) * t ** (c / g)
    return tidy(sympy.factor(sympy.cancel(e.xreplace(mapping))).xreplace(back))


def _xor_leaves(e: Expr) -> list[Expr]:
    if isinstance(e, xor):
        return _xor_leaves(e.args[0]) + _xor_leaves(e.args[1])
    return [e]


def _xor_of(leaves: Sequence[Expr]) -> Expr:
    out: Expr = sympy.S.Zero
    for leaf in leaves:
        out = xor(out, leaf)
    return out


def _solve_xor(
    lhs: Expr, rhs: Expr, bound: list[Bound], width: Expr, dim: Expr
) -> tuple[Expr, Expr] | None:
    """``(u, value)`` solving ``lhs = rhs`` for a full-range bound qubit index u that is one
    leaf of the xor ``lhs``."""
    if not isinstance(lhs, xor) or not same(dim, TWO):
        return None
    leaves = _xor_leaves(lhs)
    for k, u in enumerate(leaves):
        rest = leaves[:k] + leaves[k + 1 :]
        if _bound_ok(u, sympy.Add(rhs, *rest), bound, width, dim):
            return u, _xor_of([rhs, *rest])
    return None


def _solve_ladder(
    lhs: Expr, rhs: Expr, bound: list[Bound], width: Expr, dim: Expr
) -> tuple[Expr, Expr] | None:
    """``(u, value)`` solving ``lhs = rhs`` for a full-range bound index u of a qubit register
    that ``lhs`` maps by :func:`_linear_inverse`."""
    bits = _qubit_count(width, dim)
    if bits is None or not isinstance(lhs, (xorladder, xor)):
        return None
    with ranged({b.symbol: (b.lo, b.hi) for b in bound}):
        for b in bound:
            u = b.symbol
            if u in lhs.free_symbols and _bound_ok(u, rhs, bound, width, dim):
                back = _linear_inverse(lhs, u, bits)
                if back is not None:
                    return u, _clear_ladders(back(rhs), bits)
    return None


def _solve_alike(
    lhs: Expr, rhs: Expr, bound: list[Bound], width: Expr, dim: Expr
) -> tuple[Expr, Expr] | None:
    """``(u, v)`` solving ``f(u) = f(v)`` for full-range bound indices u and v of a qubit
    register and an f that is :func:`_unipotent` or has a :func:`_linear_inverse`."""
    bits = _qubit_count(width, dim)
    if bits is None or type(lhs) is not type(rhs) or not isinstance(lhs, (xor, xorladder)):
        return None
    full = [b.symbol for b in bound if _full_range(b, width, dim)]
    with ranged({b.symbol: (b.lo, b.hi) for b in bound}):
        for u in (x for x in full if x in lhs.free_symbols):
            for v in (x for x in full if x in rhs.free_symbols and x != u):
                alike = _xor_expand(lhs.xreplace({u: v})) == _xor_expand(rhs)
                if alike and (
                    _unipotent(lhs, u, bits) or _linear_inverse(lhs, u, bits) is not None
                ):
                    return u, v
    return None


def _sign_exponent(
    e: Expr, summed: Sequence[sympy.Symbol], bits: frozenset[sympy.Symbol] = frozenset()
) -> Expr:
    """An exponent of -1 rewritten mod 2 as a sum of distinct atoms: xor as a sum, ``bit(x, k)``
    and a summed index x as characters ``bitdot(x, c)``, characters split over xor partners;
    a product with a one-bit index b in ``bits`` read as ``bitdot(b, other)``."""
    e = inline(e)
    counts: dict[Expr, int] = {}
    stack = list(sympy.Add.make_args(expand(e)))
    while stack:
        term = stack.pop()
        coeff, rest = term.as_coeff_Mul()
        if coeff.is_Integer:
            if int(coeff) % 2 == 0:
                continue
            term = rest
        elif coeff != 1:
            counts[term] = counts.get(term, 0) + 1
            continue
        if isinstance(term, sympy.Add):
            stack.extend(sympy.Add.make_args(term))
            continue
        if term == 1:
            counts[sympy.S.One] = counts.get(sympy.S.One, 0) + 1
            continue
        if isinstance(term, xor):
            stack.extend(_xor_leaves(term))
            continue
        if isinstance(term, sympy.Mod) and term.args[1] == 2:
            stack.append(term.args[0])
            continue
        if isinstance(term, bit) and term.args[1].is_Integer:
            stack.append(bitdot(term.args[0], 2 ** term.args[1]))
            continue
        if term in summed:
            stack.append(bitdot(term, 1))
            continue
        if isinstance(term, sympy.Mul) and len(term.args) == 2:
            hit = next((a for a in term.args if a in bits), None)
            if hit is not None:
                other = next(a for a in term.args if a is not hit)
                if other.is_integer:
                    stack.append(bitdot(hit, other))
                    continue
        if isinstance(term, bitdot):
            a, b = term.args
            if a == b:
                term = pop(a)
            elif len(_xor_leaves(b)) > 1:
                stack.extend(bitdot(a, leaf) for leaf in _xor_leaves(b))
                continue
            elif len(_xor_leaves(a)) > 1:
                stack.extend(bitdot(leaf, b) for leaf in _xor_leaves(a))
                continue
            else:
                term = bitdot(*sorted((a, b), key=sympy.default_sort_key))
        counts[term] = counts.get(term, 0) + 1
    return sympy.Add(*(k for k, c in counts.items() if c % 2))


def _signs(
    amp: Expr, summed: Sequence[sympy.Symbol], bits: frozenset[sympy.Symbol] = frozenset()
) -> Expr:
    """``amp`` with its factors of -1 joined and their exponents in :func:`_sign_exponent`
    form."""
    amp = sympy.sympify(amp)
    if circular.heavy(amp) and circular.fits(amp) and not circular.signs(amp):
        return amp
    dummies = sorted(
        (x for x in amp.free_symbols | set(summed) | set(bits) if isinstance(x, sympy.Dummy)),
        key=sympy.default_sort_key,
    )
    canon = {x: sympy.Symbol(f"_signs{k}", **x.assumptions0) for k, x in enumerate(dummies)}
    key = (
        amp.xreplace(canon),
        tuple(canon.get(x, x) for x in summed),
        frozenset(canon.get(x, x) for x in bits),
    )
    if key not in _SIGNS:
        if len(_SIGNS) > 4096:
            _SIGNS.clear()
        _SIGNS[key] = _signs_plain(*key)
    return _SIGNS[key].xreplace({v: k for k, v in canon.items()})


_SIGNS: dict[tuple[object, ...], Expr] = {}


def _signs_plain(amp: Expr, summed: Sequence[sympy.Symbol], bits: frozenset[sympy.Symbol]) -> Expr:
    """:func:`_signs` without the cache."""
    exponent: Expr = sympy.S.Zero
    rest = sympy.S.One
    for f in sympy.Mul.make_args(sympy.powsimp(amp)):
        if f.is_Pow and f.base == -1:
            exponent += f.exp
        elif f == -1:
            exponent += 1
        else:
            rest *= f
    if exponent == 0:
        return amp
    exponent = _xor_parity(exponent)
    exponent = _sign_exponent(exponent, summed, bits)
    fixed = sympy.Add(*(x for x in sympy.Add.make_args(exponent) if x.is_number))
    return rest * sympy.Pow(-1, fixed) * (-1) ** (exponent - fixed)


def _xor_parity(e: Expr) -> Expr:
    """A sign exponent with each ``xor(u, v)`` read as ``u + v``, equal mod 2, when every
    term holding an xor has an integer coefficient."""
    if not e.has(xor):
        return e
    out = []
    for term in sympy.Add.make_args(expand(e)):
        if not term.has(xor):
            out.append(term)
            continue
        coeff, rest = term.as_coeff_Mul()
        if not coeff.is_integer:
            return e
        factors = []
        for f in sympy.Mul.make_args(rest):
            if isinstance(f, xor):
                f = f.args[0] + f.args[1]
            elif f.is_Pow and isinstance(f.base, xor) and f.exp.is_Integer and f.exp > 0:
                f = (f.base.args[0] + f.base.args[1]) ** f.exp
            factors.append(f)
        out.append(coeff * sympy.Mul(*factors))
    return expand(sympy.Add(*out))


def _bit_character(amp: Expr, b: Bound, limits: dict[sympy.Symbol, Expr]) -> Expr | None:
    """``sum_b C (-1)^bitdot(b, v)`` over ``0..2^w - 1`` as ``2^w C [v = 0]`` when v is
    free of b and below ``2^w`` (its symbols bounded by ``limits``); else None."""
    sym = b.symbol
    if b.lo != 0:
        return None
    size = b.hi + 1
    if _digit_width(size, TWO) is None:
        return None
    amp = _signs(amp, [sym], frozenset({sym}) if same(size, 2) else frozenset())
    factors = sympy.Mul.make_args(amp)
    sign = next((f for f in factors if f.is_Pow and f.base == -1), None)
    rest = sympy.Mul(*(f for f in factors if f is not sign))
    if sym in rest.free_symbols:
        return None
    if sign is None:
        return rest * size

    def top_ok(v: Expr, size: Expr) -> bool:
        for leaf in _xor_leaves(v):
            if leaf.is_Integer or same(leaf, size - 1) or _fits_below(leaf, size):
                continue
            top = limits.get(leaf) if isinstance(leaf, sympy.Symbol) else None
            if top is None or not same(top, size):
                return False
        return True

    terms = sympy.Add.make_args(sign.exp)
    mine = [t for t in terms if sym in t.free_symbols]
    partners: list[Expr] = []
    for term in mine:
        if isinstance(term, pop) and term.args[0] == sym:
            partners.append(size - 1)
        elif isinstance(term, bitdot) and sym in term.args and term.args[0] != term.args[1]:
            v = term.args[1] if term.args[0] == sym else term.args[0]
            if sym in v.free_symbols:
                return None
            partners.append(v)
        else:
            return None
    v = _xor_of(partners)
    other = sympy.Add(*(t for t in terms if t not in mine))
    if v.is_Integer:
        return rest * (-1) ** other * _full_sum(size, v)
    if all(top_ok(p, size) for p in partners):
        low = [_low_part(x, size) if x.is_Integer else x for x in _xor_leaves(v)]
        return rest * (-1) ** other * size * sympy.KroneckerDelta(_xor_of(low), 0)
    return None


def _digit_character(amp: Expr, b: Bound, others: Sequence[Bound]) -> Expr | None:
    """``sum_b C e^{2 pi i sum_j c_j ddot(b, v_j, d)}`` over ``0..d^w - 1``: ``d^w C`` when the
    digitwise combination of the v_j vanishes (``[v = 0]`` for one partner of unit weight),
    else 0; None outside that form. The v_j are read over the ranges of ``others``."""
    sym = b.symbol
    if b.lo != 0:
        return None
    size = b.hi + 1
    factors = sympy.Mul.make_args(amp)
    exps = [f for f in factors if isinstance(f, sympy.exp)]
    rest = sympy.Mul(*(f for f in factors if not isinstance(f, sympy.exp)))
    if not exps or sym in rest.free_symbols:
        return None
    arg = expand(sympy.Add(*(e.args[0] for e in exps)) / (2 * sympy.pi * sympy.I))
    parts: list[tuple[Expr, Expr]] = []
    other: Expr = sympy.S.Zero
    base: Expr | None = None
    plain: list[Expr] = []
    for term in sympy.Add.make_args(arg):
        if sym not in term.free_symbols:
            other += term
            continue
        hits = [a for a in sympy.Mul.make_args(term) if isinstance(a, ddot) and sym in a.args[:2]]
        if not hits and sym not in (term / sym).free_symbols:
            plain.append(term / sym)
            continue
        if len(hits) != 1:
            return None
        dd = hits[0]
        c = sympy.simplify(term / dd)
        if sym in c.free_symbols:
            return None
        v = dd.args[1] if dd.args[0] == sym else dd.args[0]
        if sym in v.free_symbols or (base is not None and not same(base, dd.args[2])):
            return None
        base = dd.args[2]
        m = sympy.simplify(c * base)
        if not m.is_Integer:
            return None
        parts.append((m, v))
    if plain and base is None:
        return None
    for c in plain:
        m = sympy.simplify(c * base)
        if not m.is_Integer:
            return None
        parts.append((m, sympy.S.One))
    if base is None or _digit_width(size, base) is None:
        return None
    if not (base.is_Integer and size.is_Integer):
        if len(parts) == 1 and parts[0][0] % base in (1, base - 1):
            return (
                rest
                * sympy.exp(2 * sympy.pi * sympy.I * other)
                * _full_sum(size, parts[0][1], others)
            )
        if len(parts) == 2 and parts[0][0] in (1, -1) and parts[0][0] + parts[1][0] == 0:
            return (
                rest
                * sympy.exp(2 * sympy.pi * sympy.I * other)
                * size
                * sympy.KroneckerDelta(*(_low_part(v, size, others) for _, v in parts))
            )
        return None
    d = int(base)
    width, top = 0, 1
    while top < int(size):
        top, width = top * d, width + 1
    if top != int(size):
        return None
    parts = [(m, _low_part(v, size, others) if v.is_Symbol else v) for m, v in parts]
    spread = _repeated_partners(parts, d, width, size)
    if spread is not None:
        return rest * sympy.exp(2 * sympy.pi * sympy.I * other) * size * spread
    if not all(v.is_Integer for _, v in parts):
        if len(parts) == 1 and int(parts[0][0]) % d in (1, d - 1):
            return (
                rest
                * sympy.exp(2 * sympy.pi * sympy.I * other)
                * size
                * (sympy.KroneckerDelta(_low_part(parts[0][1], size, others), 0))
            )
        return None
    total = [0] * width
    for m, v in parts:
        value = int(v)
        for k in range(width):
            value, digit = divmod(value, d)
            total[k] = (total[k] + int(m) * digit) % d
    if any(total):
        return sympy.S.Zero
    return rest * sympy.exp(2 * sympy.pi * sympy.I * other) * size


_DIGIT_CAP = 4096
_DIGIT_ATOMS = (pop, bitdot, dsum, ddot)


@dataclass(frozen=True)
class _Digits:
    """Registers of ``w`` base-``d`` digits read digit by digit."""

    d: int
    w: Expr

    def at(self, e: Expr, digit: dict[sympy.Symbol, int]) -> int | None:
        """The digit of ``e`` at a position where each symbol has the digit ``digit``: a symbol,
        a repeated digit ``c (d^w - 1)/(d - 1)``, an xor of these or a digitwise complement
        ``d^w - 1 - v``; None otherwise."""
        if e in digit:
            return digit[e]
        if e == 0:
            return 0
        if isinstance(e, xor) and self.d == 2:
            a, b = (self.at(x, digit) for x in e.args)
            return None if a is None or b is None else a ^ b
        if e.is_Add and e.free_symbols & set(digit):
            v = expand(sympy.Integer(self.d) ** self.w - 1 - e)
            inside = None if v.is_Add else self.at(v, digit)
            return None if inside is None else self.d - 1 - inside
        if e.free_symbols & set(digit) or same(self.w, 0):
            return None
        c = sympy.cancel(e * (self.d - 1) / (sympy.Integer(self.d) ** self.w - 1))
        return int(c) if c.is_Integer and 0 <= c < self.d else None

    def linear(self, e: Expr, syms: set[sympy.Symbol]) -> list[tuple[Expr, Expr | None]] | None:
        """``(c, atom)`` per term of ``e``, atom a digit function of ``syms`` or None for a term
        free of them; None when a term is neither."""
        out: list[tuple[Expr, Expr | None]] = []
        for term in sympy.Add.make_args(expand(e)):
            if not term.free_symbols & syms:
                out.append((term, None))
                continue
            hits = [
                a
                for a in sympy.Mul.make_args(term)
                if isinstance(a, _DIGIT_ATOMS) and a.free_symbols & syms
            ]
            if len(hits) != 1:
                return None
            c = term / hits[0]
            base = hits[0].args[-1] if isinstance(hits[0], (dsum, ddot)) else TWO
            if c.free_symbols & syms or base != self.d:
                return None
            out.append((c, hits[0]))
        return out

    def share(
        self, terms: Sequence[tuple[Expr, Expr | None]], digit: dict[sympy.Symbol, int]
    ) -> Expr | None:
        """The part of ``sum c atom`` one position with the digits ``digit`` contributes."""
        total: Expr = sympy.S.Zero
        for c, atom in terms:
            if atom is None:
                continue
            count = 1 if isinstance(atom, (pop, dsum)) else 2
            values = [self.at(a, digit) for a in atom.args[:count]]
            if any(v is None for v in values):
                return None
            total += c * math.prod(cast(list[int], values))
        return total

    def each(self, terms: Sequence[tuple[Expr, Expr | None]]) -> Expr:
        """The terms of ``terms`` without an atom divided over the positions."""
        const = sympy.Add(*(c for c, atom in terms if atom is None))
        return sympy.cancel(const / self.w) if const != 0 else const

    def count(self, v: Expr) -> Expr:
        return dsum(v, sympy.Integer(self.d))

    def repeated(self, c: int) -> Expr:
        """The value whose every digit is ``c``."""
        return c * (sympy.Integer(self.d) ** self.w - 1) / (self.d - 1)


@functools.lru_cache(maxsize=1024)
def _digit_width(size: Expr, d: Expr | int) -> Expr | None:
    """The integer w with ``size = d^w``."""
    if size.is_Integer:
        if not sympy.sympify(d).is_Integer or d < 2:
            return None
        w = sympy.multiplicity(d, int(size)) if size > 1 else 0
        return sympy.Integer(w) if d**w == int(size) else None
    if same(size, d):
        return sympy.S.One
    w = sympy.simplify(sympy.expand_log(sympy.log(size, d), force=True))
    return w if w.is_integer and same(sympy.sympify(d) ** w, size) else None


def _digit_product(
    amp: Expr, summed: Sequence[Bound], limits: dict[sympy.Symbol, Expr]
) -> tuple[Expr, list[Bound]] | None:
    """``amp`` with a group of the indices ``summed`` over ``0..d^w - 1`` summed out, and the
    indices left, when its factors in them are products over digit positions: the sum is the
    product over the positions of the sum over one digit of each index."""
    factors = sympy.Mul.make_args(amp)
    seen: set[sympy.Symbol] = set()
    for start in summed:
        if start.symbol in seen or start.symbol not in amp.free_symbols or start.lo != 0:
            continue
        group = {start.symbol}
        while True:
            near = [f for f in factors if f.free_symbols & group]
            grown = {b.symbol for b in summed if any(b.symbol in f.free_symbols for f in near)}
            if grown == group:
                break
            group = grown
        seen |= group
        bounds = [b for b in summed if b.symbol in group]
        size = start.hi + 1
        if any(b.lo != 0 or not same(b.hi + 1, size) for b in bounds):
            continue
        inner_sum = _digit_group(near, [b.symbol for b in bounds], size, limits)
        if inner_sum is not None:
            rest = sympy.Mul(*(f for f in factors if not f.free_symbols & group))
            return rest * inner_sum, [b for b in summed if b.symbol not in group]
    return None


def _digit_group(
    factors: Sequence[Expr],
    summed: Sequence[sympy.Symbol],
    size: Expr,
    limits: dict[sympy.Symbol, Expr],
) -> Expr | None:
    """:func:`_digit_product` for one group of indices and the factors that hold them."""
    atoms = {a for f in factors for a in f.atoms(*_DIGIT_ATOMS) if a.free_symbols & set(summed)}
    bases = {a.args[-1] if isinstance(a, (dsum, ddot)) else TWO for a in atoms}
    if len(bases) != 1:
        return None
    base = bases.pop()
    if not base.is_Integer or base < 2:
        return None
    d = int(base)
    w = _digit_width(size, d)
    if w is None:
        return None
    reg = _Digits(d, w)
    powers: dict[Expr, Expr] = {}
    deltas: list[sympy.KroneckerDelta] = []
    for f in factors:
        if isinstance(f, sympy.exp):
            powers[sympy.E] = powers.get(sympy.E, sympy.S.Zero) + f.args[0]
        elif f.is_Pow and not f.base.free_symbols & set(summed):
            powers[f.base] = powers.get(f.base, sympy.S.Zero) + f.exp
        elif isinstance(f, sympy.KroneckerDelta):
            deltas.append(f)
        else:
            return None
    held: set[sympy.Symbol] = set()
    for e in powers.values():
        for a in e.atoms(*_DIGIT_ATOMS):
            count = 1 if isinstance(a, (pop, dsum)) else 2
            held |= {x for v in a.args[:count] for x in v.free_symbols}
    for f in deltas:
        held |= f.free_symbols
    scope = Bound(sympy.Dummy(), sympy.S.Zero, size - 1)
    free = sorted(
        (
            x
            for x in held - set(summed)
            if (x in limits and same(limits[x], size)) or _in_known_range(x, scope)
        ),
        key=sympy.default_sort_key,
    )
    syms = [*free, *summed]
    if d ** len(syms) > _DIGIT_CAP:
        return None
    outside = sympy.S.One
    linear: list[tuple[Expr, list[tuple[Expr, Expr | None]], Expr]] = []
    solid = {b: bool(b.is_nonzero or (b.is_number and _digit_entry(b) != 0)) for b in powers}
    for b, e in powers.items():
        terms = reg.linear(e, set(syms))
        if terms is None:
            return None
        each = reg.each(terms)
        if not each.is_Integer:
            if not solid[b]:
                return None
            outside *= b ** sympy.Add(*(c for c, atom in terms if atom is None))
            each = sympy.S.Zero
        linear.append((b, terms, each))
    tests: list[tuple[Expr, ...]] = []
    for f in deltas:
        tests.append(tuple(f.args))
    table: dict[tuple[int, ...], Expr] = {}
    signs: dict[int, int] = {}
    for pattern in itertools.product(range(d), repeat=len(syms)):
        digit = dict(zip(syms, pattern, strict=True))
        value: Expr = sympy.S.One
        for k, (left, right) in enumerate(tests):
            a, c = reg.at(left, digit), reg.at(right, digit)
            if a is None or c is None:
                terms = reg.linear(left - right, set(syms))
                gap = None if terms is None else reg.share(terms, digit)
                if terms is None or gap is None:
                    return None
                gap += reg.each(terms)
                if not gap.is_Rational:
                    return None
                if gap != 0 and signs.setdefault(k, 1 if gap > 0 else -1) * gap < 0:
                    return None
                a, c = int(gap != 0), 0
            if a != c:
                value = sympy.S.Zero
        for b, terms, each in linear if value != 0 else ():
            e = reg.share(terms, digit)
            if e is None:
                return None
            e = expand(e + each)
            if not (solid[b] or (e.is_Integer and e >= 0)):
                return None
            value *= b**e
        key = pattern[: len(free)]
        table[key] = table.get(key, sympy.S.Zero) + value
    closed = _digit_form({k: _digit_entry(v) for k, v in table.items()}, free, reg)
    return None if closed is None else outside * closed


def _digit_entry(v: Expr) -> Expr:
    """A one-position sum in lowest terms, 0 when it vanishes."""
    v = expand(v)
    if v.is_number:
        return sympy.S.Zero if _is_zero_number(v) else v
    return sympy.S.Zero if sympy.simplify(v) == 0 else v


def _is_zero_number(v: Expr) -> bool:
    """Whether the number ``v`` is 0, by its canonical or simplified form."""
    short = circular.canonical(v)
    return bool((sympy.simplify(sympy.expand_complex(v)) if short is None else short) == 0)


def _digit_form(
    table: dict[tuple[int, ...], Expr], free: Sequence[Expr], reg: _Digits
) -> Expr | None:
    """``prod_p table[digits of free at p]`` over the positions p: deltas where the table
    vanishes off one digit value or off equal or complementary digits, then powers with digit
    counts as exponents; None when these counts do not express it."""
    d = reg.d
    support = [k for k, v in table.items() if v != 0]
    if not support:
        return sympy.KroneckerDelta(reg.w, 0)
    for i, u in enumerate(free):
        others = [*free[:i], *free[i + 1 :]]
        found = {k[i] for k in support}
        if len(found) == 1:
            (c,) = found
            rest = {k[:i] + k[i + 1 :]: v for k, v in table.items() if k[i] == c}
            tail = _digit_form(rest, others, reg)
            return None if tail is None else sympy.KroneckerDelta(u, reg.repeated(c)) * tail
        for j in range(i):
            for flip in (0, 1) if d == 2 else (0,):
                if any(k[i] != k[j] ^ flip for k in support):
                    continue
                rest = {k[:i] + k[i + 1 :]: v for k, v in table.items() if k[i] == k[j] ^ flip}
                tail = _digit_form(rest, others, reg)
                other = reg.repeated(1) - free[j] if flip else free[j]
                return None if tail is None else sympy.KroneckerDelta(u, other) * tail
    if not free:
        return table[()] ** reg.w
    if d == 2 and len(free) <= 2:
        return _bit_counts(table, free, reg)
    if len(support) < len(table):
        return None
    zero = (0,) * len(free)

    def unit(*at: int) -> tuple[int, ...]:
        return tuple(int(k in at) for k in range(len(free)))

    if not all(v.is_number for v in table.values()):
        return None
    first = _digit_ratio(table[zero])
    ones = [table[unit(i)] for i in range(len(free))]
    both = {(i, j): table[unit(i, j)] for i in range(len(free)) for j in range(i)}
    for k, v in table.items():
        power: dict[Expr, int] = {v: 1}
        for e, x in (
            (first, sum(k) - 1 - sum(k[i] * k[j] for i, j in both)),
            *((e, x * (sum(k) - x - 1)) for e, x in zip(ones, k, strict=True)),
            *((e, -k[i] * k[j]) for (i, j), e in both.items()),
        ):
            power[e] = power.get(e, 0) + x
        over = sympy.Mul(*(e**x for e, x in power.items() if x > 0))
        under = sympy.Mul(*(e**-x for e, x in power.items() if x < 0))
        if over != under and not _is_zero_number(over - under):
            return None
    single = [e / first for e in ones]
    pairs = {(i, j): e * first / (ones[i] * ones[j]) for (i, j), e in both.items()}
    out = first**reg.w
    for r, u in zip(single, free, strict=True):
        out *= _digit_ratio(r) ** reg.count(u)
    for (i, j), r in pairs.items():
        out *= _digit_ratio(r) ** ddot(free[i], free[j], sympy.Integer(d))
    return out


def _digit_ratio(r: Expr) -> Expr:
    """A quotient of one-position sums simplified."""
    over, under = r.as_numer_denom()
    short = circular.quotient(over, under)
    if short is not None:
        return short
    return sympy.S.One if _is_zero_number(over - under) else sympy.radsimp(sympy.simplify(r))


def _bit_counts(table: dict[tuple[int, ...], Expr], free: Sequence[Expr], reg: _Digits) -> Expr:
    """``prod_p table[bits of free at p]`` for one or two values: each entry to the number of
    positions with its bits, written with popcounts, those of a vanishing entry's delta used in
    the exponents of numbers."""
    u = free[0]
    v = free[1] if len(free) == 2 else sympy.S.Zero
    ones, twos, both = pop(u), pop(v), bitdot(u, v)
    counts: dict[tuple[int, ...], Expr] = {(1, 1): both, (1, 0): ones - both, (0, 1): twos - both}
    counts[0, 0] = reg.w - ones - twos + both
    if len(free) == 1:
        counts = {(0,): reg.w - ones, (1,): ones}
    out: Expr = sympy.S.One
    plain = dict(counts)
    known: dict[tuple[int, ...], Expr] = {
        (1, 1): sympy.S.Zero,
        (1, 0): ones,
        (0, 1): twos,
        (0, 0): ones + twos - reg.w,
    }
    for key, value in table.items():
        if value == 0:
            parts = sympy.Add.make_args(expand(counts[key]))
            left = sympy.Add(*(p for p in parts if not p.could_extract_minus_sign()))
            out *= sympy.KroneckerDelta(left, expand(left - counts[key]))
            counts = {k: expand(c.xreplace({both: known[key]})) for k, c in counts.items()}
    exponents: dict[Expr, Expr] = {}
    for key, value in table.items():
        if value not in (0, 1):
            count = counts[key] if value.is_number else plain[key]
            exponents[value] = exponents.get(value, sympy.S.Zero) + count
    return out * sympy.Mul(*(b ** expand(e) for b, e in exponents.items()))


def _repeated_partners(
    parts: Sequence[tuple[Expr, Expr]], d: int, width: int, size: Expr
) -> Expr | None:
    """The delta of ``sum_j m_j ddot(b, v_j)`` vanishing digitwise, the partners being
    integers or repeated digits ``c (d^w - 1)/(d - 1)`` (not both) but at most one, a
    whole-register value y of unit weight: ``[y = digitwise negated total]``, else
    ``[total = 0 mod d]``."""
    unit = (d**width - 1) // (d - 1)
    total: Expr = sympy.S.Zero
    digits = [0] * width
    integers = False
    free: list[tuple[Expr, Expr]] = []
    for m, v in parts:
        c = sympy.cancel(v / unit)
        if c.free_symbols and sympy.denom(c) == 1 and c.is_integer:
            total += m * c
        elif v.is_Integer:
            integers = True
            value = int(v)
            for k in range(width):
                value, digit = divmod(value, d)
                digits[k] = (digits[k] + int(m) * digit) % d
        else:
            free.append((m, v))
    if len(free) > 1 or (integers and total != 0):
        return None
    if not free:
        if integers:
            return None
        return sympy.KroneckerDelta(sympy.Mod(total, d), 0)
    m, y = free[0]
    if not y.is_Symbol or int(m) % d not in (1, d - 1):
        return None
    sign = 1 if int(m) % d == 1 else -1
    if integers:
        target = sum(((-sign * digit) % d) * d**k for k, digit in enumerate(digits))
        return sympy.KroneckerDelta(y, sympy.Integer(target))
    return sympy.KroneckerDelta(y, sympy.Mod(-sign * total, d) * unit)


def _at_unit(x: sympy.Mul) -> Expr:
    """``x`` with its powers of a base p at ``p^w = 1`` beside a factor ``[p^w = 1]``, and with
    w = 0 where p is an integer above 1 and w a symbol."""
    for f in x.args:
        if not isinstance(f, sympy.KroneckerDelta) or 1 not in f.args:
            continue
        size = f.args[0] if f.args[1] == 1 else f.args[1]
        rest = x / f
        if not size.is_Pow or rest.has(sympy.Sum, sympy.KroneckerDelta):
            continue
        base, w = size.args
        if base.is_Integer and base > 1 and w.is_Symbol:
            new = rest.subs(w, 0)
        else:
            unit = [
                a for a in sympy.Mul.make_args(rest) if a.is_Pow and _is_integer_power(a, base, w)
            ]
            new = rest / sympy.Mul(*unit)
        if new != rest and not new.has(sympy.zoo, sympy.nan, sympy.oo):
            return f * new
    return x


def _is_integer_power(a: Expr, base: Expr, w: Expr) -> bool:
    """Whether ``a`` is ``(p^w)^k`` for an integer k."""
    return bool(a.base == base and sympy.cancel(a.exp / w).is_Integer)


def _delta_tidy(e: Expr) -> Expr:
    """``[xor(a, c) = 0]`` as ``[a = c]``, squared deltas as deltas, and deltas whose sides
    differ over the running :func:`ranged` scope as 0."""
    if _RANGES.get():
        e = e.replace(
            lambda x: isinstance(x, sympy.KroneckerDelta) and _apart(x.args[0], x.args[1]),
            lambda x: sympy.S.Zero,
        )
    if _RANGES.get():
        e = e.replace(lambda x: isinstance(x, xor) and _complement(x) is not None, _complement)
        e = e.replace(
            lambda x: isinstance(x, sympy.KroneckerDelta) and _shift_pair(x) is not None,
            _shift_pair,
        )
    e = e.replace(
        lambda x: isinstance(x, sympy.KroneckerDelta) and _cancel_delta(x) is not None,
        _cancel_delta,
    )
    e = e.replace(
        lambda x: isinstance(x, sympy.KroneckerDelta) and _residue_delta(x) is not None,
        _residue_delta,
    )
    e = e.replace(
        lambda x: isinstance(x, sympy.KroneckerDelta) and _affine_delta(x) is not None,
        _affine_delta,
    )
    e = e.replace(
        lambda x: isinstance(x, sympy.KroneckerDelta) and _nonzero_factor(x) is not None,
        _nonzero_factor,
    )
    e = e.replace(
        lambda x: (
            isinstance(x, sympy.KroneckerDelta)
            and 0 not in x.args
            and any(isinstance(a, xor) for a in x.args)
        ),
        lambda x: sympy.KroneckerDelta(xor(x.args[0], x.args[1]), 0),
    )
    e = e.replace(
        lambda x: isinstance(x, sympy.KroneckerDelta) and 0 in x.args,
        lambda x: _delta_zero(next(a for a in x.args if a != 0) if x.args[0] != x.args[1] else 0),
    )
    e = e.replace(
        lambda x: (
            isinstance(x, sympy.KroneckerDelta)
            and all(isinstance(a, sympy.Mod) for a in x.args)
            and x.args[0].args[1] == x.args[1].args[1]
            and all(a.args[0].could_extract_minus_sign() for a in x.args)
        ),
        lambda x: sympy.KroneckerDelta(
            sympy.Mod(-x.args[0].args[0], x.args[0].args[1]),
            sympy.Mod(-x.args[1].args[0], x.args[1].args[1]),
        ),
    )
    e = e.replace(
        lambda x: (
            isinstance(x, sympy.KroneckerDelta)
            and all(a.is_Pow for a in x.args)
            and x.args[0].base == x.args[1].base
            and x.args[0].base.is_Integer
            and x.args[0].base > 1
            and all(a.exp.is_real for a in x.args)
        ),
        lambda x: sympy.KroneckerDelta(x.args[0].exp, x.args[1].exp),
    )
    e = e.replace(lambda x: x.is_Mul, _at_unit)
    return e.replace(
        lambda x: x.is_Pow and isinstance(x.base, sympy.KroneckerDelta) and x.exp.is_positive,
        lambda x: x.base,
    )


def _residue_delta(x: sympy.KroneckerDelta) -> Expr | None:
    """``[Mod(a - b, m) = 0]`` for ``[Mod(a, m) = Mod(b, m)]``."""
    left, right = x.args
    if not (isinstance(left, sympy.Mod) and isinstance(right, sympy.Mod)):
        return None
    if left.args[1] != right.args[1]:
        return None
    return sympy.KroneckerDelta(sympy.Mod(expand(left.args[0] - right.args[0]), left.args[1]), 0)


def _cancel_delta(x: sympy.KroneckerDelta) -> Expr | None:
    """``[a = b]`` with the additive parts common to a and b removed, and both sides negated
    when every remaining part leads with a minus; None when nothing changes."""
    if all(isinstance(e, xor) for e in x.args):
        left, right = (_xor_leaves(e) for e in x.args)
        if set(left) & set(right):
            return sympy.KroneckerDelta(
                _xor_of([v for v in left if v not in right]),
                _xor_of([v for v in right if v not in left]),
            )
    left = list(sympy.Add.make_args(expand(x.args[0])))
    right = list(sympy.Add.make_args(expand(x.args[1])))
    common = [p for p in left if p in right and p != 0]
    if not common:
        return None
    for p in common:
        left.remove(p)
        right.remove(p)
    a, b = sympy.Add(*left), sympy.Add(*right)
    parts = [p for p in (*sympy.Add.make_args(a), *sympy.Add.make_args(b)) if p != 0]
    if parts and all(p.could_extract_minus_sign() for p in parts):
        a, b = -a, -b
    return sympy.KroneckerDelta(a, b)


def _affine_delta(x: sympy.KroneckerDelta) -> Expr | None:
    """``[u = v]`` for ``[a = b]`` with ``a - b = k (u - v)``, ``[u = c]`` for ``a - b = k (u - c)``
    (k nonzero and free of u, v), when that is not already the form; else None."""
    a, b = x.args
    if (a.is_Symbol and (b.is_Symbol or not b.free_symbols)) or (
        b.is_Symbol and not a.free_symbols
    ):
        return None
    diff = expand(a - b)
    syms = [u for u in diff.free_symbols if isinstance(u, sympy.Dummy)]
    const, var = diff.as_independent(*syms, as_Add=True)
    pairs = [t.as_independent(*syms, as_Add=False) for t in sympy.Add.make_args(var)]
    if not pairs or not all(u.is_Symbol and c.is_nonzero for c, u in pairs):
        return None
    if len(pairs) == 2 and const == 0 and expand(pairs[0][0] + pairs[1][0]) == 0:
        return sympy.KroneckerDelta(pairs[0][1], pairs[1][1])
    if len(pairs) == 1:
        c, u = pairs[0]
        value = sympy.simplify(-const / c)
        if value.is_integer:
            return sympy.KroneckerDelta(u, value)
        if value.is_integer is False:
            return sympy.S.Zero
    return None


def _common_factor(x: sympy.KroneckerDelta) -> tuple[Expr, Expr] | None:
    """``(c, [u = v])`` for ``[a = b]`` with ``a - b = c (u - v)``, c a symbolic coefficient, u a
    dummy and v a rational combination of the other dummies plus a constant; else None."""
    diff = expand(x.args[0] - x.args[1])
    syms = {u for u in diff.free_symbols if isinstance(u, sympy.Dummy)}
    coeffs: dict[sympy.Symbol, Expr] = {}
    const = sympy.S.Zero
    for term in sympy.Add.make_args(diff):
        mine = term.free_symbols & syms
        if not mine:
            const += term
            continue
        u = next(iter(mine))
        c = term / u
        if len(mine) > 1 or u in c.free_symbols:
            return None
        coeffs[u] = coeffs.get(u, sympy.S.Zero) + c
    if not coeffs or all(c.is_number for c in coeffs.values()):
        return None
    (u, c), *rest = sorted(coeffs.items(), key=lambda uc: sympy.default_sort_key(uc[0]))
    value = -sympy.cancel(sympy.together(const / c))
    if not value.is_integer and not value.is_Rational:
        return None
    for v, k in rest:
        ratio = sympy.cancel(sympy.together(k / c))
        if not ratio.is_Rational:
            return None
        value -= ratio * v
    if value.is_integer is False:
        return c, sympy.S.Zero
    return c, sympy.KroneckerDelta(u, value)


def _nonzero_factor(x: sympy.KroneckerDelta) -> Expr | None:
    """``[u = v]`` for ``[c u = c v]`` with c proved nonzero; else None."""
    found = _common_factor(x)
    return found[1] if found is not None and _zero_part(found[0]) == 1 else None


def _split_factors(amp: Expr, syms: set[sympy.Symbol]) -> Expr | None:
    """``amp`` with each ``[c u = c v]`` on the indices ``syms`` written as
    ``[u = v] + [c = 0] (1 - [u = v])``; None without one."""
    mapping = {}
    for f in amp.atoms(sympy.KroneckerDelta):
        found = _common_factor(f) if f.free_symbols & syms else None
        if found is not None:
            c, core = found
            mapping[f] = core + sympy.KroneckerDelta(expand(_zero_part(c)), 0) * (1 - core)
    return amp.xreplace(mapping) if mapping else None


def _complement(x: xor) -> Expr | None:
    """``c - v`` for ``xor(v, c)`` with ``c = 2^w - 1`` and v in ``0..c`` over the running
    :func:`ranged` scope; else None."""
    for c, v in (x.args, x.args[::-1]):
        top = expand(c + 1)
        if not ((top.is_Pow and top.base == 2) or top == 2):
            continue
        w = expand(c - v)
        for u in (v, w):
            span = (_RANGES.get() or {}).get(u)
            if span is not None and span[0] == 0 and same(span[1], c):
                return w
    return None


def _delta_zero(v: Expr) -> Expr:
    leaves = _xor_leaves(v)
    if len(leaves) == 2:
        return sympy.KroneckerDelta(*leaves)
    c, size = v.as_coeff_Add()
    if abs(c) == 1 and (-c * size).is_Pow:
        return sympy.KroneckerDelta(-c * size, 1)
    if isinstance(v, sympy.Mod) and v.args[0] == 1 and v.args[1].is_nonnegative:
        return sympy.KroneckerDelta(v.args[1], 1)
    if len(leaves) > 2:
        return sympy.KroneckerDelta(leaves[0], _xor_of(leaves[1:]))
    if isinstance(v, sympy.Mul):
        c, rest = v.as_independent(*(x for x in v.free_symbols if x.is_Dummy), as_Add=False)
        if c != 1 and rest != 1 and c.is_nonzero:
            return sympy.KroneckerDelta(rest, 0)
    return sympy.KroneckerDelta(v, 0)


def _close(
    amp: Expr, bound: list[Bound], limits: dict[sympy.Symbol, Expr], digits_ok: bool = True
) -> Expr:
    """``sum_bound amp`` by closed forms: deltas substituted, geometric sums, sign characters
    and constants, until none applies; an unevaluated Sum for the rest."""
    syms = {b.symbol for b in bound}
    if syms & sympy.sympify(amp).free_symbols:
        flat = expand(amp).replace(_mixed_i_powers, _merge_i_powers)
        if isinstance(flat, sympy.Add):
            parts = sympy.Add.make_args(flat)
            return sympy.Add(*(_close(p, bound, limits, digits_ok) for p in parts))
        amp = flat
    outside = {x: (sympy.S.Zero, lim - 1) for x, lim in limits.items() if x not in syms}
    with ranged(outside):
        return _close_bounded(amp, list(bound), limits, digits_ok)


def _drop_unit(f: sympy.KroneckerDelta) -> Expr:
    """``[0 = c u mod p^n]`` as ``[0 = u mod p^n]`` for an integer c prime to p."""
    for zero, m in (f.args, f.args[::-1]):
        if zero != 0 or not isinstance(m, sympy.Mod):
            continue
        c, u = expand(m.args[0]).as_content_primitive()
        base = m.args[1].as_base_exp()[0]
        if c.is_Integer and base.is_Integer and c != 1 and math.gcd(int(c), int(base)) == 1:
            return sympy.KroneckerDelta(0, sympy.Mod(u, m.args[1]))
    return f


def _close_bounded(
    amp: Expr, bound: list[Bound], limits: dict[sympy.Symbol, Expr], digits_ok: bool
) -> Expr:
    """:func:`_close` on an amplitude already split into its additive parts."""
    limits = {**limits, **{b.symbol: b.hi + 1 for b in bound if b.lo == 0}}
    if amp.has(sympy.Mod):
        amp = amp.replace(lambda x: isinstance(x, sympy.KroneckerDelta), _drop_unit)
    with ranged({b.symbol: (b.lo, b.hi) for b in bound}):
        amp = _delta_tidy(amp)
    if amp.has(sympy.Mod, bitdot):
        amp = _reduce_mods(Term(amp, tuple(bound), ())).amp
    progress = True
    while progress and bound:
        progress = False
        t = _eliminate_deltas(Term(amp, tuple(bound), ()), limits)
        if t.amp == 0:
            return sympy.S.Zero
        if len(t.bound) < len(bound):
            amp, bound, progress = _delta_tidy(tidy(t.amp)), list(t.bound), True
            continue
        clipped = _clipped(t, limits)
        if clipped is not None:
            amp, bound, progress = _delta_tidy(tidy(clipped.amp)), list(clipped.bound), True
            continue
        ready = [b for b in _inner_first(bound) if _summable(b, bound, limits)]
        for b in _inner_first(bound):
            count = None if b.symbol in amp.free_symbols else _counted(b, bound, limits)
            if count is not None:
                done = amp * count
            elif b not in ready:
                continue
            else:
                done = _geometric(amp, b, bound)
                if done is None:
                    done = _bit_character(amp, b, limits)
                if done is None:
                    done = _digit_character(amp, b, bound)
                if done is None:
                    done = _power_sum(amp, b)
            if done is not None:
                amp = _delta_tidy(tidy(done))
                bound.remove(b)
                progress = True
                break
        found = _digit_product(amp, ready, limits) if not progress else None
        if found is not None:
            kept = [b for b in bound if b not in ready or b in found[1]]
            amp, bound, progress = _delta_tidy(tidy(found[0])), kept, True
    parts = _split_factors(amp, {b.symbol for b in bound}) if bound else None
    if parts is not None:
        done = _close(parts, bound, limits, digits_ok)
        if not done.has(sympy.Sum):
            return done
    if bound and digits_ok:
        done = _close_by_digits(amp, bound, limits)
        if done is not None:
            return done
        done = _close_by_parity(amp, bound, limits)
        if done is not None:
            return done
    for b in bound:
        done = _geometric_any(amp, b) if _summable(b, bound, limits) else None
        if done is not None:
            rest = [x for x in bound if x is not b]
            return _close(_delta_tidy(tidy(done)), rest, limits, digits_ok)
    for b in _inner_first(bound):
        amp = sympy.Sum(amp, (b.symbol, b.lo, b.hi))
    return amp


def _is_bit(e: Expr, limits: dict[sympy.Symbol, Expr], bound: Sequence[Bound]) -> bool:
    """Whether ``e`` takes only the values 0 and 1."""
    if e.is_Integer:
        return e in (0, 1)
    if isinstance(e, sympy.Symbol):
        b = next((x for x in bound if x.symbol == e), None)
        if b is not None:
            return bool(b.lo == 0 and b.hi == 1)
        span = (_RANGES.get() or {}).get(e)
        return same(limits.get(e), 2) or (span is not None and span == (0, 1))
    if isinstance(e, bit) or (isinstance(e, sympy.Mod) and e.args[1] == 2):
        return True
    if isinstance(e, xor):
        return all(_is_bit(a, limits, bound) for a in e.args)
    return False


def _close_by_parity(
    amp: Expr, bound: list[Bound], limits: dict[sympy.Symbol, Expr]
) -> Expr | None:
    """``sum_bound amp`` closed with each delta of two bits on a summed index written as the
    character sum ``(1 + (-1)^(a + b)) / 2``."""
    syms = {b.symbol for b in bound}
    hits = [
        f
        for f in sympy.sympify(amp).atoms(sympy.KroneckerDelta)
        if f.free_symbols & syms and all(_is_bit(a, limits, bound) for a in f.args)
    ]
    if not hits:
        return None
    amp = amp.xreplace(
        {f: (1 + (-1) ** (_parity_sum(f.args[0]) + _parity_sum(f.args[1]))) / 2 for f in hits}
    )
    parts = sympy.Add.make_args(expand(amp))
    done = sympy.Add(
        *(_close(_signs(p, list(syms)), bound, limits, digits_ok=False) for p in parts)
    )
    return None if done.has(sympy.Sum) else _delta_tidy(tidy(done))


def _parity_sum(e: Expr) -> Expr:
    """A bit expression with the same parity as ``e``: xor as a sum, ``Mod(v, 2)`` as v."""
    if isinstance(e, xor):
        return sympy.Add(*(_parity_sum(a) for a in e.args))
    if isinstance(e, sympy.Mod) and e.args[1] == 2:
        return e.args[0]
    return e


_DIGIT_FUNCS = (shr, sympy.Mod, bit, sympy.floor)


def _digit_base(amp: Expr) -> tuple[sympy.Symbol, int, int] | None:
    """``(x, d, w)`` for a symbol x of the running :func:`ranged` scope with a concrete range
    ``0 .. d^w - 1`` or below, met by a digit function of base d in ``amp``."""
    ranges = _RANGES.get() or {}
    for f in amp.atoms(*_DIGIT_FUNCS):
        if isinstance(f, shr):
            d = f.args[2]
        elif isinstance(f, bit):
            d = TWO
        else:
            m = f.args[1] if isinstance(f, sympy.Mod) else 1 / f.args[0].as_coeff_Mul()[0]
            primes = sympy.factorint(m) if m.is_Integer and m > 1 else {}
            if len(primes) != 1:
                continue
            d = sympy.Integer(next(iter(primes)))
        for x in f.free_symbols:
            lo, hi = ranges.get(x, (None, None))
            if lo == 0 and hi is not None and hi.is_Integer and d.is_Integer and d > 1:
                w = 1
                while int(d) ** w <= int(hi):
                    w += 1
                return x, int(d), w
    return None


def _digit_vector(
    v: Expr, digits: Sequence[sympy.Symbol], d: int
) -> dict[int, sympy.Symbol] | None:
    """``{j: digit}`` when ``v`` is ``sum_j d^j digit_j`` over some of ``digits``."""
    out: dict[int, sympy.Symbol] = {}
    for t in sympy.Add.make_args(expand(v)):
        if t == 0:
            continue
        c, sym = t.as_coeff_Mul()
        if sym not in digits or not c.is_Integer or c <= 0:
            return None
        j = sympy.multiplicity(d, int(c)) if int(c) > 1 else 0
        if d**j != int(c) or j in out:
            return None
        out[j] = sym
    return out


def _eval_digits(e: Expr, digits: Sequence[sympy.Symbol], d: int) -> Expr:
    """``e`` with digit functions of digit sums evaluated to digit sums."""
    if not e.args:
        return e
    e = e.func(*(_eval_digits(a, digits, d) for a in e.args))

    def keep(vec: dict[int, sympy.Symbol], lo: int, hi: int | None) -> Expr:
        return sympy.Add(
            *(d ** (j - lo) * b for j, b in vec.items() if j >= lo and (hi is None or j < hi))
        )

    if isinstance(e, shr) and e.args[1].is_Integer and e.args[2] == d:
        vec = _digit_vector(e.args[0], digits, d)
        if vec is not None:
            return keep(vec, int(e.args[1]), None)
    if isinstance(e, sympy.Mod) and e.args[1].is_Integer:
        m = int(e.args[1])
        k = sympy.multiplicity(d, m) if m > 1 else 0
        vec = _digit_vector(e.args[0], digits, d)
        if vec is not None and d**k == m:
            return keep(vec, 0, k)
    if isinstance(e, bit) and d == 2 and e.args[1].is_Integer:
        vec = _digit_vector(e.args[0], digits, d)
        if vec is not None:
            return vec.get(int(e.args[1]), sympy.S.Zero)
    if isinstance(e, sympy.floor):
        q = sympy.denom(sympy.together(e.args[0]))
        if q.is_Integer and q > 1:
            k = sympy.multiplicity(d, int(q))
            vec = _digit_vector(expand(e.args[0] * q), digits, d)
            if vec is not None and d**k == q:
                return keep(vec, k, None)
    return e


def _close_by_digits(
    amp: Expr, bound: list[Bound], limits: dict[sympy.Symbol, Expr]
) -> Expr | None:
    """``sum_bound amp`` closed with a symbol of concrete range written in its digits, when
    the digit functions of it then evaluate; the digits read back as digit functions."""
    found = _digit_base(amp)
    if found is None:
        return None
    x, d, w = found
    digits = [sympy.Dummy(f"{x}{j}", integer=True, nonnegative=True) for j in range(w)]
    whole = sympy.Add(*(d**j * b for j, b in enumerate(digits)))
    amp = _eval_digits(amp.xreplace({x: whole}), digits, d)
    if any(x in f.free_symbols or set(digits) & f.free_symbols for f in amp.atoms(*_DIGIT_FUNCS)):
        return None
    amp = amp.replace(
        lambda e: e.is_Pow and e.base == -1, lambda e: sympy.exp(sympy.pi * sympy.I * e.exp)
    )
    amp = tidy(sympy.powsimp(expand(amp), combine="exp"))
    done = _close(amp, bound, {**limits, **{b: d for b in digits}}, digits_ok=False)
    if done.has(sympy.Sum):
        return None
    back = {b: shr(sympy.Mod(x, d ** (j + 1)), j, d) for j, b in enumerate(digits)}
    return tidy(_delta_tidy(done.xreplace(back)))


def amplitude(
    s: State, values: Sequence[Expr], limits: dict[sympy.Symbol, Expr] | None = None
) -> Expr:
    """``<values|s>`` for one value per register, by substitution and closed-form sums;
    ``limits`` bounds the symbols of ``values`` (exclusive)."""
    limits = dict(limits or {})
    bra = Term(sympy.S.One, (), tuple(values))
    total: Expr = sympy.S.Zero
    for t in s.terms:
        t = fresh(t)
        amp, bound = _pinned(bra, t, s.widths, s.dims)
        if amp == 0:
            continue
        total += _close(_signs(amp, [b.symbol for b in bound]), bound, limits)
    return _delta_tidy(tidy(total))


def _xor_expand(e: Expr) -> Expr:
    """``e`` with the arguments of every xor expanded."""
    return e.replace(lambda x: isinstance(x, xor), lambda x: xor(*map(expand, x.args)))


def _pinned(
    ta: Term, tb: Term, widths: Sequence[Expr | None], dims: Sequence[Expr | None]
) -> tuple[Expr, list[Bound]]:
    """The amplitude of ``<ta|tb>`` with every solvable ket equation substituted, other
    equations as deltas, and the bound indices left to sum."""
    amp = ta.amp * tb.amp
    bound = list(ta.bound + tb.bound)
    eqs = list(zip(ta.kets, tb.kets, widths, dims, strict=True))
    deltas: list[Expr] = []
    waiting: list[tuple[Expr, Expr, Expr | None, Expr | None]] = []
    while eqs or waiting:
        if not eqs:
            deltas.extend(sympy.KroneckerDelta(x, y) for x, y, _, _ in waiting)
            break
        lhs, rhs, w, d = eqs.pop()
        if lhs.has(xorladder) or rhs.has(xorladder):
            lhs, rhs = (_clear_ladders(x, _qubit_count(w, d)) for x in (lhs, rhs))
        if expand(lhs - rhs) == 0 or _xor_expand(lhs) == _xor_expand(rhs):
            continue
        pick = next(
            ((x, y) for x, y in ((lhs, rhs), (rhs, lhs)) if _bound_ok(x, y, bound, w, d)), None
        )
        if pick is None:
            pick = _solve_xor(lhs, rhs, bound, w, d) or _solve_xor(rhs, lhs, bound, w, d)
        if pick is None:
            pick = (
                _solve_alike(lhs, rhs, bound, w, d)
                or _solve_ladder(lhs, rhs, bound, w, d)
                or _solve_ladder(rhs, lhs, bound, w, d)
            )
        if pick is not None and not any(
            _holds(b, pick[0]) and b.symbol in pick[1].free_symbols for b in bound
        ):
            sym, val = pick
            mapping = {sym: val}
            amp = amp.xreplace(mapping)
            eqs = [
                (x.xreplace(mapping), y.xreplace(mapping), ww, dd)
                for x, y, ww, dd in (*waiting, *eqs)
            ]
            waiting = []
            deltas = [e.xreplace(mapping) for e in deltas]
            bound = [
                Bound(x.symbol, x.lo.xreplace(mapping), x.hi.xreplace(mapping))
                for x in bound
                if x.symbol != sym
            ]
            continue
        if lhs.is_Integer and rhs.is_Integer:
            return sympy.S.Zero, []
        if isinstance(lhs, xor) and isinstance(rhs, xor):
            waiting.append((lhs, rhs, w, d))
            continue
        deltas.append(sympy.KroneckerDelta(lhs, rhs))
    return amp * sympy.Mul(*deltas), bound


def _phase_angle(f: Expr) -> Expr | None:
    """X when ``f = e^{iX}`` or a sign ``(-1)^m`` (X = pi m) with X real; None otherwise."""
    if isinstance(f, sympy.exp):
        x = expand(f.args[0] / sympy.I)
        return x if x.is_real else None
    if f == 1:
        return sympy.S.Zero
    if f == -1:
        return sympy.pi
    if f.is_Pow and f.base == -1 and f.exp.is_integer:
        return sympy.pi * f.exp
    if isinstance(f, sympy.Mul):
        parts = [_phase_angle(g) for g in f.args]
        return None if any(x is None for x in parts) else sympy.Add(*parts)
    return None


def _chord2(f: Expr) -> Expr | None:
    """``|f|^2 = 4 sin^2((X - Y)/2)`` for ``f = e^{iX} - e^{iY}``; None otherwise."""
    if not isinstance(f, sympy.Add) or len(f.args) != 2:
        return None
    a, b = f.args
    x, y = _phase_angle(a), _phase_angle(-b)
    if x is None or y is None:
        x, y = _phase_angle(b), _phase_angle(-a)
    if x is None or y is None:
        return None
    return 4 * sympy.sin(expand((x - y) / 2)) ** 2


def _phases(e: Expr) -> bool:
    """Whether ``e`` is a number or a sum of constants times unit phases."""
    return bool(e.is_number) or all(
        all(f.is_number or _phase_angle(f) is not None for f in sympy.Mul.make_args(t))
        for t in sympy.Add.make_args(e)
    )


def _abs2(a: Expr) -> Expr:
    """``|a|^2``, factor by factor where the factors are signs, phases, deltas, positive or
    chords ``e^{iX} - e^{iY}``."""
    if isinstance(a, sympy.Piecewise):
        return sympy.Piecewise(*[(_abs2(v), c) for v, c in a.args])
    if isinstance(a, sympy.Mul) and a.has(sympy.Piecewise) and not a.has(sympy.Sum):
        return sympy.Mul(*[_abs2(f) for f in a.args])
    if isinstance(a, sympy.Add) and _chord2(a) is not None:
        return _chord2(a)
    if a.is_Pow and a.exp.is_integer and _chord2(a.base) is not None:
        return _chord2(a.base) ** a.exp
    if isinstance(a, sympy.Add) or a.has(sympy.Sum):
        return tidy(expand(a * conjugate(a)))
    out = sympy.S.One
    for f in sympy.Mul.make_args(a):
        if f.is_Pow and f.base == -1 and f.exp.is_real:
            continue
        if f in (sympy.I, -sympy.I) or f == -1:
            continue
        if isinstance(f, sympy.exp) and (f.args[0] / sympy.I).is_real:
            continue
        if isinstance(f, sympy.KroneckerDelta):
            out *= f
            continue
        if f.is_positive or f.is_negative:
            out *= f**2
            continue
        if f.is_Pow and f.exp.is_integer and not f.exp.is_number and _phases(f.base):
            out *= real_form(_simp(expand(f.base * conjugate(f.base)))) ** f.exp
            continue
        if isinstance(f, sympy.Add) and _chord2(f) is not None:
            out *= _chord2(f)
            continue
        if f.is_Pow and f.exp.is_integer and _chord2(f.base) is not None:
            out *= _chord2(f.base) ** f.exp
            continue
        out *= f * conjugate(f)
    return tidy(out)


def real_form(e: Expr) -> Expr:
    """A real ``e`` with its exponentials written as cosines and sines, when that leaves no
    imaginary unit; ``e`` otherwise."""

    def root(f: sympy.Basic) -> bool:
        return bool(f.is_Pow and f.base == -1 and f.exp.is_Rational and not f.exp.is_integer)

    if not (e.has(sympy.exp) or e.find(root)) or e.has(sympy.Sum):
        return e
    out = e.replace(lambda f: isinstance(f, sympy.exp), lambda f: f.rewrite(sympy.cos))
    out = expand(
        out.replace(
            root, lambda f: sympy.cos(sympy.pi * f.exp) + sympy.I * sympy.sin(sympy.pi * f.exp)
        )
    )
    if out.has(sympy.I):
        return e
    return sympy.factor_terms(out)


def _register_symbols(s: State) -> list[sympy.Symbol]:
    return [sympy.Dummy(f"z{k}", integer=True, nonnegative=True) for k in range(len(s.widths))]


def _concat_values(values: Sequence[Expr], s: State) -> Expr:
    levels = [s.levels(k) for k in range(len(s.widths))]
    total: Expr = sympy.S.Zero
    for v, n in zip(values, levels, strict=True):
        total = total * n + v
    return expand(total)


def _pins(prob: Expr, zs: Sequence[sympy.Symbol]) -> tuple[Expr, dict[sympy.Symbol, Expr]]:
    """``prob`` with its delta factors that fix register values substituted, and the fixed
    values, constants first, then values of the other registers."""
    pins: dict[sympy.Symbol, Expr] = {}
    for dependent in (False, True):
        prob = _pin_pass(prob, zs, pins, dependent)
    return prob, {z: v.xreplace(pins) for z, v in pins.items()}


def _pin_pass(
    prob: Expr, zs: Sequence[sympy.Symbol], pins: dict[sympy.Symbol, Expr], dependent: bool
) -> Expr:
    changed = True
    while changed:
        changed = False
        for f in sympy.Mul.make_args(prob):
            if not isinstance(f, sympy.KroneckerDelta):
                continue
            for z, v in (f.args, f.args[::-1]):
                others = v.free_symbols & set(zs)
                if z in zs and z not in pins and z not in others and (dependent or not others):
                    pins[z] = v
                    prob = _delta_tidy(tidy(prob.xreplace({z: v})))
                    changed = True
                    break
            if changed:
                break
    return prob


def _born(s: State, prob: Expr, zs: Sequence[sympy.Symbol]) -> Distribution:
    """The distribution with probability ``prob`` at register values ``zs``: each additive
    part becomes a branch whose deltas pin registers, the other registers free indices."""
    prob = _delta_tidy(tidy(prob))
    parts = sympy.Add.make_args(expand(prob)) if prob.has(sympy.KroneckerDelta) else (prob,)
    grouped: dict[tuple[tuple[int, Expr], ...], Expr] = {}
    for part in parts:
        rest, pins = _pins(part, zs)
        if rest == 0:
            continue
        key = tuple(
            sorted(((k, pins[z]) for k, z in enumerate(zs) if z in pins), key=lambda kv: kv[0])
        )
        grouped[key] = grouped.get(key, sympy.S.Zero) + rest
    folded: dict[tuple[tuple[int, Expr], ...], list[tuple[Expr, Expr]]] = {}
    for key in sorted(grouped, key=len, reverse=True):
        covers = [c for c in grouped if len(c) < len(key) and set(c) <= set(key)]
        cover = min(covers, key=len, default=None)
        if cover is None:
            continue
        delta = sympy.Mul(*(sympy.KroneckerDelta(zs[k], v) for k, v in key if (k, v) not in cover))
        folded.setdefault(cover, []).append((grouped.pop(key), delta))
    branches = []
    shared = [
        new_bound("k" if len(zs) == 1 else f"k{k}", 0, s.levels(k) - 1) for k in range(len(zs))
    ]
    for key, rest in grouped.items():
        pins = {zs[k]: v for k, v in key}
        free: list[Bound] = []
        registers: list[Expr] = []
        mapping: dict[sympy.Basic, Expr] = {}
        for k, z in enumerate(zs):
            if z in pins:
                registers.append(pins[z])
                continue
            b = shared[k]
            mapping[z] = b.symbol
            free.append(b)
            registers.append(b.symbol)
        registers = [r.xreplace(mapping) for r in registers]
        p = _branch_prob(rest, mapping)
        for extra, delta in folded.get(key, []):
            p = p + _branch_prob(extra, mapping) * delta.xreplace(mapping)
        if p == 0:
            continue
        regs = tuple(registers)
        branches.append(Branch(_concat_values(regs, s), p, tuple(free), regs))
    branches = _cover(s, branches, shared)
    branches.sort(key=lambda br: sympy.default_sort_key(br.value))
    return Distribution(tuple(branches))


def _branch_prob(rest: Expr, mapping: dict[sympy.Basic, Expr]) -> Expr:
    p = real_form(_delta_tidy(tidy(_simp(rest).xreplace(mapping))))
    if p.free_symbols and not p.has(
        sympy.Sum, sympy.KroneckerDelta, sympy.Piecewise, *_DIGIT_ATOMS
    ):
        p = sympy.factor(p)
    return p


def _cover(s: State, branches: list[Branch], shared: Sequence[Bound]) -> list[Branch]:
    """Branches that differ only in one register, pinned to every one of its values with the
    same probability, merged into one branch with that register free."""
    changed = True
    while changed:
        changed = False
        for r in range(len(s.widths)):
            levels = s.levels(r)
            if not levels.is_Integer:
                continue
            groups: dict[tuple[object, ...], list[Branch]] = {}
            for br in branches:
                v = br.registers[r]
                if not v.is_Integer:
                    continue
                key: tuple[object, ...] = (
                    tuple(x for k, x in enumerate(br.registers) if k != r),
                    br.prob,
                    br.free,
                )
                groups.setdefault(key, []).append(br)
            for key, group in groups.items():
                if len(group) != int(levels):
                    continue
                values = sorted(int(br.registers[r]) for br in group)
                if values != list(range(int(levels))):
                    continue
                first = group[0]
                b = shared[r]
                regs = tuple(b.symbol if k == r else x for k, x in enumerate(first.registers))
                free = tuple(x for x in shared if x in first.free or x is b)
                merged = Branch(_concat_values(regs, s), first.prob, free, regs)
                branches = [br for br in branches if br not in group] + [merged]
                changed = True
                break
            if changed:
                break
    return branches


def joined(d: Distribution, layout: State) -> Distribution:
    """``d`` with each branch's adjacent free registers whose probability does not tell them
    apart read as one index over their joint values."""
    out = []
    for br in d.branches:
        regs = list(br.registers)
        free = {
            b.symbol: b
            for b in br.free
            if sum(1 for r in regs if b.symbol in sympy.sympify(r).free_symbols) == 1
            and any(
                r == b.symbol and b.lo == 0 and same(b.hi + 1, layout.levels(k))
                for k, r in enumerate(regs)
            )
        }
        runs: list[list[int]] = []
        for k, v in enumerate(regs):
            prev = regs[k - 1] if k else None
            if (
                v in free
                and v not in br.prob.free_symbols
                and runs
                and runs[-1][-1] == k - 1
                and prev in free
                and prev not in br.prob.free_symbols
            ):
                runs[-1].append(k)
                continue
            runs.append([k])
        if all(len(run) == 1 for run in runs):
            out.append(br)
            continue
        value = sympy.S.Zero
        bounds: list[Bound] = []
        for run in runs:
            size = sympy.Mul(*[layout.levels(k) for k in run])
            if len(run) == 1:
                value = value * size + regs[run[0]]
                bounds.extend(
                    b
                    for b in br.free
                    if b.symbol in sympy.sympify(regs[run[0]]).free_symbols and b not in bounds
                )
                continue
            b = new_bound("k", 0, size - 1)
            value = value * size + b.symbol
            bounds.append(b)
        out.append(Branch(expand(value), br.prob, tuple(bounds)))
    return Distribution(tuple(out))


def distribution(s: State | Mixed) -> Distribution:
    """The Born distribution of measuring every register of the ket or density matrix ``s``,
    derived from its path sum."""
    if isinstance(s, Mixed):
        layout = s.layout()
        zs = _register_symbols(layout)
        limits = {z: layout.levels(k) for k, z in enumerate(zs)}
        amp = amplitude(s.vec, zs + zs, limits)
        tr = trace(s)
        if tr == 0:
            raise PathSumError("cannot measure the zero matrix")
        return _born(layout, amp / tr, zs)
    if s.bra:
        raise PathSumError("measure a ket, not a bra")
    with dimensional(s.dims):
        return _distribution(simplify(s))


def _distribution(s: State) -> Distribution:
    """:func:`distribution` of a simplified ket."""
    if all(t.amp == 0 for t in s.terms):
        raise PathSumError("cannot measure the zero vector")
    listed = _listed_distribution(s)
    if listed is not None:
        return listed
    zs = _register_symbols(s)
    limits = {z: s.levels(k) for k, z in enumerate(zs)}
    amp = amplitude(s, zs, limits)
    if amp.has(sympy.Sum):
        direct = _injective_distribution(s)
        if direct is not None:
            return direct
    norm = norm2(s)
    if norm == 0:
        raise PathSumError("cannot measure the zero vector")
    return _born(s, _abs2(amp) / norm, zs)


def _listed_distribution(s: State) -> Distribution | None:
    """The distribution of a ket of distinct literal basis states with large amplitudes that
    :func:`diracula.circular.squares` reads; None for the others."""
    kets = [t.kets for t in s.terms]
    if (
        any(t.bound for t in s.terms)
        or not all(k.is_Integer for v in kets for k in v)
        or len(set(kets)) < len(kets)
        or not (
            circular.heavy(*(t.amp for t in s.terms))
            or any(circular.long(t.amp) or circular.knotty(t.amp) for t in s.terms)
        )
    ):
        return None
    found = circular.squares([t.amp for t in s.terms])
    if found is None or not found[-1].is_Rational or found[-1] == 0:
        return None
    *probs, norm = found
    branches = [
        Branch(_concat_values(v, s), _spread(p, norm), (), v)
        for v, p in zip(kets, probs, strict=True)
        if p != 0
    ]
    branches.sort(key=lambda br: sympy.default_sort_key(br.value))
    return Distribution(tuple(branches))


def _spread(e: Expr, scale: Expr) -> Expr:
    """The sum ``e`` over the number ``scale``, term by term."""
    return sympy.Add(*(x / scale for x in sympy.Add.make_args(e)))


def _injective(v: Expr, x: sympy.Symbol) -> tuple[bool, bool]:
    """Whether ``v`` is ``a x + c`` or ``a b^(e x + f) + c`` (integer b > 1), a and e free of x,
    and whether a and e are then proved nonzero."""
    dep = v.as_independent(x, as_Add=True)[1]
    scale, core = sympy.factor(dep).as_independent(x, as_Add=False)
    if scale == 0:
        return False, False
    if core == x:
        return True, _zero_part(scale) == 1
    if core.is_Pow and core.base.is_Integer and core.base > 1:
        e = expand(core.exp)
        if e.is_polynomial(x) and sympy.degree(e, x) == 1:
            return True, _zero_part(scale * e.coeff(x)) == 1
    return False, False


def _injective_distribution(s: State) -> Distribution | None:
    """The distribution of a one-term ket whose registers hold injective functions of distinct
    bound indices, every index read: one branch over those indices, a function of the only
    index allowed to degenerate to a constant; None otherwise."""
    if len(s.terms) != 1:
        return None
    t = s.terms[0]
    syms = {b.symbol for b in t.bound}
    used: set[sympy.Symbol] = set()
    for v in t.kets:
        mine = v.free_symbols & syms
        if len(mine) > 1 or mine & used:
            return None
        if mine:
            (x,) = mine
            fits, proved = _injective(v, x)
            if not (fits and (proved or len(syms) == 1)):
                return None
            used.add(x)
    if used != syms:
        return None
    weight = _abs2(t.amp)
    twin = fresh(t)
    norm = _simp(_close(_abs2(twin.amp), list(twin.bound), {}))
    if norm == 0:
        return None
    prob = real_form(_delta_tidy(tidy(weight / norm)))
    value = t.kets[0] if len(t.kets) == 1 else _concat_values(t.kets, s)
    return Distribution((Branch(value, prob, t.bound, t.kets),))


def _interval(e: Expr, free: dict[sympy.Symbol, Bound]) -> tuple[Expr, Expr] | None:
    """``(lo, hi)`` of an expression linear in the indices ``free`` with sign-known
    coefficients."""
    e = expand(e)
    lo = hi = sympy.S.Zero
    for term in sympy.Add.make_args(e):
        syms = term.free_symbols & set(free)
        if not syms:
            lo, hi = lo + term, hi + term
            continue
        if len(syms) != 1:
            return None
        (x,) = syms
        c = sympy.simplify(term / x)
        if x in c.free_symbols:
            return None
        b = free[x]
        if c.is_nonnegative:
            lo, hi = lo + c * b.lo, hi + c * b.hi
        elif c.is_nonpositive:
            lo, hi = lo + c * b.hi, hi + c * b.lo
        else:
            return None
    return lo, hi


def settle(e: Expr, free: Sequence[Bound]) -> Expr:
    """``e`` with each ``floor(u)`` replaced by the integer it takes over the ranges of the
    indices ``free``, when u less an integer part stays within one unit interval, and each
    ``Mod(u, m)`` by u less a multiple of m when that stays in ``0..m-1``."""
    table = {b.symbol: b for b in free}
    sizes = {
        b.hi + 1: sympy.Dummy(str(b.hi + 1), integer=True, positive=True)
        for b in free
        if b.lo == 0 and (b.hi + 1).is_Symbol
    }

    sized = {
        k: Bound(b.symbol, b.lo.xreplace(sizes), b.hi.xreplace(sizes)) for k, b in table.items()
    }
    unsized = {v: k for k, v in sizes.items()}

    def fold(f: sympy.floor) -> Expr:
        for whole, part in _integer_parts(f.args[0], 1):
            span = _interval(part.xreplace(sizes), sized)
            if span is None:
                continue
            lo, hi = span
            base = sympy.floor(lo)
            if base.has(sympy.floor):
                continue
            gap = sympy.simplify(hi - base - 1)
            if gap.is_negative and sympy.simplify(lo - base).is_nonnegative:
                return whole + base.xreplace(unsized)
        return f

    def fold_mod(f: sympy.Mod) -> Expr:
        top, m = f.args
        for _, part in _integer_parts(top, m):
            span = _interval(part, table)
            if span is None:
                continue
            lo, hi = span
            if sympy.simplify(lo).is_nonnegative and sympy.simplify(m - 1 - hi).is_nonnegative:
                return part
        return f

    e = e.replace(lambda x: isinstance(x, sympy.floor), fold)
    return e.replace(lambda x: isinstance(x, sympy.Mod), fold_mod)


def _integer_parts(u: Expr, m: Expr) -> Iterator[tuple[Expr, Expr]]:
    """``(w, u - m w)`` with w the sum of the terms of ``u / m`` that are integers, plainly
    and with a dividend a of each :func:`divisible` fact b | a read as ``b q``."""
    yield sympy.S.Zero, u
    readings: list[tuple[dict[Expr, Expr], dict[Expr, Expr]]] = [({}, {})]
    for a, d in _DIVISIBLE.get():
        q = _quotient_symbol(a, d)
        readings.append(({a: d * q}, {q: a / d}))
    for to, back in readings:
        terms = sympy.Add.make_args(expand(sympy.sympify(u).subs(to) / m))
        whole = sympy.Add(*(t for t in terms if t.is_integer))
        if whole == 0:
            continue
        whole = expand(whole.xreplace(back))
        yield whole, expand(u - m * whole)


def _rounded(e: sympy.Basic) -> bool:
    """Whether ``e`` is a floor or ceiling that is an integer wherever its logarithms of
    non-negative numbers are finite."""
    if not isinstance(e, (sympy.floor, sympy.ceiling)):
        return False
    real = e.args[0].replace(
        lambda x: isinstance(x, sympy.log) and x.free_symbols and _nonnegative(x.args[0]),
        lambda _: sympy.Dummy(real=True),
    )
    return bool(e.func(real).is_integer)


def integral(w: Expr) -> bool:
    """Whether ``w`` is provably an integer: by its terms, by a :func:`divisible` fact, or as
    a polynomial in one integer symbol whose finite differences at 0 are integers."""
    w = w.replace(_rounded, lambda _: sympy.Dummy(integer=True))
    if any(rest == 0 for _, rest in _integer_parts(w, sympy.S.One)):
        return True
    if len(w.free_symbols) != 1:
        return False
    (x,) = w.free_symbols
    if not (x.is_integer and w.is_polynomial(x)):
        return False
    step = w
    while step != 0:
        if not step.subs(x, 0).is_integer:
            return False
        step = expand(step.subs(x, x + 1) - step)
    return True


def _unread_first(bound: Sequence[Bound], value: Expr) -> list[Bound]:
    """``bound`` with each pair of nested ranges ``j in a..b``, ``k in c..j+s`` or
    ``k in j+s..c``, k read by ``value`` and j not, written as k over its joint range and j
    over a range that depends on k."""
    out = list(bound)
    for j in bound:
        inner = [b for b in out if _holds(b, j.symbol)]
        if (
            j.symbol in value.free_symbols
            or len(inner) != 1
            or any(_holds(b, inner[0].symbol) for b in out)
        ):
            continue
        (k,) = inner
        low, high = expand(k.lo - j.symbol), expand(k.hi - j.symbol)
        with ranged({b.symbol: (b.lo, b.hi) for b in out if b is not k}):
            if j.symbol not in k.lo.free_symbols | high.free_symbols:
                if not _reaches(k.lo - high, j.lo):
                    continue
                wide = Bound(k.symbol, k.lo, expand(j.hi + high))
                tail = Bound(j.symbol, expand(k.symbol - high), j.hi)
            elif j.symbol not in k.hi.free_symbols | low.free_symbols:
                if not _reaches(j.hi, k.hi - low):
                    continue
                wide = Bound(k.symbol, expand(j.lo + low), k.hi)
                tail = Bound(j.symbol, j.lo, expand(k.symbol - low))
            else:
                continue
        out = [wide if b is k else tail if b.symbol == j.symbol else b for b in out]
    return out


def map_outcomes(d: Distribution, fn: Callable[[Expr], Expr]) -> Distribution:
    """The distribution of ``fn(value)``: indices the new values no longer depend on summed
    out, equal outcomes merged."""
    out: list[Branch] = []
    for br in d.branches:
        value = settle(sympy.sympify(fn(br.value)), br.free)
        prob, free = br.prob, _unread_first(br.free, value)
        for b in _inner_first(free):
            if b.symbol not in value.free_symbols:
                if not _summable(b, free):
                    raise PathSumError(
                        f"cannot sum over {b.symbol.name}: the range of another index depends on it"
                    )
                prob = _close(prob, [b], {x.symbol: x.hi + 1 for x in free if x.lo == 0})
                free.remove(b)
        prob = _delta_tidy(tidy(prob))
        if prob == 0:
            continue
        same_branch = next(
            (k for k, o in enumerate(out) if not o.free and not free and same(o.value, value)),
            None,
        )
        if same_branch is not None:
            o = out[same_branch]
            out[same_branch] = Branch(o.value, tidy(o.prob + prob))
            continue
        out.append(Branch(value, prob, tuple(free)))
    return Distribution(tuple(_merge_overlaps(out)))


def _outcomes(br: Branch, cap: int = 64) -> list[dict[sympy.Symbol, Expr]] | None:
    """Every valuation of the free indices of ``br`` over their concrete ranges, or None when
    a range is symbolic or there are more than ``cap``."""
    vals: list[dict[sympy.Symbol, Expr]] = [{}]
    for b in br.free:
        if not (b.lo.is_Integer and b.hi.is_Integer):
            return None
        vals = [{**v, b.symbol: sympy.Integer(k)} for v in vals for k in range(b.lo, b.hi + 1)]
        if len(vals) > cap:
            return None
    return vals


def _merge_overlaps(branches: list[Branch]) -> list[Branch]:
    """Branches over concrete ranges whose outcomes meet another branch's split into single
    outcomes, and equal outcomes merged."""
    sets: list[set[Expr] | None] = []
    for br in branches:
        vals = _outcomes(br)
        sets.append(None if vals is None else {br.value.xreplace(v) for v in vals})
    hit = [
        a is not None and any(b is not None and k != j and a & b for j, b in enumerate(sets))
        for k, a in enumerate(sets)
    ]
    if not any(hit):
        return branches
    out: list[Branch] = [br for br, h in zip(branches, hit, strict=True) if not h]
    merged: dict[Expr, Expr] = {}
    for br, h in zip(branches, hit, strict=True):
        if h:
            for v in _outcomes(br) or []:
                value = br.value.xreplace(v)
                merged[value] = merged.get(value, sympy.S.Zero) + br.prob.xreplace(v)
    for value, prob in merged.items():
        prob = _simp(_delta_tidy(tidy(prob)))
        if prob != 0:
            out.append(Branch(value, prob))
    return out


def certain(d: Distribution) -> Expr | None:
    """The value of a distribution with one outcome of probability 1, else None."""
    if len(d.branches) == 1 and not d.branches[0].free and same(d.branches[0].prob, 1):
        return d.branches[0].value
    return None


def norm2(s: State) -> Expr:
    """``<s|s>`` by symbolic contraction."""
    ket = dagger(s) if s.bra else s
    return inner(dagger(ket), ket)


def _slices(s: State, z: Expr) -> list[Expr]:
    total = s.total_width
    d = s.uniform_dim()
    if d is not None:
        offsets = [sympy.Add(*s.widths[:k]) for k in range(len(s.widths))]
        return [
            digits(z, off, expand(off + w), total, d)
            for off, w in zip(offsets, s.widths, strict=True)
        ]
    levels = [s.levels(k) for k in range(len(s.widths))]
    return [part(z, k, sympy.Mul(*levels[k + 1 :]), levels[k]) for k in range(len(levels))]


def _concat(values: Sequence[Expr], s: State) -> Expr:
    z = sympy.Dummy("z")
    pattern = _slices(s, z)
    heads = {v.args[0] for v in values if isinstance(v, (bits, digits, part))}
    if len(heads) == 1:
        head = next(iter(heads))
        if all(same(v, p.xreplace({z: head})) for v, p in zip(values, pattern, strict=True)):
            return head
    levels = [s.levels(k) for k in range(len(s.widths))]
    shifts = [sympy.Mul(*levels[k + 1 :]) for k in range(len(levels))]
    return sympy.Add(*(v * sh for v, sh in zip(values, shifts, strict=True)))


def inline(expr: Expr) -> Expr:
    """``expr`` with user-function applications replaced by their bodies."""
    while True:
        apps = [a for a in expr.atoms(sympy.Function) if hasattr(type(a), "_body")]
        if not apps:
            return expr
        expr = expr.xreplace(
            {
                a: type(a)._body.xreplace(dict(zip(type(a)._params, a.args, strict=True)))
                for a in apps
            }
        )


def _multiplicative(w: Expr, u: sympy.Symbol, size: Expr | None) -> tuple[Expr, Expr, bool] | None:
    """``(G, M, guarded)`` when ``w = Mod(u * G, M)``, or ``w`` is that below M and u
    otherwise, G free of u; ``size`` bounds u (exclusive)."""
    tests = w.atoms(sympy.StrictLessThan, sympy.StrictGreaterThan)
    guards = [c.gts for c in tests if c.lts == u and u not in c.gts.free_symbols]
    limits = guards or [
        c.gts for c in tests if isinstance(c.lts, sympy.Mod) and same(c.lts.args[1], c.gts)
    ]
    inside = _under(w, u, limits[0], True) if limits else _flat_mod(w)
    if not isinstance(inside, sympy.Mod):
        return None
    modulus = inside.args[1]
    g = sympy.simplify(inside.args[0] / u)
    if u in g.free_symbols:
        return None
    if not guards:
        return g, modulus, False
    if not same(guards[0], modulus):
        return None
    if size is not None and _reaches(modulus - size, sympy.S.Zero):
        return g, modulus, False
    if _under(w, u, guards[0], False) != u:
        return None
    return g, modulus, True


def _under(w: Expr, u: sympy.Symbol, modulus: Expr, below: bool) -> Expr:
    """``w`` with each comparison ``u < modulus`` read as ``below``, those of a residue mod
    ``modulus`` decided, and nested residues joined."""

    def rel(c: sympy.Basic) -> sympy.Basic:
        if not same(c.gts, modulus):
            return c
        v = c.lts
        if v == u:
            return sympy.true if below else sympy.false
        return sympy.true if isinstance(v, sympy.Mod) and same(v.args[1], modulus) else c

    def walk(e: sympy.Basic) -> sympy.Basic:
        if not e.args:
            return e
        e = e.func(*map(walk, e.args))
        if isinstance(e, (sympy.StrictLessThan, sympy.StrictGreaterThan)):
            return rel(e)
        return _flat_mod(e)

    return cast(Expr, walk(w))


def _flat_mod(e: Expr) -> Expr:
    """``Mod(a Mod(b, m), m)`` as ``Mod(a b, m)`` at the top of ``e``."""
    if not isinstance(e, sympy.Mod):
        return e
    v, m = e.args
    factors = [
        f.args[0] if isinstance(f, sympy.Mod) and same(f.args[1], m) else f
        for f in sympy.Mul.make_args(v)
    ]
    return sympy.Mod(sympy.Mul(*factors), m)


def _bit_sum(e: Expr, j: sympy.Symbol, lo: Expr, hi: Expr) -> Expr:
    """``sum_{j=lo}^{hi} e``, with ``sum_{j=0}^{hi} 2^j bit(x, j) = x mod 2^(hi+1)`` and
    ``sum_{j=0}^{hi} d^j (floor(x / d^j) mod d) = x mod d^(hi+1)``, per term."""
    out: Expr = sympy.S.Zero
    for term in sympy.Add.make_args(expand(e)):
        out += _digit_term_sum(term, j, lo, hi)
    return out


def _digit_term_sum(term: Expr, j: sympy.Symbol, lo: Expr, hi: Expr) -> Expr:
    if j not in term.free_symbols:
        return term * (hi - lo + 1)
    if lo == 0:
        for b in term.atoms(bit):
            c = sympy.simplify(term / (2**j * b))
            if b.args[1] == j and j not in c.free_symbols:
                return c * sympy.Mod(b.args[0], 2 ** expand(hi + 1))
        for m in term.atoms(sympy.Mod):
            f, d = m.args
            if not (isinstance(f, sympy.floor) and j not in d.free_symbols):
                continue
            x = sympy.simplify(f.args[0] * d**j)
            c = sympy.simplify(term / (d**j * m))
            if j not in x.free_symbols and j not in c.free_symbols:
                return c * sympy.Mod(x, d ** expand(hi + 1))
    return sympy.Sum(term, (j, lo, hi)).doit()


def _loop_phase(amp: Expr, j: sympy.Symbol, lo: Expr, hi: Expr) -> Expr:
    """``prod_{j=lo}^{hi} amp``, exponents of j-free bases summed by :func:`_bit_sum`."""
    out = sympy.S.One
    for f in sympy.Mul.make_args(sympy.powsimp(amp)):
        if j not in f.free_symbols:
            out *= f ** expand(hi - lo + 1)
        elif isinstance(f, sympy.exp):
            out *= sympy.exp(_bit_sum(f.args[0], j, lo, hi))
        elif f.is_Pow and j not in f.base.free_symbols:
            out *= f.base ** _bit_sum(f.exp, j, lo, hi)
        else:
            return sympy.Product(amp, (j, lo, hi)).doit()
    return out


def _product_mod(g: Expr, j: sympy.Symbol, lo: Expr, hi: Expr, modulus: Expr) -> Expr:
    """``prod_{j=lo}^{hi} g`` up to congruence mod ``modulus``."""
    g = g.replace(
        lambda e: isinstance(e, powmod) and same(e.args[2], modulus),
        lambda e: e.args[0] ** e.args[1],
    )
    out = sympy.S.One
    for f in sympy.Mul.make_args(sympy.powsimp(denest(g))):
        if j not in f.free_symbols:
            out *= f ** expand(hi - lo + 1)
            continue
        base, e = f.as_base_exp()
        if j in base.free_symbols:
            return sympy.Product(g, (j, lo, hi))
        out *= base ** _bit_sum(e, j, lo, hi)
    return out


def _below(value: Expr, modulus: Expr) -> bool:
    """Whether a register value is known to lie in ``0..modulus-1`` (modulus at least 2)."""
    if isinstance(value, sympy.Mod) and same(value.args[1], modulus):
        return True
    if value.is_Integer and modulus.is_Integer:
        return 0 <= int(value) < int(modulus)
    return bool(value.is_Integer and int(value) in (0, 1))


_Atom: TypeAlias = "tuple[int, Expr]"
_Monomials: TypeAlias = "list[frozenset[_Atom]]"


@dataclass
class _Word:
    """A register value as an xor of the whole registers ``whole`` and of ``2^t B`` for each
    ``(t, B)`` of ``entries``, B a sum mod 2 of products of register bits."""

    whole: list[int]
    entries: list[tuple[Expr, _Monomials]]


@dataclass(frozen=True)
class _Flip:
    """One ``2^(t + dt j)`` times the product of the register bits ``consts`` and, when
    ``moving`` is ``(r, s, ds)``, bit ``s + ds j`` of register r."""

    t: Expr
    dt: int
    consts: tuple[_Atom, ...]
    moving: tuple[int, Expr, int] | None


class _BitReader:
    """Reads a loop step over the probes ``probes`` as xors of register bits; ``bits`` holds
    the qubit count of each register, None for one that is not of qubits."""

    def __init__(self, probes: Sequence[sympy.Symbol], bits: Sequence[Expr | None]) -> None:
        self.index = {u: k for k, u in enumerate(probes)}
        self.bits = bits

    def word(self, e: Expr) -> _Word | None:
        """``e`` as a :class:`_Word`; None outside that form."""
        if e == 0:
            return _Word([], [])
        if e in self.index and not same(self.bits[self.index[e]], 1):
            k = self.index[e]
            return None if self.bits[k] is None else _Word([k], [])
        if isinstance(e, xor):
            parts = [self.word(a) for a in e.args]
            if any(p is None for p in parts):
                return None
            out = _Word([], [])
            for p in cast("list[_Word]", parts):
                for r in p.whole:
                    if r in out.whole:
                        out.whole.remove(r)
                    else:
                        out.whole.append(r)
                for t, b in p.entries:
                    self._put(out, t, b)
            return out
        shift = sympy.S.Zero
        rest = []
        for f in sympy.Mul.make_args(sympy.powsimp(e)):
            if f.is_Pow and f.base == 2:
                shift += f.exp
            elif f.is_Integer and int(f) > 0 and int(f) & (int(f) - 1) == 0:
                shift += int(f).bit_length() - 1
            else:
                rest.append(f)
        value = self.bit_value(sympy.Mul(*rest))
        return None if value is None else _Word([], [(expand(shift), value)] if value else [])

    @staticmethod
    def _put(w: _Word, t: Expr, b: _Monomials) -> None:
        for k, (at, old) in enumerate(w.entries):
            if same(at, t):
                joined = _mod2(old, b)
                if joined:
                    w.entries[k] = (at, joined)
                else:
                    del w.entries[k]
                return
        w.entries.append((t, b))

    def bit_value(self, e: Expr) -> _Monomials | None:
        """An expression with values 0 and 1 as a sum mod 2 of products of register bits."""
        if e == 0:
            return []
        if e == 1:
            return [frozenset()]
        if e in self.index:
            k = self.index[e]
            return [frozenset({(k, sympy.S.Zero)})] if same(self.bits[k], 1) else None
        if isinstance(e, bit):
            return self.bit_at(e.args[0], e.args[1])
        if isinstance(e, sympy.Mod) and e.args[1] == 2:
            v, s = e.args[0], sympy.S.Zero
            if isinstance(v, sympy.floor):
                num, den = sympy.fraction(sympy.powsimp(v.args[0]))
                scale = sympy.Mul(*(f for f in sympy.Mul.make_args(num) if f.is_Pow))
                v, s = sympy.cancel(num / scale), sympy.simplify(sympy.log(den / scale, 2))
                if not s.is_integer:
                    return None
            return self.bit_at(v, s)
        if isinstance(e, xor):
            parts = [self.bit_value(a) for a in e.args]
            if any(p is None for p in parts):
                return None
            return _mod2(*cast("list[_Monomials]", parts))
        if e.is_Mul:
            out: _Monomials = [frozenset()]
            for f in e.args:
                p = self.bit_value(f)
                if p is None:
                    return None
                out = _mod2([a | b for a in out for b in p])
            return out
        if e.is_Add and expand(1 - e) != 1 and not expand(1 - e).is_Add:
            p = self.bit_value(expand(1 - e))
            return None if p is None else _mod2([frozenset()], p)
        return None

    def bit_at(self, v: Expr, s: Expr) -> _Monomials | None:
        """Bit s of ``v``."""
        w = self.word(v)
        if w is None:
            return None
        out: _Monomials = [frozenset({(r, s)}) for r in w.whole]
        for t, b in w.entries:
            gap = expand(s - t)
            if gap == 0:
                out = _mod2(out, b)
            elif not (_reaches(gap, sympy.S.One) or _reaches(-gap, sympy.S.One)):
                return None
        return out


def _mod2(*parts: _Monomials) -> _Monomials:
    """The sum mod 2 of lists of monomials."""
    out: _Monomials = []
    for m in (m for p in parts for m in p):
        if m in out:
            out.remove(m)
        else:
            out.append(m)
    return out


def _step_of(e: Expr, j: sympy.Symbol) -> tuple[Expr, int] | None:
    """``(a, s)`` for ``e = a + s j``, s one of 0, 1, -1 and a free of j."""
    e = expand(e)
    s = e.coeff(j, 1)
    a = expand(e - s * j)
    if s not in (0, 1, -1) or j in a.free_symbols:
        return None
    return a, int(s)


def _flips(entries: Sequence[tuple[Expr, _Monomials]], j: sympy.Symbol) -> list[_Flip] | None:
    """The bit flips of one register, each reading at most one bit whose place depends on j."""
    out = []
    for t, b in entries:
        to = _step_of(t, j)
        if to is None:
            return None
        for m in b:
            consts, moving = [], []
            for r, s in sorted(m, key=lambda a: (a[0], sympy.default_sort_key(a[1]))):
                at = _step_of(s, j)
                if at is None:
                    return None
                if at[1]:
                    moving.append((r, *at))
                else:
                    consts.append((r, s))
            if len(moving) > 1:
                return None
            out.append(_Flip(*to, tuple(consts), moving[0] if moving else None))
    return out


def _qubit_count(width: Expr | None, dim: Expr | None) -> Expr | None:
    """The number of qubits of a register of ``width`` digits of dimension ``dim``."""
    if width is None or dim is None:
        return None
    if dim == 2:
        return width
    if dim.is_Integer:
        m = int(dim)
        return width * (m.bit_length() - 1) if m & (m - 1) == 0 else None
    return width * dim.exp if dim.is_Pow and dim.base == 2 else None


def _span_of(a: Expr, s: int, lo: Expr, hi: Expr) -> tuple[Expr, Expr]:
    """The least and greatest ``a + s j`` for j in ``lo..hi``."""
    ends = [expand(a + s * x) for x in ((lo, hi) if s >= 0 else (hi, lo))]
    return ends[0], ends[1]


def _untouched(read: tuple[Expr, int], flip: tuple[Expr, int], lo: Expr, hi: Expr) -> bool:
    """Whether no bit ``a + s j`` is flipped at a place ``b + t i`` with ``i < j``."""
    (a, s), (b, t) = read, flip
    if s == t != 0 and _reaches(s * (a - b), sympy.S.Zero):
        return True
    (a0, a1), (b0, b1) = _span_of(a, s, lo, hi), _span_of(b, t, lo, hi)
    return _reaches(b0 - a1, sympy.S.One) or _reaches(a0 - b1, sympy.S.One)


def _window(v: Expr, a: Expr, b: Expr, count: Expr, width: Expr | None) -> Expr:
    """Bits ``a..a+count-1`` of the ``width``-bit ``v`` moved to ``b..b+count-1``."""
    masked = _as_mask(v)
    if masked is not None:
        c, p, q = masked
        bottom, top = _larger(p, a), _larger(-q, -expand(a + count))
        if bottom is not None and top is not None:
            if _reaches(bottom + top, sympy.S.Zero):
                return sympy.S.Zero
            if _reaches(-top - bottom, sympy.S.Zero):
                return c * (2 ** expand(b - a - top) - 2 ** expand(b - a + bottom))
    if width is not None and _reaches(expand(a + count - width), sympy.S.Zero):
        return 2**b * (v if a == 0 else sympy.floor(v / 2**a))
    if a == 0 and b == 1:
        return sympy.Mod(2 * v, 2 ** expand(count + 1))
    return 2**b * sympy.Mod(v if a == 0 else sympy.floor(v / 2**a), 2 ** expand(count))


def _larger(x: Expr, y: Expr) -> Expr | None:
    """The larger of ``x`` and ``y`` when their order is known."""
    if _reaches(x - y, sympy.S.Zero):
        return x
    return y if _reaches(y - x, sympy.S.Zero) else None


def _as_mask(v: Expr) -> tuple[Expr, Expr, Expr] | None:
    """``(c, p, q)`` for ``v = c (2^q - 2^p)``, c 1 or an index over ``0..1`` in the running
    :func:`ranged` scope."""
    ranges = _RANGES.get() or {}
    c: Expr = sympy.S.One
    for x in v.free_symbols:
        if (
            ranges.get(x) == (sympy.S.Zero, sympy.S.One)
            and x not in (m := expand(v / x)).free_symbols
        ):
            c, v = x, m
            break
    if v.is_Integer:
        n = int(v)
        low = n & -n
        if n <= 0 or (n + low) & (n + low - 1):
            return None
        return c, sympy.Integer(low.bit_length() - 1), sympy.Integer((n + low).bit_length() - 1)
    e = expand(sympy.powsimp(v))
    p = _exponent(e)
    if p is not None:
        return c, p, expand(p + 1)
    if e.is_Add and len(e.args) == 2:
        for up, down in (e.args, e.args[::-1]):
            q, p = _exponent(up), _exponent(-down)
            if p is not None and q is not None and _reaches(q - p, sympy.S.Zero):
                return c, p, q
    return None


def _exponent(e: Expr) -> Expr | None:
    """k for ``e = 2^k``."""
    total: Expr = sympy.S.Zero
    for f in sympy.Mul.make_args(e):
        if f.is_Pow and f.base == 2 and f.exp.is_integer:
            total += f.exp
        elif f.is_Rational and f > 0 and sympy.log(f, 2).is_Integer:
            total += sympy.log(f, 2)
        else:
            return None
    return expand(total)


def _xor_masks(a: Expr, b: Expr) -> Expr:
    """``a xor b``, evaluated for masks ``c (2^q - 2^p)`` that share c and an end."""
    x, y = _as_mask(a), _as_mask(b)
    if x is not None and y is not None and x[0] == y[0]:
        (c, p, q), (_, r, s) = x, y
        for ends in ((p, r), (q, s)) if same(q, s) or same(p, r) else ((p, s), (q, r)):
            top = _larger(*ends)
            others = (q, s) if ends == (p, r) else (p, r) if ends == (q, s) else None
            if top is None or others is None or not same(*others):
                continue
            return c * (2**top - 2 ** expand(ends[0] + ends[1] - top))
        if same(q, r):
            return c * (2**s - 2**p)
        if same(p, s):
            return c * (2**q - 2**r)
    return xor(a, b)


def _ladder(v: Expr, k: Expr, lo: Expr, hi: Expr, width: Expr | None) -> Expr:
    """:class:`xorladder` of a value of ``width`` bits, evaluated on single bits and on the
    images of its inverse."""
    masked = _as_mask(v)
    if masked is not None and k in (1, -1) and same(masked[2] - masked[1], 1):
        c, p, q = masked
        inside = (p == lo or lo == 0 or _reaches(p - lo, sympy.S.Zero)) and _reaches(
            hi - q, sympy.S.Zero
        )
        if inside:
            return c * (2**hi - 2**p) if k == 1 else c * (2**q - 2**lo)
    undone = _undo_ladder(v, k, lo, hi, width)
    return xorladder(v, k, lo, hi) if undone is None else undone


def _undo_ladder(v: Expr, k: Expr, lo: Expr, hi: Expr, width: Expr | None) -> Expr | None:
    """u for ``v`` the value that the :class:`xorladder` maps to the ``width``-bit u."""
    leaves = _xor_leaves(v)
    if len(leaves) < 2:
        return None
    for n, u in enumerate(leaves):
        if _xor_of(leaves[:n] + leaves[n + 1 :]) == _unladder(u, k, lo, hi, width):
            return u
    return None


def _clear_ladder(leaves: Sequence[Expr], width: Expr | None) -> Expr | None:
    """The xor of ``leaves`` with a :class:`xorladder` value and what it xors in replaced by the
    value the ladder acts on; None without such a pair."""
    for x in leaves:
        if isinstance(x, xorladder):
            v, k, lo, hi = x.args
            added = _unladder(x, k, lo, hi, width)
            if added in leaves:
                rest = list(leaves)
                rest.remove(x)
                rest.remove(added)
                return _xor_of([v, *rest])
    return None


def _clear_ladders(e: Expr, width: Expr | None) -> Expr:
    """``e`` with every :class:`xorladder` next to its inverse removed, on ``width``-bit values."""
    if width is None or not e.has(xorladder, xor):
        return e

    def rewrite(x: Expr) -> Expr:
        if isinstance(x, xorladder):
            v, k, lo, hi = x.args
            undone = _undo_ladder(v, k, lo, hi, width)
        else:
            undone = _clear_ladder(_xor_leaves(x), width)
        return x if undone is None else undone

    return e.replace(lambda x: isinstance(x, (xorladder, xor)), rewrite)


def _unladder(v: Expr, k: Expr, lo: Expr, hi: Expr, width: Expr | None) -> Expr:
    """What :class:`xorladder` xors into the ``width``-bit value it maps to v; nan when the sign of
    k is not known."""
    down = _reaches(-k, sympy.S.One)
    if not down and not _reaches(k, sympy.S.One):
        return sympy.nan
    size = -k if down else k
    ends = (expand(lo + size), lo) if down else (lo, expand(lo + size))
    return _window(v, *ends, expand(hi - lo - size), width)


def _linear_inverse(e: Expr, u: sympy.Symbol, width: Expr) -> Callable[[Expr], Expr] | None:
    """The inverse of ``u -> e`` on ``width``-bit values, for e built from u by
    :class:`xorladder`, by its inverse and by xors with values free of u; None otherwise."""
    if e == u:
        return lambda v: v
    if isinstance(e, xorladder):
        inside, k, lo, hi = e.args
        deeper = _linear_inverse(inside, u, width)
        signed = _reaches(k, sympy.S.One) or _reaches(-k, sympy.S.One)
        if deeper is None or not signed or not _reaches(width - hi, sympy.S.Zero):
            return None
        return lambda v: deeper(_xor_masks(v, _unladder(v, k, lo, hi, width)))
    if not isinstance(e, xor):
        return None
    leaves = _xor_leaves(e)
    fixed = [x for x in leaves if u not in x.free_symbols]
    mine = [x for x in leaves if u in x.free_symbols]
    if len(mine) == 1:
        single = _linear_inverse(mine[0], u, width)
        return None if single is None else lambda v: single(_xor_of([v, *fixed]))
    if len(mine) != 2 or u not in mine:
        return None
    moved = mine[1] if mine[0] == u else mine[0]
    spread = _copied_bit(moved, u, width)
    if spread is not None:
        return lambda v: xor(_xor_of([v, *fixed]), spread(_xor_of([v, *fixed])))
    c, moved = moved.as_independent(u, as_Add=False)
    c, scale = _without_powers(c)
    if not _zero_or_one(c):
        return None
    if scale == 1 and isinstance(moved, xor):
        return _controlled_ladder_inverse(c, moved, u, _xor_of(fixed), width)
    ends = _ladder_window(scale * moved, u, width)
    if ends is None:
        return None
    if c == 1:
        return lambda v: _ladder(_xor_of([v, *fixed]), *ends, width)

    def controlled(v: Expr) -> Expr:
        v = _xor_of([v, *fixed])
        return xor(v, c * xor(v, _ladder(v, *ends, width)))

    return controlled


def _controlled_ladder_inverse(
    c: Expr, moved: Expr, u: sympy.Symbol, fixed: Expr, width: Expr
) -> Callable[[Expr], Expr] | None:
    """The inverse of ``u -> u xor fixed xor c moved`` for ``moved = y xor xorladder(y)`` with
    ``y = u xor h``, h free of u."""
    leaves = _xor_leaves(moved)
    found = [n for n, x in enumerate(leaves) if isinstance(x, xorladder)]
    if len(found) != 1:
        return None
    n = found[0]
    y, k, lo, hi = leaves[n].args
    parts = _xor_leaves(y)
    h = _xor_of([v for v in parts if v != u])
    if (
        parts.count(u) != 1
        or u in h.free_symbols
        or _xor_of(leaves[:n] + leaves[n + 1 :]) != y
        or not (_reaches(k, sympy.S.One) or _reaches(-k, sympy.S.One))
        or not _reaches(width - hi, sympy.S.Zero)
    ):
        return None

    def back(v: Expr) -> Expr:
        z = _xor_of([v, fixed, h])
        return _xor_of([z, c * _unladder(z, k, lo, hi, width), h])

    return back


def _ladder_window(e: Expr, u: sympy.Symbol, width: Expr) -> tuple[Expr, Expr, Expr] | None:
    """``(k, lo, hi)`` of the :class:`xorladder` that inverts ``u -> u xor e`` on ``width``-bit
    values, ``e`` a :func:`_window` of u."""
    found = _window_of(e, u, width)
    if found is None:
        return None
    a, b, count = found
    k = expand(b - a)
    up = _reaches(k, sympy.S.One)
    if not up and not _reaches(-k, sympy.S.One):
        return None
    lo = a if up else b
    hi = expand(lo + count + (k if up else -k))
    return (k, lo, hi) if _reaches(width - hi, sympy.S.Zero) else None


def _without_powers(c: Expr) -> tuple[Expr, Expr]:
    """``(b, p)`` with ``c = b p`` and p the product of the powers of 2 in ``c``."""
    powers = [f for f in sympy.Mul.make_args(c) if _exponent(f) is not None]
    p = sympy.Mul(*powers)
    return sympy.cancel(c / p), p


def _zero_or_one(c: Expr) -> bool:
    """Whether ``c`` is known to be 0 or 1 over the running :func:`ranged` scope."""
    if c.is_Mul or isinstance(c, xor):
        return all(map(_zero_or_one, c.args))
    if c.is_Add:
        rest = expand(1 - c)
        return not rest.is_Add and _zero_or_one(rest)
    if c.is_Integer or isinstance(c, bit):
        return isinstance(c, bit) or int(c) in (0, 1)
    if isinstance(c, sympy.Mod):
        return bool(c.args[1] == 2)
    return (_RANGES.get() or {}).get(c) == (sympy.S.Zero, sympy.S.One)


def _unipotent(e: Expr, u: sympy.Symbol, width: Expr) -> bool:
    """Whether ``u -> e`` is one to one on ``width``-bit values: u xored with windows of u, all
    moved up or all moved down, each times a factor free of u that is 0 or 1."""
    leaves = _xor_leaves(e)
    if leaves.count(u) != 1:
        return False
    signs = set()
    for x in leaves:
        if x == u or u not in x.free_symbols:
            continue
        c, moved = x.as_independent(u, as_Add=False)
        c, scale = _without_powers(c)
        ends = _ladder_window(scale * moved, u, width) if _zero_or_one(c) else None
        if ends is None:
            return False
        signs.add(_reaches(ends[0], sympy.S.One))
    return len(signs) == 1


def _copied_bit(e: Expr, u: sympy.Symbol, width: Expr) -> Callable[[Expr], Expr] | None:
    """``v -> e`` at ``u = v`` for ``e`` a mask ``c (2^q - 2^p)`` times a bit of u, or times the
    parity of a :func:`_window` of u, that the mask leaves out."""
    for b in e.atoms(bit, sympy.Mod):
        m = expand(e / b)
        if u in m.free_symbols:
            continue
        masked = _as_mask(m)
        if masked is None:
            return None
        if isinstance(b, bit):
            a, count = b.args[1], sympy.S.One
            if b.args[0] != u:
                return None
        elif b.args[1] == 2 and isinstance(b.args[0], pop):
            found = _window_of(b.args[0].args[0], u, width)
            if found is None or found[1] != 0:
                return None
            a, _, count = found
        else:
            return None
        _, p, q = masked
        if not (_reaches(p - a - count, sympy.S.Zero) or _reaches(a - q, sympy.S.Zero)):
            return None
        return lambda v: (
            m
            * (
                _bit_of(v, a, width)
                if count == 1
                else sympy.Mod(pop(_window(v, a, sympy.S.Zero, count, width)), 2)
            )
        )
    return None


def _window_of(e: Expr, u: sympy.Symbol, width: Expr) -> tuple[Expr, Expr, Expr] | None:
    """``(a, b, count)`` for ``e`` the :func:`_window` of ``u``."""
    b: Expr = sympy.S.Zero
    core: Expr = sympy.S.One
    for f in sympy.Mul.make_args(e):
        p = _exponent(f) if u not in f.free_symbols else None
        if p is None:
            core *= f
        else:
            b += p
    count = None
    if isinstance(core, sympy.Mod):
        count = _exponent(core.args[1])
        if count is None:
            return None
        core = core.args[0]
        p = _exponent(sympy.cancel(core / u))
        if p is not None:
            b, count, core = b + p, expand(count - p), u
    a: Expr = sympy.S.Zero
    if isinstance(core, sympy.floor):
        p = _exponent(sympy.powsimp(u / core.args[0]))
        if p is None:
            return None
        a, core = p, u
    if core != u:
        return None
    count = expand(width - a) if count is None else count
    return a, expand(b), count


def _bit_of(v: Expr, s: Expr, width: Expr | None) -> Expr:
    """Bit s of the ``width``-bit ``v``."""
    if s == 0 and same(width, 1):
        return v
    masked = _as_mask(v)
    if masked is not None:
        c, p, q = masked
        if _reaches(s - p, sympy.S.Zero) and _reaches(q - s, sympy.S.One):
            return c
        if _reaches(p - s, sympy.S.One) or _reaches(s - q, sympy.S.Zero):
            return sympy.S.Zero
    return bit(v, s)


def _split_ladder(
    k: int, flips: Sequence[_Flip], lo: Expr, hi: Expr
) -> tuple[_Flip | None, list[_Flip]]:
    """The flip of register k that reads bits it flipped before and moves in step with them, and
    the terms it stands for, equal but for the constant bits that multiply them; no flip where
    those terms have no common form."""
    carry = [
        f
        for f in flips
        if f.moving is not None
        and f.moving[0] == k
        and not _untouched(f.moving[1:], (f.t, f.dt), lo, hi)
    ]
    if not carry:
        return None, []
    f = carry[0]
    _, a, s = cast("tuple[int, Expr, int]", f.moving)
    alike = all((g.t, g.dt, g.moving) == (f.t, f.dt, f.moving) for g in carry)
    if not alike or s != f.dt or not _reaches(s * (f.t - a), sympy.S.One):
        return None, carry
    return f, carry


@dataclass
class _FlipPlan:
    """The closed form of the flips of one register: those ``inside`` are xored in before the
    ladder ``(k, low, high)``, taken where the products of bits in ``control`` add up to an odd
    number, those ``outside`` after it."""

    inside: list[_Flip]
    outside: list[_Flip]
    ladder: tuple[Expr, Expr, Expr] | None
    control: list[tuple[tuple[int, Expr], ...]] = field(default_factory=list)


def _plan_flips(
    flips: dict[int, list[_Flip]], bits: Sequence[Expr | None], lo: Expr, hi: Expr
) -> dict[int, _FlipPlan]:
    """The plan of each register for j over ``lo..hi``; raises unless every bit is read before
    any flip reaches it, or is carried by the only ladder of its register."""
    out = {}
    for k, mine in flips.items():
        chain, carry = _split_ladder(k, mine, lo, hi)
        if carry and chain is None:
            raise PathSumError(
                f"register {k} reads bits it changed earlier in the loop, with no closed form"
            )
        plan = _FlipPlan([], [], None)
        for f in mine:
            reads = [(r, (s, 0)) for r, s in f.consts]
            if f.moving is not None and f not in carry:
                reads.append((f.moving[0], f.moving[1:]))
            for r, at in reads:
                if any(not _untouched(at, (g.t, g.dt), lo, hi) for g in flips.get(r, ())):
                    raise PathSumError(
                        f"register {k} reads bits of register {r} the loop changed earlier"
                    )
            if chain is None:
                plan.inside.append(f)
        if chain is not None:
            _, a, s = cast("tuple[int, Expr, int]", chain.moving)
            for f in mine:
                if f in carry:
                    continue
                if _untouched((a, s), (f.t, f.dt), lo, hi):
                    plan.outside.append(f)
                elif f.dt == s and _reaches(s * (f.t - a), sympy.S.One):
                    plan.inside.append(f)
                else:
                    raise PathSumError(
                        f"register {k} reads bits it changed earlier in the loop, with no "
                        "closed form"
                    )
            (a0, a1), (t0, t1) = _span_of(a, s, lo, hi), _span_of(chain.t, s, lo, hi)
            low, high = (a0, t1) if s == 1 else (t0, a1)
            high = expand(high + 1)
            if _reaches(high - cast(Expr, bits[k]), sympy.S.Zero):
                high = cast(Expr, bits[k])
            plan.ladder = expand(chain.t - a), low, high
            plan.control = [f.consts for f in carry]
        for f in mine:
            if f.moving is not None and f.dt and f.dt != f.moving[2]:
                raise PathSumError(f"register {k} takes bits in reversed order in the loop")
        out[k] = plan
    return out


def _misfit(
    flips: dict[int, list[_Flip]],
    bits: Sequence[Expr | None],
    j: sympy.Symbol,
    lo: Expr,
    hi: Expr,
) -> str | None:
    """The first bit flipped or read for j over ``lo..hi`` that is not known to lie in its
    register, in words; None without one."""
    for k, mine in flips.items():
        size = cast(Expr, bits[k])
        for f in mine:
            places = [("flips", k, f.t, f.dt), *(("reads", r, s, 0) for r, s in f.consts)]
            if f.moving is not None:
                places.append(("reads", *f.moving))
            for verb, r, a, s in places:
                low, high = _span_of(a, s, lo, hi)
                place = f"the loop {verb} bit {expand(a + s * j)} of register {r}"
                if not _reaches(low, sympy.S.Zero):
                    at = f", bit {low} at {j} = {lo if s >= 0 else hi}" if s else ""
                    return f"{place}{at}; it is not known to be at least 0"
                if verb == "flips" and not _reaches(size - high, sympy.S.One):
                    at = f", bit {high} at {j} = {hi if s >= 0 else lo}" if s else ""
                    return f"{place}{at}; it is not known to be below the {size} bits it has"
    return None


def _odd(values: Sequence[Expr]) -> Expr:
    """The parity of the sum of ``values``, each 0 or 1."""
    if len(values) == 2 and sympy.S.One in values:
        return expand(1 - next((v for v in values if v != 1), sympy.S.One))
    return _xor_of(values)


def _flipped(
    f: _Flip, kets: Sequence[Expr], bits: Sequence[Expr | None], lo: Expr, hi: Expr
) -> Expr:
    """The xor of the flips ``f`` over ``j = lo..hi`` with the registers at ``kets``."""
    count = expand(hi - lo + 1)
    low, high = _span_of(f.t, f.dt, lo, hi)
    c = sympy.Mul(*(_bit_of(kets[r], s, bits[r]) for r, s in f.consts))
    if f.moving is None:
        return c * (2 ** expand(high + 1) - 2**low if f.dt else sympy.Mod(count, 2) * 2**low)
    r, a, s = f.moving
    start = _span_of(a, s, lo, hi)[0]
    if f.dt:
        return c * _window(kets[r], start, low, count, bits[r])
    return c * 2**low * sympy.Mod(pop(_window(kets[r], start, sympy.S.Zero, count, bits[r])), 2)


def _flips_of(reader: _BitReader, k: int, w: Expr, j: sympy.Symbol) -> list[_Flip] | None:
    """The bit flips that take register k to ``w``; None outside that form."""
    if same(reader.bits[k], 1):
        value = reader.bit_value(w)
        own = frozenset({(k, sympy.S.Zero)})
        if value is None or own not in value:
            return None
        rest = [m for m in value if m != own]
        return _flips([(sympy.S.Zero, rest)] if rest else [], j)
    word = reader.word(w)
    return None if word is None or word.whole != [k] else _flips(word.entries, j)


def fold(
    cur: State,
    step: State,
    probes: Sequence[sympy.Symbol],
    j: sympy.Symbol,
    lo: Expr,
    hi: Expr,
    inner: bool = False,
) -> State:
    """``cur`` after ``step`` for ``j = lo..hi``; ``step`` is one iteration on the probe basis
    state ``|probes>``. Registers must stay fixed, update as ``y -> y G(j) mod M``, or have
    bits flipped by products of register bits at places ``a``, ``a + j`` or ``a - j``;
    ``inner`` marks a part of a range already checked."""
    if step.bra or len(step.terms) != 1 or step.terms[0].bound or not _same_layout(cur, step):
        raise PathSumError("a symbolic loop step must map basis states to basis states")
    t = step.terms[0]
    bits = [_qubit_count(w, d) for w, d in zip(cur.widths, cur.dims, strict=True)]
    reader = _BitReader(probes, bits)
    updates: dict[int, tuple[Expr, Expr, bool]] = {}
    flips: dict[int, list[_Flip]] = {}
    for k, (u, w) in enumerate(zip(probes, t.kets, strict=True)):
        w = inline(w)
        if w == u:
            continue
        found = _flips_of(reader, k, w, j)
        if found is not None:
            if found:
                flips[k] = found
            continue
        size = None if cur.widths[k] is None else cur.levels(k)
        product = _multiplicative(w, u, size)
        if product is None:
            raise PathSumError(
                f"register {k} does not update as y -> y*G mod M or by bit flips "
                "y -> y xor h*2^j or bit(y, j)*2^(j+k) in the loop"
            )
        updates[k] = product
    moving = {probes[k] for k in (*updates, *flips)}
    scaled = {probes[k] for k in updates}
    if any(g.free_symbols & moving for g, _, _ in updates.values()) or any(
        probes[r] in scaled
        for fs in flips.values()
        for f in fs
        for r in (*(r for r, _ in f.consts), *((f.moving[0],) if f.moving else ()))
    ):
        raise PathSumError("loop updates of different registers depend on each other")
    amp = inline(t.amp)
    if amp.free_symbols & moving:
        raise PathSumError("the loop phase depends on a register the loop changes")
    if (updates or amp != 1 or any(f.moving is None for fs in flips.values() for f in fs)) and not (
        inner or _reaches(expand(hi - lo + 1), sympy.S.Zero)
    ):
        raise PathSumError(
            f"the range {lo}..={hi} may have a negative length; bound its symbols with assume"
        )
    plans = _plan_flips(flips, bits, lo, hi)
    outside = None if inner else _misfit(flips, bits, j, lo, hi)
    if outside is not None:
        raise PathSumError(outside)
    terms = []
    for term in cur.terms:
        fixed = {
            probes[k]: v for k, v in enumerate(term.kets) if k not in updates and k not in flips
        }
        kets = list(term.kets)
        with ranged({b.symbol: (b.lo, b.hi) for b in term.bound}):
            for k, plan in plans.items():
                for f in plan.inside:
                    kets[k] = _xor_masks(kets[k], _flipped(f, term.kets, bits, lo, hi))
                if plan.ladder is not None:
                    c = _odd(
                        [
                            sympy.Mul(*(_bit_of(term.kets[r], s, bits[r]) for r, s in consts))
                            for consts in plan.control
                        ]
                    )
                    done = _ladder(kets[k], *plan.ladder, bits[k])
                    kets[k] = done if c == 1 else xor(kets[k], c * xor(kets[k], done))
                for f in plan.outside:
                    kets[k] = _xor_masks(kets[k], _flipped(f, term.kets, bits, lo, hi))
        for k, (g, modulus, guarded) in updates.items():
            below = _below(term.kets[k], modulus) or _no_less(modulus, cur.levels(k))
            if not (below or guarded):
                raise PathSumError(f"register {k} is not known to start below {modulus}")
            product = _product_mod(g.xreplace(fixed), j, lo, hi, modulus)
            if same(product, 1) or same(product, modulus + 1):
                continue
            kets[k] = sympy.Mod(term.kets[k] * product, modulus)
            if not below:
                kets[k] = sympy.Piecewise(
                    (kets[k], sympy.StrictLessThan(term.kets[k], modulus)), (term.kets[k], True)
                )
        total = _loop_phase(amp.xreplace(fixed), j, lo, hi) if amp != 1 else 1
        terms.append(Term(term.amp * total, term.bound, tuple(kets)))
    return _with(cur, terms=terms)
