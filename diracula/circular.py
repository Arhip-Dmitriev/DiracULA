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

"""Canonical form of polynomials in sines, cosines, phases and square roots.

An expression is read as a sum of ``c sqrt(m) e^(iA)``: A a sum of rational multiples of
symbols or numbers, m a squarefree integer, and c in the field of the N-th roots of unity,
held as a rational vector over the powers of ``z = e^(2 pi i/N)`` below the degree of the
cyclotomic polynomial. A rational multiple of pi in an angle, i, and the square roots the
field contains go into c, so equal numbers have equal vectors. :func:`canonical` writes the
sum back as real and imaginary parts in cosines and sines, each number over the smallest
field that holds it.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Iterable, Iterator, Sequence
from functools import lru_cache
from typing import Any, TypeAlias

import sympy  # type: ignore[import-untyped]  # sympy ships no py.typed marker
from sympy.polys.euclidtools import dup_invert  # type: ignore[import-untyped]

Expr: TypeAlias = sympy.Expr
Angle: TypeAlias = "tuple[tuple[Expr, Any], ...]"
Vector: TypeAlias = "list[Any]"
Value: TypeAlias = "dict[tuple[Angle, int], Vector]"

QQ = sympy.QQ
_MAX_DEGREE = 400
_HEAVY = 400
_MIDDLE = 100
_SHIFTED = 40
_LONG = 8
_SIGNS = 4
_KEPT = 256


class _OutsideError(Exception):
    """An expression with a part that is no polynomial in sines, phases and square roots."""


@lru_cache(maxsize=64)
def _cyclotomic(n: int) -> tuple[int, ...]:
    """The coefficients of the n-th cyclotomic polynomial, constant term first."""
    x = sympy.Symbol("x")
    poly = sympy.Poly(sympy.cyclotomic_poly(n, x), x)
    return tuple(int(c) for c in reversed(poly.all_coeffs()))


@lru_cache(maxsize=64)
def _low(n: int) -> list[tuple[int, int]]:
    """``(k, c)`` per nonzero coefficient below the leading one of the n-th cyclotomic
    polynomial."""
    return [(k, c) for k, c in enumerate(_cyclotomic(n)[:-1]) if c]


@lru_cache(maxsize=1)
def _radicals() -> tuple[tuple[Expr, Expr, int, int], ...]:
    """``(a, b, j, M)`` rows with ``a + b = cos(pi j/M)^2``, a rational and b a rational multiple
    of a square root."""
    out = []
    for m in (8, 10, 12):
        for j in range(1, m // 2):
            square = sympy.expand((1 + sympy.cos(2 * sympy.pi * j / m)) / 2)
            if not square.is_Rational:
                out.append((*_quadratic(square), j, m))
    return tuple(out)


def _quadratic(e: Expr) -> tuple[Expr, Expr]:
    """``(a, b sqrt(c))`` of ``a + b sqrt(c)``; raises outside that form."""
    a, rest = sympy.expand(e).as_coeff_Add()
    root = rest.as_coeff_Mul()[1]
    if not (root.is_Pow and root.base.is_Integer and root.exp == sympy.S.Half):
        raise _OutsideError
    return a, rest


def _nested(r: Expr) -> tuple[Expr, int, int]:
    """``(q, j, M)`` with ``sqrt(r) = sqrt(q) cos(pi j/M)``, q rational."""
    a, rest = _quadratic(r)
    for u, v, j, m in _radicals():
        ratio = a / u
        if ratio.is_positive and ratio * v == rest:
            return ratio, j, m
    raise _OutsideError


@lru_cache(maxsize=4096)
def _rank(core: Expr) -> Any:
    return sympy.default_sort_key(core)


def _order(part: tuple[Expr, Any]) -> Any:
    """The place of one summand of an angle."""
    return _rank(part[0])


def _split_angle(e: Expr) -> tuple[Angle, Any]:
    """``(A, q)`` for the angle ``e = A + 2 pi q``."""
    turn = QQ(0)
    parts: dict[Expr, Any] = {}
    for t in sympy.Add.make_args(sympy.expand(e)):
        c, core = t.as_coeff_Mul()
        if not c.is_Rational or core.has(sympy.I) or core.has(sympy.Function, sympy.Integral):
            raise _OutsideError
        if core == sympy.pi:
            turn += QQ(int(c.p), 2 * int(c.q))
        else:
            parts[core] = parts.get(core, QQ(0)) + QQ(int(c.p), int(c.q))
    kept = [(k, v) for k, v in parts.items() if v]
    return tuple(sorted(kept, key=_order)), turn


@lru_cache(maxsize=4096)
def _root_order(e: Expr) -> int:
    """An N whose field holds the roots of unity the atom ``e`` needs."""
    if isinstance(e, (sympy.sin, sympy.cos)):
        return int(_split_angle(e.args[0])[1].denominator)
    if isinstance(e, sympy.exp):
        return int(_split_angle(e.args[0] / sympy.I)[1].denominator)
    if e.is_Pow and e.exp.is_Rational and not e.exp.is_integer:
        if e.base == -1:
            return 2 * int(e.exp.q)
        if e.base.is_Rational and e.base > 0:
            if e.exp.q != 2:
                raise _OutsideError
            return 1
        if e.base.is_Add and e.exp.q == 2:
            return 2 * _nested(e.base if e.base.is_positive else -e.base)[2]
        raise _OutsideError
    return 1


class Field:
    """Arithmetic of the values read from ``exprs``."""

    def __init__(self, exprs: Iterable[Expr]) -> None:
        orders = {4}
        for x in _parts(exprs):
            if x in _READ:
                orders.add(_READ[x][0])
            elif isinstance(x, (sympy.sin, sympy.cos, sympy.exp, sympy.Pow)):
                orders.add(_root_order(x))
        self.n = math.lcm(*orders)
        poly = _cyclotomic(self.n) if self.n <= 8 * _MAX_DEGREE else ()
        self.degree = len(poly) - 1
        if not 0 < self.degree <= _MAX_DEGREE:
            raise _OutsideError
        self.low = _low(self.n)
        self.atoms: dict[Expr, Value] = {}

    def reduced(self, v: Vector) -> Vector:
        """The sum of ``v[k] z^k`` over the powers of z below the degree."""
        n, d = self.n, self.degree
        for k in range(len(v) - 1, n - 1, -1):
            if v[k]:
                v[k - n] += v[k]
        del v[n:]
        for k in range(len(v) - 1, d - 1, -1):
            c = v[k]
            if c:
                for i, x in self.low:
                    v[k - d + i] -= c * x
        del v[d:]
        return v + [QQ(0)] * (d - len(v))

    def root(self, turn: Any, c: Any = 1) -> Vector:
        """``c e^(2 pi i turn)``."""
        k = turn * self.n
        v = [QQ(0)] * self.n
        v[int(k) % self.n] = QQ(c)
        return self.reduced(v)

    def number(self, c: Any) -> Value:
        """The rational number ``c``."""
        return {((), 1): self.root(QQ(0), c)} if c else {}

    @staticmethod
    def add(parts: Iterable[Value]) -> Value:
        """The sum of ``parts``."""
        out: Value = {}
        for p in parts:
            for key, v in p.items():
                old = out.get(key)
                out[key] = v if old is None else [a + b for a, b in zip(old, v, strict=True)]
        return {k: v for k, v in out.items() if any(v)}

    def times(self, a: Vector, b: Vector) -> Vector:
        """The product of two field elements."""
        right = [(j, y) for j, y in enumerate(b) if y]
        out = [QQ(0)] * (2 * self.degree - 1)
        for i, x in enumerate(a):
            if x:
                for j, y in right:
                    out[i + j] += x * y
        return self.reduced(out)

    def mul(self, a: Value, b: Value) -> Value:
        """The product of two values."""
        out: Value = {}
        for (p, m), x in a.items():
            for (q, n), y in b.items():
                g = math.gcd(m, n)
                v = self.times(x, y)
                if g > 1:
                    v = [c * g for c in v]
                key = _join_angles(p, q), m * n // (g * g)
                old = out.get(key)
                out[key] = v if old is None else [s + t for s, t in zip(old, v, strict=True)]
        return {k: v for k, v in out.items() if any(v)}

    def power(self, a: Value, n: int) -> Value:
        """``a**n`` for ``n >= 0``."""
        out = self.number(1)
        while n:
            if n & 1:
                out = self.mul(out, a)
            n >>= 1
            if n:
                a = self.mul(a, a)
        return out

    def conj(self, a: Value) -> Value:
        """The complex conjugate of ``a``, its angles real."""
        return {
            (tuple((x, -c) for x, c in angle), m): self.flipped(v) for (angle, m), v in a.items()
        }

    def flipped(self, v: Vector) -> Vector:
        """The complex conjugate of a field element."""
        out = [QQ(0)] * self.n
        for k, c in enumerate(v):
            out[-k % self.n] += c
        return self.reduced(out)

    def lifted(self, n: int, a: Value) -> Value:
        """The value ``a`` of a field of order ``n``, a divisor of this order."""
        step = self.n // n
        if step == 1:
            return a
        out = {}
        for key, v in a.items():
            wide = [QQ(0)] * self.n
            wide[: step * len(v) : step] = v
            out[key] = self.reduced(wide)
        return out

    def inverse(self, a: Value) -> Value:
        """``1/a`` for a nonzero number ``a`` with one square root outside the field."""
        if len(a) != 1:
            raise _OutsideError
        (((angle, m), v),) = a.items()
        if angle:
            raise _OutsideError
        dense = [c / 1 for c in reversed(v)]
        while not dense[0]:
            del dense[0]
        modulus = [QQ(c) for c in reversed(_cyclotomic(self.n))]
        out = list(reversed(dup_invert(dense, modulus, QQ)))
        return {((), m): [c / m for c in out + [QQ(0)] * (self.degree - len(out))]}

    def polar(self, a: Value) -> Expr | None:
        """``c sqrt(m) e^(2 pi i q)``, c and q rational, for a number of that form."""
        if len(a) != 1:
            return None
        (((angle, m), v),) = a.items()
        if angle:
            return None
        for k in range(self.n):
            w = self.times(v, self.root(QQ(-k, self.n)))
            if not any(w[1:]) and w[0] > 0:
                turn = sympy.Rational(k if 2 * k <= self.n else k - self.n, self.n)
                scale = sympy.Rational(int(w[0].numerator), int(w[0].denominator))
                return scale * sympy.sqrt(m) * sympy.exp(2 * sympy.pi * sympy.I * turn)
        return None

    def read(self, e: Expr) -> Value:
        """The value of ``e``; raises outside the form."""
        if e.is_Rational:
            return self.number(QQ(int(e.p), int(e.q)))
        if e.is_Add:
            known = _READ.get(e)
            return self.add(map(self.read, e.args)) if known is None else self.lifted(*known)
        if e.is_Mul:
            out = self.number(1)
            for f in sorted(map(self.read, e.args), key=len):
                out = self.mul(out, f)
            return out
        if e.is_Pow and e.exp.is_Integer and e.exp > 0:
            return self.power(self.read(e.base), int(e.exp))
        if e not in self.atoms:
            self.atoms[e] = self.atom(e)
        return self.atoms[e]

    def atom(self, e: Expr) -> Value:
        """The value of a sine, cosine, phase, square root or i."""
        if e is sympy.I:
            return {((), 1): self.root(QQ(1, 4))}
        if isinstance(e, sympy.exp):
            angle, turn = _split_angle(e.args[0] / sympy.I)
            return {(angle, 1): self.root(turn)}
        if isinstance(e, (sympy.sin, sympy.cos)):
            angle, turn = _split_angle(e.args[0])
            back = tuple((x, -c) for x, c in angle)
            if isinstance(e, sympy.cos):
                ends = self.root(turn, QQ(1, 2)), self.root(-turn, QQ(1, 2))
            else:
                quarter = QQ(1, 4)
                ends = self.root(turn - quarter, QQ(1, 2)), self.root(quarter - turn, QQ(1, 2))
            return self.add([{(angle, 1): ends[0]}, {(back, 1): ends[1]}])
        if e.is_Pow and e.exp.is_Rational:
            if e.base == -1:
                return {((), 1): self.root(QQ(int(e.exp.p), 2 * int(e.exp.q)))}
            whole, half = divmod(e.exp, 1)
            if e.base.is_Rational and e.base > 0 and half in (0, sympy.S.Half):
                scale = e.base**whole
                out = self.number(QQ(int(scale.p), int(scale.q)))
                return self.mul(out, self.square_root(e.base)) if half else out
            if e.base.is_Add and half == sympy.S.Half and whole >= 0:
                sign = 1 if e.base.is_positive else -1
                ratio, j, m = _nested(sign * e.base)
                cosine: list[Value] = [
                    {((), 1): self.root(QQ(s * j, 2 * m), QQ(1, 2))} for s in (1, -1)
                ]
                root = self.mul(self.square_root(ratio), self.add(cosine))
                if sign < 0:
                    root = self.mul(root, self.read(sympy.I))
                return self.mul(root, self.power(self.read(e.base), int(whole)))
        raise _OutsideError

    def square_root(self, q: Expr) -> Value:
        """``sqrt(q)`` for a rational ``q > 0``."""
        out = self.number(QQ(1, int(q.q)))
        rest = 1
        for p, k in sympy.factorint(int(q.p) * int(q.q)).items():
            out = self.mul(out, self.number(QQ(int(p) ** (k // 2))))
            if k % 2:
                inside = self.prime_root(int(p))
                if inside is None:
                    rest *= int(p)
                else:
                    out = self.mul(out, {((), 1): inside})
        return self.mul(out, {((), rest): self.root(QQ(0))})

    def prime_root(self, p: int) -> Vector | None:
        """``sqrt(p)`` for a prime p when the field holds it, by the quadratic Gauss sum."""
        if self.n % (8 if p == 2 else p):
            return None
        v = [QQ(0)] * self.n
        if p == 2:
            for k in (1, -1):
                v[k * self.n // 8 % self.n] += 1
            return self.reduced(v)
        turn = 0 if p % 4 == 1 else -self.n // 4
        for k in range(p):
            v[(k * k * self.n // p + turn) % self.n] += 1
        return self.reduced(v)

    # writing back

    def keep(self, e: Expr, a: Value) -> Expr:
        """``e``, a long sum recorded with its value ``a``."""
        if long(e):
            if len(_READ) >= _KEPT:
                _READ.clear()
            _READ[e] = self.n, a
        return e

    def write(self, a: Value) -> Expr:
        """``a`` in cosines and sines of its angles."""
        numbers: dict[Angle, dict[int, Vector]] = {}
        for (angle, m), v in a.items():
            numbers.setdefault(angle, {})[m] = v
        out = []
        for angle in list(numbers):
            if angle not in numbers:
                continue
            plus = numbers.pop(angle)
            if not angle:
                out.append(self.write_number(plus))
                continue
            back = tuple((x, -c) for x, c in angle)
            minus = numbers.pop(back, {})
            if angle[0][1] < 0:
                angle, plus, minus = back, minus, plus
            theta = sympy.Add(
                *(sympy.Rational(int(c.numerator), int(c.denominator)) * x for x, c in angle)
            )
            even: dict[int, Vector] = {}
            odd: dict[int, Vector] = {}
            i = self.root(QQ(1, 4))
            zero = [QQ(0)] * self.degree
            for m in sorted({*plus, *minus}):
                x, y = plus.get(m, zero), minus.get(m, zero)
                even[m] = [s + t for s, t in zip(x, y, strict=True)]
                odd[m] = self.times(i, [s - t for s, t in zip(x, y, strict=True)])
            out.append(_spread(self.write_number(even), sympy.cos(theta)))
            out.append(_spread(self.write_number(odd), sympy.sin(theta)))
        return sympy.Add(*out)

    def write_number(self, parts: dict[int, Vector]) -> Expr:
        """``sum_m sqrt(m) parts[m]`` as a real and an imaginary part."""
        out = []
        for m, v in sorted(parts.items()):
            if not any(v):
                continue
            conj = self.flipped(v)
            real = [(s + t) / 2 for s, t in zip(v, conj, strict=True)]
            imag = self.times(
                self.root(QQ(3, 4)), [(s - t) / 2 for s, t in zip(v, conj, strict=True)]
            )
            root = sympy.sqrt(m)
            out.append(_spread(self.write_real(real), root))
            out.append(_spread(self.write_real(imag), sympy.I * root))
        return sympy.Add(*out)

    def write_real(self, v: Vector) -> Expr:
        """A real field element as a combination of the first cosines ``cos(2 pi k/n)``, n the
        least order whose field holds it."""
        if not any(v):
            return sympy.S.Zero
        return _write_real(tuple(v), self.n)


@lru_cache(maxsize=4096)
def _write_real(v: tuple[Any, ...], n: int) -> Expr:
    """:meth:`Field.write_real` of an element of the n-th field."""
    x = list(v)
    for p in sorted(map(int, sympy.primefactors(n)), reverse=True):
        while n % p == 0:
            smaller = _descend(x, n, p)
            if smaller is None:
                break
            n, x = n // p, smaller
    return sympy.Add(
        *(
            sympy.Rational(int(c.numerator), int(c.denominator))
            * sympy.cos(sympy.Rational(2 * k, n) * sympy.pi)
            for k, c in enumerate(_cosines(x, n))
            if c
        )
    )


def _join_angles(a: Angle, b: Angle) -> Angle:
    if not a or not b:
        return a or b
    parts = dict(a)
    for x, c in b:
        parts[x] = parts.get(x, QQ(0)) + c
    kept = [(k, v) for k, v in parts.items() if v]
    return tuple(sorted(kept, key=_order))


def _spread(total: Expr, factor: Expr) -> Expr:
    """``total * factor`` with the sum ``total`` multiplied out."""
    return sympy.Add(*(t * factor for t in sympy.Add.make_args(total)))


def _reduce(v: Vector, n: int) -> Vector:
    """``sum_k v[k] z^k``, z a primitive n-th root of unity, over the powers below the degree."""
    low = _low(n)
    d = len(_cyclotomic(n)) - 1
    v = v + [QQ(0)] * (d - len(v))
    for k in range(len(v) - 1, d - 1, -1):
        c = v[k]
        if c:
            for i, x in low:
                v[k - d + i] -= c * x
    return v[:d]


def _descend(v: Vector, n: int, p: int) -> Vector | None:
    """The reduced element ``v`` of the n-th field over the (n/p)-th field; None when it lies
    outside, by comparison with its mean over the automorphisms that fix the smaller field."""
    small = n // p
    mean = [QQ(0)] * small
    if small % p == 0:
        for k, c in enumerate(v):
            if c and k % p == 0:
                mean[k // p] += c
    else:
        inverse = pow(p, -1, small) if small > 1 else 0
        for k, c in enumerate(v):
            if c:
                mean[k * inverse % small] += c if k % p == 0 else -c / (p - 1)
    lifted = [QQ(0)] * n
    for k, c in enumerate(mean):
        lifted[k * p] += c
    if _reduce(lifted, n) != v:
        return None
    return _reduce(mean, small)


def _cosines(v: Vector, n: int) -> Vector:
    """The coefficients of the real element ``v`` of the n-th field over ``cos(2 pi k/n)`` for
    k below half the degree."""
    poly = _cyclotomic(n)
    d = len(poly) - 1
    if d == 1:
        return [v[0]]
    h = d // 2
    out = [QQ(0)] * (n // 2 + h + 1)
    for k, c in enumerate(v):
        out[min(k, n - k)] += c
    for k in range(len(out) - 1, h - 1, -1):
        c, out[k] = out[k], QQ(0)
        if not c:
            continue
        shift = k - h
        if shift == 0:
            c = c / 2
        for i in range(d + 1):
            at = abs(shift + i - h)
            if at != k:
                out[at] -= c * poly[i]
    return out[:h]


def _parts(exprs: Iterable[Expr]) -> Iterator[Expr]:
    """The distinct subexpressions of ``exprs``, those inside a member of ``_READ`` left out."""
    stack, seen = list(exprs), set()
    while stack:
        x = stack.pop()
        if x not in seen:
            seen.add(x)
            yield x
            if x not in _READ:
                stack.extend(x.args)


def heavy(*exprs: Expr, limit: int = _HEAVY) -> bool:
    """Whether ``exprs`` have more than ``limit`` nodes together."""
    stack, count = list(exprs), 0
    while stack:
        x = stack.pop()
        count += 1
        if count > limit:
            return True
        stack.extend(x.args)
    return False


def long(e: Expr) -> bool:
    """Whether ``e`` is a sum of at least ``_LONG`` terms."""
    return bool(e.is_Add and len(e.args) >= _LONG)


def knotty(e: Expr) -> bool:
    """Whether ``e`` holds a square root of a sum, a sine or cosine of a number, or a sine or
    cosine among more than ``_MIDDLE`` nodes, ``_SHIFTED`` when some angle is a sum."""
    if any(x.base.is_Add and not x.exp.is_integer for x in e.atoms(sympy.Pow)):
        return True
    waves = e.atoms(sympy.sin, sympy.cos)
    if any(x.args[0].is_number for x in waves):
        return True
    shifted = any(x.args[0].is_Add for x in waves)
    return bool(waves) and heavy(e, limit=_SHIFTED if shifted else _MIDDLE)


def tangled(e: Expr) -> bool:
    """Whether a product or power in ``e`` holds a sum of at least ``_LONG`` terms."""
    stack = [e]
    while stack:
        x = stack.pop()
        if (x.is_Mul or x.is_Pow) and any(map(long, x.args)):
            return True
        stack.extend(x.args)
    return False


def nodes(e: Expr) -> int:
    """The number of nodes of ``e``."""
    return 1 + sum(map(nodes, e.args))


def fits(e: Expr) -> bool:
    """Whether every part of ``e`` is a number, a sum, a product, a rational power, a sine, a
    cosine, an exponential or, next to one of these three, a sign ``(-1)^m``."""
    stack = [e]
    wave = sign = False
    while stack:
        x = stack.pop()
        if x in _READ:
            wave = True
        elif x.is_Add or x.is_Mul or (x.is_Pow and x.exp.is_Rational):
            stack.extend(x.args if not x.is_Pow else x.args[:1])
        elif isinstance(x, (sympy.sin, sympy.cos, sympy.exp)):
            wave = True
        elif _is_sign(x):
            sign = True
        elif not (x.is_Rational or x is sympy.I):
            return False
    return wave or not sign


def _is_sign(e: Expr) -> bool:
    return bool(e.is_Pow and e.base == -1 and e.exp.is_integer and not e.exp.is_number)


def signs(e: Expr) -> list[Expr]:
    """The factors ``(-1)^m`` of ``e``, m not a number."""
    return [x for x in _parts([e]) if _is_sign(x)]


def _split_signs(e: Expr) -> Expr | None:
    """:func:`canonical` of ``e`` as a sum over the products of its signs ``(-1)^x``, each
    coefficient the mean of ``e`` times the product over the values 1 and -1 of the signs."""
    marks: dict[Expr, sympy.Dummy] = {}
    mapping = {}
    for x in signs(e):
        value = sympy.S.One
        for t in sympy.Add.make_args(sympy.expand(x.exp)):
            c, core = t.as_coeff_Mul()
            if not c.is_Integer or not (core == 1 or core.is_integer):
                return None
            if int(c) % 2:
                value *= -1 if core == 1 else marks.setdefault(core, sympy.Dummy("s"))
        mapping[x] = value
    cores = sorted(marks, key=sympy.default_sort_key)
    if len(cores) > _SIGNS:
        return None
    e = e.xreplace(mapping)
    points = list(itertools.product((1, -1), repeat=len(cores)))
    at = [
        e.xreplace({marks[c]: sympy.Integer(v) for c, v in zip(cores, p, strict=True)})
        for p in points
    ]
    out = []
    for chosen in itertools.product((0, 1), repeat=len(cores)):
        weights = [math.prod(v for v, k in zip(p, chosen, strict=True) if k) for p in points]
        part = canonical(sympy.Add(*(w * x for w, x in zip(weights, at, strict=True))) / len(at))
        if part is None:
            return None
        factor = sympy.Mul(*((-1) ** c for c, k in zip(cores, chosen, strict=True) if k))
        out.append(_spread(part, factor))
    return sympy.Add(*out)


def _evaluate(exprs: Sequence[Expr], build: Callable[[Field], Value]) -> Expr | None:
    try:
        field = Field(exprs)
        value = build(field)
        return field.keep(field.write(value), value)
    except _OutsideError:
        return None


_CANONICAL: dict[Expr, Expr | None] = {}
_READ: dict[Expr, tuple[int, Value]] = {}


def canonical(e: Expr) -> Expr | None:
    """The canonical form of ``e``; None when ``e`` is no polynomial in sines, cosines, phases
    and square roots."""
    if e not in _CANONICAL:
        if len(_CANONICAL) > 4096:
            _CANONICAL.clear()
        if not fits(e):
            out = None
        elif signs(e):
            out = _split_signs(e)
        else:
            out = _evaluate([e], lambda f: f.read(e))
        _CANONICAL[e] = out
        if out is not None:
            _CANONICAL[out] = out
    return _CANONICAL[e]


def quotient(over: Expr, under: Expr) -> Expr | None:
    """``over/under`` for numbers, ``under`` not 0: a multiple of a phase as one, any other in
    canonical form; None when a part has no canonical form."""
    if not (fits(over) and fits(under)):
        return None
    try:
        field = Field([over, under])
        value = field.mul(field.read(over), field.inverse(field.read(under)))
        polar = field.polar(value)
        return field.write(value) if polar is None else polar
    except _OutsideError:
        return None


def squares(values: Sequence[Expr]) -> list[Expr] | None:
    """``|v|^2`` of each of ``values`` and last their sum, in canonical form, for values whose
    symbols are real; None when some value has no canonical form."""
    if not all(map(fits, values)) or not all(x.is_real for v in values for x in v.free_symbols):
        return None
    try:
        field = Field(values)
        read = [field.read(v) for v in values]
        parts = [field.mul(v, field.conj(v)) for v in read]
        return [field.keep(field.write(p), p) for p in (*parts, field.add(parts))]
    except _OutsideError:
        return None
