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

"""Symbolic results at boundary values (empty registers, zero symbols, bases that are not a
power of 2), against sums written out in Python."""

from __future__ import annotations

import cmath
import itertools
from collections.abc import Callable

import pytest
import sympy

from diracula import pathsum as P
from diracula.embed import Program
from diracula.lang import Interpreter, LangError


def value(source: str, **at: int) -> complex:
    """The scalar ``r`` of the program ``source`` at the symbol values ``at``."""
    return values(source, [at])[0]


def values(source: str, points: list[dict[str, int]]) -> list[complex]:
    """The scalar ``r`` of the program ``source`` at each of ``points``."""
    interp = Interpreter()
    interp.execute(source)
    e = sympy.sympify(interp.values["r"])
    out = []
    for at in points:
        x = e.xreplace({s: sympy.Integer(at[s.name]) for s in e.free_symbols}).doit()
        out.append(complex(sympy.N(x)))
    return out


def overlap(head: str) -> sympy.Expr:
    """The amplitude of ``|0..0>`` after a balanced Deutsch-Jozsa oracle."""
    interp = Interpreter()
    interp.execute(
        head + "gate U = |x>|y> -> |x>|y xor bit(x, 0)>\n"
        "|t> = |0>^@n @ |->\nvar r = <t|(H^@n @ I) U (H^@n @ H) (|0>^@n @ |1>)"
    )
    return interp.values["r"]


def grid(**axes: range | tuple[int, ...]) -> list[dict[str, int]]:
    points: list[dict[str, int]] = [{}]
    for name, axis in axes.items():
        points = [{**p, name: v} for p in points for v in axis]
    return points


def dot(x: int, y: int, d: int = 2) -> int:
    total = 0
    while x and y:
        total += (x % d) * (y % d)
        x, y = x // d, y // d
    return total


def agrees(source: str, expected: Callable[..., complex], points: list[dict[str, int]]) -> None:
    for at, got in zip(points, values(source, points), strict=True):
        assert abs(got - expected(**at)) < 1e-9, (at, got, expected(**at))


class TestSigns:
    @pytest.mark.parametrize("size", ["n", "3^n", "2^n + 1", "2*n"])
    def test_alternating_sum_over_any_range(self, size: str) -> None:
        source = f"""var n
|u> = sum(x in 0..{size}){{ |x>_({size}) }}
|v> = sum(x in 0..{size}){{ (-1)^x |x>_({size}) }}
var r = <u|v>"""
        count = {"n": lambda n: n, "3^n": lambda n: 3**n, "2^n + 1": lambda n: 2**n + 1}
        length = count.get(size, lambda n: 2 * n)
        agrees(source, lambda n: length(n) % 2, grid(n=range(1, 5)))

    @pytest.mark.parametrize("mask", [1, 4, 5])
    def test_character_bit_outside_the_register(self, mask: int) -> None:
        agrees(
            f"var n\nvar r = sum(x in 0..2^n){{ (-1)^dot(x,{mask}) }}",
            lambda n: sum((-1) ** dot(x, mask) for x in range(2**n)),
            grid(n=range(5)),
        )

    def test_weights_by_parity(self) -> None:
        agrees(
            "var n\n|b> = sum(x in 0..2^n){ ifelse(x % 2 == 0, 2, -1) |x>_(2^n) }\nvar r = <b|b>",
            lambda n: sum(4 if x % 2 == 0 else 1 for x in range(2**n)),
            grid(n=range(5)),
        )

    def test_digit_product_over_a_range_of_no_known_base(self) -> None:
        agrees(
            "var d\n|p> = 1/d sum(x in 0..d){ i^dot(x,x) |0> }\nvar r = <0|p>",
            lambda d: sum(1j ** dot(x, x) for x in range(d)) / d,
            grid(d=range(2, 8)),
        )

    def test_symbolic_sign_keeps_both_cases(self) -> None:
        source = """var n
var w
|u> = sum(x in 0..n){ |x>_n }
|b> = sum(x in 0..n){ (-1)^(x*w) |x>_n }
var r = <u|b>"""
        agrees(
            source,
            lambda n, w: sum((-1) ** (x * w) for x in range(n)),
            grid(n=range(1, 5), w=range(4)),
        )

    def test_geometric_sum_beside_a_case_split(self) -> None:
        source = """var d
var w
|p> = sum(x in 0..d){ ifelse(x % 2 == 0, 1, i) * e^(2*pi*i*w*x/d) |0>_d }
|q> = sum(x in 0..d){ |x>_d }
var r = <q|p>"""

        def total(d: int, w: int) -> complex:
            return sum(
                (1j if x % 2 else 1) * cmath.exp(2j * cmath.pi * w * x / d) for x in range(d)
            )

        agrees(source, total, grid(d=range(2, 6), w=range(4)))

    def test_fourier_sum_with_an_unbounded_parameter(self) -> None:
        source = """var d
var s
gate V = |x>_d -> e^(2*pi*i*x/d) |x>_d
|p> = 1/sqrt(d) sum(x in 0..d){ |x>_d }
var r = <p|V^s|p>"""
        agrees(source, lambda d, s: s % d == 0, grid(d=range(2, 5), s=range(9)))


class TestConjugate:
    def test_delta_of_a_zero_symbol(self) -> None:
        source = "var w\n|q> = ifelse(w == 0, 1, 0)|0> + |1>\nvar r = <q|q>"
        agrees(source, lambda w: 2 if w == 0 else 1, grid(w=range(3)))

    def test_case_split_on_a_zero_symbol(self) -> None:
        agrees(
            "var w\nvar r = conj(ifelse(w == 0, i, 1))",
            lambda w: -1j if w == 0 else 1,
            grid(w=range(3)),
        )

    def test_power_of_a_projector_at_zero(self) -> None:
        source = "var k\ngate A = |0><0|\n|p> = A^k |+>\nvar r = <p|p>"
        agrees(source, lambda k: 1 if k == 0 else 0.5, grid(k=range(3)))


class TestEmptyRegisters:
    def test_one_value_of_a_register(self) -> None:
        source = """var n
|b> = sum(x in 0..2^(n+1)){ ifelse(x == 3, 1, 0) |x>_(2^(n+1)) }
var r = <b|b>"""
        agrees(source, lambda n: 1 if n >= 1 else 0, grid(n=range(4)))

    def test_first_value_of_an_empty_range(self) -> None:
        source = "var n\n|b> = |1> + sum(x in 0..n){ ifelse(x == 0, 1, 0) |0> }\nvar r = <0|b>"
        agrees(source, lambda n: 1 if n >= 1 else 0, grid(n=range(4)))

    def test_product_states_without_factors(self) -> None:
        agrees("var n\nvar r = <0|^@n |1>^@n", lambda n: n == 0, grid(n=range(4)))

    def test_sign_sum_of_no_qubits(self) -> None:
        source = "var n\n|a> = sum(x in 0..2^n){ (-1)^x |0> }\nvar r = <0|a>"
        agrees(source, lambda n: n == 0, grid(n=range(4)))

    def test_dimension_assumed_at_least_one(self) -> None:
        source = """var n
var w
assume n >= 1
assume w < n
|p> = sum(x in 0..n){ ifelse(x == n - 1, 1, 0) |(x+w) % n>_n }
|q> = sum(x in 0..n){ |x>_n }
gate F = |x>_n -> 1/sqrt(n) sum(y in 0..n){ e^(2*pi*i*x*y/n) |y>_n }
|f> = F |p>
var r = <q|f>"""

        def total(n: int, w: int) -> complex:
            x = (n - 1 + w) % n
            return sum(cmath.exp(2j * cmath.pi * x * y / n) for y in range(n)) / n**0.5

        agrees(source, total, [at for at in grid(n=range(1, 5), w=range(4)) if at["w"] < at["n"]])

    def test_amplitude_beside_a_unit_size(self) -> None:
        assert str(overlap("var n\n")) == "KroneckerDelta(1, 2**n)"
        assert overlap("var n\nassume n >= 1\n") == 0
        assert overlap("var n = 3\n") == 0


class TestPowers:
    def test_nilpotent_operator(self) -> None:
        source = "var k\ngate N = |0><1|\n|p> = N^k |1>\nvar r = 2 <0|p> + 3 <1|p>"
        agrees(source, lambda k: {0: 3, 1: 2}.get(k, 0), grid(k=range(4)))

    def test_affine_map_of_unit_slope(self) -> None:
        source = """var a
var b
var k
gate A = |x>_16 -> |(a*x + b) % 16>_16
|p> = A^k |1>_16
|w> = sum(x in 0..16){ x |x>_16 }
var r = <w|p>"""

        def orbit(a: int, b: int, k: int) -> int:
            x = 1
            for _ in range(k):
                x = (a * x + b) % 16
            return x

        agrees(source, orbit, grid(a=range(1, 4), b=(0, 3), k=range(4)))


class TestUnclosedForms:
    def test_phase_oracle_beside_a_fourier_kernel(self) -> None:
        source = """var n
assume n >= 1
|p> = |+> @ (H^@n |0>^@n)
gate G = |x>|y> -> e^(2*pi*i*x*y/2^n) |x>|y xor bit(x,0)>
|q> = G |p>
show(tr(|q>, 1))
var r = <p|q>"""

        def overlap(n: int) -> complex:
            size = 2**n
            return sum(
                cmath.exp(2j * cmath.pi * x * y / size) / (2 * size)
                for x in range(2)
                for y in range(size)
            )

        agrees(source, overlap, grid(n=range(1, 4)))

    def test_nested_residues(self) -> None:
        source = """var n
var w
assume w < 2^(n+1)
|p> = sum(x in 0..2^(n+1)){ (-1)^dot(x,5) |2^(n+1)-1-x>_(2^(n+1)) }
|q> = sum(x in 0..2^(n+1)){ (-1)^x |(x+w) % (2^(n+1))>_(2^(n+1)) }
var r = <q|p>"""

        def overlap(n: int, w: int) -> int:
            size = 2 ** (n + 1)
            p = {size - 1 - x: (-1) ** dot(x, 5) for x in range(size)}
            return sum((-1) ** x * p[(x + w) % size] for x in range(size))

        agrees(source, overlap, grid(n=(0, 1), w=(0, 1)) + grid(n=(2,), w=(3, 7)))

    def test_zero_state_binds_no_index(self) -> None:
        interp = Interpreter(style="ascii")
        out = interp.execute(
            "var n\n|p> = sum(y in 0..2*n){ |y>_(2*n) }\n|z> = |p> - |p>\nshow(|z>)"
        )
        assert out == "|z>_(2*n) = 0 |0>_(2*n)"

    def test_loop_on_a_full_register(self) -> None:
        source = """var n
|q> = (H^@n |0>^@n) @ |1>
gate M = |x>|y> -> |x*3 % 2^n>|y>
for j in 0..n { |q> = M |q> }
|w> = sum(x in 0..2^n){ (-1)^dot(x,1) |x> @ |1> }
var r = <w|q>"""

        def overlap(n: int) -> complex:
            size = 2**n
            return sum((-1) ** dot(x * 3**n % size, 1) for x in range(size)) / size**0.5

        agrees(source, overlap, grid(n=range(4)))

    @pytest.mark.parametrize("weight", ["(x%4)^2", "dot(x,3)^2", "floor(x/2)^2", "bit(x,1)^2"])
    def test_powers_of_functions_in_latex(self, weight: str) -> None:
        interp = Interpreter(style="latex")
        out = interp.execute(f"var n\n|s> = sum(x in 0..2^n){{ {weight} |x> }}\nshow(|s>)")
        assert out.startswith("$") and "^{2}" in out


class TestEmbedding:
    def test_assumptions_hold_in_python_operations(self) -> None:
        ula = Program()
        n = ula.var("n")
        ula("assume n >= 1")
        assert (ula.bra(0) ** n | (ula.ket(1) ** n)).sympy() == 0
        ula.s = ula.ket(1) ** n
        assert (ula.bra(0) ** n | ula.s).sympy() == 0


class TestPhases:
    @pytest.mark.parametrize(("k", "s"), [(8, 6), (3, 5), (1, 3), (5, 7)])
    def test_overlap_of_rotated_states(self, k: int, s: int) -> None:
        got = value(
            f"var t: real\n|a> = cos(t) |0> + e^(i*pi*{s}/12) sin(t) |1>\n"
            f"|b> = e^(i*pi*{k}/12) |0> + e^(i*pi/4) |1>\nvar r = <a|b>",
            t=1,
        )
        first, second = cmath.exp(1j * cmath.pi * k / 12), cmath.exp(1j * cmath.pi * (3 - s) / 12)
        assert abs(got - first * cmath.cos(1) - second * cmath.sin(1)) < 1e-9


class TestMeasurement:
    def test_nested_condition_sets_of_a_distribution(self) -> None:
        delta = sympy.KroneckerDelta
        a, b = sympy.symbols("a b", cls=sympy.Dummy, integer=True, nonnegative=True)
        one = sympy.Integer(1)
        prob = sympy.Rational(1, 16) + delta(b, 0) / 8 + delta(a, 0) * delta(b, 0) / 2
        dist = P._born(P.basis_kets([a, b], [one, one], [2 * one, 2 * one]), prob, [a, b])
        got: dict[int, float] = {}
        for br in dist.branches:
            for point in itertools.product(range(2), repeat=len(br.free)):
                free = {x.symbol: sympy.Integer(k) for x, k in zip(br.free, point, strict=True)}
                v = int(br.value.xreplace(free))
                got[v] = got.get(v, 0) + float(br.prob.xreplace(free))
        assert got == {0: 11 / 16, 1: 1 / 16, 2: 3 / 16, 3: 1 / 16}


class TestScalarSums:
    @pytest.mark.parametrize(
        ("lo", "hi", "body", "term"),
        [
            ("0", "n-1", "1", lambda j, m: 1),
            ("2", "n", "2^j", lambda j, m: 2**j),
            ("m", "n", "j", lambda j, m: j),
            ("0", "n", "sum(k in 0..j-1){ 1 }", lambda j, m: max(0, j - 1)),
        ],
    )
    def test_a_range_of_negative_length_is_empty(
        self, lo: str, hi: str, body: str, term: Callable[[int, int], int]
    ) -> None:
        def total(n: int, m: int) -> int:
            first, last = ({"n": n, "m": m, "n-1": n - 1}.get(x, x) for x in (lo, hi))
            return sum(term(j, m) for j in range(int(first), int(last)))

        source = f"var n, m\nvar r = sum(j in {lo}..{hi}){{ {body} }}"
        agrees(source, total, grid(n=range(5), m=range(4)))


class TestComparisons:
    def test_roots_of_complex_symbols_stay_apart(self) -> None:
        interp = Interpreter()
        out = interp.execute(
            "var a: complex, b: complex\n|p> = sqrt(a)*sqrt(b)|0>\n|q> = sqrt(a*b)|0>\n"
            "show(|p> == |q>)"
        )
        assert "true" not in out


class TestRangeWidths:
    @pytest.mark.parametrize("size", ["2^(n/2)", "n*2^m"])
    def test_a_width_that_may_be_no_integer(self, size: str) -> None:
        with pytest.raises(LangError, match="may not be an integer"):
            Interpreter().execute(f"var n, m\n|s> = sum(x in 0..{size}){{ |x> }}")

    @pytest.mark.parametrize(
        ("fact", "size"), [("assume n % 2 == 0", "2^(n/2)"), ("", "2^(n*(n-1)/2)")]
    )
    def test_an_integer_width(self, fact: str, size: str) -> None:
        source = f"var n\n{fact}\n|s> = sum(x in 0..{size}){{ |x> }}\nvar r = <s|s>"
        for n in (0, 2, 4):
            assert value(source, n=n) == 2 ** (n // 2 if fact else n * (n - 1) // 2)

    @pytest.mark.parametrize("width", ["bitlen(N)", "2*floor(log(N))", "ceil(log(N+1)/2)"])
    def test_a_rounded_logarithm_is_an_integer_width(self, width: str) -> None:
        source = f"var N\nvar m = {width}\n|s> = sum(x in 0..2^m){{ |x> }}\nvar r = <s|s>"
        assert abs(value(source, N=6) - 2 ** {"b": 3, "2": 2, "c": 1}[width[0]]) < 1e-9

    def test_a_rounded_logarithm_that_may_be_complex(self) -> None:
        with pytest.raises(LangError, match="may not be an integer"):
            Interpreter().execute("var N\n|s> = sum(x in 0..2^floor(log(N-3))){ |x> }")


class TestLevels:
    @pytest.mark.parametrize(
        "source",
        [
            "assume n >= 2\n|s> = |2^n-1>_2^@n",
            "|s> = |n>_n",
            "|s> = |2^n+n>_(2^n)",
            "|s> = sum(x in 0..n){ |x+n>_n }",
            "assume n >= 8\n|s> = |n>_8",
            "var k: int\nassume k < 0\n|s> = |k>_4",
        ],
    )
    def test_a_value_outside_its_register_is_refused(self, source: str) -> None:
        with pytest.raises(LangError, match="not a level|non-negative"):
            Interpreter().execute(f"var n\n{source}")

    @pytest.mark.parametrize(
        "ket", ["|2^n-1>_2^@n", "|n-1>_n", "|1>_n", "|(2^n+n)%2^n>_(2^n)", "|3^n>_(2^n)"]
    )
    def test_a_value_that_may_fit_is_kept(self, ket: str) -> None:
        Interpreter().execute(f"var n\n|s> = {ket}")


class TestLoops:
    def test_operators_applied_in_place(self) -> None:
        head = "var n\n|p> = |+> @ |0>^@n\ngate B = |c>|x> -> |c>|x xor c*2^j>\nfor j in 0..n "
        shown = [
            Interpreter().execute(f"{head}{{ {step} }}\nshow(|p>)")
            for step in ("B|p>", "|p> = B|p>", "I^@(n+1) B|p>")
        ]
        assert shown[0] == shown[1] == shown[2]


class TestSignCases:
    def test_unreachable_branches_are_dropped(self) -> None:
        w, n = sympy.symbols("w n", integer=True, nonnegative=True)
        sign = (-1) ** w
        e = sympy.Piecewise(
            (4**n * (1 + sign) / 2, sympy.Eq(sign, 1)),
            (4**n * (3 - sign) / 4, sympy.Eq(-sign, 1)),
            (sympy.zoo, True),
        )
        assert P._sign_cases(e) == 4**n
        three = P._sign_cases(sympy.Piecewise((3, sympy.Eq(sign, -1)), (sign, True)))
        assert [three.subs(w, k) for k in range(4)] == [1, 3, 1, 3]

    def test_overlap_with_signs_of_a_parameter(self) -> None:
        agrees(
            "var w, n\n|a> = sum(x in 0..n){ (-1)^(x*w+x) |x>_n }\n"
            "|b> = sum(x in 0..n){ |x>_n }\nvar r = <b|a>",
            lambda n, w: sum((-1) ** (x * w + x) for x in range(n)),
            grid(n=range(1, 6), w=range(4)),
        )


class TestRefusals:
    @pytest.mark.parametrize(
        "source",
        [
            "show((1 < 2) + 1)",
            "show(2 * (1 < 2))",
            "show(2 ^ (1 == 2))",
            "show(i > 3)",
            "show(sum(j in 0..pi){ j })",
            "show(sum(j in 0..1/0){ j })",
            "show(sum(j in 0..2){ |j> == |j> })",
            "var n\nshow(sum(j in 0..n){ sum(k in 0..1/j){ 2^k } })",
            "for j in 0..i { show(j) }",
            'var n, a\nshow(f"{n:d}")',
            "|a> = |0>^@0 - |3>",
            "|a> = |+>_2 + |5>",
        ],
    )
    def test_ill_typed_programs_are_language_errors(self, source: str) -> None:
        with pytest.raises(LangError):
            Interpreter().execute(source)


class TestSizeOfOne:
    @pytest.mark.parametrize(
        ("source", "shown"),
        [
            ("var n\nvar r = <0|^@n |1>^@n", "n = 0"),
            ("var n\nvar r = <0|^@(2*n) |1>^@(2*n)", "n = 0"),
            ("var n\nassume n >= 1\nvar r = <0|^@(n-1) |1>^@(n-1)", "n = 1"),
            ("var n, d\nvar r = <0|_d^@n |1>_d^@n", "n = 0"),
            ("var n, d\nassume d >= 1\nvar r = <0|_d^@n |1>_d^@n", "0 = (d^n - 1)/(d - 1)"),
            ("var n, d\nvar r = ifelse(d^n == 1, 1, 0)", "1 = d^n"),
        ],
    )
    def test_the_width_is_shown(self, source: str, shown: str) -> None:
        assert Interpreter(style="ascii").execute(f"{source}\nshow(r)") == f"r = [{shown}]"

    def test_equal_forms_agree(self) -> None:
        interp = Interpreter()
        interp.execute(
            "var n\nvar r = <0|^@n |1>^@n\n|a> = sum(x in 0..2^n){ (-1)^x |0> }\nvar s = <0|a>"
        )
        assert interp.values["r"] == interp.values["s"]
