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

"""Programs whose certificates must be refused or state the right hypotheses."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import sympy

from diracula.embed import Program
from diracula.lang import Interpreter, LangError

BIT_SUM = "|s> = sum(x in 0..2^n){ ifelse(x == 1, 1, 0) |x>_(2^n) }"


def certificate(source: str, name: str, out: Path) -> tuple[str, str]:
    """The report line and the text of the certificate of ``name`` after ``source``."""
    interp = Interpreter()
    interp.certify_dir = str(out)
    interp.execute(source)
    line = interp.certify(name)
    return line, next(out.glob(f"*_{name}.lean")).read_text(encoding="utf-8")


def statement(text: str, theorem: str) -> str:
    """The statement of ``theorem`` in the certificate ``text``."""
    found = re.search(rf"theorem \S*{theorem}\b(.*?):=", text, re.DOTALL)
    assert found is not None
    return found[1]


class TestHypotheses:
    @pytest.mark.parametrize("fact", ["n < 1", "n == 0"])
    def test_vacuous_bound_on_a_width_is_refused(self, fact: str, tmp_path: Path) -> None:
        with pytest.raises(LangError, match="no values that meet the assumptions"):
            certificate(f"var n\nassume {fact}\n{BIT_SUM}", "s", tmp_path)

    @pytest.mark.parametrize("fact", ["n < 2", "n == 1"])
    def test_vacuous_bound_on_a_condition_is_refused(self, fact: str, tmp_path: Path) -> None:
        source = f"var n\nassume {fact}\n|p> = sum(x in 0..2^n){{ ifelse(x == 2, 1, 0) |x>_(2^n) }}"
        with pytest.raises(LangError, match="no values that meet the assumptions"):
            certificate(source, "p", tmp_path)

    def test_a_dimension_that_is_a_width_is_positive(self, tmp_path: Path) -> None:
        source = "var n\nvar k\n|w> = 1/sqrt(n) sum(j in 0..n){ |j>_n }\n|v> = X^k|0>"
        _, text = certificate(source, "v", tmp_path)
        assert "DiracULA.LWit.wit [1] " in text

    @pytest.mark.parametrize(
        "summand", ["2^n){ (-1)^x", "3^n){ e^(2*pi*i*x/3)", "3^n){ e^(4*pi*i*x/3)"]
    )
    def test_a_sum_of_roots_of_unity_holds_at_width_zero(
        self, summand: str, tmp_path: Path
    ) -> None:
        line, text = certificate(f"var n\n|s> = sum(x in 0..{summand} |0> }}", "s", tmp_path)
        assert "for " not in line
        assert "1 ≤ n" not in text

    def test_a_condition_on_a_width_holds_at_zero(self, tmp_path: Path) -> None:
        source = "var n\n|p> = ifelse(n == 0, 2, 3)|0>^@n"
        line, text = certificate(source, "p", tmp_path)
        assert "for " not in line
        assert "(dim_2_n, [([], 1)])" in text

    def test_a_power_shown_as_a_condition_on_its_width(self, tmp_path: Path) -> None:
        interp = Interpreter()
        interp.certify_dir = str(tmp_path)
        out = interp.execute("var n, d\n|q> = ifelse(d^n == 1, 2, 3)|0>_d\nshow(|q>, ascii)")
        assert "[n = 0]" in out
        assert "for d >= 2" in interp.certify("q")

    def test_an_overlap_that_differs_at_width_zero(self, tmp_path: Path) -> None:
        source = (
            "var n\ngate U = |x>|y> -> |x>|y xor bit(x, 0)>\n|t> = |0>^@n @ |->\n"
            "|p> = (H^@n @ I) U (H^@n @ H) (|0>^@n @ |1>)\nvar s = <t|p>"
        )
        line, _ = certificate(source, "s", tmp_path)
        assert "for " not in line

    def test_the_witness_names_each_coefficient_atom(self, tmp_path: Path) -> None:
        source = "var n\n|v> = H^@n|0>^@n\nS^@n|v>\nH^@n|v>"
        _, text = certificate(source, "v", tmp_path)
        assert re.search(r"wit_val \[1\] 4 WB 0 _ \(by decide \+kernel\)", text)

    def test_a_dimension_of_one_is_not_excluded(self, tmp_path: Path) -> None:
        source = "var d\nassume d < 2\n|s> = 1/sqrt(d) sum(k in 0..d){ |k>_d |k>_d }"
        _, text = certificate(source, "s", tmp_path)
        assert "2 ≤ V.ρ.dv 0" not in text
        assert "V.ρ.dv 0 : ℤ) < (2 : ℤ)" in statement(text, "s_hyps")

    def test_the_hypotheses_are_shown_to_hold(self, tmp_path: Path) -> None:
        _, text = certificate(f"var n\nassume n >= 3\n{BIT_SUM}", "s", tmp_path)
        shown = statement(text, "s_hyps")
        assert "∃ (V : LV)" in shown
        assert "(n : ℤ) ≥ (3 : ℤ)" in shown

    def test_an_added_bound_is_reported(self, tmp_path: Path) -> None:
        line, text = certificate(f"var n\n{BIT_SUM}", "s", tmp_path)
        assert line.endswith("(0 axioms: none; for n >= 1)")
        assert "with n >= 1." in text

    def test_a_result_without_bounds_reports_none(self, tmp_path: Path) -> None:
        line, _ = certificate("var n\n|s> = H^@n|0>^@n", "s", tmp_path)
        assert line.endswith("(0 axioms: none)")


class TestAssumptions:
    @pytest.mark.parametrize(
        ("first", "second"),
        [
            ("x == 2", "x == 3"),
            ("x > 5", "x < 6"),
            ("x < y", "y < x"),
            ("x == 2", "x % 2 == 1"),
        ],
    )
    def test_a_contradiction_is_an_error(self, first: str, second: str) -> None:
        interp = Interpreter()
        interp.execute(f"var x, y\nassume {first}")
        with pytest.raises(LangError, match="contradicts"):
            interp.execute(f"assume {second}")
        assert len(interp.assumptions) == 1

    def test_a_new_declaration_drops_the_assumptions(self, tmp_path: Path) -> None:
        line, _ = certificate(f"var n\nassume n < 1\nvar n\n{BIT_SUM}", "s", tmp_path)
        assert line.endswith("; for n >= 1)")


NORM = "|q> = H|0>\nvar s = <q|q>\n"


class TestComputedValues:
    @pytest.mark.parametrize(
        "source",
        [
            "|r> = s|0>",
            "|r> = X^(1+s)|0>",
            "|r> = |0>\nif s == 1 { |r> = X|r> }",
            "|r> = |0>\nfor k in 0..s+1 { |r> = X|r> }",
            "|r> = |0>\nwhile s == 2 { |r> = X|r> }",
            "gate G = |x> -> s|x>\n|r> = G|0>",
            "gate M = [[s,0],[0,1]]\n|r> = M|0>",
            "func f(x) = s*x\n|r> = f(1)|0>",
            "var u = s + 1\n|r> = u|0>",
            "|r> = |0>\nif s == 1 { gate W = X } else { gate W = Z }\n|r> = W|r>",
            "var n\nassume n == 1 + s\n|r> = H^@n|0>^@n",
        ],
    )
    def test_a_computed_value_is_refused(self, source: str, tmp_path: Path) -> None:
        with pytest.raises(LangError, match="comput"):
            certificate(NORM + source, "r", tmp_path)

    @pytest.mark.parametrize(
        "source",
        [
            "var a = 2*s\nassert a == 2",
            "assert abs(s) == 1",
            "assert abs(s)^2 == 1",
        ],
    )
    def test_an_assertion_reads_the_tree_of_a_variable(self, source: str, tmp_path: Path) -> None:
        interp = Interpreter()
        interp.certify_dir, interp.certify_all = str(tmp_path), True
        interp.execute(NORM + source)
        text = next(tmp_path.glob("*_assert_1.lean")).read_text(encoding="utf-8")
        assert "def lhs : Prog :=\n  .mul" in text
        assert ".inn" in text.split("def lhs : Prog :=")[1].split("def rhs")[0]

    @pytest.mark.parametrize(
        "source",
        [
            "var a = 2*s\n|q> = Z|q>\nassert a == 2",
            "var a = 2*s\nvar s = 1\nassert a == 2",
            "var a = 2*s\nvar s = <0|0>\nassert a == 2",
            "func f(x) = x + 1\nvar a = f(s)\nassert a == 2",
            "var k = 2\ngate R = |x> -> (-1)^(k*x)|x>\nvar a = <1|R|1>\nvar k = 4\nassert a == 1",
        ],
    )
    def test_an_assertion_on_a_changed_tree_is_refused(self, source: str, tmp_path: Path) -> None:
        interp = Interpreter()
        interp.certify_dir, interp.certify_all = str(tmp_path), True
        with pytest.raises(LangError, match="not certified"):
            interp.execute(NORM + source)

    def test_a_computed_value_is_certified_by_its_own_tree(self, tmp_path: Path) -> None:
        _, text = certificate(NORM, "s", tmp_path)
        assert "def value_s : Prog :=\n  .inn" in text

    def test_a_value_names_its_own_measurement(self, tmp_path: Path) -> None:
        source = "|s> = H|0>\nvar r = measure|s>\nvar y = r + 1\n|t> = |0>\nvar z = measure|t>"
        _, text = certificate(source, "y", tmp_path)
        assert "measure|s>" in text
        assert "measure|t>" not in text


class TestReasons:
    @pytest.mark.parametrize("width", ["bitlen(k)", "k^2"])
    def test_a_width_that_is_not_linear(self, width: str, tmp_path: Path) -> None:
        source = f"var k\n|s> = sum(x in 0..2^({width})){{ |x> }}"
        with pytest.raises(LangError, match="exponent is not linear in k"):
            certificate(source, "s", tmp_path)


class TestOutcomes:
    def test_an_outcome_beyond_its_register_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(LangError, match="the outcome 1 of a register of 2\\^n levels"):
            certificate("var n\n|a> = |1>_(2^n)\nvar m = measure|a>", "m", tmp_path)

    def test_an_outcome_under_a_bound_is_a_value_of_its_register(self, tmp_path: Path) -> None:
        source = "var n\nassume n >= 1\n|a> = |1>_(2^n)\nvar m = measure|a>"
        _, text = certificate(source, "m", tmp_path)
        said = statement(text, "m_outcomes")
        assert "(1 < (2 ^ n))" in said
        assert said.count("≥ (1 : ℤ)") == 1

    def test_the_outcome_of_two_registers_joins_their_values(self, tmp_path: Path) -> None:
        source = "var d\n|a> = sum(k in 0..d){ 1/sqrt(d) |k>_d |1> }\nvar m = measure|a>"
        _, text = certificate(source, "m", tmp_path)
        assert "1 < 2 ∧ " in statement(text, "m_outcomes")

    def test_a_value_listed_for_several_outcomes_is_refused(self, tmp_path: Path) -> None:
        source = "var n\n|r> = sum(x in 0..2^n){ 1/sqrt(2^n)|x> }\nvar q = (measure|r>) % 4"
        with pytest.raises(LangError, match="several outcomes share"):
            certificate(source, "q", tmp_path)

    def test_a_negative_outcome_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(LangError, match="the outcome expression -2"):
            certificate("|b> = H|0>\nvar q = 1 - 2*measure|b>", "q", tmp_path)


class TestDefinitions:
    @pytest.mark.parametrize(
        "source",
        [
            "gate W = |x> -> |1-x>\n|y> = W|0>\ngate W = |x> -> (-1)^x|1-x>",
            "gate W = |x> -> |1-x>\ngate V = |x> -> W|x>\n|y> = V|0>\ngate W = |x> -> |x>",
            "gate W = X @ I\ngate W = |x> -> |1-x>\n|y> = W|0>",
            "func f(x) = x + 1\n|y> = |f(0)>\nfunc f(x) = x",
        ],
    )
    def test_a_redefined_name_is_refused(self, source: str, tmp_path: Path) -> None:
        with pytest.raises(LangError, match="defined twice"):
            certificate(source, "y", tmp_path)

    def test_an_operator_over_a_changed_variable_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(LangError, match="assigned again"):
            certificate("var k = 1\ngate G = X^k\nvar k = 2\n|y> = G|0>", "y", tmp_path)

    def test_a_name_bound_around_a_gate_is_refused(self, tmp_path: Path) -> None:
        source = "var x = 1\ngate V = |y>_4 -> |(y + x) % 4>_4\n|y> = sum(x in 0..2){ V|x>_4 }"
        with pytest.raises(LangError, match="bound where it is used"):
            certificate(source, "y", tmp_path)

    def test_a_gate_is_translated_at_each_value(self, tmp_path: Path) -> None:
        source = "var k = 1\ngate R = |x> -> e^(i*pi*k*x/2)|x>\n|y> = R|1>\nvar k = 3\n|y> = R|y>"
        _, text = certificate(source, "y", tmp_path)
        assert "def gate_R : Prog" in text
        assert "def gate_R_2 : Prog" in text

    def test_a_list_of_changed_states_is_refused(self, tmp_path: Path) -> None:
        interp = Interpreter()
        interp.certify_dir, interp.certify_all = str(tmp_path), True
        out = interp.execute("|a> = |0>\nlist L = {|a>}\n|a> = |1>\nshow(L)")
        assert "cannot certify L" in out

    def test_a_value_under_a_dropped_assumption_is_refused(self, tmp_path: Path) -> None:
        source = "var a, b\nassume a % b == 0\nvar w = a/b + 1\nvar a\n|y> = w|0>"
        with pytest.raises(LangError, match="dropped since"):
            certificate(source, "y", tmp_path)

    def test_a_value_or_gate_from_python_is_refused(self, tmp_path: Path) -> None:
        for name, value in (("k", sympy.Integer(3)), ("W", None)):
            program = Program()
            program("var k = 1\ngate W = |x> -> |1-x>")
            setattr(program, name, program.Z if value is None else value)
            program("|y> = |k>_4\n|w> = W|0>")
            with pytest.raises(LangError, match="from Python"):
                program.certify("y" if name == "k" else "w", tmp_path)
