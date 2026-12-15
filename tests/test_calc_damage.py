"""Unit tests for the calc_damage tool handler."""

import pytest
from src.tools.handlers import calc_damage, _parse_damage_expr


# ---------------------------------------------------------------------------
# _parse_damage_expr
# ---------------------------------------------------------------------------

class TestParseDamageExpr:
    def test_simple(self):
        avg, _ = _parse_damage_expr("1d6")
        assert avg == 3.5

    def test_multiple_dice(self):
        avg, _ = _parse_damage_expr("8d6")
        assert avg == 28.0

    def test_flat_modifier(self):
        avg, _ = _parse_damage_expr("1d8+3")
        assert avg == 7.5

    def test_negative_modifier(self):
        avg, _ = _parse_damage_expr("1d4-1")
        assert avg == 1.5

    def test_multi_term(self):
        # 1d8 (avg 4.5) + 1d6 (avg 3.5) = 8.0
        avg, _ = _parse_damage_expr("1d8+1d6")
        assert avg == pytest.approx(8.0)

    def test_d20(self):
        avg, _ = _parse_damage_expr("1d20")
        assert avg == 10.5


# ---------------------------------------------------------------------------
# calc_damage — damage only (no attack roll)
# ---------------------------------------------------------------------------

class TestCalcDamageNakedDice:
    def test_fireball(self):
        r = calc_damage("8d6")
        assert r["average_damage_on_hit"] == 28.0

    def test_longsword_flat_mod(self):
        r = calc_damage("1d8", damage_modifier=3)
        assert r["average_damage_on_hit"] == 7.5
        assert "breakdown" in r

    def test_no_attack_fields(self):
        r = calc_damage("2d6")
        assert "hit_chance_percent" not in r
        assert "expected_damage_per_attack" not in r


# ---------------------------------------------------------------------------
# calc_damage — with attack roll
# ---------------------------------------------------------------------------

class TestCalcDamageWithAttack:
    def test_hit_chance_basic(self):
        # min_roll = AC - bonus = 15 - 5 = 10
        # Normal hit faces: [10..19] = 10 faces; crit faces: [20] = 1 face → 55% total
        r = calc_damage("1d8", to_hit_bonus=5, target_ac=15)
        assert r["hit_chance_percent"] == pytest.approx(55.0)
        assert r["crit_chance_percent"] == pytest.approx(5.0)

    def test_nat_1_always_misses(self):
        # +20 vs AC 1 → effective_min=2, normal=[2..19]=18 faces, crit=1 → 95%, not 100%
        r = calc_damage("1d6", to_hit_bonus=20, target_ac=1)
        assert r["hit_chance_percent"] == pytest.approx(95.0)
        assert r["hit_chance_percent"] < 100.0

    def test_crit_doubles_dice_not_modifier(self):
        # 1d6, modifier +5: avg hit = 3.5+5 = 8.5; crit = 2*3.5+5 = 12.0
        r = calc_damage("1d6", damage_modifier=5, to_hit_bonus=5, target_ac=10)
        assert r["average_on_crit"] == pytest.approx(12.0)

    def test_expected_damage_formula(self):
        # p_normal_hit=0.50, p_crit=0.05; avg_hit=7.5, avg_crit=1d8*2+3=12
        # expected = 0.50*7.5 + 0.05*12 = 3.75 + 0.60 = 4.35
        r = calc_damage("1d8", damage_modifier=3, to_hit_bonus=5, target_ac=15)
        assert r["expected_damage_per_attack"] == pytest.approx(4.35, abs=0.05)

    def test_advantage_increases_hit_chance(self):
        base = calc_damage("1d8", to_hit_bonus=4, target_ac=14)
        adv = calc_damage("1d8", to_hit_bonus=4, target_ac=14, advantage="advantage")
        assert adv["hit_chance_percent"] > base["hit_chance_percent"]

    def test_disadvantage_decreases_hit_chance(self):
        base = calc_damage("1d8", to_hit_bonus=4, target_ac=14)
        dis = calc_damage("1d8", to_hit_bonus=4, target_ac=14, advantage="disadvantage")
        assert dis["hit_chance_percent"] < base["hit_chance_percent"]

    def test_crit_range_19(self):
        # Champion Fighter: crit on 19-20 (2 faces) → 10% crit chance
        r = calc_damage("1d8", to_hit_bonus=5, target_ac=10, crit_range=19)
        assert r["crit_chance_percent"] == pytest.approx(10.0)

    def test_greatsword_avg(self):
        # 2d6 avg = 7.0
        r = calc_damage("2d6")
        assert r["average_damage_on_hit"] == pytest.approx(7.0)
