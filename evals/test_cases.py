"""
Eval test cases for the D&D rules engine.

Each case has:
  question    - what the user asks
  must_contain - facts that MUST appear in a correct answer (all required)
  must_not_contain - strings that indicate a wrong or hallucinated answer
  category    - for grouping results in the report
  difficulty  - "easy" / "medium" / "hard"
"""

from dataclasses import dataclass, field


@dataclass
class TestCase:
    question: str
    must_contain: list[str]
    must_not_contain: list[str] = field(default_factory=list)
    category: str = "general"
    difficulty: str = "easy"
    notes: str = ""


TEST_CASES: list[TestCase] = [

    # ── Single-entity spell lookups ─────────────────────────────────────────
    TestCase(
        question="What level is Fireball and how much damage does it deal?",
        must_contain=["3", "8d6"],
        category="spell_lookup",
        difficulty="easy",
    ),
    TestCase(
        question="What are the components for Wish?",
        must_contain=["V"],
        category="spell_lookup",
        difficulty="easy",
        notes="Wish is verbal component only — LLM grader checks for incorrect S/M claims",
    ),
    TestCase(
        question="What is the range of Cure Wounds?",
        must_contain=["touch"],
        category="spell_lookup",
        difficulty="easy",
    ),
    TestCase(
        question="How long does Haste last?",
        must_contain=["concentration", "1 minute"],
        category="spell_lookup",
        difficulty="easy",
        notes="SRD 5.2.1: Haste lasts 1 minute, requires Concentration, and causes lethargy (Incapacitated, Speed 0) until end of next turn when it ends. The Potion of Speed grants the Haste effect for 1 minute without Concentration and WITHOUT the lethargy — this is correct per SRD 5.2.1 and should not be penalised.",
    ),
    TestCase(
        question="What school of magic is Counterspell?",
        must_contain=["abjuration"],
        category="spell_lookup",
        difficulty="easy",
    ),

    # ── Condition mechanics ─────────────────────────────────────────────────
    TestCase(
        question="What are the mechanical effects of the Blinded condition?",
        must_contain=["attack rolls", "advantage", "disadvantage"],
        category="condition",
        difficulty="easy",
    ),
    TestCase(
        question="What happens when a creature is Paralyzed?",
        must_contain=["incapacitated", "automatically fail", "critical hit"],
        category="condition",
        difficulty="medium",
    ),
    TestCase(
        question="How many levels of Exhaustion are there and what does level 3 do?",
        must_contain=["6", "15"],
        category="condition",
        difficulty="medium",
        notes="SRD 5.2.1: 6 levels, cumulative D20 Test penalty of -2 per level and Speed -5 ft per level (so level 3 = -6 to D20 Tests, -15 ft Speed). The Tireless feat does remove one Exhaustion level on a Short Rest — this is correct per SRD 5.2.1 and should not be penalised.",
    ),

    # ── List / completeness questions ───────────────────────────────────────
    TestCase(
        question="What spells in the SRD can impose the Blinded condition?",
        must_contain=["Blindness/Deafness"],
        category="list_question",
        difficulty="hard",
        notes="String check requires the most obvious answer; LLM grader scores completeness",
    ),
    TestCase(
        question="Which conditions cause a creature to be incapacitated?",
        must_contain=["Paralyzed", "Petrified", "Stunned", "Unconscious"],
        category="list_question",
        difficulty="medium",
    ),

    # ── Class features ──────────────────────────────────────────────────────
    TestCase(
        question="How many uses of Action Surge does a Fighter get, and when do they recover?",
        must_contain=["one use", "rest", "short", "long"],
        category="class_feature",
        difficulty="easy",
    ),
    TestCase(
        question="What is the Rogue's Sneak Attack and how does it scale?",
        must_contain=["1d6", "finesse", "ranged"],
        category="class_feature",
        difficulty="medium",
    ),
    TestCase(
        question="At what level does a Wizard gain their Arcane Tradition feature?",
        must_contain=["3"],
        category="class_feature",
        difficulty="easy",
    ),

    # ── Combat rules ────────────────────────────────────────────────────────
    TestCase(
        question="How does grappling work? What check is made and what does it do?",
        must_contain=["Athletics", "Strength", "speed", "0"],
        category="combat_rule",
        difficulty="medium",
    ),
    TestCase(
        question="What is a critical hit and what happens to damage dice?",
        must_contain=["20", "roll", "twice"],
        must_not_contain=["triple"],
        category="combat_rule",
        difficulty="easy",
        notes="Critical hit doubles dice rolled, does not triple",
    ),
    TestCase(
        question="How does the Help action work in combat?",
        must_contain=["advantage", "ability check"],
        category="combat_rule",
        difficulty="easy",
    ),

    # ── Ability score / skill rules ─────────────────────────────────────────
    TestCase(
        question="What ability modifier corresponds to an ability score of 16?",
        must_contain=["+3"],
        category="ability_scores",
        difficulty="easy",
    ),
    TestCase(
        question="What skills use Dexterity?",
        must_contain=["Acrobatics", "Stealth", "Sleight of Hand"],
        category="ability_scores",
        difficulty="easy",
    ),
    
    # ── Monster rules ─────────────────────────────────────────
    TestCase(
        question="What CR is a Wyrmling Green Dragon and what immunities does it have?",
        must_contain=["2", "Poison"],
        category="monster",
        difficulty="easy",
    ),

    TestCase(
        question="What monsters are immune or resistant to radiant damage?",
        must_contain=["Couatl", "Deva", "Giant Eagle", "Giant Elk", "Giant Owl", "Planetar", "Solar", "Sphinx"],
        category="monsters",
        difficulty="medium",
        notes="SRD 5.2.1 facts: Couatl and Solar are IMMUNE to radiant. Giant Eagle, Giant Elk, Giant Owl, Deva, Planetar, and Sphinxes are RESISTANT to radiant. These are all confirmed in the SRD 5.2.1 stat blocks. Colossus and Empyrean are not in SRD 5.2.1.",
    ),


    # ── Damage calculations ─────────────────────────────────────────────────
    TestCase(
        question="What is the average damage of a Fireball spell?",
        must_contain=["28", "8d6"],
        category="damage_calc",
        difficulty="easy",
        notes="8d6 average = 28.0",
    ),
    TestCase(
        question="What is the average damage of a Magic Missile (single missile)?",
        must_contain=["3.5", "1d4"],
        category="damage_calc",
        difficulty="easy",
        notes="1d4+1 average = 3.5",
    ),
    TestCase(
        question="What is the expected damage per attack for a longsword with +5 to hit against AC 15, with a +3 damage modifier?",
        must_contain=["55", "7.5"],
        category="damage_calc",
        difficulty="medium",
        notes="Hit chance = 55% (need 10+ on d20). Avg on hit = 1d8+3 = 7.5. Expected ≈ 4.35",
    ),
    TestCase(
        question="What is the average damage of a Greatsword with a +4 Strength modifier?",
        must_contain=["11", "2d6"],
        category="damage_calc",
        difficulty="easy",
        notes="2d6+4 average = 7.0+4 = 11.0",
    ),

    # ── Hallucination guards ────────────────────────────────────────────────
    TestCase(
        question="What does the spell Eldritch Blast do?",
        must_contain=["force", "beam", "cantrip"],
        category="hallucination_guard",
        difficulty="medium",
        notes="Eldritch Blast IS in the SRD — engine should find it",
    ),
    TestCase(
        question="What is the spell Psychic Scream?",
        must_contain=[],
        category="hallucination_guard",
        difficulty="medium",
        notes="Psychic Scream is not in the SRD — engine should say so rather than hallucinate details",
    ),
]
