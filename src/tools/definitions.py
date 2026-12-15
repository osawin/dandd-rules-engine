"""
Anthropic tool schemas for structured D&D rules lookups.
These handle deterministic, structured queries; RAG handles interpretation.
"""

TOOLS: list[dict] = [
    {
        "name": "lookup_spell",
        "description": (
            "Look up a specific D&D 5e spell by exact name. "
            "Returns casting time, range, components, duration, description, and spell level."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "spell_name": {
                    "type": "string",
                    "description": "The exact spell name, e.g. 'Fireball' or 'Cure Wounds'",
                },
                "field": {
                    "type": "string",
                    "enum": ["all", "level", "casting_time", "range", "components", "duration", "description"],
                    "description": "Which field to return; 'all' returns everything",
                },
            },
            "required": ["spell_name"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "lookup_monster",
        "description": (
            "Look up a specific monster's stat block from the SRD. "
            "Returns AC, HP, speed, ability scores, attacks, and special traits."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "monster_name": {
                    "type": "string",
                    "description": "Exact monster name, e.g. 'Adult Red Dragon' or 'Goblin'",
                },
                "field": {
                    "type": "string",
                    "enum": ["all", "ac", "hp", "speed", "abilities", "attacks", "traits", "cr"],
                    "description": "Which stat to return; 'all' returns the full stat block",
                },
            },
            "required": ["monster_name"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "lookup_condition",
        "description": "Return the mechanical effects of a D&D 5e condition (Blinded, Charmed, etc.)",
        "input_schema": {
            "type": "object",
            "properties": {
                "condition_name": {
                    "type": "string",
                    "description": "Condition name, e.g. 'Blinded', 'Exhaustion', 'Paralyzed'",
                },
            },
            "required": ["condition_name"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "roll_check",
        "description": (
            "Simulate a D&D dice roll or ability check. "
            "Applies proficiency and ability modifiers if provided."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "dice": {
                    "type": "string",
                    "description": "Dice expression, e.g. '1d20', '2d6+3', '4d6kh3'",
                },
                "ability_score": {
                    "type": "integer",
                    "description": "Raw ability score (8-20) to derive the modifier from",
                },
                "proficiency_bonus": {
                    "type": "integer",
                    "description": "Proficiency bonus to add (usually 2-6)",
                },
                "advantage": {
                    "type": "string",
                    "enum": ["none", "advantage", "disadvantage"],
                },
            },
            "required": ["dice"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "calc_damage",
        "description": (
            "Calculate average damage and expected damage per attack for a D&D 5e attack or spell. "
            "Use this whenever the user asks about average damage, expected damage, DPR, "
            "or 'how much damage does X do on average'. "
            "Provide to_hit_bonus and target_ac to include hit probability and expected damage per attack. "
            "Omit them for a pure damage-on-hit calculation."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "damage_dice": {
                    "type": "string",
                    "description": "Dice expression for the damage roll, e.g. '2d6', '1d8+1d6', '8d6'",
                },
                "damage_modifier": {
                    "type": "integer",
                    "description": "Flat modifier added to damage (e.g. Strength modifier +3)",
                },
                "to_hit_bonus": {
                    "type": "integer",
                    "description": "Total attack roll bonus (proficiency + ability modifier), e.g. 5",
                },
                "target_ac": {
                    "type": "integer",
                    "description": "Target's Armor Class",
                },
                "crit_range": {
                    "type": "integer",
                    "description": "Minimum d20 roll for a critical hit (default 20; Champion Fighter uses 19)",
                },
                "advantage": {
                    "type": "string",
                    "enum": ["none", "advantage", "disadvantage"],
                },
            },
            "required": ["damage_dice"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "lookup_class_feature",
        "description": "Return a specific class feature description for a D&D 5e class and level.",
        "input_schema": {
            "type": "object",
            "properties": {
                "class_name": {
                    "type": "string",
                    "description": "Character class, e.g. 'Fighter', 'Wizard', 'Rogue'",
                },
                "feature_name": {
                    "type": "string",
                    "description": "Feature name, e.g. 'Action Surge', 'Sneak Attack', 'Spellcasting'",
                },
                "level": {
                    "type": "integer",
                    "description": "Character level (1-20) for scaling features",
                },
            },
            "required": ["class_name", "feature_name"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "find_monsters_by_trait",
        "description": (
            "Find ALL SRD monsters that match structured criteria such as damage immunities, "
            "resistances, vulnerabilities, condition immunities, creature type, CR range, or "
            "legendary status. Use this instead of search_rules for 'which monsters are immune "
            "to X', 'list all undead', 'what CR 5 monsters resist fire' etc. Returns every "
            "match — not just the most similar ones."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "immune_to": {
                    "type": "string",
                    "description": "Damage type immunity, e.g. 'fire', 'radiant', 'poison'",
                },
                "resistant_to": {
                    "type": "string",
                    "description": "Damage type resistance, e.g. 'cold', 'bludgeoning'",
                },
                "vulnerable_to": {
                    "type": "string",
                    "description": "Damage type vulnerability, e.g. 'fire', 'thunder'",
                },
                "condition_immune_to": {
                    "type": "string",
                    "description": "Condition immunity, e.g. 'poisoned', 'charmed', 'exhaustion'",
                },
                "monster_type": {
                    "type": "string",
                    "description": "Creature type, e.g. 'undead', 'celestial', 'elemental', 'fiend'",
                },
                "size": {
                    "type": "string",
                    "description": "Size category, e.g. 'tiny', 'large', 'huge', 'gargantuan'",
                },
                "cr_max": {
                    "type": "string",
                    "description": "Maximum challenge rating (inclusive), e.g. '5', '1/2'",
                },
                "cr_min": {
                    "type": "string",
                    "description": "Minimum challenge rating (inclusive), e.g. '1', '10'",
                },
                "legendary": {
                    "type": "boolean",
                    "description": "If true, only return monsters with legendary actions or legendary resistance",
                },
                "has_spellcasting": {
                    "type": "boolean",
                    "description": "If true, only return monsters with spellcasting",
                },
            },
            "required": [],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "search_rules",
        "description": (
            "Full-text search across all SRD rules. "
            "Use this for open-ended rule questions that don't map to a specific entity. "
            "Returns the most relevant rule passages."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural language rules question, e.g. 'how does grappling work'",
                },
                "category": {
                    "type": "string",
                    "enum": ["any", "spell", "monster", "condition", "class", "item", "rule"],
                    "description": "Narrow the search to a specific content type",
                },
                "n_results": {
                    "type": "integer",
                    "description": "Number of passages to return (1-10)",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]
