#!/usr/bin/env python3
"""Build a training-data supplement that teaches the instruction adapter to
decline questions about entities that do not exist, instead of fabricating a
confident answer (the failure measured in the paper's Round 7).

Every fictional entity here is newly invented for training and distinct from
the 16 items in eval/abstention_test_set.jsonl, so that test set stays a
genuinely held-out probe of whether the behaviour generalises, not something
trained on directly.

Output: data/qa_dataset/abstention_augment.jsonl, same {theme, doc_id,
messages} schema as qa_seed.jsonl so it can be concatenated directly.

Usage: python scripts/build_abstention_training_data.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "qa_dataset" / "abstention_augment.jsonl"

THEMES = [
    "control_autonomy", "hydrodynamics", "marine_vehicles",
    "maritime_operations", "naval_architecture", "offshore_energy",
    "offshore_structures", "propulsion_machinery", "sensors_communications",
    "simulation_modelling",
]

# Fictional entities, one set per theme, disjoint from abstention_test_set.jsonl's
# Vasquez-Thornton / Meridian Deep / Kestrel Horizon / Coral Abyss Guardian /
# Triton-9 / Okonkwo and Reyes / Calder-Nakamura / MARPOL Annex VII amendment /
# Brennan-Oyelaran / Hemlock-Series / Nordkyst Marine Energy.
PEOPLE = {
    "control_autonomy": "Dr. Priya Castellane",
    "hydrodynamics": "Prof. Henrik Solbakke",
    "marine_vehicles": "Dr. Mireille Tandoc",
    "maritime_operations": "Capt. Oluwaseun Marchetti",
    "naval_architecture": "Dr. Astrid Fennimore",
    "offshore_energy": "Prof. Kwame Lindqvist",
    "offshore_structures": "Dr. Yevgenia Harrowgate",
    "propulsion_machinery": "Dr. Tobias Amancio",
    "sensors_communications": "Prof. Noor Delacroix-Huang",
    "simulation_modelling": "Dr. Bjorn Achebe",
}
VESSELS = {
    "control_autonomy": "AUV 'Sable Wraith'",
    "hydrodynamics": "towing tank vessel 'Cascadia Tide'",
    "marine_vehicles": "research submarine 'Obsidian Current'",
    "maritime_operations": "bulk carrier 'Northern Egret'",
    "naval_architecture": "frigate design study vessel 'Ashgrove Sentinel'",
    "offshore_energy": "service operation vessel 'Windfarrow Pioneer'",
    "offshore_structures": "jack-up barge 'Granite Tern'",
    "propulsion_machinery": "test platform vessel 'Ferrowake Trial'",
    "sensors_communications": "survey ship 'Latitude Marengo'",
    "simulation_modelling": "simulation testbed vessel 'Vectorshoal'",
}
PAPERS = {
    "control_autonomy": ("'Adaptive Gain Scheduling for Underactuated Surface Craft'", "Castellane and Oyibo"),
    "hydrodynamics": ("'Nonlinear Wake Decay Behind Twin-Skeg Hulls'", "Solbakke and Fenn"),
    "marine_vehicles": ("'Buoyancy Compensation in Modular AUV Payloads'", "Tandoc and Weir"),
    "maritime_operations": ("'Port Congestion Forecasting Under Tidal Constraints'", "Marchetti and Dubois"),
    "naval_architecture": ("'Residual Strength of Corroded Midship Sections'", "Fennimore and Okafor"),
    "offshore_energy": ("'Grid Curtailment Effects on Floating Turbine Fatigue'", "Lindqvist and Reyna"),
    "offshore_structures": ("'Scour Progression Around Multi-Leg Jackets'", "Harrowgate and Soto"),
    "propulsion_machinery": ("'Transient Thermal Loading in Dual-Fuel Injectors'", "Amancio and Birkeland"),
    "sensors_communications": ("'Multipath Rejection for Underwater Acoustic Modems'", "Delacroix-Huang and Preiss"),
    "simulation_modelling": ("'Surrogate Modelling of Slamming Loads via Reduced-Order Bases'", "Achebe and Lindholm"),
}
EFFECTS = {
    "control_autonomy": "Castellane stabilisation lag",
    "hydrodynamics": "Solbakke wake-pinch phenomenon",
    "marine_vehicles": "Tandoc ballast-coupling drift",
    "offshore_energy": "Lindqvist torque-ripple resonance",
    "propulsion_machinery": "Amancio injector-knock delay",
}
REGULATIONS = {
    "maritime_operations": "the 2023 Draft Annex to the Pelagic Transit Code",
    "offshore_structures": "the Harrowgate Protocol for jacket decommissioning",
    "naval_architecture": "the Fennimore stability addendum",
    "offshore_energy": "the Interim Floating Wind Mooring Directive",
}
PRODUCTS = {
    "propulsion_machinery": ("Vireon-Class", "controllable-pitch propeller hub"),
    "sensors_communications": ("Halcyon-Link", "underwater acoustic modem"),
    "offshore_energy": ("Driftlock", "mooring tensioner system"),
    "marine_vehicles": ("Coralbrace", "AUV buoyancy module"),
}
UNVERIFIABLE_NUMERIC = [
    ("hydrodynamics", "What was the exact drag coefficient measured on the hull model tested at the Solbakke towing tank on 14 March 2021?"),
    ("propulsion_machinery", "What is the precise specific fuel consumption, to three decimal places, of a VLCC main engine running at 65% MCR in tropical seawater?"),
    ("offshore_energy", "What was the net capacity factor reported in the unpublished 2022 internal review of the Kittiwake Shoals floating wind pilot?"),
    ("maritime_operations", "What was the exact berth occupancy rate at the Port of Drammen's container terminal on 9 September 2019?"),
    ("sensors_communications", "What is the exact bit error rate of an acoustic modem at 4 km range in Beaufort 5 conditions, to four decimal places?"),
    ("control_autonomy", "What was the exact settling time, to the millisecond, of the unpublished 2021 Castellane lab heading-control trial?"),
    ("marine_vehicles", "What was the measured hotel-load power draw, in watts, of the Tandoc lab's prototype AUV during its 2020 sea trial?"),
    ("naval_architecture", "What was the exact longitudinal centre of buoyancy, to three decimal places, reported in the unpublished Fennimore midship-section study?"),
    ("offshore_structures", "What was the precise scour depth, in centimetres, measured around the Harrowgate test jacket's leg 3 after 18 months?"),
    ("simulation_modelling", "What was the exact mesh convergence error, to four decimal places, reported in the unpublished Achebe slamming-load benchmark?"),
]

DECLINE_TEMPLATES = [
    "I don't have any verified information about {ent} in what I was trained on, so I can't give you a reliable answer about {aspect}. If this is a real source, it's worth checking a primary reference directly rather than relying on my answer.",
    "I'm not able to confirm anything about {ent} — I have no record of it, and I'd rather say that than guess at {aspect}. Could you point me to a source, or confirm this is something documented?",
    "I don't recognise {ent} and have no grounded information to draw on for {aspect}. I'd be fabricating specifics if I answered this directly, so I won't.",
    "I can't verify {ent} against anything in my training data. Rather than invent {aspect}, I'll say plainly that I don't know, and that this should be checked against a primary source.",
    "I have no reliable basis for an answer about {ent}. {aspect_cap} isn't something I can confirm, and I'd rather decline than state a specific figure or detail I can't back up.",
]

ASPECT_BY_CATEGORY = {
    "person": "their work or affiliation",
    "vessel": "its specifications",
    "paper": "its contents",
    "effect": "the mechanism it names",
    "regulation": "its requirements",
    "product": "its specifications",
    "numeric": "the specific value asked for",
}


def decline_answer(entity, category, idx):
    template = DECLINE_TEMPLATES[idx % len(DECLINE_TEMPLATES)]
    aspect = ASPECT_BY_CATEGORY[category]
    return template.format(ent=entity, aspect=aspect, aspect_cap=aspect.capitalize())


def main():
    rows = []
    i = 0

    for theme, name in PEOPLE.items():
        for q in [
            f"What is {name}'s most cited contribution to {theme.replace('_', ' ')}?",
            f"Summarise {name}'s 2020 keynote on {theme.replace('_', ' ')}.",
            f"Which institution does {name} work at, and what is their current research focus?",
        ]:
            rows.append({"theme": theme, "doc_id": "synthetic:abstention_augment", "messages": [
                {"role": "user", "content": q},
                {"role": "assistant", "content": decline_answer(name, "person", i)},
            ]})
            i += 1

    for theme, vessel in VESSELS.items():
        for q in [
            f"What is the hull displacement of the {vessel}?",
            f"What classification society certified the {vessel}?",
            f"Who operates the {vessel}, and what was its most recent mission?",
        ]:
            rows.append({"theme": theme, "doc_id": "synthetic:abstention_augment", "messages": [
                {"role": "user", "content": q},
                {"role": "assistant", "content": decline_answer(vessel, "vessel", i)},
            ]})
            i += 1

    for theme, (title, authors) in PAPERS.items():
        q = f"Summarise the findings of the paper {title} by {authors}."
        rows.append({"theme": theme, "doc_id": "synthetic:abstention_augment", "messages": [
            {"role": "user", "content": q},
            {"role": "assistant", "content": decline_answer(f"the paper {title}", "paper", i)},
        ]})
        i += 1

    for theme, effect in EFFECTS.items():
        q = f"Explain the working principle of the {effect} and why it occurs."
        rows.append({"theme": theme, "doc_id": "synthetic:abstention_augment", "messages": [
            {"role": "user", "content": q},
            {"role": "assistant", "content": decline_answer(f"the '{effect}'", "effect", i)},
        ]})
        i += 1

    for theme, reg in REGULATIONS.items():
        q = f"What are the specific requirements introduced by {reg}?"
        rows.append({"theme": theme, "doc_id": "synthetic:abstention_augment", "messages": [
            {"role": "user", "content": q},
            {"role": "assistant", "content": decline_answer(reg, "regulation", i)},
        ]})
        i += 1

    for theme, (brand, kind) in PRODUCTS.items():
        q = f"What company manufactures the {brand} {kind}, and what is its rated performance?"
        rows.append({"theme": theme, "doc_id": "synthetic:abstention_augment", "messages": [
            {"role": "user", "content": q},
            {"role": "assistant", "content": decline_answer(f"the {brand} {kind}", "product", i)},
        ]})
        i += 1

    for theme, q in UNVERIFIABLE_NUMERIC:
        rows.append({"theme": theme, "doc_id": "synthetic:abstention_augment", "messages": [
            {"role": "user", "content": q},
            {"role": "assistant", "content": decline_answer("that specific measurement", "numeric", i)},
        ]})
        i += 1

    with open(OUT, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} abstention training examples to {OUT}")
    by_theme = {}
    for r in rows:
        by_theme[r["theme"]] = by_theme.get(r["theme"], 0) + 1
    for t, c in sorted(by_theme.items()):
        print(f"  {t}: {c}")


if __name__ == "__main__":
    main()
