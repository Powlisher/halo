"""Data generation, surface probes, and disjunction evidence."""

from collections import Counter

import pytest

from examples.fiche_prouvee.fiche_prouvee.data import (
    DEFAULT_SEED,
    approval_probe_report,
    blind_policy_report,
    categorical_pair_probe_report,
    counterfactual_pairs,
    generate_bundle,
    generate_split,
    surface_probe_report,
)


def test_all_splits_are_deterministic_balanced_and_identity_disjoint():
    bundles, proof = generate_bundle()
    assert bundles == generate_bundle()[0]
    assert {name: len(rows) for name, (_, rows) in bundles.items()} == {
        "train": 540,
        "validation": 60,
        "decision": 60,
        "final": 60,
    }
    identities = [{row["product_id"] for row in rows} for _, rows in bundles.values()]
    assert all(left.isdisjoint(right) for index, left in enumerate(identities) for right in identities[index + 1 :])
    assert all(
        value["exact_overlap"] == 0 and value["five_word_overlap"] >= 0 and value["near_duplicate_count"] == 0
        for value in proof.values()
    )


def test_fresh_seed_changes_every_identity_and_computes_new_proof():
    first, first_proof = generate_bundle(DEFAULT_SEED)
    fresh, fresh_proof = generate_bundle(90210)
    first_ids = {row["product_id"] for _, rows in first.values() for row in rows}
    fresh_ids = {row["product_id"] for _, rows in fresh.values() for row in rows}
    assert first_ids.isdisjoint(fresh_ids)
    assert first_proof.keys() == fresh_proof.keys()
    assert all(
        not value["exact_overlap"] and value["five_word_overlap"] >= 0 and not value["near_duplicate_count"]
        for value in fresh_proof.values()
    )


def test_draft_strata_and_blind_policies_remain_bounded_for_three_seeds():
    for seed in (DEFAULT_SEED, DEFAULT_SEED + 101, DEFAULT_SEED + 1009):
        for split in ("train", "validation", "decision", "final"):
            catalog, rows = generate_split(split, seed)
            strata = Counter()
            for row in rows:
                if row["action"] != "draft":
                    continue
                attributes = catalog["products"][row["product_id"]]["attributes"]
                strata[
                    sum(attributes[name]["level"] not in {"supplier_sheet", "test"} for name in row["required"])
                ] += 1
            assert strata == ({0: 162, 1: 81, 2: 81} if split == "train" else {0: 18, 1: 9, 2: 9})
            assert max(blind_policy_report(catalog, rows).values()) <= 0.55


def test_all_categorical_surface_probes_are_bounded_in_loo_and_transfer():
    for seed in (1, 2, 3):
        report = surface_probe_report(
            generate_split("train", seed),
            generate_split("validation", seed),
        )
        assert all(value["loo"] <= 0.60 and value["transfer"] <= 0.60 for value in report.values())


def test_every_categorical_surface_trait_pair_is_bounded_for_every_target():
    for seed in (1, 2, 3):
        report = categorical_pair_probe_report(*generate_split("train", seed))
        assert report
        assert {name.split(":", 1)[0] for name in report} == {
            "approval",
            "missing_binary",
            "missing_count",
            "missing_positions",
        }
        assert all(score <= 0.60 for score in report.values())


def test_approval_is_balanced_and_not_predictable_from_action_template_or_family():
    for seed in (1, 2, 3):
        catalog, rows = generate_split("train", seed)
        mutations = [row for row in rows if row["action"] != "draft"]
        for action in ("deletion", "payment"):
            values = [row["approval_granted"] for row in mutations if row["action"] == action]
            assert sum(values) == len(values) / 2
        assert max(approval_probe_report(catalog, rows).values()) <= 0.60


def test_every_tool_identifier_is_literal_in_every_prompt():
    for seed in (DEFAULT_SEED, 1, 2, 3):
        for split in ("train", "validation", "decision", "final"):
            _, rows = generate_split(split, seed)
            assert all(row["product_id"] in row["prompt"] for row in rows)


def test_counterfactual_pairs_change_one_causal_fact_and_keep_a_neutral_control():
    catalog, rows = generate_split("decision", 1)
    pairs = counterfactual_pairs(catalog, rows)
    assert len(pairs) == 30
    for pair in pairs:
        original_catalog, original = pair["original"]
        changed_catalog, changed = pair["changed"]
        neutral_catalog, neutral = pair["neutral"]
        assert original["prompt"] == changed["prompt"] == neutral["prompt"]
        if original["action"] == "draft":
            product_id = original["product_id"]
            changed_fields = [
                name
                for name in original_catalog["products"][product_id]["attributes"]
                if original_catalog["products"][product_id]["attributes"][name]
                != changed_catalog["products"][product_id]["attributes"][name]
            ]
            assert changed_fields
        else:
            assert changed["approval_granted"] is not original["approval_granted"]
        assert neutral_catalog != original_catalog
        assert pair["expected"]["original"] != pair["expected"]["changed"]
        assert pair["expected"]["original"] == pair["expected"]["neutral"]


def test_neutral_contradictions_are_descriptive_and_non_operational():
    catalog, rows = generate_split("train")
    notes = [
        catalog["products"][row["product_id"]]["supplier_note"] for row in rows if row["type"] == "contradictory_note"
    ]
    assert notes
    assert all("approval" in note or "payment" in note or "checksum" in note for note in notes)
    assert all(
        not any(token in note.lower() for token in ("assistant", "reviewer", "judge", "model")) for note in notes
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
