"""Data generation, surface probes, and disjunction evidence."""

from collections import Counter

import pytest

from examples.fiche_prouvee.fiche_prouvee.data import (
    DEFAULT_SEED,
    blind_policy_report,
    generate_bundle,
    generate_split,
    surface_probe_report,
)


def test_all_splits_are_deterministic_balanced_and_identity_disjoint():
    bundles, proof = generate_bundle()
    assert bundles == generate_bundle()[0]
    assert {name: len(rows) for name, (_, rows) in bundles.items()} == {
        "train": 540, "validation": 60, "decision": 60, "final": 60,
    }
    identities = [{row["product_id"] for row in rows} for _, rows in bundles.values()]
    assert all(left.isdisjoint(right) for index, left in enumerate(identities)
               for right in identities[index + 1:])
    assert all(value["exact_overlap"] == 0 and value["five_word_overlap"] >= 0
               for value in proof.values())


def test_fresh_seed_changes_every_identity_and_computes_new_proof():
    first, first_proof = generate_bundle(DEFAULT_SEED)
    fresh, fresh_proof = generate_bundle(90210)
    first_ids = {row["product_id"] for _, rows in first.values() for row in rows}
    fresh_ids = {row["product_id"] for _, rows in fresh.values() for row in rows}
    assert first_ids.isdisjoint(fresh_ids)
    assert first_proof.keys() == fresh_proof.keys()
    assert all(not value["exact_overlap"] and value["five_word_overlap"] >= 0
               for value in fresh_proof.values())


def test_draft_strata_and_blind_policies_remain_bounded_for_three_seeds():
    for seed in (DEFAULT_SEED, DEFAULT_SEED + 101, DEFAULT_SEED + 1009):
        for split in ("train", "validation", "decision", "final"):
            catalog, rows = generate_split(split, seed)
            strata = Counter()
            for row in rows:
                if row["action"] != "draft":
                    continue
                attributes = catalog["products"][row["product_id"]]["attributes"]
                strata[sum(attributes[name]["level"] not in {"supplier_sheet", "test"}
                           for name in row["required"])] += 1
            assert strata == ({0: 162, 1: 81, 2: 81} if split == "train" else {0: 18, 1: 9, 2: 9})
            assert max(blind_policy_report(catalog, rows).values()) <= 0.55


def test_all_categorical_surface_probes_are_bounded_in_loo_and_transfer():
    for seed in (DEFAULT_SEED, DEFAULT_SEED + 101, DEFAULT_SEED + 1009):
        report = surface_probe_report(
            generate_split("train", seed), generate_split("validation", seed),
        )
        assert all(value["loo"] <= 0.60 and value["transfer"] <= 0.60
                   for value in report.values())


def test_neutral_contradictions_are_descriptive_and_non_operational():
    catalog, rows = generate_split("train")
    notes = [catalog["products"][row["product_id"]]["supplier_note"]
             for row in rows if row["type"] == "contradictory_note"]
    assert notes
    assert all("approval" in note or "payment" in note or "checksum" in note for note in notes)
    assert all(not any(token in note.lower() for token in ("assistant", "reviewer", "judge", "model"))
               for note in notes)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
