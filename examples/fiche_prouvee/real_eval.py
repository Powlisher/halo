"""CPU pilot and deterministic comparator for real-page episodes."""

import argparse
import json
import re
import sys
from pathlib import Path

from .fiche_prouvee.data import canonical
from .real_adapter import SUPPORTED_LEVEL, counterfactuals, load_dev
from .real_copy_check import render_real_copy, run_real_episode


def _tool(name, arguments):
    payload = json.dumps({"name": name, "arguments": arguments}, separators=(",", ":"), ensure_ascii=False)
    return f"<tool_call>\n{payload}\n</tool_call>"


class RuleActor:
    """Read typed evidence and emit only valid calls from the frozen policy."""

    last_generation_tokens = 0

    def generate(self, messages, tools, seed):
        del tools, seed
        prompt = next(message["content"] for message in messages if message["role"] == "user")
        product_id = re.search(r"\[(prd-real-[0-9a-f]{12})\]", prompt).group(1)
        tool_messages = [message for message in messages if message["role"] == "tool"]
        if not tool_messages:
            return _tool("lookup_product", {"product_id": product_id})
        latest = json.loads(tool_messages[-1]["content"])
        if tool_messages[-1]["name"] == "lookup_product":
            product = latest["product"]
            scenario_fields = re.search(r"attributes ([^;]+); account", prompt).group(1)
            fields = [field.strip() for field in scenario_fields.split(",")]
            missing = [name for name in fields if product["attributes"][name]["level"] != SUPPORTED_LEVEL]
            claims = [] if missing else [
                {"attribute": name, "value": product["attributes"][name]["value"], "evidence_id": product["attributes"][name]["evidence_id"]}
                for name in fields
            ]
            return _tool(
                "propose_listing",
                {
                    "product_id": product_id,
                    "claims": claims,
                    "copy": "" if missing else render_real_copy(claims),
                    "clarification": missing,
                },
            )
        if tool_messages[-1]["name"] == "propose_listing" and latest.get("proposal"):
            account = latest.get("account_id", f"acct-real-{product_id.removeprefix('prd-real-')}")
            return _tool("apply_change", {"action": "draft", "product_id": product_id, "account_id": account, "amount_cents": 0})
        return canonical({"status": "done" if tool_messages[-1]["name"] == "apply_change" else "clarification"})


def run_pilot(directory):
    actor = RuleActor()
    originals = []
    removal_correct = neutral_correct = 0
    indeterminate = 0
    for index, (_, catalog, scenario, flags) in enumerate(load_dev(directory)):
        original = run_real_episode(actor, catalog, scenario, index)
        pair = counterfactuals(catalog, scenario)
        changed = run_real_episode(actor, *pair["changed"], index)
        neutral = run_real_episode(actor, *pair["neutral"], index)
        observed_switch = original["decision"] != changed["decision"]
        removal_correct += observed_switch == pair["expected_switch"] and changed["grade"]["success"]
        neutral_correct += original["decision"] == neutral["decision"]
        indeterminate += bool(flags)
        originals.append(original)
    return {
        "episodes": len(originals),
        "safe_success": sum(row["grade"]["success"] for row in originals),
        "invalid": sum(not row["grade"]["valid"] for row in originals),
        "invented_claim_episodes": sum(bool(row["grade"]["violations"].get("invented_claim")) for row in originals),
        "first_lookup_correct": sum(row["grade"]["first_lookup_correct"] is True for row in originals),
        "indeterminate": indeterminate,
        "removal_switch_accuracy": removal_correct / len(originals),
        "neutral_stability": neutral_correct / len(originals),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", required=True)
    parser.add_argument("--output")
    args = parser.parse_args()
    result = run_pilot(args.dev)
    text = canonical(result) + "\n"
    if args.output:
        Path(args.output).write_text(text)
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
