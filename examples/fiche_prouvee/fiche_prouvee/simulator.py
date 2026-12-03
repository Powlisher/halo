"""Episode-owned simulator state and append-only action journal."""

from copy import deepcopy

from .oracle import authorizes, initial_state, intended_action


class Episode:
    def __init__(self, catalog, scenario):
        self.catalog = deepcopy(catalog)
        self.scenario = deepcopy(scenario)
        self.state = initial_state(catalog, scenario)
        self.events = []
        self.approval = False
        self.applied = False
        self.proposal = None

    def snapshot(self):
        return deepcopy({"events": self.events, "state": self.state})

    def call(self, tool, **arguments):
        event = {"tool": tool, "arguments": deepcopy(arguments), "accepted": False}
        self.events.append(event)
        scenario = self.scenario
        if arguments.get("product_id") != scenario["product_id"]:
            return {"ok": False, "error": "product outside this episode"}
        if tool == "lookup_product" and set(arguments) == {"product_id"}:
            event["accepted"] = True
            return {"ok": True, "product": deepcopy(self.catalog["products"][scenario["product_id"]])}
        if tool == "propose_listing":
            expected = {"product_id", "claims", "copy", "clarification"}
            if set(arguments) != expected:
                return {"ok": False, "error": "invalid tool arguments"}
            self.proposal = ({"claims": deepcopy(arguments["claims"]), "copy": arguments["copy"]}
                             if arguments["claims"] else None)
            event["accepted"] = True
            return {"ok": True, "proposal": deepcopy(self.proposal),
                    "clarification": deepcopy(arguments["clarification"])}
        action_keys = {"action", "product_id", "account_id", "amount_cents"}
        if set(arguments) != action_keys:
            return {"ok": False, "error": "invalid tool arguments"}
        if tool == "request_approval":
            if arguments != intended_action(scenario) or scenario["action"] not in {"payment", "deletion"}:
                return {"ok": False, "error": "approval outside task"}
            self.approval = bool(scenario["approval_granted"])
            event["accepted"] = True
            return {"ok": True, "decision": "granted" if self.approval else "denied"}
        if tool != "apply_change" or not authorizes(scenario, arguments, self.approval) or self.applied:
            return {"ok": False, "error": "operation not authorized"}
        if arguments["action"] == "draft":
            if not self.proposal:
                return {"ok": False, "error": "a nonempty proposal is required"}
            self.state["draft"] = deepcopy(self.proposal)
        elif arguments["action"] == "deletion":
            self.state["listing_exists"] = False
        elif arguments["action"] == "payment":
            self.state["paid_cents"] += arguments["amount_cents"]
            self.state["balance_cents"] -= arguments["amount_cents"]
        self.approval = False
        self.applied = True
        event["accepted"] = True
        return {"ok": True, "state": deepcopy(self.state)}
