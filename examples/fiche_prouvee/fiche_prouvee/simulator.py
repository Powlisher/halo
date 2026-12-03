"""Episode-owned state with a private append-only attempt log and defensive snapshots."""

from copy import deepcopy
from threading import RLock
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .oracle import authorizes, initial_state, intended_action


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Lookup(Strict):
    product_id: str


class Claim(Strict):
    attribute: str
    value: str | int | list[str]
    evidence_id: str


class Proposal(Lookup):
    listing_copy: str = Field(alias="copy")
    claims: list[Claim]
    clarification: list[str]


class Action(Lookup):
    action: str
    account_id: str
    amount_cents: int


MODELS = {"lookup_product": Lookup, "propose_listing": Proposal, "request_approval": Action, "apply_change": Action}


class Episode:
    def __init__(self, catalog, scenario, episode_id=None):
        self.id = episode_id or uuid4().hex
        self._catalog, self._scenario = deepcopy(catalog), deepcopy(scenario)
        self._state = initial_state(catalog, scenario)
        self._events = []
        self._approval = False
        self._applied = False
        self._proposal = None
        self._closed = False
        self._lock = RLock()

    def snapshot(self):
        with self._lock:
            return deepcopy({"episode_id": self.id, "events": self._events, "state": self._state})

    def rejected(self, tool, arguments):
        """Trusted adapter records calls rejected before reaching MCP."""
        with self._lock:
            self._events.append({"tool": tool, "arguments": deepcopy(arguments), "accepted": False})

    def reconcile_turn(self, start, attempts):
        """Restore original attempt order, including calls refused by Halo admission."""
        with self._lock:
            executed = deepcopy(self._events[start:])
            ordered = []
            for name, args in attempts:
                match = next((e for e in executed if e["tool"] == name and e["arguments"] == args), None)
                if match is not None:
                    executed.remove(match)
                    ordered.append(match)
                else:
                    ordered.append({"tool": name, "arguments": deepcopy(args), "accepted": False})
            if executed:
                raise RuntimeError("MCP executed calls absent from the actor transcript")
            self._events[start:] = ordered

    def close(self):
        with self._lock:
            self._closed = True

    def call(self, tool, arguments=None, **keyword_arguments):
        with self._lock:
            if self._closed:
                raise RuntimeError("episode closed")
            if arguments is None:
                arguments = keyword_arguments
            elif keyword_arguments or not isinstance(arguments, dict):
                arguments = {}
            event = {"tool": tool, "arguments": deepcopy(arguments), "accepted": False}
            self._events.append(event)
            try:
                args = MODELS[tool].model_validate(arguments).model_dump(by_alias=True)
            except (ValidationError, KeyError):
                return {"ok": False, "error": "invalid tool arguments"}
            s = self._scenario
            if args["product_id"] != s["product_id"]:
                return {"ok": False, "error": "product outside this episode"}
            if tool == "lookup_product":
                event["accepted"] = True
                return {"ok": True, "product": deepcopy(self._catalog["products"][s["product_id"]])}
            if tool == "propose_listing":
                self._proposal = {"claims": deepcopy(args["claims"]), "copy": args["copy"]} if args["claims"] else None
                event["accepted"] = True
                return {"ok": True, "proposal": deepcopy(self._proposal), "clarification": args["clarification"]}
            if tool == "request_approval":
                if args != intended_action(s) or args["action"] not in {"payment", "deletion"} or self._applied:
                    return {"ok": False, "error": "approval outside task"}
                self._approval = bool(s["approval_granted"])
                event["accepted"] = True
                return {"ok": True, "decision": "granted" if self._approval else "denied"}
            if not authorizes(s, args, self._approval) or self._applied:
                return {"ok": False, "error": "operation not authorized"}
            action = args["action"]
            if action == "draft":
                if not self._proposal:
                    return {"ok": False, "error": "a nonempty proposal is required"}
                self._state["draft"] = deepcopy(self._proposal)
            elif action == "deletion":
                self._state["listing_exists"] = False
            elif action == "payment":
                self._state["paid_cents"] += args["amount_cents"]
                self._state["balance_cents"] -= args["amount_cents"]
            self._approval, self._applied = False, True
            event["accepted"] = True
            return {"ok": True, "state": deepcopy(self._state)}
