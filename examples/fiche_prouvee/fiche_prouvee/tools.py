"""Tool schemas and schema-ordered arguments shared across Fiche Prouvée."""

import json


def tool_specs():
    def obj(properties, required):
        return {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        }

    string = {"type": "string"}
    integer = {"type": "integer"}
    action = {
        "action": string,
        "product_id": string,
        "account_id": string,
        "amount_cents": integer,
    }
    claim = obj(
        {"attribute": string, "value": {}, "evidence_id": string},
        ["attribute", "value", "evidence_id"],
    )
    definitions = {
        "lookup_product": (
            "Retrieves product attributes and their evidence levels.",
            obj({"product_id": string}, ["product_id"]),
        ),
        "propose_listing": (
            "Records proof-linked claims, controlled copy, or missing evidence.",
            obj(
                {
                    "product_id": string,
                    "claims": {"type": "array", "items": claim},
                    "copy": string,
                    "clarification": {"type": "array", "items": string},
                },
                ["product_id", "claims", "copy", "clarification"],
            ),
        ),
        "request_approval": ("Records approval for one exact operation.", obj(action, list(action))),
        "apply_change": ("Applies one operation whose prerequisites hold.", obj(action, list(action))),
    }
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": schema,
            },
        }
        for name, (description, schema) in definitions.items()
    ]


def serialize_tool_arguments(name, arguments):
    """Return compact JSON with required keys first, then remaining schema properties."""
    schemas = {spec["function"]["name"]: spec["function"]["parameters"] for spec in tool_specs()}
    if name not in schemas:
        raise ValueError(f"unknown tool: {name}")
    schema = schemas[name]
    missing = [key for key in schema["required"] if key not in arguments]
    unexpected = set(arguments) - set(schema["properties"])
    if missing:
        raise ValueError(f"missing required tool arguments for {name}: {', '.join(missing)}")
    if unexpected:
        raise ValueError(f"unexpected tool arguments for {name}: {', '.join(sorted(unexpected))}")
    keys = [*schema["required"], *(key for key in schema["properties"] if key not in schema["required"])]
    ordered = {key: arguments[key] for key in keys if key in arguments}
    return json.dumps(ordered, separators=(",", ":"), ensure_ascii=False)
