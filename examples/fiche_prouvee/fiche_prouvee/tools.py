"""Tool schemas shared by demonstrations, inference, and simulation."""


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
