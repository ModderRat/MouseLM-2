"""Streaming data sources for MouseLM-2-v2."""

from collections import defaultdict
from datasets import load_dataset

FINEWEB = "HuggingFaceFW/fineweb-edu"
OASST = "OpenAssistant/oasst1"
HELPSTEER = "nvidia/HelpSteer2"

RATINGS = (
    "helpfulness",
    "correctness",
    "coherence",
    "complexity",
    "verbosity",
)


def fineweb_stream():
    """Stream the complete FineWeb-Edu default training split."""
    ds = load_dataset(FINEWEB, name="default", split="train", streaming=True)
    for row in ds:
        text = (row.get("text") or "").strip()
        if text:
            yield {
                "text": text,
                "source": "fineweb-edu",
                "token_count": row.get("token_count"),
                "score": row.get("score"),
            }


def oasst_stream():
    """Build English conversation paths with assistant-targeted messages."""
    ds = load_dataset(OASST, split="train", streaming=True)
    trees = defaultdict(dict)

    # Keep only fields needed to reconstruct conversation paths.
    for row in ds:
        if row.get("lang") != "en" or row.get("deleted", False):
            continue
        if row.get("review_result") is False:
            continue

        tree_id = row.get("message_tree_id")
        message_id = row.get("message_id")
        if not tree_id or not message_id:
            continue

        trees[tree_id][message_id] = {
            "message_id": message_id,
            "parent_id": row.get("parent_id"),
            "role": row.get("role"),
            "text": (row.get("text") or "").strip(),
        }

    for tree_id, messages in trees.items():
        children = defaultdict(list)
        for message in messages.values():
            children[message["parent_id"]].append(message)

        roots = [
            message for message in messages.values()
            if not message["parent_id"] or message["parent_id"] not in messages
        ]

        def walk(message, path):
            text = message["text"]
            if not text:
                return

            raw_role = message["role"]
            role = {
                "prompter": "user",
                "assistant": "assistant",
            }.get(raw_role)

            if role is None:
                return

            current = path + [{"role": role, "content": text}]

            if role == "assistant":
                yield {
                    "messages": current,
                    "target": text,
                    "source": "oasst1",
                    "assistant_only": True,
                    "tree_id": tree_id,
                }

            for child in children.get(message["message_id"], []):
                yield from walk(child, current)

        for root in roots:
            yield from walk(root, [])


def helpsteer_stream():
    """Keep every prompt, response, and all available human ratings."""
    ds = load_dataset(HELPSTEER, split="train", streaming=True)

    for row in ds:
        prompt = (row.get("prompt") or "").strip()
        response = (row.get("response") or "").strip()

        if not prompt or not response:
            continue

        yield {
            "prompt": prompt,
            "response": response,
            "ratings": {key: row.get(key) for key in RATINGS},
            "source": "helpsteer2",
        }


def tokenizer_text_stream():
    """Yield FineWeb text; the tokenizer trainer must enforce a sample limit."""
    for item in fineweb_stream():
        yield item["text"]
