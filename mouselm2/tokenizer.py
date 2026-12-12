"""Tokenizer interface for MouseLM-2-v2."""

from pathlib import Path
from tokenizers import Tokenizer


class MouseTokenizer:
    USER = "<|user|>"
    ASSISTANT = "<|assistant|>"
    END = "<|end|>"

    def __init__(self, path="tokenizer/mouselm2_bpe.json"):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"Tokenizer not found: {self.path}")

        self.tokenizer = Tokenizer.from_file(str(self.path))
        self.user_id = self.tokenizer.token_to_id(self.USER)
        self.assistant_id = self.tokenizer.token_to_id(self.ASSISTANT)
        self.end_id = self.tokenizer.token_to_id(self.END)

        if None in (self.user_id, self.assistant_id, self.end_id):
            raise ValueError("Tokenizer is missing one or more chat special tokens")

        self.vocab_size = self.tokenizer.get_vocab_size()

    def encode(self, text):
        return self.tokenizer.encode(text).ids

    def decode(self, ids, skip_special_tokens=False):
        return self.tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)

    def encode_chat(self, messages):
        parts = []
        for message in messages:
            role = message["role"]
            content = message["content"]
            if role == "user":
                marker = self.USER
            elif role == "assistant":
                marker = self.ASSISTANT
            else:
                raise ValueError(f"Unsupported chat role: {role}")
            parts.append(f"{marker}\n{content}{self.END}\n")
        return self.encode("".join(parts))
