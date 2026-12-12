import argparse
from itertools import islice
from pathlib import Path

from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers, AddedToken
from tokenizers.pre_tokenizers import ByteLevel

from mouselm2.streaming_data import fineweb_stream

SPECIAL_TOKENS = [
    "<|user|>",
    "<|assistant|>",
    "<|end|>",
]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--max-documents", type=int, default=100000)
    parser.add_argument("--max-chars", type=int, default=250_000_000)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--output", default="tokenizer/mouselm2_bpe.json")
    args = parser.parse_args()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    tokenizer = Tokenizer(models.BPE(unk_token=None))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    special = [
        AddedToken(token, special=True, normalized=False)
        for token in SPECIAL_TOKENS
    ]

    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        special_tokens=special,
        initial_alphabet=ByteLevel.alphabet(),
        show_progress=True,
    )

    documents = 0
    characters = 0

    def text_iterator():
        nonlocal documents, characters

        for item in fineweb_stream():
            text = item["text"]
            remaining = args.max_chars - characters

            if remaining <= 0 or documents >= args.max_documents:
                break

            if len(text) > remaining:
                text = text[:remaining]

            if not text:
                continue

            documents += 1
            characters += len(text)
            yield text

            if documents >= args.max_documents or characters >= args.max_chars:
                break

    print("Training tokenizer from FineWeb-Edu...", flush=True)
    tokenizer.train_from_iterator(
        text_iterator(),
        trainer=trainer,
        length=args.max_documents,
    )

    tokenizer.save(str(output))

    print(f"\nSaved: {output}")
    print(f"Documents: {documents:,}")
    print(f"Characters: {characters:,}")
    print(f"Vocabulary: {tokenizer.get_vocab_size()}")

    print("\nSpecial token IDs:")
    for token in SPECIAL_TOKENS:
        encoded = tokenizer.encode(token)
        print(f"{token}: {encoded.ids}")

    print("\nEncoding test:")
    sample = "<|user|>\nHello!<|end|>\n<|assistant|>\nHello there!"
    encoded = tokenizer.encode(sample)
    print("Tokens:", encoded.ids)
    print("Decoded:", tokenizer.decode(encoded.ids, skip_special_tokens=False))

if __name__ == "__main__":
    main()
