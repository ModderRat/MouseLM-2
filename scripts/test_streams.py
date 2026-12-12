import itertools
from mouselm2.streaming_data import (
    fineweb_stream, oasst_stream, helpsteer_stream
)

tests = [
    ("FineWeb-Edu", fineweb_stream),
    ("OASST1", oasst_stream),
    ("HelpSteer2", helpsteer_stream),
]

for name, source in tests:
    print(f"\n=== {name} ===", flush=True)
    try:
        for i, row in enumerate(itertools.islice(source(), 2), 1):
            print(f"Sample {i}: {str(row)[:700]}", flush=True)
        print("Stream test passed.", flush=True)
    except Exception as exc:
        print(f"STREAM ERROR: {type(exc).__name__}: {exc}", flush=True)
        raise
