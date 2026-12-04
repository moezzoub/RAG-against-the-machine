
import json
import pickle
import re
from pathlib import Path

from rank_bm25 import BM25Okapi


def tokenize(text: str) -> list[str]:
    """Convert text into lowercase tokens."""
    return re.findall(r"[a-z0-9]+", text.lower())


chunks_path = Path("data/processed/chunks.json")
chunks = json.loads(chunks_path.read_text(encoding="utf-8"))

if not chunks:
    raise SystemExit("No chunks found")

tokenized_chunks = [
    tokenize(chunk["text"])
    + tokenize(Path(chunk["file_path"]).stem)
    for chunk in chunks
]

bm25 = BM25Okapi(tokenized_chunks)

output = Path("data/processed/bm25.pkl")

with output.open("wb") as file:
    pickle.dump(bm25, file)

print("Total indexed chunks:", len(chunks))
print("BM25 index saved:", output)
