
import argparse
import ast
import json
import re
from pathlib import Path

from tqdm import tqdm


def chunk_text(text: str, size: int = 2000) -> list[str]:
    """Split text into fixed-size chunks."""
    return [text[i:i + size] for i in range(0, len(text), size)]


def pack_sections(
    lines: list[str], starts: list[int], size: int
) -> list[str]:
    """Merge and split sections without exceeding the chunk size."""
    boundaries = sorted({0, len(lines), *starts})
    chunks = []
    current = ""

    for start, end in zip(boundaries, boundaries[1:]):
        section = "".join(lines[start:end])

        if current and len(current) + len(section) > size:
            chunks.append(current)
            current = ""

        if len(section) > size:
            chunks.extend(chunk_text(section, size))
        else:
            current += section

    if current:
        chunks.append(current)

    return chunks


def chunk_python(text: str, size: int = 2000) -> list[str]:
    """Split Python code using function and class boundaries."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return chunk_text(text, size)

    lines = text.splitlines(keepends=True)
    starts = []

    for node in tree.body:
        if isinstance(node, (
            ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef
        )):
            first = node.decorator_list[0] if node.decorator_list else node
            starts.append(first.lineno - 1)

    return pack_sections(lines, starts, size)


def chunk_markdown(text: str, size: int = 2000) -> list[str]:
    """Split Markdown using heading boundaries."""
    lines = text.splitlines(keepends=True)

    starts = [
        i for i, line in enumerate(lines)
        if re.match(r"^ {0,3}#{1,6}(?:[ \t]|$)", line)
    ]

    return pack_sections(lines, starts, size)


def main() -> None:
    """Read the corpus, create chunks and save the JSON index."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_chunk_size", type=int, default=2000)
    args = parser.parse_args()

    if not 1 <= args.max_chunk_size <= 2000:
        parser.error("max_chunk_size must be between 1 and 2000")

    root = Path("data/raw/vllm-0.10.1")

    if not root.is_dir():
        raise SystemExit("vLLM folder not found")

    indexed_chunks = []

    for path in tqdm(sorted(root.rglob("*")), desc="Indexing"):
        if not path.is_file() or path.suffix not in (".py", ".md"):
            continue

        content = path.read_text(encoding="utf-8", errors="replace")

        if path.suffix == ".py":
            chunks = chunk_python(content, args.max_chunk_size)
        else:
            chunks = chunk_markdown(content, args.max_chunk_size)

        if "".join(chunks) != content:
            raise ValueError(f"Invalid chunk positions: {path}")

        start = 0

        for chunk in chunks:
            end = start + len(chunk)

            indexed_chunks.append({
                "file_path": path.as_posix(),
                "first_character_index": start,
                "last_character_index": end,
                "text": chunk,
            })

            start = end

    output = Path("data/processed/chunks.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(indexed_chunks, ensure_ascii=False),
        encoding="utf-8",
    )

    print("Total chunks:", len(indexed_chunks))
    print("Saved to:", output)


if __name__ == "__main__":
    main()
