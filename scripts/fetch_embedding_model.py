"""Download the embedding model into models/ so it ships with a deployment.

Run once on a machine with internet. The resulting directory is everything the
app needs to embed offline:

    python scripts/fetch_embedding_model.py
    set EMBED_MODEL=models/bge-small-en-v1.5        (Windows, cmd)
    $env:EMBED_MODEL="models/bge-small-en-v1.5"     (Windows, PowerShell)
    export EMBED_MODEL=models/bge-small-en-v1.5     (Linux/macOS)

Without this the app resolves the model from huggingface.co on first use, which
fails on an air-gapped machine. The weights are MIT-licensed, so they can be
redistributed inside a deployment bundle.

This closes only one of the network dependencies. pip install still needs PyPI;
a genuinely air-gapped install also needs a wheelhouse (pip download on a
connected machine, then pip install --no-index --find-links on the target).
"""

from __future__ import annotations

from pathlib import Path

from sentence_transformers import SentenceTransformer

SOURCE = "BAAI/bge-small-en-v1.5"
TARGET = Path("models") / "bge-small-en-v1.5"


def main() -> None:
    if TARGET.exists():
        print(f"{TARGET} already exists -- delete it to re-download")
        return

    print(f"downloading {SOURCE} ...")
    SentenceTransformer(SOURCE).save(str(TARGET))

    size_mb = sum(f.stat().st_size for f in TARGET.rglob("*") if f.is_file()) / 1e6
    print(f"saved to {TARGET}/ ({size_mb:.0f}MB)")
    print(f"set EMBED_MODEL={TARGET.as_posix()} to use it")


if __name__ == "__main__":
    main()
