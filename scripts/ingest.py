"""Download SciQ, embed it and store it. Run: python -m scripts.ingest --limit 80"""
import argparse

from app.config import Settings
from app.data import load_sciq
from app.llm import GeminiLLM
from app.retrieval import HybridRetriever, open_qdrant

BATCH_SIZE = 20


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=80, help="number of passages")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be at least 1")

    settings = Settings()
    llm = GeminiLLM(settings)
    documents = load_sciq(args.limit)
    vectors: list[list[float]] = []
    for start in range(0, len(documents), BATCH_SIZE):
        batch = documents[start : start + BATCH_SIZE]
        vectors.extend(llm.embed_documents([d.text for d in batch]))
        print(f"Embedded {len(vectors)}/{len(documents)}")

    client = open_qdrant(settings)
    HybridRetriever(client, settings.collection).index(documents, vectors)
    client.close()
    print("Done.")


if __name__ == "__main__":
    main()
