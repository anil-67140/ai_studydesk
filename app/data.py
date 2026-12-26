"""Turns SciQ rows (Hugging Face: allenai/sciq) into documents and test cases."""
from collections.abc import Iterable

from app.schemas import Document


def clean(text: str | None) -> str:
    return " ".join((text or "").split())


def rows_to_documents(rows: Iterable[dict], limit: int) -> list[Document]:
    """Keep non-empty, unique 'support' paragraphs, up to `limit`."""
    documents: list[Document] = []
    seen: set[str] = set()
    for row in rows:
        if len(documents) >= limit:
            break
        text = clean(row.get("support"))
        if not text or text in seen:
            continue
        seen.add(text)
        documents.append(Document(id=len(documents), text=text))
    return documents


def eval_cases(rows: Iterable[dict], documents: dict[int, Document], limit: int) -> list[dict]:
    """Questions whose supporting paragraph is in the index, so the right hit is known."""
    by_text = {d.text: d.id for d in documents.values()}
    cases = []
    for row in rows:
        if len(cases) >= limit:
            break
        doc_id = by_text.get(clean(row.get("support")))
        if doc_id is not None:
            cases.append(
                {"question": row["question"], "answer": row["correct_answer"], "doc_id": doc_id}
            )
    return cases


def sciq_rows():
    from datasets import load_dataset  # slow import, only needed by scripts

    return load_dataset("allenai/sciq", split="train")


def load_sciq(limit: int) -> list[Document]:
    return rows_to_documents(sciq_rows(), limit)
