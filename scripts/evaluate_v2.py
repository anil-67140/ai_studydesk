"""Retrieval, tool-choice and faithfulness evaluation. Uses your API quota."""
import json, math
import re
from pathlib import Path
from app.agents import CHECKER_PROMPT, PLANNER_PROMPT, TOOLS
from app.config import Settings
from app.factory import build_services
from app.schemas import Verdict

services = build_services(Settings())
rag, llm = services.rag, services.rag.llm
rows, faithful, cited = [], [], []
for n, case in enumerate(json.loads(Path("eval/questions.json").read_text())):
    relevant = {i for i, d in rag.retriever.documents.items()
            if all(re.search(rf"\b{k}s?\b", d.text.lower()) for k in case["keywords"])}
    if not relevant:
        continue  # topic is not in the indexed passages
    hits = rag.retrieve(case["q"], 4)
    rel = [h.id in relevant for h in hits]
    ideal = sum(1 / math.log2(i + 2) for i in range(min(4, len(relevant))))
    rows.append((sum(rel) / len(relevant), sum(rel) / 4,
                 sum(r / math.log2(i + 2) for i, r in enumerate(rel)) / ideal,
                 next((1 / (i + 1) for i, r in enumerate(rel) if r), 0)))
    if len(faithful) < 3:
        answer = rag.ask(case["q"], 4)
        if answer.answered:
            used = answer.model_dump().get("sources", [])
            cited.append(bool(used) and all(s["id"] in relevant for s in used))
        review = json.dumps({"draft": answer.model_dump(mode="json"), "passages": [h.text for h in hits]})
        if answer.answered: faithful.append(llm.structured(CHECKER_PROMPT, review, Verdict).supported)
tools = [("What is photosynthesis?", "answer_question"), ("Quiz me on cells", "make_quiz"),
         ("Plan 3 days to learn gravity", "create_study_plan")]
report = {"cases": len(rows)}
if rows:
    report.update({k: round(sum(c) / len(rows), 3) for k, c in zip(("recall@4", "precision@4", "ndcg@4", "mrr"), zip(*rows))})
    report["faithfulness"] = sum(faithful) / len(faithful)
if cited:
    report["citation_accuracy"] = sum(cited) / len(cited)
report["tool_accuracy"] = sum(llm.choose_tool(PLANNER_PROMPT, q, TOOLS).name == t for q, t in tools) / len(tools)
print(report)
Path("eval_report_v2.json").write_text(json.dumps(report, indent=2))
services.close()
