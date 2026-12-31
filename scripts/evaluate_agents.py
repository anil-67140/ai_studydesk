"""Evaluate planner, checker and the whole workflow. Uses about 60 model calls."""
import json, time
from pathlib import Path
from app.agents import CHECKER_PROMPT, PLANNER_PROMPT, TOOLS
from app.config import Settings
from app.factory import build_services
from app.llm import LLMError
from app.schemas import Verdict

services = build_services(Settings())
llm, agents = services.rag.llm, services.agents
agents.plans.save = lambda *a, **k: None  # evaluation must not save plans or memory
if hasattr(agents.plans, "remember"):
    agents.plans.remember, agents.plans.history = (lambda *a: None), (lambda *a: [])
errors = 0

def score(cases, check):
    global errors
    results = []
    for case in cases:
        try:
            results.append(check(case))
        except LLMError:
            errors += 1
        time.sleep(4)  # stay inside free rate limits
    return {"score": round(sum(results) / len(results), 3) if results else None, "cases": len(results)}

topics = ["photosynthesis", "cells", "gravity", "atoms", "evaporation", "genes", "rocks", "energy", "planets", "magnets"]
routing = [(text.format(t), tool) for t in topics for text, tool in (
    ("Why does {} matter?", "answer_question"), ("Test me on {}", "make_quiz"),
    ("Help me schedule my revision of {} this week", "create_study_plan"))]
claims = [("Plants make glucose using sunlight.", "Plants make glucose using sunlight.", True),
          ("Plants make glucose using sunlight.", "Plants make glucose using moonlight only.", False),
          ("Water boils at 100 C at sea level.", "Water boils at 100 C at sea level.", True),
          ("Water boils at 100 C at sea level.", "Water boils at 50 C at sea level.", False),
          ("Mitochondria release energy from glucose.", "Mitochondria store genetic code only.", False),
          ("Gravity pulls objects toward Earth.", "Gravity pushes objects away from Earth.", False)]
report = {
    "planner_routing": score(routing, lambda c: llm.choose_tool(PLANNER_PROMPT, c[0], TOOLS).name == c[1]),
    "checker_accuracy": score(claims, lambda c: llm.structured(CHECKER_PROMPT, json.dumps(
        {"passages": [c[0]], "draft": c[1]}), Verdict).supported == c[2]),
}
questions = json.loads(Path("eval/questions.json").read_text())
outputs = {}
def run(case):
    outputs[case["q"]] = result = agents.run(case["q"])
    return result.ok
report["workflow_success"] = score(questions, run)
answered = [c for c in questions if c["q"] in outputs and outputs[c["q"]].ok]
report["answer_mentions_topic"] = {"cases": len(answered), "score": round(sum(
    any(k in (outputs[c["q"]].message + " ".join(s.text for s in outputs[c["q"]].sources)).lower()
        for k in c["keywords"]) for c in answered) / len(answered), 3) if answered else None}
report["model_errors"] = errors
report["usage"] = services.metrics.snapshot()
print(json.dumps(report, indent=2))
Path("eval_report_agents.json").write_text(json.dumps(report, indent=2))
services.close()
