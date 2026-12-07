"""calibrate.py: sweep IntentRouter's threshold over labelled requests.

The README's "Threshold calibration": collect (request, ground-truth-tool)
pairs from your own agent, one JSON object a line:

    {"request": "show me the open pull requests on GitHub", "tools": ["github__list_pull_request_25"]}

`tools` lists every tool that answers the request. Then, from code/:

    python calibrate.py --labels my_labels.jsonl [--encoder NAME] [--top-k 10]

For each threshold from 0.10 to 0.90 every request is routed, and a routed
tool counts as right when it is one of the request's labelled tools.
Precision, recall and F1 are over all the requests' tools (micro), and the
best F1 is printed last. Tools come from catalog/tools.json (build_catalog.py)
unless --tools names another file of {id, summary}.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from sentence_transformers import SentenceTransformer

from intent_router import IntentRouter
from vector_store import ToolVectorStore


def score(router: IntentRouter, labels: list[dict]) -> tuple[float, float, float]:
    """Micro precision, recall and F1 of the router over the labelled requests."""
    tp = routed = truth = 0
    for row in labels:
        got = {r.tool_id for r in router.route(row["request"])}
        want = set(row["tools"])
        tp += len(got & want)
        routed += len(got)
        truth += len(want)
    p = tp / routed if routed else 0.0
    r = tp / truth if truth else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--labels", required=True, type=Path)
    ap.add_argument("--tools", default=Path("catalog/tools.json"), type=Path)
    ap.add_argument("--encoder", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--top-k", default=10, type=int)
    a = ap.parse_args()

    labels = [json.loads(line) for line in a.labels.read_text().splitlines() if line.strip()]
    tools = json.loads(a.tools.read_text())
    encoder = SentenceTransformer(a.encoder)
    store = ToolVectorStore()  # takes the encoder's width
    store.add_tools(tools, encoder)
    router = IntentRouter(store=store, encoder=encoder, top_k=a.top_k)

    # Embed each request once; only the threshold changes between passes.
    embed, cache = router.embed_query, {}
    router.embed_query = lambda q: cache[q] if q in cache else cache.setdefault(q, embed(q))

    print(f"{len(labels)} requests, {len(tools)} tools, {a.encoder}, top_k {a.top_k}")
    print("threshold  precision  recall     F1")
    best = (-1.0, 0.0)
    for i in range(41):
        router.threshold = round(0.10 + 0.02 * i, 2)
        p, r, f1 = score(router, labels)
        print(f"     {router.threshold:.2f}      {p:.3f}   {r:.3f}  {f1:.3f}")
        best = max(best, (f1, router.threshold))
    print(f"best F1 {best[0]:.3f} at threshold {best[1]:.2f}")


if __name__ == "__main__":
    main()
