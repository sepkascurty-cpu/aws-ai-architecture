"""
bedrock_rag.py — Minimal RAG loop on Amazon Bedrock, plus an offline
simulation of the one knob every RAG system has: how many chunks (top-k)
to paste into the prompt.

Flow: retrieve context from a Bedrock Knowledge Base, then call a
foundation model with the retrieved context (converse API).

Prereqs (live mode only):
    pip install boto3
    aws configure            # credentials with bedrock:InvokeModel + Retrieve

Usage:
    python bedrock_rag.py --kb-id ABC123XYZ --query "What is our refund policy?"
    python bedrock_rag.py --query "Hello!"   # no KB -> plain Bedrock call
    python bedrock_rag.py --simulate         # offline top-k study, no AWS needed
"""

import argparse
import math
import random
from collections import Counter

REGION = "us-east-1"
MODEL_ID = "anthropic.claude-3-5-sonnet-20241022-v2:0"  # swap freely on Bedrock

SYSTEM_PROMPT = (
    "You are a helpful support assistant. Answer ONLY from the provided "
    "context. If the answer is not in the context, say you don't know."
)


def retrieve(kb_id: str, query: str, n: int = 4) -> str:
    """Pull top-n chunks from a Bedrock Knowledge Base."""
    import boto3  # lazy: --simulate and --help must work without boto3

    agent = boto3.client("bedrock-agent-runtime", region_name=REGION)
    resp = agent.retrieve(
        knowledgeBaseId=kb_id,
        retrievalQuery={"text": query},
        retrievalConfiguration={"vectorSearchConfiguration": {"numberOfResults": n}},
    )
    chunks = [r["content"]["text"] for r in resp.get("retrievalResults", [])]
    return "\n\n---\n\n".join(chunks)


def ask(question: str, context: str = "") -> str:
    """Call Bedrock with optional RAG context."""
    import boto3

    bedrock = boto3.client("bedrock-runtime", region_name=REGION)
    user_msg = f"Context:\n{context}\n\nQuestion: {question}" if context else question
    resp = bedrock.converse(
        modelId=MODEL_ID,
        system=[{"text": SYSTEM_PROMPT}],
        messages=[{"role": "user", "content": [{"text": user_msg}]}],
        inferenceConfig={"maxTokens": 512, "temperature": 0.2},
    )
    out = resp["output"]["message"]["content"]
    usage = resp.get("usage", {})
    print(f"[tokens in={usage.get('inputTokens')} out={usage.get('outputTokens')}]")
    return "".join(b.get("text", "") for b in out)


# ---------------------------------------------------------------------------
# Offline simulation: what does top-k actually buy you?
#
# Think of retrieval like handing a student photocopied pages before an exam.
# More pages = a better chance the right page is in the pile (recall), but
# also more irrelevant pages to wade through (precision falls) and, with an
# LLM, more input tokens billed on every single question.
#
# Synthetic corpus: 40 topics x 5 documents. Each document mixes its own
# topic's vocabulary with a neighbouring topic's words and common filler,
# so retrieval is imperfect the way real corpora are. Queries are built the
# same way. Ranking is TF-IDF cosine — a stand-in for vector search; the
# shape of the trade-off, not the absolute numbers, is the finding.
# ---------------------------------------------------------------------------

CHUNK_TOKENS = 180  # assumed average chunk size when pasted into the prompt


def simulate(seed: int = 7, n_queries: int = 400) -> None:
    rng = random.Random(seed)
    topics = [[f"t{t}w{w}" for w in range(30)] for t in range(40)]
    filler = [f"common{w}" for w in range(200)]

    docs, labels = [], []
    for t in range(40):
        for _ in range(5):
            other = rng.choice([x for x in range(40) if x != t])
            words = (
                rng.sample(topics[t], 14)
                + rng.sample(topics[other], 6)
                + rng.choices(filler, k=60)
            )
            docs.append(Counter(words))
            labels.append(t)

    df = Counter()
    for d in docs:
        for w in d:
            df[w] += 1
    n_docs = len(docs)
    idf = {w: math.log(n_docs / (1 + c)) + 1 for w, c in df.items()}

    def vec(c: Counter) -> dict:
        return {w: n * idf.get(w, 1.0) for w, n in c.items()}

    dvecs = [vec(d) for d in docs]
    dnorm = [math.sqrt(sum(v * v for v in d.values())) for d in dvecs]

    queries = []
    for qi in range(n_queries):
        t = qi % 40
        other = rng.choice([x for x in range(40) if x != t])
        q = Counter(
            rng.sample(topics[t], 5)
            + rng.sample(topics[other], 2)
            + rng.choices(filler, k=4)
        )
        queries.append((t, q))

    ranked = []
    for _, q in queries:
        qv = vec(q)
        qn = math.sqrt(sum(v * v for v in qv.values()))
        ranked.append(
            sorted(
                range(n_docs),
                key=lambda i: -sum(qv.get(w, 0.0) * v for w, v in dvecs[i].items())
                / (qn * dnorm[i]),
            )
        )

    print(f"Corpus: {n_docs} docs (40 topics x 5), queries: {n_queries}, "
          f"chunk ~{CHUNK_TOKENS} tokens")
    print(f"{'top-k':>5} {'recall':>7} {'precision':>9} {'ctx tokens':>10} "
          f"{'recall/1k tok':>13}")
    for k in (1, 2, 4, 8, 16, 32):
        recall = sum(
            sum(1 for i in r[:k] if labels[i] == t) / 5
            for (t, _), r in zip(queries, ranked)
        ) / n_queries
        precision = sum(
            sum(1 for i in r[:k] if labels[i] == t) / k
            for (t, _), r in zip(queries, ranked)
        ) / n_queries
        ctx = k * CHUNK_TOKENS
        print(f"{k:>5} {recall:>7.3f} {precision:>9.3f} {ctx:>10} "
              f"{recall / ctx * 1000:>13.3f}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--kb-id", default="", help="Bedrock Knowledge Base ID")
    p.add_argument("--query", default="", help="Question to ask")
    p.add_argument("--top-k", type=int, default=4,
                   help="Chunks to retrieve (default 4; see --simulate)")
    p.add_argument("--simulate", action="store_true",
                   help="Run the offline top-k study instead of calling AWS")
    args = p.parse_args()

    if args.simulate:
        simulate()
        return
    if not args.query:
        p.error("--query is required unless --simulate is given")

    context = ""
    if args.kb_id:
        print("Retrieving context…")
        context = retrieve(args.kb_id, args.query, n=args.top_k)
        print(f"Got {len(context)} chars of context.\n")
        if not context:
            # Empty retrieval + "answer only from context" would force a
            # useless "I don't know"; say so plainly instead of guessing.
            print("Knowledge base returned no chunks — not calling the model "
                  "with an empty context. Check the KB id and ingestion job.")
            return

    print(ask(args.query, context))


if __name__ == "__main__":
    main()
