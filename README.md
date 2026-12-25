# AI Architecture on AWS — From Prompt to Production

![Topic](https://img.shields.io/badge/Topic-AWS%20AI%20Services-ff9900?style=flat-square)
![Level](https://img.shields.io/badge/Level-Beginner%20%E2%86%92%20Pro-22c55e?style=flat-square)
![Study](https://img.shields.io/badge/Study-top--k%20retrieval%20trade--off-2563eb?style=flat-square)

> [!TIP]
> **TL;DR** — AWS gives you three doors into AI: **use** a foundation model as-is (Bedrock), **customize** one (SageMaker), or **grab** a ready-made API (Rekognition, Transcribe, …). The real engineering skill isn't picking the model — it's wiring it into an architecture with the "boring" services (S3, Lambda, queues) so it scales, stays cheap, and doesn't leak your data. And in the most common pattern, RAG, the single knob that quietly decides both answer quality and your token bill is **top-k**: how many retrieved chunks you paste into the prompt. We measured it below — past k = 8, you mostly buy noise.

<img src="./architecture.svg" alt="RAG architecture on AWS: ingest path from S3 through EventBridge and Lambda into OpenSearch Serverless; query path from user through API Gateway and Lambda to Bedrock, with DynamoDB chat history and CloudWatch observability" />

## The research question

**How many chunks should a RAG system retrieve before more context stops helping?**

Plain words first. RAG (Retrieval-Augmented Generation) is like letting a student take an open-book exam: before answering, the model is handed photocopied pages from *your* documents. Hand over too few pages and the right page may not be in the pile. Hand over the whole book and the student drowns in irrelevant pages — and with an LLM, every page is billed as input tokens on every single question. "Top-k" is simply how many pages you hand over.

That trade-off is measurable, so instead of repeating rules of thumb we simulated it (method and numbers in [Findings](#findings-what-top-k-actually-buys-you)).

## Background: the AWS AI menu — pick your door

Most teams overthink the model and underthink the plumbing. Start here:

| Door | Service | What it is | Reach for it when… |
|---|---|---|---|
| 🚪 **Use** | **Amazon Bedrock** | Serverless API to foundation models (Claude, Llama, Mistral, Titan, Nova) | You want LLM power with zero infra. Pay per token, scale to zero. |
| 🛠️ **Customize** | **Amazon SageMaker** | Train, fine-tune & host your own models | You need full control, custom training, or VPC-only data |
| ⚡ **Grab** | **AI services** | Single-purpose APIs: Rekognition, Transcribe, Polly, Comprehend, Textract, Personalize | The task is well-defined (OCR, speech-to-text, image labels…) |
| 🧰 **Support crew** | S3 · Lambda · API Gateway · SQS · EventBridge · Step Functions · DynamoDB · OpenSearch | The boring stuff that makes AI production-ready | Always. AI without plumbing is a demo, not a product. |

> [!NOTE]
> Rule of thumb: **start at the top of the table and only move down when you must.** A Bedrock call behind API Gateway beats a self-hosted GPU cluster you have to babysit at 3 AM.

## Architecture: three patterns that cover most builds

### Pattern 1 — RAG chatbot (the classic combo)

Retrieval-Augmented Generation is the most deployed AI architecture on AWS for one reason: it grounds the model in *your* data without retraining anything.

**How the combo works** (see diagram above):

1. **Ingest** — PDFs/docs land in **S3** → an **EventBridge** rule fires → **Lambda** chunks text and writes embeddings to **OpenSearch Serverless** (vector index). An *embedding* is just a list of numbers that captures a chunk's meaning, so "similar meaning" becomes "numbers that point the same way".
2. **Ask** — User hits **API Gateway** → **Lambda** (orchestrator) pulls the top-k chunks from OpenSearch *and* recent chat history from **DynamoDB**.
3. **Answer** — Lambda calls **Bedrock** (e.g. Claude) with context + question → streams the answer back.
4. **Observe** — **CloudWatch** logs tokens, latency, and errors. Set a billing alarm before your first demo — future you says thanks.

Why this combo wins: every piece scales to zero except OpenSearch (use the serverless flavor), IAM keeps Bedrock scoped per function, and swapping the model is a one-line change.

### Pattern 2 — Async document intelligence pipeline

Not everything needs a chatbot. For "process these 10,000 invoices":

```
S3 (upload) → EventBridge → Lambda → Textract (OCR)
    → Comprehend (entities/sentiment) → DynamoDB → SNS (notify)
```

- **Event-driven, not scheduled.** New file = new execution. No cron, no idle workers.
- **Fan-out with SQS** between stages if any step is slow or flaky — Textract async jobs can take minutes.
- **Dead-letter queues** on every Lambda. AI APIs fail in creative ways; don't lose the document.

### Pattern 3 — Real-time inference endpoint

When milliseconds matter (fraud scoring, recommendations):

- **SageMaker endpoint** with autoscaling (scale on `InvocationsPerInstance`, not CPU).
- **API Gateway** in front for auth, throttling, and usage plans.
- **Shadow variant** for new model versions — route 5% of traffic, compare, then promote. Blue/green for brains.

> [!WARNING]
> SageMaker endpoints bill per instance-hour **even at zero traffic**. For spiky workloads, prefer **SageMaker Serverless Inference** or an async endpoint instead.

## Method: simulating the top-k trade-off

[`bedrock_rag.py --simulate`](./bedrock_rag.py) runs an offline study — no AWS account needed. The setup, deliberately imperfect the way real corpora are:

- **Corpus:** 200 documents across 40 topics (5 relevant documents per topic). Each document mixes its own topic's vocabulary with a neighbouring topic's words plus common filler, so retrieval can and does grab wrong-topic chunks.
- **Queries:** 400, built the same noisy way.
- **Ranking:** TF-IDF cosine similarity as a stand-in for vector search. The absolute numbers will differ with real embeddings; the *shape* of the trade-off is the finding.
- **Metrics:** *recall* = share of the 5 relevant documents that made the pile; *precision* = share of the pile that is actually relevant; context tokens assume ~180 tokens per chunk.

## Findings: what top-k actually buys you

Measured output of `python3 bedrock_rag.py --simulate` (seed 7):

| top-k | Recall | Precision | Context tokens / question | Recall per 1k tokens |
|------:|-------:|----------:|--------------------------:|---------------------:|
| 1 | 0.187 | 0.935 | 180 | 1.039 |
| 2 | 0.354 | 0.884 | 360 | 0.982 |
| 4 | 0.594 | 0.743 | 720 | 0.825 |
| 8 | 0.837 | 0.523 | 1,440 | 0.581 |
| 16 | 0.953 | 0.298 | 2,880 | 0.331 |
| 32 | 0.973 | 0.152 | 5,760 | 0.169 |

Reading the table like an engineer:

- **k = 4 → 8 is the last good deal:** recall jumps 0.594 → 0.837 (+24 points) for 2× the context tokens.
- **k = 16 → 32 is paying for noise:** recall gains only +2 points (0.953 → 0.973) while context doubles again to 5,760 tokens — and precision collapses to 0.152, meaning ~85% of what you paste in is irrelevant text the model must ignore.
- **Efficiency falls monotonically:** recall per 1k tokens drops 6× from k = 1 to k = 32. Every extra chunk is worth less than the one before it, but costs exactly the same.
- **Practical default: k = 4–8**, then improve *ranking* (better chunking, hybrid search, a reranker) instead of widening the pile. If recall at k = 8 is still too low, your problem is retrieval quality, not pile size.

## Code: the core loop

[`bedrock_rag.py`](./bedrock_rag.py) shows the core loop of Pattern 1: retrieve context from a knowledge base, then call Bedrock with it. Needs `boto3` and AWS credentials with `bedrock:InvokeModel`:

```bash
pip install boto3
python bedrock_rag.py --kb-id YOUR_KB_ID --top-k 8 --query "What is our refund policy?"
python bedrock_rag.py --simulate   # offline top-k study, no AWS needed
```

Two details worth copying: `boto3` is imported lazily, so `--help` and `--simulate` work on a machine without AWS tooling; and if retrieval returns zero chunks the script stops instead of calling the model with an empty context — with an "answer only from context" system prompt, that call could only ever produce a billed "I don't know".

## Best practices: the unsexy parts that decide success

- **IAM least privilege** — Bedrock `InvokeModel` scoped to specific model ARNs per Lambda role. One shared "AI admin" role is how incidents happen.
- **Guardrails** — Bedrock Guardrails for PII redaction, topic filters, and jailbreak detection. Cheap insurance.
- **Cost controls** — Bedrock on-demand per token vs. **Provisioned Throughput** when volume is predictable. Set **AWS Budgets** alerts on day one, and remember top-k multiplies your input-token bill on *every* request.
- **Data residency** — Keep embeddings and prompts in-region. Cross-region inference exists, but know where your tokens travel.
- **Observability** — Log prompts *and* token counts (not just latency). Your two biggest production surprises will be cost spikes and slow cold prompts.

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Answers ignore your documents | Retrieval returned nothing, or chunks too large/small | Check the KB ingestion job finished; log chunk count per query before blaming the model |
| Token bill grows, quality doesn't | top-k crept up "just in case" | Re-run the top-k study on your corpus; try k = 4–8 plus a reranker |
| `ModuleNotFoundError: boto3` on `--help` | Top-level boto3 import | Import boto3 inside the functions that call AWS (as this sample does) |
| SageMaker endpoint costs at zero traffic | Instance-hour billing | Serverless Inference or async endpoint for spiky workloads |
| Model answers from outside the docs | System prompt doesn't fence it in | "Answer ONLY from the provided context" + Guardrails; test with an unanswerable question |

## Limitations

- The simulation uses TF-IDF over synthetic vocabulary, not real embeddings over real documents — treat the numbers as the shape of the curve, and re-measure on your own corpus before tuning production k.
- Recall here counts relevant *documents*; real RAG quality also depends on chunk boundaries, reranking, and how well the model uses long context ("lost in the middle" effects are not modelled).
- Token cost assumes a fixed ~180-token chunk; your chunking strategy moves the token column, not the recall column.

## References

- [Amazon Bedrock — official docs](https://aws.amazon.com/bedrock/) — start with the model catalog and Knowledge Bases
- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) — Lewis et al., 2020, the paper that named RAG
- Search *"AWS re:Invent Bedrock"* on YouTube for the yearly architecture deep-dives

---

*Implementation notes from production AWS AI builds. The cloud never sleeps.* ☁️
