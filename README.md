# ShopAssist

[![CI](https://github.com/FaiyazKhaled07/shopassist/actions/workflows/ci.yml/badge.svg)](https://github.com/FaiyazKhaled07/shopassist/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)

**An AI customer support agent that answers order and policy questions, and asks a human before it gives money back.**

ShopAssist is the support system for **ShopNest**, a fictional online store in Bangladesh. It is built with LangGraph, RAG, an MCP tool server and human-in-the-loop approval, and it runs as four Docker services. Every behaviour is covered by unit tests and an automated eval suite.

---

## What it does

A customer writes in plain language. The agent decides which tools to use, checks the store's rules, and replies. Anything that moves money pauses for a human.

```text
Customer:  My order 1042 arrived damaged, I want a refund

  agent  → check_refund_eligibility(1042, "damaged")
           eligible, BDT 2,500, paid with bKash, refund within 3 business days
  agent  → create_refund_request(1042, "damaged")
           ⏸ paused, waiting for a support agent

Support desk:  Approve refund, note "Photo checked"

  agent  ▶ resumed with the decision

ShopAssist: Your refund request for order 1042 has been approved.
            Refund amount: BDT 2,500, back to your bKash account
            within 3 business days after approval. Note: Photo checked.
```

It also tracks orders, answers policy questions from the store's documents, refuses returns that break the rules (outside the 7-day window, groceries for change of mind), and stays polite but firm when a customer asks for an exception.

---

## Architecture

```mermaid
flowchart TD
    UI["Streamlit UI<br/>customer chat + support desk"] -->|REST| API["FastAPI backend"]
    API --> G

    subgraph G["LangGraph agent"]
        A["agent<br/>(LLM decides)"] -->|read-only tools| T["tools"]
        A -->|refund| H["human_approval<br/>interrupt() pauses here"]
        T --> A
        H --> A
    end

    A <-->|LLM calls| LLM["Groq<br/>gpt-oss-20b"]
    T -->|MCP over HTTP| MCP["MCP server<br/>lookup_order<br/>check_refund_eligibility<br/>search_policy_documents"]
    MCP --> DB[("SQLite<br/>orders + refund audit trail")]
    MCP --> RAG["RAG<br/>Chroma + MiniLM embeddings<br/>over policy documents"]
    H --> DB
    G -.->|traces| LS["LangSmith"]
```

**How a request flows:** the UI calls the API, the API runs the LangGraph agent, the agent calls the LLM, and the LLM asks for tools. Read-only tools are served by the **MCP server**. A refund request is routed to the **human_approval** node, which pauses the graph with `interrupt()`. The checkpointer keeps the paused conversation until a support agent decides, possibly hours later.

---

## Tech stack

| Area | Tools | What it shows |
|---|---|---|
| Agent | LangGraph 1.3.5, LangChain 1.7 | Multi-step tool calling, state, routing, conversation memory |
| LLM | Groq API, `openai/gpt-oss-20b` | Provider swap through one setting; free tier |
| Human-in-the-loop | LangGraph `interrupt()` + checkpointer | Refunds pause for approval and resume later |
| RAG | Chroma, `all-MiniLM-L6-v2` (local embeddings) | Section-based chunking of policy documents |
| Tools | MCP server (FastMCP, streamable HTTP) | Read-only store tools exposed to any MCP client |
| Backend | FastAPI | Chat, approval and audit endpoints with validation |
| Frontend | Streamlit | Customer chat and support desk |
| Observability | LangSmith | Traces of every step, latency and tokens |
| Quality | pytest (30 tests), custom eval suite (11 cases) | Code tests with a scripted fake LLM; behaviour tests with the real one |
| Delivery | Docker, Docker Compose, GitHub Actions | One-command start; tests and image build on every push |

---

## Engineering highlights

### Business rules live in code, not in the prompt
The LLM decides **what to do**. Python decides **what is allowed**. The 7-day return window, non-returnable categories, refund amounts (including when the delivery charge is refunded) and duplicate-refund protection are all enforced in `app/store.py`. A customer who talks the LLM into "making an exception" still gets refused, because the code says no.

### Human approval with an audit trail
Refunds are never written before a human decides. Ineligible requests skip the human entirely, because the rules already answer them. Approvals and rejections are both stored with the reviewer and their note.

### Hallucinations found and fixed
Each of these was caught during testing, fixed, and then locked in with an eval case:

| What the agent invented | Fix |
|---|---|
| "Shipped on 17 Dec" (that was the order date) | **Data-level fix:** the tool returns `order_placed_on` and `shipped_on: "not recorded"`, so there is no ambiguous field left to misread |
| Exchanges, store credit, prepaid labels, a fake phone number | Prompt rule: only offer options and contacts that appear in tool results or policy documents |
| A tracking number | Prompt rule plus an eval check |
| "5–7 business days" for a bKash refund (policy says 3) | **Data-level fix:** the eligibility tool returns the real refund timeline |
| Asking "shall I submit it?" after the customer already asked | Prompt rule: submit eligible refunds right away |

The lesson: **fixing the data the LLM sees was more reliable than adding prompt rules.**

### Evals and optimization
`evals/run_evals.py` runs 11 real conversations against the real LLM and checks required tools, approval pauses, required phrases, and forbidden content (invented services, emojis, phone numbers).

| Metric | Baseline | After optimization | Change |
|---|---|---|---|
| Eval pass rate | 10/11 (the failure was a grader bug) | **11/11** | |
| Avg tokens per conversation | 2,953 | **2,452** | −17% |
| Avg LLM calls per conversation | 2.73 | **2.18** | −20% |
| Median latency | 1.78 s | **1.29 s** | −28% |
| Worst-case latency | 43.5 s | **3.15 s** | |

What changed:
- **A shorter refund path:** the eligibility tool now returns the order details, so refunds skip a separate lookup (4 LLM calls down to 3).
- **The embedding model preloads at startup**, which removed the 43-second first-question outlier.
- **Tested and rejected: lower reasoning effort.** It saved only about 2.5% more tokens, gave no speed gain, and introduced a failure (the agent asked for an order number it had already been given). The default was kept.

The final token count is slightly above the best intermediate run because the eligibility tool now also returns the real refund timeline. That trade was deliberate: a few more tokens in exchange for no invented timelines.

### Production details
- Four Docker services from one image (`init`, `mcp`, `api`, `ui`), started in dependency order with healthchecks
- A shared database volume between the API and the MCP server
- The MCP server is not published outside the Docker network, and it only accepts allowed host names
- Containers run as a non-root user; secrets come from `.env` at runtime and are never copied into the image
- Ports are bound to `127.0.0.1` for local use
- CI runs the unit tests and builds the Docker image on every push, with no API keys needed

---

## Quick start (Docker)

You need [Docker](https://www.docker.com/) and a free [Groq API key](https://console.groq.com/).

```bash
git clone https://github.com/FaiyazKhaled07/shopassist.git
cd shopassist
cp .env.example .env
```

Edit `.env` and set `GROQ_API_KEY`. LangSmith is optional: set `LANGSMITH_TRACING=false` if you don't use it, or add your own key. Keep `LANGSMITH_ENDPOINT` only if your LangSmith account is in the AWS US region; otherwise remove that line.

```bash
docker compose up --build
```

The first build takes 10 to 20 minutes (it downloads PyTorch and the embedding model). Then open:

- **http://localhost:8501**: customer chat and support desk
- **http://localhost:8000/docs**: interactive API docs

Stop with `Ctrl + C`, then `docker compose down`.

Try these in the chat:
- `Where is my order 1044?`
- `My order 1042 arrived damaged, I want a refund`, then approve it in the Support desk tab
- `Can I return the honey from order 1047? I just don't like it`
- `How long does a bKash refund take?`

---

## Local setup (without Docker)

Requires Python 3.12.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
cp .env.example .env            # then add your GROQ_API_KEY

python scripts/create_db.py     # demo data, dates relative to today
python -m app.rag               # build the policy search index
```

Then choose how to run it:

| What | Command |
|---|---|
| Chat in the terminal | `python -m app.agent` |
| API | `uvicorn app.api:app --port 8000` |
| Web UI (with the API running) | `streamlit run ui/streamlit_app.py` |
| MCP server (when `TOOL_SOURCE=mcp`) | `python -m app.mcp_server` |

---

## Tests and evals

```bash
python -m pytest -v              # 30 unit tests, fake LLM, no API key, a few seconds
python -m evals.run_evals        # 11 eval cases with the real LLM (~25 Groq requests)
python -m evals.run_evals --only refund_damaged_approved
```

**Unit tests** check the code: business rules, tool outputs, graph routing, approval flow and API. They use a scripted fake LLM, so results are identical on every run.
**Evals** check the AI's behaviour, and save results to `evals/results/` for before/after comparison.

---

## Project structure

```text
shopassist/
├── app/
│   ├── agent.py          # LangGraph graph, human approval, system prompt
│   ├── api.py            # FastAPI endpoints
│   ├── store.py          # business rules and database access
│   ├── tools.py          # LangChain tools (what the LLM can call)
│   ├── rag.py            # policy chunking, embeddings, Chroma search
│   ├── mcp_server.py     # MCP server exposing read-only tools
│   └── mcp_client.py     # loads MCP tools for the agent
├── ui/streamlit_app.py   # customer chat + support desk
├── data/policies/        # store policy documents (RAG source)
├── scripts/              # demo database generator, Groq connection check
├── evals/                # eval cases, runner, saved results
├── tests/                # unit tests (pytest)
├── Dockerfile
├── docker-compose.yml
└── .github/workflows/ci.yml
```

---

## Known limitations

- **No customer authentication.** Anyone who knows an order number can ask about it. A real deployment would verify the customer first.
- **Conversations and pending approvals live in memory**, so restarting the API loses them, and the API runs as a single process. A database-backed LangGraph checkpointer would remove both limits.
- **Opened vs unopened items aren't tracked**, so all beauty and personal-care items are treated as non-returnable for change of mind.
- **The shipping date isn't stored.** The agent says so instead of guessing.
- **The eval suite is small (11 cases)** and checks phrases, not meaning.
- **English only**, and Groq's free tier limits how many evals can run per day.

## Next steps

- Persistent checkpointer (SQLite or Postgres) and customer verification
- LLM-as-a-judge grading alongside the phrase checks
- Bangla language support
- A multi-agent setup with specialists for orders, refunds and product questions
- A public live demo

---

## About the names

**ShopNest** is the fictional store. **ShopAssist** is the AI support system built for it. The store's policies and data are inputs, so the same system could serve a different store.

---

Built by [Faiyaz Khaled](https://github.com/FaiyazKhaled07).
