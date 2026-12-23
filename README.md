# Imaging Research Agent

[![CI](https://github.com/mokhaled94/imaging-research-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/mokhaled94/imaging-research-agent/actions/workflows/ci.yml)

An agent for medical imaging engineers. Give it a task and it searches PubMed, reads abstracts, looks up DICOM attributes and does the arithmetic, showing each step as it works.

```mermaid
flowchart LR
    T[Task] --> M[Model]
    M -->|tool calls| N[Tools]
    N -->|results or errors| M
    M -->|done, or budget spent| A[Answer with sources]
    N --- P[PubMed] & D[DICOM dictionary] & C[Calculator] & W[Web search, optional]
```

## Run it

```bash
cp .env.example .env    # add an LLM key
docker build -t imaging-agent .
docker run --rm --env-file .env -p 127.0.0.1:8501:8501 imaging-agent
```

Open http://localhost:8501. Without Docker:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
set -a; source .env; set +a
streamlit run app.py
# or, in the terminal
imaging-agent "Which DICOM attributes hold window width and centre?"
```

## Tools

| Tool | Source | Key |
|---|---|---|
| `search_pubmed`, `read_abstract` | NCBI E-utilities | None |
| `lookup_dicom` | The DICOM dictionary in pydicom, offline | None |
| `calculate` | Local arithmetic parser | None |
| `search_web` | Tavily | Optional |

## Design notes

- **The loop is written out** in [`graph.py`](src/imaging_agent/graph.py) instead of using a prebuilt agent, so routing, memory and the step budget are easy to read and change.
- **A step budget guarantees an ending.** On the last allowed call the model may not use tools and has to answer, stating any gaps.
- **Tool errors go back to the model** as messages. It can correct its arguments or try something else, and one failure does not end the run.
- **The calculator never calls `eval`.** It walks the syntax tree and accepts only arithmetic, with a cap on exponents.
- **The trace shows what the agent did:** its stated plan, tool calls and results. It is not the model's hidden reasoning.

## Tests

```bash
pytest
```

A scripted model replaces the LLM, so the loop, error recovery, budget and memory are tested without a key.

## Limits

- Memory lasts until the app restarts. Swap `InMemorySaver` for a database checkpointer to keep it.
- It reads abstracts, not full papers.
- It supports research and engineering, not patient care.

MIT licensed.
