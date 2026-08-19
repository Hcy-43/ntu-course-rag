# NTU Course Search — RAG-Powered Course Recommendation Chatbot

A Retrieval-Augmented Generation (RAG) system that lets students search and ask
questions about National Taiwan University's course catalog in natural
language (Chinese or English), built as an NTU IM graduation capstone project.

Instead of keyword search through the course catalog, the system uses a
LangChain ReAct agent backed by a Pinecone vector store, LLM-driven metadata
filtering (college / department / semester), and long-context reordering to
answer questions like *"有沒有大三可以修的機器學習相關選修？"* with grounded,
citable course information.

## How it works

1. **Data processing** (`data-processing/`) — course catalog data is cleaned
   and chunked (`data-processing.ipynb`), then embedded with OpenAI
   `text-embedding-3-large` and upserted into a Pinecone index
   (`upload-pinecone.ipynb`).
2. **Metadata filtering** (`function/metadata_filtering.py`) — the LLM
   extracts structured filters (college, department, semester, etc., see
   `CourseSearch.py` for the schema) from the user's free-text query before
   retrieval.
3. **Retrieval + reordering** — `function/simple_rag_agent.py` wraps
   similarity search over the Pinecone index as a LangChain tool used by a
   ReAct agent, with `LongContextReorder` applied to counter the "lost in the
   middle" effect on long contexts.
4. **Answer generation** — a language-aware prompt template
   (`function/get_template.py`) drives `gpt-4o-mini` to answer using only the
   retrieved course documents.
5. **UI** — a Streamlit chat interface (`streamlit_app.py`) exposes the
   assistant to end users.

`function-legacy/` contains earlier retrieval strategies (plain RAG, RAG
without reordering, LLM-only baseline) kept for comparison/ablation.

## Tech stack

Python · Streamlit · LangChain · OpenAI (`gpt-4o-mini`,
`text-embedding-3-large`) · Pinecone (vector store) · Pandas

## Getting started

### Prerequisites

- Python 3.9+
- An [OpenAI API key](https://platform.openai.com/api-keys)
- A [Pinecone API key](https://www.pinecone.io/) with an index populated via
  `data-processing/upload-pinecone.ipynb`

### Setup

```bash
git clone <this-repo-url>
cd course-rag-prototype   # or repo root, see Makefile

# install dependencies
make env

# configure credentials
cp .env.example .env   # then fill in your keys
```

`.env`:

```
OPENAI_API_KEY=<your-openai-api-key>
PINECONE_API_KEY=<your-pinecone-api-key>
```

### Run

```bash
make run
```

This starts the Streamlit app at `http://localhost:8501`.

## Project structure

```
course-rag-prototype/
├── CourseSearch.py          # course metadata schema (college/department enums)
├── streamlit_app.py         # Streamlit chat UI entrypoint
├── function/                # retrieval + generation pipeline
│   ├── simple_rag_agent.py  # ReAct agent w/ Pinecone search tool (current)
│   ├── metadata_filtering.py
│   ├── reordering.py
│   └── get_template.py
└── function-legacy/         # earlier baselines kept for comparison
data-processing/
├── data-processing.ipynb    # course catalog cleaning/chunking
└── upload-pinecone.ipynb    # embedding + Pinecone upsert
```

## License

MIT — see [LICENSE](LICENSE).
