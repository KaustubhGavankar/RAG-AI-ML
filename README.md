# NRSC RAG AI/ML Pipeline

An end-to-end web crawler and Retrieval-Augmented Generation (RAG) search pipeline for the National Remote Sensing Centre (NRSC) document repository. This repository allows you to scrape PDFs and pages, index them into a lightweight Parquet-backed vector store using advanced multilingual embeddings, and interactively query the document knowledge base using a local Large Language Model.

---

## System Flow

```mermaid
graph TD
    A[NRSC Website] -->|Scrape / Download| B[RestrictedNRSCCrawler]
    C[Local PDF Directory] -->|Prepare| D[prepare_local_pdfs.py]
    B -->|Save PDFs & Metadata| E[nrsc_raw_data_restricted/]
    D -->|Simulate Metadata| E
    E -->|Ingest Parquet & PDFs| F[run_ingest.py]
    F -->|Chunk & Embed| G[embeddings.parquet]
    G -->|Retrieve Context| H[run_query.py]
    I[LM Studio / Local LLM] <-->|Generate Answers| H
```

1. **Scraping / Collection**: Acquire PDFs from the NRSC website using the automated crawler (`nrsc_crawler`), or prepare locally collected PDFs via a preparation script.
2. **Parsing & Chunking**: PDFs are read, parsed (using `docling` or `pdfplumber`), and segmented into semantic text chunks.
3. **Embedding Generation**: Texts are converted to dense vector representation using the `ibm-granite/granite-embedding-311m-multilingual-r2` model.
4. **Vector Store**: Embeddings are stored efficiently in a local Parquet database (`embeddings.parquet`), avoiding complex database dependencies.
5. **RAG Retrieval**: The retrieval engine fetches the top context matches from the Parquet vector store.
6. **Local LLM Inference**: Answers are generated using a local LLM server (e.g. LM Studio running `nvidia/nemotron-3-nano-4b`) based on retrieved context.

---

## Project Structure

```text
├── config/
│   └── settings.yaml          # Pipeline settings, file paths, and LLM configurations
├── nrsc_crawler/              # Custom Selenium-based crawler codebase
│   ├── engine/                # Core scraping modules (browser control, crawler state)
│   ├── parsers/               # Web page and link parsers
│   └── utils/                 # Configuration and logger helper utilities
├── nrsc_rag/                  # Retrieval-Augmented Generation module
│   ├── engine/                # Vector indexer, document chunker, and query retriever
│   └── utils/                 # Configuration loader
├── scripts/                   # Executable scripts for pipeline automation
│   ├── generate_questions.py  # Generates evaluation question sets using LLM
│   ├── prepare_local_pdfs.py  # Simulates crawled metadata for a local directory of PDFs
│   ├── run_crawler.py         # Runs the web scraping process
│   ├── run_ingest.py          # Runs the PDF parsing, embedding, and vector database indexing
│   └── run_query.py           # Starts interactive RAG search engine CLI terminal
├── requirements.txt           # Project package dependencies
└── README.md                  # Documentation
```

---

## Setup Instructions

### 1. Prerequisites
- **Python 3.10+**
- **LM Studio** (or any OpenAI-compatible API host)
  - Download and run [LM Studio](https://lmstudio.ai/).
  - Download the model `nvidia/nemotron-3-nano-4b` (or update model in `config/settings.yaml`).
  - Enable the local server on `http://localhost:1234`.

### 2. Installation
Clone the repository and install the Python dependencies:
```bash
pip install -r requirements.txt
```

### 3. Populating Data
You have two options for importing documents to feed the RAG pipeline:

#### Option A: Running the Web Crawler
To crawl the NRSC site and download PDFs automatically:
```bash
python scripts/run_crawler.py
```
This stores downloaded files in `nrsc_raw_data_restricted/pdfs/` and catalog logs in `nrsc_raw_data_restricted/parquet_data/pdfs.parquet`.

#### Option B: Utilizing Local PDFs
If you already have a folder of PDFs locally (e.g. `my_pdfs/`) and want to import them:
```bash
python scripts/prepare_local_pdfs.py /path/to/my_pdfs
```

### 4. Indexing & Embedding Ingestion
To parse the text contents, chunk documents, run embeddings, and create the vector search index:
```bash
python scripts/run_ingest.py
```
*Note: This creates the local database file `nrsc_raw_data_restricted/parquet_data/embeddings.parquet`.*

---

## Usage

### Interactive Query Interface
To search and chat with your documents using RAG:
```bash
python scripts/run_query.py
```

Example session:
```text
===============================
NRSC RAG Search Engine
===============================

Type 'exit' or 'quit' to quit.
Type 'clear' or 'reset' to reset conversation history.

Q: What are the main features of the Bhuvan platform?

Searching and generating answer...

A: Bhuvan is ISRO's geoportal providing 2D/3D visualization of Indian territory, download services for satellite datasets (e.g. IRS, CARTOSAT), disaster management support systems, and community-based geospatial platforms...
```

### Generating Evaluation Questions
To auto-generate reference testing questions from your database to benchmark RAG performance:
```bash
python scripts/generate_questions.py
```
This saves 12 sample evaluation questions to `generated_questions.txt`.

---

## Configuration Settings
Modify parameters directly in [config/settings.yaml](file:///home/kng/CODE-BASE/config/settings.yaml) to customize:
- LLM and Embedding models
- Vector store path
- Chunk size / Overlap parameters
- Target crawling URLs and limits
