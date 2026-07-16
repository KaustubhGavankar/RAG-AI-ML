import os
import pandas as pd
import logging
import requests
import json
from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings

from nrsc_rag.engine.parser import DoclingParser

logger = logging.getLogger(__name__)

class LMStudioEmbeddings(Embeddings):
    """OpenAI-compatible embeddings client for local LM Studio."""

    def __init__(self, base_url: str, model: str, timeout: int = 120):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def _request_embeddings(self, inputs):
        resp = requests.post(
            f"{self.base_url}/embeddings",
            json={"model": self.model, "input": inputs},
            headers={"Content-Type": "application/json"},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
        data = payload.get("data", [])
        if not data:
            raise ValueError("No embeddings returned from embedding endpoint")
        data = sorted(data, key=lambda x: x.get("index", 0))
        return [item["embedding"] for item in data]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._request_embeddings(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._request_embeddings([text])[0]

class VectorIndexer:
    def __init__(self, config: dict):
        self.config = config.get("rag")
        if not self.config:
            raise ValueError("Missing 'rag' section in config/settings.yaml")
        
        embed_model_name = self.config.get("embedding_model_name")
        embedding_provider = self.config.get("embedding_provider")
        if not embed_model_name or not embedding_provider:
            raise ValueError("rag.embedding_provider and rag.embedding_model_name are required")
        embedding_provider = embedding_provider.lower()
        if embedding_provider == "huggingface":
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self.embeddings = HuggingFaceEmbeddings(
                model_name=embed_model_name,
                model_kwargs={'device': device},
                encode_kwargs={'batch_size': 8, 'normalize_embeddings': True}
            )
        else:
            embedding_base_url = self.config.get("embedding_base_url")
            if not embedding_base_url:
                raise ValueError("rag.embedding_base_url is required when embedding_provider is not 'huggingface'")
            self.embeddings = LMStudioEmbeddings(
                base_url=embedding_base_url,
                model=embed_model_name,
            )
        
        # Human-readable vector store path (Parquet).
        self.vector_store_path = self.config.get("vector_store_parquet_path")
        if not self.vector_store_path:
            raise ValueError("rag.vector_store_parquet_path is required")
        os.makedirs(os.path.dirname(self.vector_store_path), exist_ok=True)

        chunk_size = self.config.get("chunk_size")
        if chunk_size is None:
            raise ValueError("rag.chunk_size is required")
        child_chunk_size = self.config.get("child_chunk_size")
        child_chunk_overlap = self.config.get("child_chunk_overlap")
        ocr_mode = self.config.get("ocr_mode")
        if child_chunk_size is None or child_chunk_overlap is None:
            raise ValueError("rag.child_chunk_size and rag.child_chunk_overlap are required")
        if not ocr_mode:
            raise ValueError("rag.ocr_mode is required")

        # We configure Docling to return HUGE structural parent chunks
        self.parser = DoclingParser(
            tokenizer_model=embed_model_name,
            max_tokens=chunk_size, # Large Parent size
            ocr_mode=ocr_mode,
        )
        
        # Split large parser chunks before embedding for better recall.
        self.child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=child_chunk_size,
            chunk_overlap=child_chunk_overlap,
        )

    def ingest_parquet(self, parquet_path: str):
        if not os.path.exists(parquet_path):
            raise FileNotFoundError(f"Parquet file not found: {parquet_path}")

        df = pd.read_parquet(parquet_path)
        logger.info(f"Loaded {len(df)} documents from index.")

        processed_filenames = set()
        current_chunk_id = 0

        if os.path.exists(self.vector_store_path):
            try:
                existing_df = pd.read_parquet(self.vector_store_path)
                if "filename" in existing_df.columns:
                    processed_filenames = set(existing_df["filename"].unique())
                    logger.info(f"Found {len(processed_filenames)} already processed documents in vector store.")
                if "chunk_id" in existing_df.columns and not existing_df.empty:
                    current_chunk_id = existing_df["chunk_id"].max() + 1
            except Exception as e:
                logger.warning(f"Could not read existing vector store: {e}")
        
        for _, row in df.iterrows():
            local_path = row["local_path"]
            filename = row.get("filename", "")
            
            if filename in processed_filenames:
                logger.info(f"Skipping already processed file: {filename}")
                continue

            if not os.path.exists(local_path):
                logger.warning(f"File not found, skipping: {local_path}")
                continue
            
            try:
                # Get massive structural chunks as Parents
                chunks = self.parser.parse_and_chunk(local_path)
                docs_to_index = []
                for idx, chunk_text in enumerate(chunks):
                    parent_doc = Document(
                        page_content=chunk_text,
                        metadata={
                            "source_url": row.get("pdf_url", ""),
                            "title": row.get("link_text", ""),
                            "filename": filename,
                            "parent_chunk_idx": idx,
                        },
                    )
                    docs_to_index.extend(self.child_splitter.split_documents([parent_doc]))

                if docs_to_index:
                    logger.info(f"Generating embeddings for {len(docs_to_index)} chunks from {filename}...")
                    texts = [doc.page_content for doc in docs_to_index]
                    
                    # Process embeddings in batches to prevent Memory/OOM Kills
                    import gc
                    import torch
                    vectors = []
                    batch_size = 16
                    for i in range(0, len(texts), batch_size):
                        batch = texts[i:i+batch_size]
                        vectors.extend(self.embeddings.embed_documents(batch))
                        # Flush VRAM
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

                    rows = []
                    for doc, vec in zip(docs_to_index, vectors):
                        md = doc.metadata or {}
                        rows.append(
                            {
                                "chunk_id": current_chunk_id,
                                "chunk_text": doc.page_content,
                                "source_url": md.get("source_url", ""),
                                "title": md.get("title", ""),
                                "filename": md.get("filename", ""),
                                "parent_chunk_idx": md.get("parent_chunk_idx", -1),
                                # JSON keeps the file easy to inspect manually.
                                "embedding": json.dumps(vec),
                            }
                        )
                        current_chunk_id += 1

                    out_df = pd.DataFrame(rows)
                    
                    if os.path.exists(self.vector_store_path):
                        existing_df = pd.read_parquet(self.vector_store_path)
                        combined_df = pd.concat([existing_df, out_df], ignore_index=True)
                        combined_df.to_parquet(self.vector_store_path, index=False)
                    else:
                        out_df.to_parquet(self.vector_store_path, index=False)
                        
                    processed_filenames.add(filename)
                    logger.info(f"Successfully processed and appended {filename} to vector store.")
                else:
                    processed_filenames.add(filename)
                    logger.info(f"No text extracted from {filename}.")
                    
            except Exception as e:
                logger.error(f"Failed to process {local_path}: {str(e)}")

        logger.info(f"Ingestion complete. Total unique documents in vector store: {len(processed_filenames)}")
