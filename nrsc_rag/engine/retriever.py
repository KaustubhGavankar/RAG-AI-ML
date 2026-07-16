from langchain_openai import ChatOpenAI
from langchain_core.embeddings import Embeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_huggingface import HuggingFaceEmbeddings
import pandas as pd
import json
import math
import os
import requests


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

class RagRetriever:
    """Handles Advanced Agentic Parent-Child Search and LLM Generation."""
    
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
            self.embeddings = HuggingFaceEmbeddings(model_name=embed_model_name)
        else:
            embedding_base_url = self.config.get("embedding_base_url")
            if not embedding_base_url:
                raise ValueError("rag.embedding_base_url is required when embedding_provider is not 'huggingface'")
            self.embeddings = LMStudioEmbeddings(
                model=embed_model_name,
                base_url=embedding_base_url,
            )
        
        self.vector_store_path = self.config.get("vector_store_parquet_path")
        if not self.vector_store_path:
            raise ValueError("rag.vector_store_parquet_path is required")
        if not os.path.exists(self.vector_store_path):
            raise FileNotFoundError(
                f"Embedding Parquet not found: {self.vector_store_path}. "
                "Run scripts/run_ingest.py first."
            )
        self.embeddings_df = pd.read_parquet(self.vector_store_path)
        if self.embeddings_df.empty:
            raise ValueError(f"Embedding Parquet is empty: {self.vector_store_path}")
        
        llm_base_url = self.config.get("llm_base_url")
        llm_model = self.config.get("llm_model")
        llm_temperature = self.config.get("llm_temperature")
        if llm_base_url is None or llm_model is None or llm_temperature is None:
            raise ValueError("rag.llm_base_url, rag.llm_model, and rag.llm_temperature are required")
        self.llm = ChatOpenAI(
            base_url=llm_base_url,
            api_key="not-needed",
            model=llm_model,
            temperature=llm_temperature,
        )

        self.prompt = ChatPromptTemplate.from_template("""Use the following pieces of information and conversation history to answer the user's question.
If you don't know the answer, just say that you don't know, don't try to make up an answer.
Do not mention any source file names or document names in your answer. Provide a direct and natural response.

Context: {context}

Conversation History:
{history}

Question: {question}

Only return the helpful answer. Answer must be detailed and well explained.
Helpful answer:
""")
        
        self.chain = self.prompt | self.llm | StrOutputParser()

    def _parse_embedding(self, value):
        if isinstance(value, str):
            return json.loads(value)
        if isinstance(value, list):
            return value
        return list(value)

    def _cosine_similarity(self, a, b):
        dot = sum(x * y for x, y in zip(a, b))
        a_norm = math.sqrt(sum(x * x for x in a))
        b_norm = math.sqrt(sum(y * y for y in b))
        if a_norm == 0.0 or b_norm == 0.0:
            return -1.0
        return dot / (a_norm * b_norm)

    def _keyword_search_scores(self, question: str):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        texts = self.embeddings_df["chunk_text"].tolist()
        vectorizer = TfidfVectorizer(stop_words='english')
        try:
            tfidf_matrix = vectorizer.fit_transform(texts)
            q_vec = vectorizer.transform([question])
            scores = cosine_similarity(q_vec, tfidf_matrix)[0]
        except Exception:
            scores = [0.0] * len(texts)
        return scores

    def _retrieve_top_chunks(self, question: str):
        q_vec = self.embeddings.embed_query(question)
        
        dense_scored = []
        for i, row in self.embeddings_df.iterrows():
            emb = self._parse_embedding(row["embedding"])
            dense_score = self._cosine_similarity(q_vec, emb)
            dense_scored.append((dense_score, i))
            
        keyword_scores = self._keyword_search_scores(question)
        sparse_scored = [(score, i) for i, score in enumerate(keyword_scores)]
        
        dense_scored.sort(key=lambda x: x[0], reverse=True)
        sparse_scored.sort(key=lambda x: x[0], reverse=True)
        
        # Reciprocal Rank Fusion (RRF)
        k_rrf = 60
        rrf_scores = {i: 0.0 for i in range(len(self.embeddings_df))}
        
        for rank, (score, idx) in enumerate(dense_scored):
            rrf_scores[idx] += 1.0 / (k_rrf + rank + 1)
            
        for rank, (score, idx) in enumerate(sparse_scored):
            rrf_scores[idx] += 1.0 / (k_rrf + rank + 1)
            
        hybrid_scored = [(score, idx) for idx, score in rrf_scores.items()]
        hybrid_scored.sort(key=lambda x: x[0], reverse=True)
        
        search_top_k = self.config.get("search_top_k", 5)
        k = int(search_top_k)
        
        top_indices = [idx for score, idx in hybrid_scored[:k]]
        return [self.embeddings_df.iloc[idx] for idx in top_indices]

    def _format_history(self, history: list) -> str:
        """Helper to format the session conversation history cache into a single string for LLM injection.
        
        Supports history formats of either lists of tuples/lists `[(user_q, assistant_a), ...]`
        or lists of dicts `[{"role": "user", "content": "..."}]`.
        """
        if not history:
            return "No previous conversation history."
        
        formatted = []
        for turn in history:
            if isinstance(turn, (tuple, list)):
                if len(turn) == 2:
                    formatted.append(f"User: {turn[0]}\nAssistant: {turn[1]}")
            elif isinstance(turn, dict):
                role = turn.get("role", "")
                content = turn.get("content", "")
                if role.lower() == "user":
                    formatted.append(f"User: {content}")
                elif role.lower() in ("assistant", "system"):
                    formatted.append(f"Assistant: {content}")
        return "\n".join(formatted)

    def query(self, question: str, history: list = None) -> str:
        """Retrieves relevant document chunks and answers the user's question,
        providing the LLM with conversational context history to enable multi-turn
        comparison and reference across questions.
        """
        history_str = self._format_history(history)
            
        # Retrieve context chunks based on the user's current question
        context_parts = []
        for row in self._retrieve_top_chunks(question):
            chunk_text = row.get("chunk_text", "")
            context_parts.append(f"{chunk_text}\n")
            
        context_str = "\n".join(context_parts)
        
        # Invoke generation chain with context and formatted history context cache
        return self.chain.invoke({
            "context": context_str,
            "history": history_str,
            "question": question
        })
