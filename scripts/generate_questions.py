import os
import sys
import json
import requests
import pandas as pd

# Ensure project root is in path (for nrsc_rag imports)
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nrsc_rag.utils.config import load_config

def generate_questions_from_parquet(
    parquet_path: str,
    output_path: str,
    num_questions: int = 12,
    sample_size: int = 5
):
    """
    Reads the embeddings parquet file, samples a few text chunks,
    and uses the local LLM to generate evaluation questions using `requests`.
    """
    print(f"Loading data from {parquet_path}...")
    df = pd.read_parquet(parquet_path)
    
    # Ensure chunk_text is available
    if "chunk_text" not in df.columns:
        raise ValueError("Column 'chunk_text' not found in the parquet file.")
    
    # Sample a few chunks to provide context for question generation
    sampled_texts = df['chunk_text'].dropna().sample(min(sample_size, len(df))).tolist()
    context_text = "\n\n---\n\n".join(sampled_texts)
    
    settings = load_config()
    rag = (settings or {}).get("rag") or {}
    llm_base_url = rag["llm_base_url"]
    llm_model = rag["llm_model"]
    
    print(f"Initializing Local LLM request ({llm_model} at {llm_base_url})...")
    
    prompt = (
        "You are an expert evaluator. Based on the provided text excerpts, "
        f"generate exactly {num_questions} diverse and challenging questions that "
        "can be answered using this information. The questions should test reading "
        "comprehension and factual extraction.\n\n"
        f"Context Information:\n{context_text}\n\n"
        "Questions list:"
    )

    payload = {
        "model": llm_model,
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.7
    }

    response = requests.post(
        f"{llm_base_url}/chat/completions",
        json=payload,
        headers={"Content-Type": "application/json"},
        timeout=120,
    )
    
    if response.status_code == 200:
        questions = response.json()["choices"][0]["message"]["content"]
    else:
        raise Exception(f"Failed to generate questions: {response.text}")
    
    # Save the generated questions to a file
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(questions)
        
    print(f"\nGenerated Questions saved to {output_path}:\n")
    print(questions)

if __name__ == "__main__":
    PARQUET_FILE = "nrsc_raw_data_restricted/parquet_data/embeddings.parquet"
    OUTPUT_FILE = "generated_questions.txt"
    
    # Run the generation
    generate_questions_from_parquet(
        parquet_path=PARQUET_FILE,
        output_path=OUTPUT_FILE,
        num_questions=12,
        sample_size=10
    )
