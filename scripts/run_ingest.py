import os
import sys
import logging

# Set thread limits to prevent openMP from eating all RAM on heavy PDF OCR
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

# Ensure project root is in path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nrsc_rag.utils.config import load_config
from nrsc_rag.engine.indexer import VectorIndexer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

def main():
    config = load_config()
    
    storage_cfg = config.get("storage")
    if not storage_cfg:
        raise ValueError("Missing 'storage' section in config/settings.yaml")
    output_dir = storage_cfg.get("output_dir")
    parquet_dir = storage_cfg.get("parquet_dir")
    if not output_dir or not parquet_dir:
        raise ValueError("storage.output_dir and storage.parquet_dir are required in config/settings.yaml")
    parquet_path = os.path.join(output_dir, parquet_dir, "pdfs.parquet")
    
    indexer = VectorIndexer(config)
    indexer.ingest_parquet(parquet_path)

if __name__ == "__main__":
    main()
