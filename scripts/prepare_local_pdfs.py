import os
import sys
import pandas as pd
from datetime import datetime
import shutil

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nrsc_rag.utils.config import load_config

if len(sys.argv) < 2:
    print("Usage: python scripts/prepare_local_pdfs.py <path_to_pdf_folder>")
    sys.exit(1)

input_folder = sys.argv[1]
if not os.path.exists(input_folder):
    print(f"Error: {input_folder} does not exist.")
    sys.exit(1)

config = load_config()
storage_cfg = config.get("storage", {})
output_dir = storage_cfg.get("output_dir", "nrsc_raw_data_restricted")
parquet_dir = storage_cfg.get("parquet_dir", "parquet_data")
pdf_dir = storage_cfg.get("pdf_dir", "pdfs")

pdf_out_path = os.path.join(output_dir, pdf_dir)
parquet_out_path = os.path.join(output_dir, parquet_dir)

os.makedirs(pdf_out_path, exist_ok=True)
os.makedirs(parquet_out_path, exist_ok=True)

pdf_rows = []
for filename in os.listdir(input_folder):
    if filename.lower().endswith(".pdf"):
        source_path = os.path.join(input_folder, filename)
        dest_path = os.path.join(pdf_out_path, filename)
        
        # Copy file to output directory to match crawler behavior
        shutil.copy2(source_path, dest_path)
        
        # Add to parquet rows
        pdf_rows.append({
            "source_page_url": "local",
            "pdf_url": f"local://{filename}",
            "link_text": filename,
            "filename": filename,
            "local_path": dest_path,
            "text_content": "",
            "status": "success",
            "file_size": str(os.path.getsize(dest_path)),
            "scraped_at": datetime.now().isoformat()
        })

if not pdf_rows:
    print(f"No PDFs found in {input_folder}.")
    sys.exit(0)

pdfs_df = pd.DataFrame(pdf_rows)
pdfs_parquet_file = os.path.join(parquet_out_path, "pdfs.parquet")
pdfs_df.to_parquet(pdfs_parquet_file, index=False)
print(f"Successfully processed {len(pdf_rows)} PDFs.")
print(f"Created {pdfs_parquet_file}")

# Generate an empty or dummy pages.parquet to satisfy expectations
pages_df = pd.DataFrame([{
    "source_url": "local",
    "title": "Local Import Dataset",
    "meta_description": "",
    "full_text_content": "",
    "visited_at": datetime.now().isoformat()
}])
pages_parquet_file = os.path.join(parquet_out_path, "pages.parquet")
pages_df.to_parquet(pages_parquet_file, index=False)
print(f"Created {pages_parquet_file}")

