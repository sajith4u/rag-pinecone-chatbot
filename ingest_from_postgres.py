# ingest_from_postgres.py
import os
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine
from langchain_community.document_loaders import DataFrameLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from tqdm import tqdm

load_dotenv()

# ==========================
# Configuration from .env
# ==========================
INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")
TABLE = os.getenv("PG_TABLE", "documents")
TEXT_COLUMN = os.getenv("PG_TEXT_COLUMN", "content")
ID_COLUMN = os.getenv("PG_ID_COLUMN", "id")
METADATA_COLUMNS = [
    col.strip()
    for col in os.getenv("PG_METADATA_COLUMNS", "").split(",")
    if col.strip()
]

# PostgreSQL connection string
DATABASE_URL = (
    f"postgresql://{os.getenv('POSTGRES_USER')}:{os.getenv('POSTGRES_PASSWORD')}"
    f"@{os.getenv('POSTGRES_HOST')}:{os.getenv('POSTGRES_PORT')}/{os.getenv('POSTGRES_DB')}"
)

# ==========================
# 1. Load data from PostgreSQL
# ==========================
print("Connecting to PostgreSQL...")
engine = create_engine(DATABASE_URL)

query = f"""
SELECT {ID_COLUMN}, {TEXT_COLUMN}
{', ' + ', '.join(METADATA_COLUMNS) if METADATA_COLUMNS else ''}
FROM {TABLE}
"""
df = pd.read_sql(query, engine)
print(f"Loaded {len(df)} rows from table '{TABLE}'")

# ==========================
# 2. Convert to LangChain Documents with metadata
# ==========================
documents = []
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

for _, row in tqdm(df.iterrows(), total=len(df), desc="Chunking"):
    text = str(row[TEXT_COLUMN])
    if not text.strip():
        continue

    chunks = splitter.split_text(text)

    for idx, chunk in enumerate(chunks):
        metadata = {"source_id": row[ID_COLUMN], "chunk_index": idx, "text": chunk}
        for col in METADATA_COLUMNS:
            if col in row and pd.notna(row[col]):
                metadata[col] = row[col]

        documents.append(
            {
                "page_content": chunk,
                "metadata": metadata
            }
        )

print(f"Created {len(documents)} chunks")

# ==========================
# 3. Embed & upsert to Pinecone (full refresh)
# ==========================
embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

print("Upserting to Pinecone (this may take a few minutes)...")
PineconeVectorStore.from_documents(
    documents=documents,
    embedding=embeddings,
    index_name=INDEX_NAME,
)

print("Ingestion completed successfully! Your RAG chatbot is now up-to-date.")