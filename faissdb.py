import time
from pathlib import Path

from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS

BASE_DIR = Path(__file__).resolve().parent
PDF_DIR = BASE_DIR / "pdfs" if (BASE_DIR / "pdfs").is_dir() else BASE_DIR
DB_DIR = BASE_DIR / "faiss_db"

start = time.time()

# Read every PDF from the pdfs directory, or directly from the project directory.
docs = []
pdf_files = sorted(PDF_DIR.glob("*.pdf"))
if not pdf_files:
    raise FileNotFoundError(f"No PDF files found in {PDF_DIR}")

for pdf_path in pdf_files:
    for i, page in enumerate(PdfReader(str(pdf_path)).pages):
        docs.append(Document(
            page_content=page.extract_text() or "",
            metadata={"source": pdf_path.name, "page": i + 1},
        ))
print("PDF files loaded:", len(pdf_files))
print("Pages loaded:", len(docs))

# Split into chunks.
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(docs)
print("Chunks:", len(chunks))

# Embed in small batches.
embeddings = OllamaEmbeddings(model="nomic-embed-text")
batch_size = 50

if not chunks:
    raise ValueError("The PDF files contained no readable text")

# The first batch creates the FAISS index.
db = FAISS.from_documents(chunks[:batch_size], embeddings)
print(f"Saved {min(batch_size, len(chunks))} / {len(chunks)} chunks")

# The remaining batches are added to it.
for i in range(batch_size, len(chunks), batch_size):
    db.add_documents(chunks[i:i + batch_size])
    print(f"Saved {min(i + batch_size, len(chunks))} / {len(chunks)} chunks")

# Save to disk (FAISS keeps everything in memory until you save).
db.save_local(str(DB_DIR))
print(f"Done in {time.time() - start:.0f} seconds")

