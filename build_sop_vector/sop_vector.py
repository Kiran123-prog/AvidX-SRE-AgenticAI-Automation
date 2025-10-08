"""
sop_vector.py
------------------
Load DOCX SOPs, split into sentence-level nodes, embed using HuggingFace,
store in FAISS via LlamaIndex, and persist the index.
"""

import os
import faiss
from docx import Document
from llama_index.core import VectorStoreIndex, StorageContext, Settings, Document as LlamaDocument
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.faiss import FaissVectorStore
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.core.storage.index_store import SimpleIndexStore

# ================= CONFIG ================= #
PERSIST_DIR = "./faiss_metadata"
DATA_DIR = "./dataset"
MODEL_NAME = "thenlper/gte-small"
EMBEDDING_DIM = 384

os.makedirs(PERSIST_DIR, exist_ok=True)

# ================= STEP 1: Load DOCX files ================= #
docx_files = [os.path.join(DATA_DIR, f) for f in os.listdir(DATA_DIR) if f.endswith(".docx")]
if not docx_files:
    print(f"⚠️ No DOCX files found in {DATA_DIR}. Please add files and try again.")
    exit()

documents = []
for file_path in docx_files:
    doc = Document(file_path)
    full_text = "\n".join([p.text for p in doc.paragraphs if p.text.strip() != ""])
    documents.append(LlamaDocument(text=full_text, doc_id=os.path.basename(file_path)))

# ================= STEP 2: Sentence Splitting ================= #
parser = SentenceSplitter()
nodes = parser.get_nodes_from_documents(documents)

# ================= STEP 3: Embedding ================= #
embed_model = HuggingFaceEmbedding(model_name=MODEL_NAME)
Settings.embed_model = embed_model
Settings.node_parser = parser

# ================= STEP 4: FAISS Index Creation ================= #
faiss_index = faiss.IndexFlatL2(EMBEDDING_DIM)
vector_store = FaissVectorStore(faiss_index=faiss_index)

# ================= STEP 5: Storage Context ================= #
doc_store = SimpleDocumentStore()
index_store = SimpleIndexStore()
storage_context = StorageContext.from_defaults(
    vector_store=vector_store,
    docstore=doc_store,
    index_store=index_store
)

# ================= STEP 6: Build & Persist Index ================= #
print("Building the vector index...")
index = VectorStoreIndex(nodes, storage_context=storage_context)

print(f"Persisting index components to {PERSIST_DIR}...")
storage_context.docstore.persist(persist_path=os.path.join(PERSIST_DIR, "docstore.json"))
storage_context.index_store.persist(persist_path=os.path.join(PERSIST_DIR, "index_store.json"))
faiss.write_index(faiss_index, os.path.join(PERSIST_DIR, "faiss.index"))

print("✅ Full FAISS index created from SOPs.")
