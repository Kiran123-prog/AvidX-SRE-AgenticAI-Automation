import os
import faiss
import re
from typing import List

from llama_index.vector_stores.faiss import FaissVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core import Settings, StorageContext, load_index_from_storage
from llama_index.core.query_engine import BaseQueryEngine
from transformers import pipeline, T5Tokenizer

from llm_agent_tool import extract_commands_from_sop, save_commands_to_file

# --- Configuration ---
PERSIST_DIR = "./faiss_metadata"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 5
FALLBACK_TOP_K = 10
SIMILARITY_THRESHOLD = 0.95

# --- Globals ---
rag_index = None
rag_query_engine: BaseQueryEngine = None
summarizer = pipeline("summarization", model="t5-small", tokenizer="t5-small", device=-1)  # CPU
tokenizer = T5Tokenizer.from_pretrained("t5-small", legacy=False)


# --- Helpers ---
def split_into_sentences(text: str) -> List[str]:
    return [s for s in re.split(r'(?<=[.!?])\s+', text.strip()) if s]


def chunk_text(text: str, max_tokens: int = 450):
    tokens = tokenizer.encode(text, truncation=False)
    for i in range(0, len(tokens), max_tokens):
        yield tokenizer.decode(tokens[i:i + max_tokens], skip_special_tokens=True)


def query_focused_summary(query: str, retrieved_texts: List[str], max_sentences: int = 10) -> List[str]:
    try:
        mini_summaries = []
        print(query)
        for text in retrieved_texts:
            input_text = f"Question: {query}\nContext: {text}\nAnswer in 2–3 sentences."
            for chunk in chunk_text(input_text):
                summary = summarizer(chunk, max_new_tokens=120, min_length=40, do_sample=False)[0]['summary_text']
                mini_summaries.append(summary)

        combined_summary = " ".join(mini_summaries)
        final_summary = summarizer(
            f"Question: {query}\nProvide a detailed step-by-step answer in at least {max_sentences} sentences.\nContext: {combined_summary}",
            max_new_tokens=300, min_length=100, do_sample=False
        )[0]['summary_text']

        sentences = split_into_sentences(final_summary)
        if len(sentences) < max_sentences:
            extra = []
            for s in mini_summaries:
                extra.extend(split_into_sentences(s))
            sentences.extend(extra)

        return sentences[:max_sentences]

    except Exception as e:
        print(f"⚠️ Query-focused summarization failed: {e}")
        return retrieved_texts[:max_sentences]


# --- Load RAG Index ---
def load_rag_index():
    global rag_index, rag_query_engine
    print("--- Loading RAG Index ---")

    Settings.embed_model = HuggingFaceEmbedding(model_name=MODEL_NAME)
    Settings.llm = None

    faiss_index_path = os.path.join(PERSIST_DIR, "faiss.index")
    if not os.path.exists(faiss_index_path):
        raise FileNotFoundError(f"FAISS index not found at {faiss_index_path}")

    faiss_index = faiss.read_index(faiss_index_path)
    vector_store = FaissVectorStore(faiss_index=faiss_index)
    storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR, vector_store=vector_store)

    rag_index = load_index_from_storage(storage_context=storage_context)
    rag_query_engine = rag_index.as_query_engine(similarity_top_k=TOP_K)
    print("✅ RAG Index and Query Engine loaded successfully.\n")


# --- Query Functions ---
def sop_rag_search_internel(query_text: str, use_summary: bool = True) -> str:
    if rag_query_engine is None:
        return "Error: RAG query engine not initialized. Please call load_rag_index() first."

    retriever = rag_index.as_retriever(similarity_top_k=TOP_K)
    print(query_text)
    nodes_with_scores = retriever.retrieve(query_text)

    retrieved_texts = []
    scores = []
    for nws in nodes_with_scores:
        retrieved_texts.append(nws.node.text)
        scores.append(nws.score)

    # Fallback if results too similar
    if len(scores) >= 2 and min(scores) > SIMILARITY_THRESHOLD:
        fallback_retriever = rag_index.as_retriever(similarity_top_k=FALLBACK_TOP_K)
        fallback_nodes = fallback_retriever.retrieve(query_text)
        for nws in fallback_nodes:
            if nws.node.text not in retrieved_texts:
                retrieved_texts.append(nws.node.text)
                break

    if use_summary:
        final_sentences = query_focused_summary(query_text, retrieved_texts)
        return "\n".join([f"- {s.strip()}" for s in final_sentences])
    else:
        sentences = []
        for text in retrieved_texts:
            sentences.extend(split_into_sentences(text))
        return "\n".join([f"- {s.strip()}" for s in sentences])


def sop_rag_search(query_text: str) -> str:
    print(query_text)
    if not query_text:
        return "Error: 'query_text' not provided."
    return sop_rag_search_internel(query_text)


# --- Auto Tool Detection ---
def detect_tool_type(query: str, sop_text: str) -> str:
    query_lower = (query + sop_text).lower()

    # Windows or PowerShell indicators
    if any(x in query_lower for x in ["windows", "iis", "event viewer", "registry", "powershell"]):
        return "powershell"
    elif any(x in query_lower for x in ["cmd", "batch", ".bat", "tasklist", "net stop"]):
        return "cmd"

    # Linux/Unix indicators
    elif any(x in query_lower for x in ["linux", "ubuntu", "centos", "systemctl", "bash", "shell", "esxi"]):
        return "shell"

    # Infra or orchestration indicators
    elif any(x in query_lower for x in ["ansible", "playbook", "infrastructure", "vmware", "vcenter", "hypervisor"]):
        return "ansible"

    # Default fallback
    return "ansible"

# --- Example Usage ---
if __name__ == "__main__":
    try:
        load_rag_index()
        query = '''ESXi host 'esxi-node-01' CPU utilization has exceeded 90% for the past 10 minutes.'''
        result = sop_rag_search(query)
        print(f"\n--- Query Result --- {query}")
        print(result)
        print("extract the steps")
        print(type(result))
        # 🔹 Auto-detect which tool to use
        ##selected_tool = detect_tool_type(query, result)
        selected_tool = "ansible"
        print(f"\n🧠 Auto-selected automation tool: {selected_tool.upper()}")

        # 🔹 Generate automation commands
        sop_action = extract_commands_from_sop(result, tool=selected_tool)
        print("\n--- ✅ Generated Automation Script ---\n")
        print(sop_action)

        script_file = save_commands_to_file(sop_action, selected_tool)

    except Exception as e:
        print(f"Fatal error: {e}")
