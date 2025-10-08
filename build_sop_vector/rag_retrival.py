import os
import faiss
import json
import re
import time
from typing import List

from llama_index.vector_stores.faiss import FaissVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core import Settings, StorageContext, load_index_from_storage
from llama_index.core.query_engine import BaseQueryEngine
from transformers import pipeline, T5Tokenizer

# --- Configuration ---
PERSIST_DIR = "./faiss_metadata"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
TOP_K = 5
FALLBACK_TOP_K = 10
SIMILARITY_THRESHOLD = 0.95
MAX_REACT_STEPS = 3

# --- Global Variables ---
rag_index: any = None
rag_query_engine: BaseQueryEngine = None
summarizer = pipeline("summarization", model="t5-small", tokenizer="t5-small")
tokenizer = T5Tokenizer.from_pretrained("t5-small")

# --- Helpers ---
def split_into_sentences(text: str):
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s for s in sentences if s]

def chunk_text(text, max_tokens=450):
    tokens = tokenizer.encode(text, truncation=False)
    for i in range(0, len(tokens), max_tokens):
        yield tokenizer.decode(tokens[i:i + max_tokens], skip_special_tokens=True)

# --- Load RAG Index ---
def load_rag_index():
    global rag_index, rag_query_engine
    print("Loading FAISS RAG index...")

    Settings.embed_model = HuggingFaceEmbedding(model_name=MODEL_NAME)
    Settings.llm = None

    faiss_index_path = os.path.join(PERSIST_DIR, "faiss.index")
    faiss_index = faiss.read_index(faiss_index_path)
    vector_store = FaissVectorStore(faiss_index=faiss_index)

    storage_context = StorageContext.from_defaults(
        persist_dir=PERSIST_DIR,
        vector_store=vector_store
    )

    rag_index = load_index_from_storage(storage_context=storage_context)
    rag_query_engine = rag_index.as_query_engine(similarity_top_k=TOP_K)
    print("RAG index loaded successfully.\n" + "-"*50)

# --- Internal RAG Search ---
def sop_rag_search_internel(query_text: str, use_summary: bool = True) -> List[str]:
    retriever = rag_index.as_retriever(similarity_top_k=TOP_K)
    nodes_with_scores = retriever.retrieve(query_text)

    retrieved_texts = [nws.node.text for nws in nodes_with_scores]

    # Fallback retrieval if results too similar
    scores = [n.score for n in nodes_with_scores]
    if len(scores) >= 2 and min(scores) > SIMILARITY_THRESHOLD:
        fallback_retriever = rag_index.as_retriever(similarity_top_k=FALLBACK_TOP_K)
        fallback_nodes = fallback_retriever.retrieve(query_text)
        for fn in fallback_nodes:
            if fn.node.text not in retrieved_texts:
                retrieved_texts.append(fn.node.text)

    # Summarization
    if use_summary:
        mini_summaries = []
        for text in retrieved_texts:
            for chunk in chunk_text(text):
                summary = summarizer(
                    chunk,
                    max_new_tokens=120,
                    min_length=40,
                    do_sample=False
                )[0]['summary_text']
                mini_summaries.append(summary)
        combined_summary = " ".join(mini_summaries)
        return split_into_sentences(combined_summary)[:10]
    else:
        sentences = []
        for t in retrieved_texts:
            sentences.extend(split_into_sentences(t))
        return sentences[:10]

# --- ReAct Parsing ---
def parse_action(output_text: str):
    """
    Parse action like: REACT: RETRIEVE("query_text")
    """
    m = re.search(r'RETRIEVE\(["\'](.+?)["\']\)', output_text, re.IGNORECASE)
    if m:
        return "RETRIEVE", m.group(1)
    return None, None

# --- ReAct Agent ---
def react_agent(user_alert: str):
    """
    Executes a simple ReAct loop:
    1. Reason (LLM suggestion)
    2. Action (RAG retrieval)
    3. Observation
    """
    history = [f"ALERT: {user_alert}"]
    observations = []

    for step in range(MAX_REACT_STEPS):
        print(f"\n--- ReAct Step {step+1} ---")
        # Simulate reasoning step (here we just print the alert + previous observations)
        print("Reasoning based on alert and previous observations...")
        prompt = "\n".join(history) + "\nAction:"
        print(prompt)

        # For now, assume always retrieve from RAG
        action, arg = parse_action(f'RETRIEVE("{user_alert}")')
        if action != "RETRIEVE":
            print("No actionable retrieval step found. Ending ReAct loop.")
            break

        # Execute retrieval
        obs_texts = sop_rag_search_internel(arg)
        observations.append({"query": arg, "retrieved_texts": obs_texts})
        print("Observation (retrieved SOPs):")
        for t in obs_texts:
            print(f"- {t[:120]}...")

        # Append observation to history
        history.append(f"Observation: {obs_texts}")

    # Final answer (simple aggregation)
    final_answer = "\n".join([f"- {s}" for obs in observations for s in obs["retrieved_texts"]])
    return final_answer

'''
# --- Main Execution ---
if __name__ == "__main__":
    load_rag_index()
    #test_alert = "DB connection latency impacting requests - (agroal_blocking_time_total > 1000ms)"
    #result = react_agent(test_alert)
    #print("\n" + "="*50)
    #print("✅ FINAL REACT + RAG ANSWER:\n", result)
    #print("="*50 + "\n")
'''