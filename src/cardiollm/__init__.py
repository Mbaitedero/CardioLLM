"""CardioLLM: an LLM based multimodal conversational assistant for cardiovascular healthcare.

Package layout (read docs/ARCHITECTURE.md for the full picture):

    ecg/     12-lead ECG preprocessing and the 1D ResNet classifier
    risk/    tabular cardiovascular risk model (vitals and lifestyle)
    rag/     knowledge base indexing and hybrid retrieval (BM25 + embeddings)
    llm/     LLM client and prompts
    safety/  emergency detection and output checks
    agent/   LangGraph conversation graph that ties everything together
    api/     FastAPI server exposing the assistant
"""

__version__ = "0.1.0"
