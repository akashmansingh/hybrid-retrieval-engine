---
title: Hybrid Retrieval Engine
emoji: 🔍
colorFrom: yellow
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# Deploying Hybrid Retrieval Engine to Hugging Face Spaces (Free 16 GB RAM)

1. Create a new **Docker Space** on Hugging Face (`https://huggingface.co/new-space`).
2. Copy `deploy/Dockerfile` and `deploy/.dockerignore` to your repo root.
   - To enable real dense embeddings + cross-encoder reranking on the free 16 GB RAM tier, uncomment `RUN pip install "sentence-transformers>=3.0"` in `Dockerfile`.
3. In Space **Settings -> Variables and secrets**:
   - **Secrets:**
     - `HRE_JWT_SECRET` = 48-character random string
     - `GEMINI_API_KEY` = your Google AI Studio key
   - **Variables:**
     - `PORT` = `7860`
     - `HRE_DEMO_MODE` = `1`
     - `HRE_ANSWERER` = `llm`
     - `HRE_REWRITER` = `llm` *(optional)*
     - `HRE_EMBEDDER` = `sentence-transformers` *(if uncommented in Dockerfile, else `hashing`)*
     - `HRE_RERANKER` = `cross-encoder` *(if uncommented in Dockerfile, else `lexical`)*
4. Push to the Space remote. Your live resume URL will be:
   `https://<your-username>-hybrid-retrieval-engine.hf.space`
