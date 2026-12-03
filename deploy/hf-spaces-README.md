---
title: Hybrid Retrieval Engine
emoji: 🔍
colorFrom: yellow
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# Deploying to Hugging Face Spaces (Recommended Free 16 GB RAM Live Link)

Hugging Face Spaces gives **2 vCPU + 16 GB RAM free**, which means you can run the real
`BAAI/bge-base-en-v1.5` embedder and `BAAI/bge-reranker-base` cross-encoder live on uploaded PDFs!

1. Create a new **Docker Space** on Hugging Face (`https://huggingface.co/new-space`).
2. Add the YAML frontmatter at the top of this file to your Space's `README.md`.
3. In Space **Settings -> Variables and secrets**:
   - Secret: `HRE_JWT_SECRET` (48-char random string)
   - Variable: `PORT=7860`
   - Variable: `HRE_DEMO_MODE=1`
   - Variable: `HRE_DEMO_SEED=1`
   - Optional (for full semantic retrieval on uploaded PDFs):
     - Uncomment `sentence-transformers>=3.0` in `Dockerfile`
     - Set `HRE_EMBEDDER=sentence-transformers` and `HRE_RERANKER=cross-encoder`
4. Push your repo to the Space remote. Your live resume link will be:
   `https://<your-hf-username>-hybrid-retrieval-engine.hf.space`
