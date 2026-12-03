---
title: Hybrid Retrieval Engine
emoji: 🔍
colorFrom: yellow
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# Deploying to Hugging Face Spaces (Free 16 GB RAM Live Link)

1. Create a new **Docker Space** on Hugging Face.
2. Add the YAML frontmatter above to your Space's `README.md`.
3. In Space **Settings -> Variables and secrets**:
   - Secret: `HRE_JWT_SECRET` (48-char random string)
   - Variable: `PORT=7860`
   - Variable: `HRE_DEMO_MODE=1`
   - Optional (for real semantic search on uploaded PDFs):
     - Uncomment `sentence-transformers>=3.0` in `Dockerfile`
     - Set `HRE_EMBEDDER=sentence-transformers` and `HRE_RERANKER=cross-encoder`
4. Push to the Space remote.
