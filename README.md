# Transformer Atlas
A visual, browser-only learning lab for decoder-only Transformer language models. Follow a token through an actual tiny numerical model, rotate its 3D architecture, select layers/heads, inspect values, and explore modern attention, sparse experts, training, reasoning budgets and frontier model disclosures.

**Live:** https://amilawjsr.github.io/transformer-atlas/

## Run locally
```sh
python3 -m http.server 8000
# http://localhost:8000/
node tests/model.test.mjs
```

No API, external dependencies, credentials or training data required. The model is **deterministic and untrained**, with 3 layers, 2 attention heads, 4 hidden dimensions, RMSNorm, RoPE, causal softmax attention, residuals and SwiGLU. The simplified word/punctuation tokenizer is not a real GPT tokenizer. Numerical outputs are genuine toy computations, not vendor model predictions. MoE, training and reasoning diagrams are illustrative; no real commercial model weights, hidden traces, or layer counts are claimed.

See the app's primary-source library for research papers and official vendor cards. Frontier disclosures checked 2026-12-28. Code is independent of corporate systems.
