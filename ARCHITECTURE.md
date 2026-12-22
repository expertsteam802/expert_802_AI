# Expert 802 — full system architecture

**Brand:** Expert 802 · **Platform:** ExpertsTeam DevStudio · **Creator:** ChrisExpert (@ExpertsTeam)

## Goal

Expert 802 is intended to be a conversational and programming assistant that handles difficult multi-step engineering tasks without keyword-based over-refusal. Dictionary lookup is only a knowledge tool. The architecture separates language generation from inspectable reasoning and executable tools.

## Request lifecycle

```text
Browser chat / in-chat source attachments
        |
        v
HTTP validation + request limits
        |
        v
Language normalization and semantic frame
        |
        +--> dialogue-state and reference resolution
        |
        +--> explicit fact graph and local retrieval
        |
        +--> symbolic calculation / deterministic rules
        |
        +--> programming task planner
        |       |
        |       +--> bounded project snapshot
        |       +--> static code intelligence
        |       +--> registered tool calls
        |
        v
Response orchestrator
        |
        +--> deterministic answer when evidence is sufficient
        |
        +--> Kilo AI Gateway chat/completions (free models by default)
        |
        +--> optional private Expert 802 neural runtime (fallback)
        |
        +--> optional browser-local SmolLM2 when no hosted gateway is configured
        v
Answer + evidence + trace + confidence
```

## Runtime modules

- `intent.py`: normalizes chat shorthand and builds intent frames.
- `memory.py`: builds bounded dialogue state and resolves topic phrases from supplied history.
- `conversation_memory.py`: extracts explicit user-taught meanings with provenance and attaches pronoun corrections to the active topic. The browser persists chat and learned corrections locally; the server does not maintain a cross-user memory store.
- `knowledge_graph.py`: extracts explicit relations, preserves provenance, surfaces contradictions and performs limited transitive location inference.
- `retrieval.py`: BM25-style local passage ranking with WordNet synonym expansion.
- `reasoning.py`: restricted AST arithmetic and safe deterministic operations; arbitrary Python evaluation is prohibited.
- `programming.py`: recognizes programming tasks and builds task-specific engineering plans.
- `code_intelligence.py`: validates file paths and size limits; parses Python with AST; checks JSON; indexes selected JavaScript/TypeScript declarations; checks delimiters, HTML duplicate IDs and selected security patterns. Static diagnostics are not a full compiler or type checker.
- `agent.py`: explicit tool registry and bounded project inspection entry point.
- `kilo_gateway.py`: OpenAI-compatible client for `https://ai-gateway.kilo.ai/api/v1`, with free-model discovery, candidate fallback and actionable HTTP errors.
- `neural_runtime.py`: dispatches generation to the Kilo AI Gateway first, then the optional private inference server.
- `sandbox_runtime.py`: authenticated HTTP client for a separately hosted, allowlisted Docker test runner.
- `orchestrator.py`: applies deterministic capabilities first, keeps explicit facts and safety decisions authoritative, and supplies structured evidence and engineering plans to the active language generator.

## In-chat programming tool contract

The chat composer accepts pasted fenced code or source-file attachments. The project inspection API accepts up to 40 files and 1 MB of UTF-8 text. It rejects absolute paths, parent traversal, duplicate paths and unsupported file extensions. The source is inspected as text and is never executed. Static findings are returned in the same chat thread, where the Kilo AI Gateway model can explain them and draft changes.

Supported static inspection: Python, JavaScript, TypeScript, HTML, CSS and JSON, plus selected text/config formats. It reports a project file map, symbols, imports and diagnostics. It does not currently perform full type checking, dependency installation, arbitrary test execution or repository writes.

The active generator can draft code in chat. Drafts are not silently applied to repositories. The optional Docker runner supports only Python unittest discovery and JavaScript syntax checks; it uses network-disabled, read-only containers with resource limits. Running tests and deploying require separate explicit tool permissions.

## Hosted and browser-local language generation

By default the backend sends generation requests to the Kilo AI Gateway at `https://ai-gateway.kilo.ai/api/v1/chat/completions` using `KILO_MODEL=kilo-auto/free`. Model discovery uses `GET /models` to find free `:free` fallbacks. `KILO_API_KEY` is optional; `KILO_GATEWAY_TIMEOUT` defaults to 45 seconds. Prompts, recent conversation turns and retrieved evidence are transmitted to that external provider, and free-model availability and rate limits are governed by Kilo.

When no hosted gateway is configured, the web interface loads an instruction-tuned ONNX model through Transformers.js. Devices reporting WebGPU and at least 8 GB of memory attempt Llama 3.2 3B in q4f16, then fall back to SmolLM2 1.7B and finally SmolLM2 360M. Other devices use the 360M instruct model. If WebGPU initialization fails, the client falls back to 360M on WASM/CPU. Transformers.js caches model weights in the browser Cache API, so later visits reuse the local copy. The first download ranges from a few hundred MB to about 2.7 GB.

Separately, the project includes:
- byte-level BPE tokenizer trained on the supplied corpus;
- decoder-only Transformer with causal self-attention and residual feed-forward blocks;
- held-out corpus preparation;
- random-initialization pretraining;
- whole-conversation supervised fine-tuning data preparation;
- resumable checkpoints and validation loss;
- local generation and private inference HTTP service.

The custom Expert 802 Transformer still starts from random weights; no trained Expert 802 checkpoint is checked into Git. Current language generation uses Kilo AI Gateway free models, with the separate pretrained SmolLM2 foundation model available only as a browser fallback when no hosted gateway is configured. Neither component should be described as GPT-equivalent. No Qwen weights or API are used.

## Deployment boundary

Vercel hosts the web interface and lightweight CPU orchestration. Chat generation calls the Kilo AI Gateway; browser model weights are only fetched when no hosted gateway is configured and are cached in browser storage. The optional custom Expert 802 private inference service can still be configured separately with:
- `EXPERT802_NEURAL_URL`: private HTTPS `/generate` endpoint;
- `EXPERT802_INFERENCE_TOKEN`: strong shared secret of at least 32 characters.

The inference server reports health on `/health`. A configured URL is not considered ready until the health endpoint responds successfully.

## Safety and evaluation

- Never execute uploaded source code automatically.
- Treat project files and retrieved passages as untrusted data.
- Restrict tools to an allowlist and validate all arguments.
- Keep credentials, user data and checkpoints out of Git.
- Evaluate on held-out conversations, not training examples.
- Measure code correctness using tests run in an isolated sandbox before enabling execution.
- Track hallucination, unsupported claims, tool success, task completion and regression rate.
- A passing unit test suite validates implemented behavior; it does not prove general intelligence.

## Capability boundary

This is an extensible architecture with working symbolic and code-inspection modules, Kilo AI Gateway language generation and a trainable neural-model implementation. It is not yet GPT-equivalent. The custom Expert 802 neural weights have not been trained and are not connected to production; the optional browser-local SmolLM2 fallback is a compact pretrained model and remains less capable than a large frontier assistant.
