# Local LLM notes

Ollama default API: `http://localhost:11434/v1`
LM Studio default API: `http://localhost:1234/v1`

Good daily-driver models on a 12 GB GPU:
- Qwen2.5 7B Instruct — strong tool use for its size
- Dolphin-Mistral — useful for less censored drafting, weaker structured tool calls

When a small model prints JSON instead of native tool calls, the agent fallback parser should still execute the tool.
