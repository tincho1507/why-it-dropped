# Why it dropped

An agent that investigates why something happened at a made-up company. It checks the numbers with
SQL, looks for the explanation in internal documents, and answers with the cause and the evidence.

## Try the demo

The demo shows four recorded investigations. It needs neither a model nor a graphics card.

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/).
2. Clone this repo and open a terminal in its folder.
3. Run:

```bash
uv run demo
```

4. Open http://127.0.0.1:8501 if the browser does not open by itself. Ctrl+C stops it.

## Run it in full

You also need [Ollama](https://ollama.com/download) and the model, which is a 36 GB download:

```bash
ollama pull qwen4:35b-a3b-q4_K_M
uv run app
```

The same agent answers in the terminal:

```bash
uv run ask "Why did sales of the E-420 fall in May 2026?"
```
