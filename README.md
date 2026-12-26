# Study agent

[![tests](https://github.com/raniamohammedi/study-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/raniamohammedi/study-agent/actions/workflows/tests.yml)

A command-line assistant that answers questions from Markdown course notes, does arithmetic and saves study tasks. The agent loop is written by hand to show how tool calling works.

```mermaid
flowchart LR
    Q[Question] --> M[Model]
    M -- tool call --> T[Search / calculator / planner]
    T -- result --> M
    M -- no more tools --> A[Answer]
```

## Try it

Requires Python 3.11 or later. No dependencies are needed.

```bash
python -m study_agent --verbose "What is the complexity of binary search?"
python -m study_agent "What is (17 + 5) * 3?"
python -m study_agent "add task revise databases due 2027-01-15"
python -m study_agent "show my tasks"
```

By default a **demo mode** picks tools with simple rules. It is not an LLM. To use one, start a server with an OpenAI-compatible API, such as [Ollama](https://ollama.com), with a model that supports tools:

```bash
export LLM_URL=http://localhost:11434/v1
export LLM_MODEL=llama3.1
python -m study_agent --verbose "Explain ACID using my notes"
```

`LLM_API_KEY` is also read if the server needs a key.

## Design choices

- **Safe calculator.** The model's text is never passed to `eval()`. The calculator walks the syntax tree and allows only numbers and basic operators.
- **Errors go back to the model.** A bad date or an unknown tool becomes a text result, so the model can correct itself.
- **Step limit.** The loop stops after five steps, so it cannot run forever.
- **Replaceable model.** Tests use a scripted model, which makes them fast and repeatable.

## Limits

TF-IDF matches words, not meaning: a question that uses synonyms may find nothing. Embeddings would be the next step.

## Run the tests

```bash
pip install -r requirements-dev.txt
ruff check .
pytest
```

**En français :** un assistant d'étude en ligne de commande qui choisit ses outils pour chercher dans des notes de cours, calculer et planifier des révisions.
