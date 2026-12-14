# MedGraph

MedGraph is a memory system for long-term medical dialogue. It extracts clinical facts from each session, records which person each fact describes, keeps dated state chains for medications, diagnoses, labs, and vitals, and gives the answering model a patient profile with every question.

This repository contains the MedGraph method. It runs inside the [MedMemoryBench](https://github.com/AQ-MedAI/MedMemoryBench) evaluation framework.

## Files

```
methods/medgraph_agent.py            memory building and question answering
methods/medgraph/
    extract.py                       fact extraction (one LLM call per session)
    store.py                         SQLite graph store: sessions, facts, state chains, causal edges
    resolve.py, aliases_zh.py        entity and subject resolution
    embedder.py                      dense and BM25 indexes, reciprocal rank fusion
    retrieve.py                      indexes and evidence rendering
    read_path.py                     retrieval: chain-level units, evidence packs, causal and date expansion
    profile.py                       patient profile
    router.py                        question text cleanup for retrieval
configs/method_config/medgraph_bge.yaml
integration/agent_registration.py    lines to add to MedMemoryBench's src/agent.py
```

## Setup

1. Clone MedMemoryBench and download its dataset by following its README.
2. Copy `methods/` and `configs/` from this repository into the MedMemoryBench folder.
3. Register MedGraph in MedMemoryBench's `src/agent.py` as shown in `integration/agent_registration.py`.
4. Download [BAAI/bge-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5) into `models/bge-small-zh-v1.5` (use `bge-small-en-v1.5` for the English release).
5. Set your API key: `export OPENAI_API_KEY=...`

## Running

```bash
python main.py -m medgraph_bge -d medmemorybench -o outputs/medgraph
```

In `configs/method_config/medgraph_bge.yaml`, `extract_model` builds the memory and `model.name` answers the questions. To build memory with a locally served open model, set `extract_model` to its name and point `MEDGRAPH_EXTRACT_BASE_URL` (and, if needed, `MEDGRAPH_EXTRACT_API_KEY`) to its endpoint.

## Evaluation setting in the paper

| Role | Model | Where it is set |
|---|---|---|
| Builds memory (fact extraction) | `gpt-6-luna` | `extract_model` in the config |
| Answers questions (reader) | `gpt-5.1`, temperature 0.3 | `model` in the config |
| Judges answers | `claude-sonnet-4-5` | `export JUDGE_MODEL=claude-sonnet-4-5` |

The judge uses MedMemoryBench's own judge prompts, unchanged. EEM is scored by string match and MQ by option match; the other four question types are scored by the LLM judge. A judge reply that cannot be parsed counts as wrong.

Note: `claude-sonnet-4-5` was retired on 2026-11-30. With another judge model, absolute scores can differ slightly from the paper.

## Changes to the MedMemoryBench harness

We made three small compatibility changes to MedMemoryBench so that it can run the models above. They do not change the benchmark's prompts or scoring rules.

1. **Claude as the judge** (`metrics/llm_judge.py`). The harness creates the judge client with `provider="openai"`. We choose the provider from the judge model name, so that a Claude judge uses the Anthropic API and `ANTHROPIC_API_KEY`:

   ```python
   ml = (model or "").lower()
   if any(k in ml for k in ("claude", "anthropic", "sonnet", "haiku", "opus")):
       provider = "anthropic"
       api_key = self._judge_api_key or api_config.anthropic_api_key
       base_url = self._judge_base_url or None
   else:
       provider = "openai"
       api_key = self._judge_api_key or api_config.get_judge_api_key()
       base_url = self._judge_base_url or api_config.get_judge_base_url()
   ```

   Then pass `provider=provider` instead of `provider="openai"` when the client is created. If you reach Claude through an OpenAI-compatible gateway (`JUDGE_BASE_URL`), this change is not needed.

2. **Anthropic SDK and `temperature`** (`utils/llm_client.py`, `AnthropicClient.chat`). Recent versions of the `anthropic` package reject the `temperature` argument, which makes every judge call fail and every LLM-judged answer score 0. Before calling `messages.create`, drop the argument when the installed SDK does not accept it:

   ```python
   import inspect
   if "temperature" not in inspect.signature(self.client.messages.create).parameters:
       params.pop("temperature", None)
   ```

3. **Newer OpenAI models** (`utils/llm_client.py`, `OpenAIClient`). `gpt-5.x` and `gpt-6-luna` take `max_completion_tokens` instead of `max_tokens`, and `gpt-6-luna` accepts only the default temperature. Match these models by family when choosing the token argument (e.g. `re.search(r"gpt-([5-9]|\d{2})", model)`), and drop `temperature` for `gpt-6-luna`. With this change, extraction runs at the model's default temperature and the reader `gpt-5.1` runs at 0.3.

## Ablations

Set these switches in the config file to `false`:

| Switch | Removes |
|---|---|
| `use_subject_isolation` | the subject filter |
| `use_profile` | the patient profile |
| `use_state_chain` | state chains (facts are stored as independent records) |

## Notes

- Extraction outputs are cached under the working directory, so reruns do not call the extraction model again.
- The dataset is not included. Please obtain it from the MedMemoryBench repository and follow its license.
