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
