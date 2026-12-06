<p><img src="./assets/portfolio-banner.svg" width="100%" alt="Long Dialogue Augmentation" /></p>

# Long Dialogue Augmentation

**Language data engineering · Persona-aware Korean conversation synthesis**

A Python pipeline that extends multi-session dialogue data through a LLaMA completion endpoint. It combines recent history, speaker profiles, and persona summaries, then saves generated dialogue with configuration metadata.

## Design at a glance

| Decision | Implemented behaviour |
| :--- | :--- |
| Context control | Most recent 20 utterances per request by default |
| Persona context | Speaker profiles, persona features, last-session summaries |
| Serving interface | vLLM-compatible `/v1/completions` |
| Generation target | 60 turns by default; one turn is two utterances |
| Failure control | Request timeout/retries, no-progress stop, iteration ceiling |
| Output | JSON object with `metadata` and `dialog` |

## How it works

```mermaid
flowchart TD
    A["Multi-session JSON"] --> B["Flatten dialogue and extract personas"]
    B --> C["Recent history + prompt template"]
    C --> D["LLaMA via vLLM"]
    D --> E["Parse speaker-labelled utterances"]
    E --> F{"Target reached or no progress?"}
    F -->|Continue| C
    F -->|Stop| G["Save dialogue and run metadata"]
```

The prompt template contains the model's chat-format tokens. [llm_generator.py](./llm_generator.py) submits it directly to the completions endpoint without applying a second chat wrapper.

## Setup

Use a Python environment for the client and a separate, suitably provisioned model-serving environment.

```bash
git clone https://github.com/andimsewon/long-dialog-augment.git
cd long-dialog-augment
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

In the model-serving environment, an example launch is:

```bash
python -m pip install vllm
python -m vllm.entrypoints.openai.api_server \
  --model ibnzterrell/Meta-Llama-3.3-70B-Instruct-AWQ-INT4 \
  --port 8001
```

The default model is a quantised 70B model and needs appropriate GPU resources. The client itself uses HTTP requests; it does not load the model.

```bash
export LLAMA_SERVER_URL=http://localhost:8001/v1/completions
export LLAMA_MODEL_ID=ibnzterrell/Meta-Llama-3.3-70B-Instruct-AWQ-INT4
```

## Run

Single file:

```bash
python main.py \
  --input data/your_dialog.json \
  --output outputs/augmented/your_dialog-augmented.json \
  --topic "호캉스"
```

Batch mode:

```bash
python main.py \
  --input-dir data/your_dialogs \
  --output-dir outputs/augmented \
  --topic "여행"
```

Optional `--template` selects a prompt file; the default is `templates/prompt_template.txt`. Batch mode processes JSON files directly in the given directory, not recursively.

## Input and output contract

Expected input paths:

| Content | JSON path |
| :--- | :--- |
| Speaker profiles | `participantsInfo.speaker1`, `participantsInfo.speaker2` |
| Persona features | `personaInfo.clInfo.personaFeatures`, `personaInfo.cpInfo.personaFeatures` |
| Utterances | `sessionInfo[].dialog[].{speaker, utterance}` |
| Persona summary | Last session's `sessionPersonaSummary` |

The output is an **object**, not a bare turn list:

```json
{
  "metadata": {
    "source_file": "your_dialog.json",
    "topic": "여행",
    "generated_at": "UTC timestamp",
    "total_utterances": 120,
    "total_turns": 60,
    "config": {
      "target_turns": 60,
      "window_size": 20,
      "temperature": 0.7,
      "max_new_tokens": 256,
      "model": "configured model identifier"
    }
  },
  "dialog": [
    {"speaker": "speaker1", "utterance": "Illustrative utterance"},
    {"speaker": "speaker2", "utterance": "Illustrative reply"}
  ]
}
```

This example shows the schema, not a complete output. Final length can exceed the target when a response contains several utterances, or stop below it if generation makes no progress.

## Configuration

See [config.py](./config.py): `TARGET_TURNS=60`, `WINDOW_SIZE=20`, `MAX_NEW_TOKENS=256`, `TEMPERATURE=0.7`, `MAX_RETRIES=3`, and `REQUEST_TIMEOUT=60` seconds. The loop has a separate 200-iteration ceiling in [main.py](./main.py).

## Evaluation & boundaries

The repository includes parser, generator, and utility tests. These check implementation behaviour; they do not establish dialogue quality.

Generation length is not evidence of persona consistency or long-context reasoning. A research evaluation should measure persona contradictions, repetition, topic drift, and downstream utility against an unaugmented baseline. Fixed seeds/model revisions and source/generated-turn boundaries would improve experimental traceability.

## Data & licensing

Input schemas are associated with [AI Hub multi-session dialogue dataset 71630](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=71630); the earlier project notes also reference dataset 543. The repository currently contains dialogue JSON samples. Check source dataset terms before reusing or redistributing those files. The [MIT licence](./LICENSE) covers project code; it does not grant rights to third-party datasets or model weights.

## Code map

[main.py](./main.py) · [dialog_parser.py](./dialog_parser.py) · [llm_generator.py](./llm_generator.py) · [Prompt template](./templates/prompt_template.txt) · [tests/](./tests/)

[Portfolio](https://andimsewon.github.io)
