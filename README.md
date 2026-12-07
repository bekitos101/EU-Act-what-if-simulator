# EU AI Act What-If Simulator

Describe an AI system in plain language and get its risk classification under the EU AI Act
(prohibited, high-risk, Art. 6(3) derogation, transparency obligations, or none), with the
exact legal text behind each result. Then ask follow-ups in a chat: *"why?"*, *"what if we
only sold it to retailers?"*, *"how could we avoid being high-risk?"*.

> **Educational tool, not legal advice.** The legal source is the EUR-Lex consolidated text of
> Regulation (EU) 2024/1689 as amended by Regulation (EU) 2026/1744 (version 27.07.2026), a
> documentation tool without legal effect. Scope: Art. 5, Art. 6(2)-(4) with Annex III,
> Art. 50, and the application dates in Art. 111(4) and Art. 113.

- **Live demo:** _TODO: Hugging Face Spaces URL_
- **Demo video (3 min):** _TODO_
- **Lessons learned:** [Experiences and lessons learned](#experiences-and-lessons-learned)

---

## Screenshots

**Landing page:** describe your own system, pick an example, or ask about the law.

![Landing page](docs/screenshots/1-landing.png)

**While a message is processed:** the message appears at once and the reply shows what is
happening.

![Processing a description](docs/screenshots/2-processing.png)

**Result:** every rule that applies, with its legal text, its reasons and the date it applies
from; the sidebar shows the current result and the facts, which can be corrected. Below, the
engine's highest-impact clarifying question with one-click answers.

![Result with clarifying question](docs/screenshots/3-result.png)

**Question about the law:** answered with the verbatim provisions and links to EUR-Lex.

![Answer to a question about Article 50](docs/screenshots/4-law-question.png)

---

## Contents

1. [Screenshots](#screenshots)
2. [Why not RAG?](#why-not-rag)
3. [Architecture](#architecture)
4. [Main design decisions](#main-design-decisions)
5. [Components](#components)
6. [Evaluation](#evaluation)
7. [Technologies](#technologies)
8. [How to run](#how-to-run)
9. [Experiences and lessons learned](#experiences-and-lessons-learned)

---

## Why not RAG?

A few years ago I built a QA chatbot over product user manuals with
**retrieval-augmented generation (RAG)**: split the documents into chunks, embed them, retrieve
the closest chunks for a question, and let an LLM write the answer from them. That works well
when the answer is *written somewhere* in the documents: "how do I reset the device?"

The AI Act is a different kind of problem. The question *"is my system high-risk?"* is not
answered by any single passage. The answer comes from **applying conditions**: Annex III
point 4(a) applies *if* the system is used for recruitment, *unless* the Art. 6(3) derogation
applies, *unless* the system profiles people. A RAG chatbot would retrieve the right articles
and then let the LLM *reason* over them, which gives fluent answers but:

- no guarantee the conditions were applied correctly (the LLM can skip an exception);
- no reliable way to answer *"what is the smallest change that makes it not high-risk?"*;
- citations that may look right but are not checked.

So this project replaces "retrieve and generate" with **"read, then decide"**:

| | RAG chatbot (user manuals) | This project |
|---|---|---|
| Knowledge | text chunks + embeddings | the law encoded as **42 rules** over **48 facts**, every rule tied to an exact quote |
| LLM role | finds and writes the answer | only **reads** the user's text into facts (and routes chat messages) |
| Decision | the LLM | a **deterministic rules engine** (three-valued logic) |
| Explanations | generated text | templates built from the rule trace, quotes copied verbatim |
| What-ifs | re-ask and hope | change one fact, re-run the engine, show the exact difference |
| "How to avoid X" | not really possible | breadth-first search for the **minimal** set of fact changes |
| Testing | hard (answers vary) | each stage tested separately; rules tested against labelled scenarios |

This is a **neuro-symbolic** design: the neural part (the LLM) handles language, and the
symbolic part (the rules engine) handles the legal logic. A small piece of retrieval remains:
general questions ("what does Article 50 require?") use keyword search over the provisions,
but the answer is the **verbatim** legal text, not generated text.

---

## Architecture

```mermaid
flowchart TD
    subgraph OFFLINE["Offline: from the law to data (done once)"]
        PDF["EUR-Lex PDF<br/>consolidated AI Act"] --> PRE["preprocess.py<br/>clean + split"]
        PRE --> PROV[("provisions.json<br/>136 provisions with IDs")]
        PROV --> RULES[("rules.json<br/>42 rules + exact quotes")]
        FEAT[("features.json<br/>48 facts")] --> RULES
        RULES --> VAL["validate_rules.py<br/>quotes, dates, coverage"]
    end

    subgraph ONLINE["Online: one chat turn"]
        USER(["User message"]) --> UI["Streamlit chat UI"]
        UI -->|"POST /chat + state"| API["FastAPI"]
        API --> FAST{"Structured input?<br/>button / yes-no reply"}
        FAST -->|yes| ACT
        FAST -->|no| ROUTER["LLM router<br/>intent + changed facts"]
        ROUTER --> ACT{"Intent"}
        ACT -->|new system| EXTRACT["LLM extractor<br/>48 facts, k samples, vote"]
        ACT -->|correction / answer / what-if| DELTA["Update the facts"]
        ACT -->|question about result| TPL["Answer templates"]
        ACT -->|how to change| CF["Counterfactual search"]
        ACT -->|general AI Act question| SEARCH["Keyword search<br/>verbatim quote"]
        EXTRACT --> ENGINE
        DELTA --> ENGINE["Rules engine<br/>Kleene logic"]
        CF --> ENGINE
        ENGINE --> OUT["Assessment + trace<br/>+ clarifying questions<br/>+ before/after diff"]
        TPL --> OUT
        SEARCH --> OUT
        OUT --> UI
    end

    RULES -.-> ENGINE
    PROV -.-> SEARCH
    FEAT -.-> EXTRACT

    OPENAI["OpenAI API<br/>gpt-4.1-mini (main)"]
    QWEN["Qwen 3.5 4B via Ollama<br/>(optional fallback)"]
    ROUTER -.-> OPENAI
    EXTRACT -.-> OPENAI
    OPENAI -.->|"if the call fails"| QWEN
```

The API is **stateless**: the browser sends the whole chat state (facts, open questions, an
open what-if) with every message, and the server recomputes every assessment from the facts.
It never trusts results sent by the client.

---

## Main design decisions

1. **The LLM reads, the code decides.** The LLM never outputs a legal conclusion. Its output
   is validated against a schema of 48 facts; the classification is computed by code. This
   makes results reproducible and testable.
2. **The law is data, not code.** The 42 rules live in `data/rules.json`, in a small condition
   language (`all` / `any` / `not` over facts). Every rule carries an exact quote that a
   validator checks is a substring of the official text, plus its application date.
3. **"Unknown" is a first-class answer.** Facts are yes / no / unknown, and the engine uses
   three-valued (Kleene) logic. A rule is `applies`, `possible` (depends on unknown facts),
   `excepted` or `not_applicable`. The tool says "possibly high-risk" instead of guessing.
4. **Uncertainty drives the conversation.** The extractor samples the LLM *k* times and votes;
   the share of agreeing samples is the confidence. The engine then asks about the uncertain
   fact that could change the most rules ("highest impact first").
5. **Explanations are templates, not generated text.** "Why" answers are built from the
   engine's trace (which facts made which conditions true) and quote the law verbatim, so a
   citation can never be invented.
6. **Each stage is evaluated separately.** Rules are tested on gold facts (is the law encoded
   right?), extraction against gold facts (does the LLM read correctly?), and the end-to-end
   result. That shows *where* errors come from.
7. **Hosted model, not local.** The project started with a local 4B model on a CPU-only laptop;
   it was too slow (minutes per analysis) and too inaccurate. It now calls the OpenAI API
   (`gpt-4.1-mini`), with no change to the architecture. See [Evaluation](#evaluation).
   The local Qwen model remains as an optional **fallback**: if the OpenAI call fails (no key,
   no network), the same request goes to Qwen through Ollama, which speaks the same API.

---

## Components

### 1. From the legal text to data (offline)

`scripts/preprocess.py` turns the EUR-Lex PDF into **136 addressable provisions**:

1. `pdftotext -layout` extracts the text.
2. Page headers, footnotes and amendment markers (▼B, ▼M1, ►M1 … ◄) are removed. The
   provisions amended by Regulation 2026/1744 are recorded.
3. The in-scope articles and Annex III are split into a tree (article → paragraph →
   subparagraph → point) and flattened into provisions with stable IDs, for example
   `art5.1.f` (Art. 5(1)(f)), `art6.3.s3` (third subparagraph of Art. 6(3)) and `annex3.4.a`.
4. Line breaks and hyphenation are repaired, so each provision is one clean line of text.

The **48 facts** (`data/features.json`) and the **42 rules** (`data/rules.json`) were
written from these provisions. The rules cover 10 prohibited practices, 25 high-risk Annex III
use cases, the Art. 6(3) derogation and 6 transparency obligations. `scripts/validate_rules.py`
checks that every quote is an exact substring of its provision, that dates match Art. 113, and
that every in-scope point is covered by a rule.

### 2. The extractor (LLM → facts)

`app/extraction/llm_extractor.py`

- One prompt lists all 48 facts with their definitions and allowed values. The model answers
  in **strict JSON** (OpenAI structured output): for every fact, a value and a short evidence
  quote from the description.
- It runs **k = 3 samples in parallel** and takes a **majority vote** per fact. Confidence =
  share of samples that agree; a tie becomes `unknown`.
- Evidence that is not an actual substring of the user's text is dropped, so the model
  cannot invent a quote.
- Replies are cached on disk, so re-running the evaluation costs nothing.
- If `LLM_FALLBACK_MODEL` is set and an OpenAI call fails, the call is retried on the local
  model (Ollama's OpenAI-compatible endpoint, thinking switched off). The result records which
  model answered.

### 3. The rules engine (facts → classification)

`app/core/engine.py`

- Each rule is a condition over facts plus exceptions, e.g. Art. 5(1)(f) =
  *emotion recognition* AND (*workplace* OR *education*), except *medical or safety purpose*.
- Conditions are evaluated in **Kleene three-valued logic**: `yes AND unknown = unknown`,
  `no AND unknown = no`. So an unknown fact only matters when it can change the result.
- Annex III and the Art. 6(3) derogation are handled specially: a use case is high-risk unless
  the derogation test is met *and* the system does not profile people.
- The output is an **assessment**: the status of every rule, the headline tier
  (prohibited > high-risk > derogation > transparency > minimal), the highest tier still
  *possible*, the application dates, and a **trace** (each fact and condition that led to
  each result).

On top of the engine:

- **Clarifying questions** (`app/extraction/clarify.py`): for each uncertain fact, count how
  many rules would change status for each possible answer, and ask the highest-impact one first.
- **Counterfactual search** (`app/core/counterfactual.py`): breadth-first search over fact
  edits (1 edit, then 2, then 3). This returns the **smallest** changes that reach a goal such as
  "no longer prohibited". Facts that define what the system *is* (role, emotion recognition,
  biometric categorisation, remote biometric identification) are frozen.
- **Diff** (`app/core/diff.py`): rules added, removed and changed between two assessments.

### 4. The chat router (message → intent)

`app/chat/router.py`, `app/chat/service.py`

Every message gets one of 8 intents: `new_system`, `correction`, `what_if`, `answer`,
`result_question`, `how_to_change`, `general_question`, `out_of_scope`.

1. **Fast path, no LLM:** a clicked suggestion becomes a `what_if`, and an answer button or a
   short "yes" / "no" / "don't know" reply to an open question becomes an `answer`.
2. **Otherwise, one LLM call** returns, in strict JSON, the intent, the facts the message
   changes (e.g. *"only used on customers"* → `ctx_workplace = no`), and for questions the
   kind (why / when / who / what to do) and keywords.
3. The proposed facts are **validated** (unknown names and invalid values are dropped), then
   the service acts:
   - a **correction** or **answer** updates the facts and shows a before/after diff;
   - a **what-if** is kept as a hypothetical next to the current facts, and can be adopted;
   - **questions** are answered by deterministic templates;
   - **how to change** runs the counterfactual search.

A follow-up takes about 1 second; a new description takes about 10–15 seconds.

---

## Evaluation

The analysis component is in `scripts/evaluate.py`, with `scripts/eval_interview.py` and
`scripts/eval_multiturn.py`. It uses **17 scenarios, each with a variant (34 cases)**
(`data/scenarios/scenarios.yaml`), labelled with gold facts and the expected outcomes. 31 cases are labelled *clear* and 3
*debatable*. Numbers below are for clear cases.

### What is measured

| Stage | Metric | Question it answers |
|---|---|---|
| Rules | exact outcome sets on **gold** facts | Is the law encoded correctly? |
| Extraction | per-fact accuracy, **macro-F1**, unknown rate | Does the LLM read the description correctly? |
| Uncertainty | **AUROC** of (1 − confidence) for detecting errors | Does low confidence point to wrong facts? |
| End-to-end | headline tier correct, exact outcome sets | Is the final answer right? |
| Counterfactuals | validity, minimality | Do the suggested changes really work, and are they the smallest? |
| Interview | headline correct after *N* answered questions | How fast do clarifying questions fix errors? |

Macro-F1 averages the F1 score over the answer classes (`yes`, `no`, and each enum value), so
the rare `yes` answers count as much as the common `no` answers. A predicted `unknown` counts
as an error.

### Results: local Qwen vs. OpenAI gpt-4.1-mini

| Metric (clear cases) | Qwen 3.5 4B, first prompt (k=3) | Qwen 3.5 4B, fixed prompt (k=1) | **gpt-4.1-mini (k=1)** | **gpt-4.1-mini (k=3)** |
|---|---|---|---|---|
| Extraction macro-F1 | 0.508 | 0.675 | **0.907** | 0.866 |
| Extraction accuracy | 32% | 79.8% | 88.6% | 88.1% |
| Unknown rate | 62% | 9.5% | 3.7% | 3.7% |
| Confidence AUROC | 0.47 | n/a (k=1) | n/a (k=1) | 0.675 |
| Headline correct | 45% | 71% | 71.0% | **74.2%** |
| Exact outcome sets | 3% | 25.8% | 22.6% | 16.1% |
| Time per analysis | ~727 s | ~190 s | ~10 s | ~11 s (parallel) |

On gold facts, the rules engine is correct for **100%** of the cases (exact outcome sets and
headline). Counterfactual validity and minimality are both **100%**.

- **Qwen 3.5 4B** ran locally with Ollama on a CPU-only laptop. The first prompt cut fact
  definitions at 320 characters, which removed the *"no if …"* part of 23 of 48 definitions.
  Fixing that took the F1 from 0.51 to 0.68, but each analysis still took minutes.
- **gpt-4.1-mini** reads the facts much better (F1 0.87–0.91) and is about 20× faster. But the
  headline only rises to 74%: the remaining errors sit in the few facts that decide the
  result (Annex III use cases, social scoring, exploiting vulnerabilities), and the model now
  makes *confident* mistakes rather than saying "unknown".

### Interview: accuracy after clarifying questions

The engine asks its highest-impact question and a simulated user answers with the gold value:

| Questions answered | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| `uncertain`: asks only about unknown / low-confidence facts | 74.2% | 80.7% | 80.7% | 80.7% | 80.7% | 80.7% |
| `verify`: also confirms confident facts that decide a rule | 74.2% | 83.9% | 83.9% | **90.3%** | 90.3% | **93.5%** |

**Takeaway:** improving the extraction prompt or the model has a limit. Letting the engine ask
2–3 targeted questions raises the headline accuracy from 74% to 90%. That is the real strength
of the symbolic design: the engine knows which fact matters.

### Limitations

- The gold labels and the rules were written with the help of an AI assistant and have only
  been partly reviewed by a human; "100% rule correctness" means the engine matches those labels.
- 34 cases is a small test set, and the prompt was improved using errors on the same cases
  (there is no held-out set).
- The scope covers four parts of the Act (Art. 5, Art. 6 with Annex III, Art. 50, dates), not
  provider obligations, general-purpose AI models or penalties.

### Reproduce

```powershell
python scripts/evaluate.py                  # main evaluation -> reports/eval_*.md / .json
python scripts/evaluate.py --interview      # interview curve -> reports/interview_*.md / .json
python scripts/evaluate.py --multiturn      # chat follow-ups -> reports/multiturn_*.md
python scripts/export_excel.py              # all results in one Excel workbook
```

Each model's extractions are recorded in `data/recordings/extractions/`, so both columns of the
comparison can be recomputed offline, without an API key or Ollama:

```powershell
python scripts/evaluate.py --mock                                                       # gpt-4.1-mini
python scripts/evaluate.py --mock --fixtures data/recordings/extractions/qwen3.5-4b.json # Qwen 3.5 4B
```

---

## Technologies

| | Technology | Used for |
|---|---|---|
| 🐍 | **Python 3.12** | everything |
| ⚡ | **FastAPI** + Uvicorn | REST API (`/chat`, `/assess`, `/counterfactuals`, …) |
| 🎈 | **Streamlit** | chat UI with the facts panel |
| 🤖 | **OpenAI API** (`gpt-4.1-mini`) | fact extraction and chat routing, strict JSON output |
| 🦙 | **Ollama** + **Qwen 3.5 4B** | first version; now the optional local fallback |
| 🧱 | **Pydantic** | data models and validation of every LLM reply |
| 📄 | **pdftotext** (Poppler) | extracting the legal text from the EUR-Lex PDF |
| 🧪 | **pytest** + **Hypothesis** | automated tests during development (kept out of this repo) |
| 📊 | **scikit-learn** | macro-F1 and AUROC in the evaluation |
| 📗 | **openpyxl** | Excel export of the results |
| 🐳 | **Docker** / Docker Compose | container for the API and the UI |
| 🧹 | **Ruff** | linting and import order |
| 🧠 | **Claude Code** | AI coding assistant and agents used during development (see [lessons learned](#experiences-and-lessons-learned)) |

---

## How to run

### Prerequisites

- Python 3.12
- An OpenAI API key (<https://platform.openai.com/api-keys>), with billing enabled. One
  analysis costs about one cent with `gpt-4.1-mini`.
- Optional: Docker

### 1. Install

```powershell
git clone <repo-url>
cd "EU AI act simulator"
python -m venv .venv
.\.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure

```powershell
copy .env.example .env              # Linux/macOS: cp .env.example .env
```

Open `.env` and set your key:

```
OPENAI_API_KEY=sk-...
LLM_MODEL=gpt-4.1-mini
LLM_SAMPLES=3
```

### 3. Start the API and the UI (two terminals)

```powershell
uvicorn app.api.main:app --env-file .env
```

```powershell
streamlit run ui/streamlit_app.py
```

Open <http://localhost:8501>. Pick an example from the sidebar, or describe your own system.

### Alternative: Docker

```powershell
docker compose up --build
```

The UI is at <http://localhost:8501> and the API at <http://localhost:8000/docs>.

### Without an API key (mock mode)

Set `EXTRACTOR=mock` in `.env`. The example scenarios are then answered from the recorded
gpt-4.1-mini outputs (`data/recordings/`), with no network calls. Other descriptions and
free-form chat messages need the API.

### Optional: local fallback model (Qwen via Ollama)

If the OpenAI call fails, the app can fall back to a local model. Install
[Ollama](https://ollama.com), then create a Qwen variant with a context window large enough
for the prompt (about 7,500 tokens):

```powershell
ollama pull qwen3.5:4b
"FROM qwen3.5:4b`nPARAMETER num_ctx 16384" | Out-File -Encoding ascii Modelfile
ollama create qwen3.5-4b-16k -f Modelfile
```

and add to `.env`:

```
LLM_FALLBACK_MODEL=qwen3.5-4b-16k
LLM_FALLBACK_TIMEOUT=900
API_TIMEOUT=900
```

On a CPU-only laptop an analysis then takes minutes instead of seconds, and is less accurate
(see [Evaluation](#evaluation)).

### Checks

```powershell
python scripts/check_scenarios.py   # scenario format and rules engine vs. gold labels
python scripts/validate_rules.py    # rule quotes, dates and coverage against the legal text
ruff check .
```

### Rebuild the legal data (optional)

Needs `pdftotext` (Poppler) and the consolidated AI Act PDF from
[EUR-Lex](https://eur-lex.europa.eu/eli/reg/2024/1689) saved as
`data/raw/eli_reg_2024_1689_2026-07-27_EN_TXT.pdf` (not included in the repo):

```powershell
python scripts/preprocess.py
python scripts/validate_provisions.py
```

---

## Experiences and lessons learned

> **Draft:** TODO rewrite in my own words and fill in the TODO parts.

### Tools used

| Tool | Role |
|---|---|
| **Claude Code** (VS Code extension, Claude Opus) | main AI coding assistant: planning, code, tests, debugging, evaluation runs |
| **Claude Code sub-agents** | agents launched in parallel, one per phase or component (rule base, engine, extractor, API/UI, evaluation, chat), each following the spec and reporting back |
| **Ollama** + **Qwen 3.5 4B** | local LLM for the first version |
| **OpenAI API** (`gpt-4.1-mini`) | LLM for the final version |

TODO: other tools I used myself, and what I did by hand.

### How the work was organised

- **One detailed specification** served as the master prompt for the agents. It split the
  project into phases (preprocessing, rule base, facts, engine, counterfactuals, extraction,
  API, UI, evaluation, chat), and each phase had a **validation gate**, e.g. "every rule
  quote is an exact substring of the legal text" or "rule correctness on gold facts = 100%".
- The agents kept a progress log (what is done, gate results) and a decision log (every legal
  interpretation and engineering choice, with article references).
- Ground rules: nothing is committed without my approval, and no AI co-author in commits; AI
  use is declared here instead.

### Key prompts

Prompts that shaped the project (shortened):

1. *"Launch agents to work on the spec, it's all detailed. Don't commit anything without me."*
   (spec-driven start)
2. *"This model doesn't seem to be performing well in long context."* (questioning the local
   model)
3. *"Let's improve the extraction first; if the results don't improve, we will see."* (fix
   the prompt before changing the model)
4. *"Explain the architecture to me from the front end to the back end."* (making sure I can
   defend the design)
5. *"The simulator should be a real chat app and accept follow-ups."* (from a one-shot form
   to a chat with corrections, what-ifs and questions)
6. *"Are we sure we followed the best approach to solve this problem?"* (asking for an honest
   critique)
7. *"Keep the code clean, remove the CPU optimisation code, keep the core architecture; we
   will use the OpenAI API."* (the simplification)
8. *"Add an interview metric, with the results in an Excel file."*

### What went wrong and what had to be fixed

| Problem | How it showed up | Fix |
|---|---|---|
| **A local 4B model on a CPU-only laptop was too slow** | 3–12 minutes per analysis; the first full evaluation took about 7 hours | Many workarounds (caching, output caps, merged calls, keep-awake), then a switch to the OpenAI API: about 10 s per analysis |
| **The laptop throttled and slept** | On battery the CPU dropped to 1.5 GHz; sleep killed two evaluation runs | By hand: plugged in, best-performance power mode, sleep disabled. The evaluation resumed from the cache |
| **A hidden prompt bug** | Fact definitions were cut at 320 characters, removing the *"no if …"* clause from 23 of 48 definitions | Found only after the 7-hour run, by reading the generated prompt. Fixing it moved macro-F1 from 0.51 to 0.68 |
| **A wrong diagnosis** | The assistant first blamed "unknown" answers for the low accuracy | Reading every unknown as "no" only raised the headline from 45% to 52%; the real cause was wrong values in a few decisive facts |
| **Over-engineering** | ~280 lines of regular expressions to route chat messages without the slow model, plus CPU-specific evaluation code | Removed when moving to the API: about 1,000 lines less, no loss of function |
| **A bug only live testing found** | With clarifying questions open, *"What does Article 50 require?"* was routed as an *answer* | Prompt clarified and a guard added in the service. Mock tests could not catch it: they replay recorded replies |
| **Self-checking evaluation** | The same AI wrote the rules **and** the gold labels, so "100% rule correctness" only shows they agree | TODO: my own review of the labels (role, Art. 6(3) derogation, S12v, S15) |
| **Git hygiene** | Reports, logs, the virtual environment and caches showed up as changes; "10k changes" in VS Code came from **another** repo with an un-ignored virtual environment | Cleaned up `.gitignore` |
| **Agent usage limits** | Parallel agents stopped mid-task | Resumed after the limit reset |

### Lessons learned

1. **Look at the real prompts and outputs early.** One read of the generated prompt would have
   found the truncation bug in minutes instead of after a 7-hour run.
2. **Choose constraints consciously.** "Everything local, on a CPU" was a choice, not a
   requirement, and it drove most of the effort. A hosted model improved speed (20×) and
   quality (F1 0.68 → 0.87–0.91) without touching the architecture.
3. **Evaluate each stage separately.** It showed that the rules were right and extraction was
   the bottleneck, and later that a high F1 (0.87) does not mean a high headline accuracy
   (74%): a few decisive facts matter most.
4. **The symbolic part pays off.** Because the engine knows which fact changes the result,
   2–3 targeted questions raise the headline accuracy from 74% to 90%. A pure LLM or RAG
   chatbot cannot do that in a controlled way.
5. **Mock tests are not enough for LLM code.** Hundreds of tests passed, yet the first live
   chat session found a routing bug. Always test against the real model, even briefly.
6. **AI agents write code fast; understanding it is the slow part.** About 6,300 lines of code
   were produced. I needed the architecture explained twice, and the simplification step was
   needed to keep the project defensible.
7. **AI-written labels need a human check.** When the same assistant writes the rules and the
   test labels, the evaluation partly checks itself.

### What I would do differently

- Start with a hosted model; go local only if required.
- Write a small held-out test set *before* tuning the prompt.
- Make the clarifying-question interview the main evaluation from the start.
- Review the gold labels myself before relying on the numbers.

TODO: time spent (hours), and personal reflections.
