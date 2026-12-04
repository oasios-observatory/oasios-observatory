# OASIOS
 
**Open Artificial Superintelligence Ontologies and Scenarios Observatory**
 
An open-source research platform for exploring alternative futures of artificial superintelligence (ASI). OASIOS generates structured scenarios from three parameter-generation methods, builds narratives with locally hosted LLMs, validates them, and records the full chain from source signal to final scenario.
 
> **OASIOS explores possibilities. It does not forecast.** Scenarios are structured explorations of what could happen, not predictions, and carry no probabilities. See [Scope and limitations](#scope-and-limitations).
 
[![CI](https://github.com/oasios-observatory/oasios/actions/workflows/ci.yml/badge.svg)](https://github.com/oasios-observatory/oasios/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
 
---
 
## Contents
 
- [Features](#features)
- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [Usage](#usage)
- [Project structure](#project-structure)
- [Configuration](#configuration)
- [Reproducibility](#reproducibility)
- [Scope and limitations](#scope-and-limitations)
- [Development](#development)
- [Documentation](#documentation)
- [License](#license)
 
---
 
## Features
 
- **Three generation methods**
  - *Speculative*: randomized sampling of the parameter space.
  - *Evidence-based*: parameters shaped by collected weak signals through a versioned, switchable influence model.
  - *Genetic*: evolutionary search over parameter sets, scored by novelty, diversity, consistency, plausibility and strategic significance.
- **Weak-signal collection** from arXiv, GitHub, Hugging Face and RSS/Atom feeds, with normalization, classification, relevance scoring, near-duplicate detection and trend detection.
- **Local LLM inference** through [Ollama](https://ollama.com), so no data leaves your machine.
- **Layered validation**: structural, semantic and consistency checks, with deterministic repair and bounded LLM correction.
- **Full provenance**: signal → parameter set → scenario, with influence weights, validation history and correction history.
- **Experiment management**: seeded runs, stored configurations and run metadata (model digest, prompt hash, sampling parameters, code commit).
- **Analysis tools**: comparative, diversity, novelty, evidence-provenance and evolutionary analysis.
- **Streamlit dashboard** for experiments, scenarios, signals, evolution and analysis.
- **Prompt-injection hardening** for scraped text that reaches LLM prompts.
 
---
 
## How it works
 
```
 Signal sources                Parameter generation              Scenario engine
 ┌────────────┐                ┌──────────────────┐             ┌──────────────────┐
 │ arXiv      │   collect &    │ speculative      │  parameters │ information      │
 │ GitHub     ├──► classify ──►│ evidence-based   ├────────────►│ extraction       │
 │ HuggingFace│   score        │ genetic          │             │ narrative (LLM)  │
 │ RSS/Atom   │                └──────────────────┘             │ assembly         │
 └────────────┘                         ▲                       │ validation       │
                                        │                       │ correction       │
                              influence model (config)          └────────┬─────────┘
                                                                         │
                          SQLite: experiments, parameter sets, scenarios, signals,
                          validation results, evolutionary generations, provenance
                                                                         │
                                                       analysis  ·  Streamlit dashboard
```
 
1. **Collect** signals from external sources and store them with classification and relevance.
2. **Generate parameters** with one of three methods. Each parameter set follows a shared schema covering capability progression, architecture, economics, governance, alignment, geopolitics, human-AI relationships, technological concentration and ASI emergence.
3. **Build the scenario**: the LLM writes a narrative from the parameters (and, for evidence-based runs, the linked signals). The result is assembled into a structured scenario.
4. **Validate** structure, semantics and consistency. Failures go to repair and correction before being stored with their full history.
5. **Analyze** results across methods, parameters, signals and generations.
 
---
 
## Quick start
 
### Requirements
 
- Python 3.10 or newer
- [Ollama](https://ollama.com) running locally
- A model pulled in Ollama. The default configuration uses `gemma3:4b`.
 
### Install
 
```bash
git clone https://github.com/oasios-observatory/oasios.git
cd oasios
 
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
 
pip install -r requirements-lock.txt   # pinned versions
# or: pip install -r requirements.txt
```
 
### Configure
 
```bash
cp .env.example .env             # then adjust paths and host if needed
ollama pull gemma3:4b
ollama serve                     # if it is not already running
```
 
### Check the setup
 
```bash
python main.py health            # database, resources and (optionally) Ollama
```
 
### Run your first experiment
 
```bash
python main.py run --method speculative --count 3 --seed 42
python main.py dashboard         # open the Streamlit UI
```
 
---
 
## Usage
 
All commands go through one CLI:
 
```bash
python main.py {health,scrape,analyze,run,dashboard} [options]
```
 
### Collect signals
 
```bash
python main.py scrape --source arxiv --query "AI alignment" --max-items 25
python main.py scrape --source github --query "agent framework" --max-items 25
python main.py scrape --source huggingface --max-items 25
python main.py scrape --source feeds --feed-url https://example.org/feed.xml
python main.py scrape --source seed_records      # bundled sample records
```
 
### Run experiments
 
```bash
# Speculative generation
python main.py run --method speculative --count 10 --seed 1 --name baseline
 
# Evidence-based generation, filtered by signal quality
python main.py run --method evidence_based --count 10 --seed 1 \
    --min-relevance 0.5 --max-signals 5 --name evidence-run
 
# Genetic generation
python main.py run --method genetic --population-size 12 --generations 5 \
    --seed 1 --name genetic-run
 
# Force the model to unload after each call (cleaner timing and memory)
python main.py run --method speculative --count 5 --cold
```
 
| Option | Meaning |
|---|---|
| `--method` | `speculative`, `evidence_based` or `genetic` |
| `--count` | Number of scenarios to generate |
| `--seed` | Base random seed (each scenario uses `seed + index`) |
| `--cold` | Unload the model after each call (`keep_alive=0`) |
| `--min-relevance`, `--classification`, `--max-signals` | Evidence selection filters |
| `--population-size`, `--generations` | Genetic search size |
| `--db-path` | Use a specific SQLite database |
 
### Analyze
 
```bash
python main.py analyze           # read-only comparative and provenance analysis
```
 
### Dashboard
 
```bash
python main.py dashboard         # launches the Streamlit Observatory UI
```
 
---
 
## Project structure
 
```
oasios/
├── main.py                  # unified CLI entry point
├── core/                    # config, Ollama client, execution, experiments, resources, logging
├── parameter_engine/        # speculative, evidence-based and genetic parameter generation, validation
├── genetic_algorithm/       # population, fitness, selection, crossover, mutation, evolution manager
├── scenario_engine/         # extraction, narrative, assembly, correction, provenance
├── signal_intelligence/     # connectors, normalizer, classifier, scorer, duplicates, trends
├── validation/              # structural, semantic and consistency validators
├── database/                # SQLite schema and repositories
├── analysis/                # comparative, diversity, novelty, evidence and evolutionary analysis
├── interface/               # Streamlit dashboard views
├── prompts/                 # versioned prompt templates
├── config/                  # settings, models, Ollama, experiments, JSON schemas
├── tools/                   # inspection and verification utilities
├── tests/                   # unit and integration tests
└── docs/                    # status, structure and coding guidelines
```
 
---
 
## Configuration
 
| File | Purpose |
|---|---|
| `config/settings.json` | Application, logging, validation and `evidence_influence` settings |
| `config/ollama.json` | Ollama host and default model |
| `config/models.json` | Model options |
| `config/experiments.json` | Experiment defaults |
| `config/database.json` | Database location |
| `config/schemas/` | JSON schemas for parameters, scenarios, signals and experiments |
| `.env` | Local overrides (never commit this file) |
 
### Evidence influence model
 
Evidence-based generation turns signals into parameter shifts through a declared, versioned model:
 
```json
"evidence_influence": {
  "model_version": "influence-v1.0",
  "enabled": true,
  "strength": 1.0,
  "categorical_overrides": true
}
```
 
- `enabled: false` disables the influence entirely and should reproduce a signal-free baseline.
- `strength` scales the size of the shifts.
- `categorical_overrides: false` keeps shifts continuous and does not overwrite categorical fields.
- The model version is recorded with each run.
 
The influence model encodes **assumptions about how signals relate to parameters**. It is not learned from data. Treat results from evidence-based runs accordingly.
 
---
 
## Reproducibility
 
Every scenario records:
 
- the experiment configuration and base seed
- the Ollama model **digest** (or `unpinned` if it could not be read)
- a SHA-256 hash of the rendered prompt
- sampling parameters
- the code commit, where a git repository is available
- the evidence influence model version
- links to the signals that shaped its parameters, with weights
 
Use `--cold` for clean, comparable runs. Note that LLM output is not guaranteed to be bit-identical across hardware and thread settings, even at a fixed seed.
 
---
 
## Scope and limitations
 
OASIOS is a research prototype. Please read this before drawing conclusions from its output.
 
- **Exploration, not forecasting.** Scenarios have no probabilities and are not validated against real outcomes. "Validated" in this project means *structurally, semantically and logically well-formed*, not *accurate*.
- **Assumed evidence model.** The influence of signals on parameters is a hand-written model, so the difference between evidence-based and speculative runs partly reflects those assumptions.
- **Small signal corpus.** Source coverage is limited to four connectors, and a small corpus gives limited evidence.
- **Small local models.** Narrative quality and consistency depend on the model you run. Results from one model may not carry over to another.
- **Statistics.** Comparisons across methods need many seeds per method. Do not report single-run differences as effects.
- **Misuse.** Scenario text about powerful AI can be quoted out of context. Always present it together with its parameters and limitations.
 
---
 
## Development
 
```bash
pip install -r requirements-lock.txt
pip install pytest pytest-cov black ruff
 
pytest                           # run the test suite
pytest --cov=. --cov-fail-under=70
ruff check .                     # lint
black --check .                  # formatting
```
 
Live network smoke tests for connectors are opt-in:
 
```bash
RUN_LIVE_CONNECTOR_TESTS=1 pytest tests/test_connectors.py
```
 
CI runs lint, format and tests with a coverage floor. Contributions are welcome: open an issue to discuss a change before large pull requests, and add tests with new behavior.
 
---
 
## Documentation
 
- [Glossary](docs/GLOSSARY.md): terms used across the project
- [Implementation status](docs/OASIOS_IMPLEMENTATION_STATUS.md): what is implemented and verified
- [Project structure](docs/OASIOS_PROJECT_STRUCTURE.md): module layout and responsibilities
- [Coding guidelines](docs/OASIOS_CODING_GUIDELINES.md): conventions for contributors
 
---
 
## License
 
MIT. See [LICENSE](LICENSE).
 

## Citation
> Bukhtoyarov, M., Bukhtoyarova, A. (2026). OASIOS Observatory: Open Artificial Superintelligence Ontologies and Scenarios Observatory Project. GitHub: [https://github.com/oasios-observatory/oasios-observatory](https://github.com/oasios-observatory/oasios-observatory) 
