# OASIOS Observatory

## Open Artificial Superintelligence Ontologies and Scenarios Observatory

**A modular, experiment-driven research platform for exploring, generating, evolving, and analyzing alternative futures of Artificial Superintelligence (ASI).**

OASIOS is an experimental foresight framework designed to investigate the possibility space of Artificial Superintelligence through computational scenario generation, evolutionary computation, evidence-informed parameter synthesis, and multi-ASI ecosystem modeling.

The observatory integrates structured ontologies, deterministic computational methods, weak-signal intelligence, uncertainty quantification, temporal modeling, and interactive analytical tools to explore alternative technological, economic, political, and societal trajectories.

**OASIOS explores possibilities. It does not predict the future.**

Scenarios are structured research artifacts intended to support exploration and analysis, not probability-weighted forecasts.

----------

# 1. Project Overview

OASIOS provides an integrated environment for exploring alternative ASI futures through multiple complementary scenario-generation methodologies.

The platform uses a common 10-dimension, 30-parameter ontology (`config/schemas/parameter_schema.json`) to represent important aspects of potential ASI development.

The system implements four complementary generation approaches:

1.  **Speculative Generation** — explores alternative futures through seeded randomized parameter sampling and cross-field coherence constraints.
2.  **Evidence-Based Generation** — conditions parameter generation on external weak signals using a bounded Bayesian log-odds pathway.
3.  **Genetic Generation** — applies NSGA-II multi-objective evolutionary computation to explore and evolve parameter configurations.
4.  **Multi-ASI Interaction Synthesis** — models ecosystems of multiple coexisting artificial superintelligences and their potential interactions.

All four approaches share a common downstream pipeline for parameter validation, scenario synthesis, uncertainty quantification, temporal trajectory modeling, narrative generation, and analytical evaluation.

Generated scenarios can be compared across methodologies, experiments, evolutionary lineages, and counterfactual branches.

OASIOS is designed as a reproducible research and exploration environment rather than a predictive forecasting system.

## 1.1 Primary Implementation

This repository contains the **principal and actively developed implementation of the OASIOS Observatory**, built with TypeScript, Node.js, React, and Vite.

It represents the main integrated development direction of the OASIOS project.

The platform combines scenario generation, Signal Intelligence, evolutionary computation, multi-ASI modeling, temporal analysis, simulation experiments, and interactive visualization within a single application.

## 1.2 Other OASIOS Implementations

OASIOS is developed through multiple complementary and independently evolving software implementations.

The broader project includes:

-   **OASIOS-2027-gAIs (this repository):** Primary TypeScript-based implementation of the OASIOS Observatory.
-   **OASIOS Python:** Independent Python implementation maintained as a parallel development line for alternative architectural and methodological experimentation.
-   **OASIOS Observatory Research:** Complementary research and ontology-oriented development.
-   **OASIOS Generator:** Experimental scenario-generation implementation exploring local LLM-based approaches.

These repositories belong to the broader OASIOS research initiative but are developed independently. Their functionality, architecture, methodologies, and development priorities may differ.

----------

# 2. Research Objectives

## 2.1 Primary Objectives

OASIOS aims to:

-   Explore alternative trajectories of Artificial Superintelligence development.
-   Investigate how different initial conditions influence possible futures.
-   Compare speculative and evidence-informed scenario generation.
-   Apply evolutionary computation to the exploration of future scenarios.
-   Identify recurring patterns, emerging trends, and critical uncertainties.
-   Analyze relationships between weak signals and generated scenarios.
-   Investigate diversity, novelty, and convergence within scenario populations.
-   Model interactions between multiple coexisting artificial superintelligences.
-   Explore temporal trajectories, regime transitions, and counterfactual developments.
-   Provide a reproducible framework for computational foresight experiments.

## 2.2 Core Research Questions

The observatory supports investigations into questions such as:

-   How do randomized and evidence-informed parameters influence generated ASI scenarios?
-   Do evidence-based scenarios differ systematically from speculative scenarios?
-   Can genetic algorithms discover interesting combinations of future-development parameters?
-   How does evolutionary selection influence scenario diversity?
-   Which technological, economic, and geopolitical factors appear most frequently across generated futures?
-   Which combinations of parameters produce substantially different outcomes?
-   How do emerging weak signals influence the exploration of possible futures?
-   How might multiple artificial superintelligences interact within different technological and geopolitical environments?
-   How do uncertainty, capability development, governance, and alignment evolve over time?

----------

# 3. Scenario Generation Methodology

All four generation approaches use a common 10-dimension, 30-parameter ontology and share the same downstream scenario-processing architecture.

## 3.1 Speculative Generation

Speculative generation explores possible futures through deterministic Mulberry32 PRNG parameter sampling.

The methodology operates across ten dimensions of ASI development:

-   AI capability progression
-   Technological development
-   AI architecture
-   Economic transformation
-   Governance structures
-   Alignment and control
-   Geopolitical competition
-   Human-AI relationships
-   Technological concentration
-   ASI emergence

Parameter values are generated using predefined distributions and enforced cross-field coherence invariants (`server/parameterRules.ts`).

This approach explores a broad possibility space without requiring every generated scenario to be directly supported by existing empirical evidence.

## 3.2 Evidence-Based Generation

Evidence-based generation conditions baseline parameter priors using external weak signals processed through Signal Intelligence.

The system uses a bounded Bayesian log-odds pathway (`bounded_bayesian_log_odds_v1`) with polarity-aware extraction and a strict 35% per-signal reuse cap.

The processing pipeline includes:

1.  Live feed collection (RSS/Atom, arXiv, Hacker News) or manual signal ingestion.
2.  Signal normalization and SHA-256 duplicate detection.
3.  Cross-feed syndicated event clustering and source-independence grouping.
4.  Domain classification and bounded relevance/confidence scoring.
5.  Polarity-aware directional extraction (`direction-rules-v1`).
6.  Domain-stratified signal selection with a strict 35% per-signal batch reuse cap.
7.  Independent per-dimension bounded tanh log-odds parameter synthesis.
8.  Provenance attribution through `anchor_signals`, influence weights, and directional rationales.

Evidence-based batches are evaluated through Diagnostic Publication Gates:

-   Effective sample size (`n_eff >= 3.0`).
-   Top-1 signal capture (`<= 35%`).
-   Boilerplate content (`<= 10%`).

Blocked batches undergo programmatic recovery resampling.

See `docs/EVIDENCE_PATHWAY_DESIGN.md`.

## 3.3 Genetic Generation

Genetic generation applies rank-normalized NSGA-II multi-objective evolutionary computation (`server/evolutionEngine.ts`) directly to structured 30-parameter chromosomes.

The evolutionary process includes:

1.  Parent selection through `k = 3` tournament selection with epsilon clone filtering.
2.  Categorical-aware uniform/blend crossover.
3.  Bounded domain mutation and cross-field repair.
4.  Multi-objective fitness evaluation.
5.  Scenario synthesis, validation, and parent/offspring lineage persistence.

The fitness objectives include:

-   Novelty
-   Parameter-space diversity
-   Internal consistency
-   Strategic significance

Operating directly on typed parameter configurations preserves categorical semantics and supports reproducible evolutionary experiments through deterministic seeds.

## 3.4 Multi-ASI Interaction Synthesis

Multi-ASI synthesis (`server/multiAsiEngine.ts`) models ecosystems of **2–12 coexisting artificial superintelligences**.

Actors can originate from curated roster archetypes, custom configurations, randomized rosters, or existing scenarios promoted into distinct ASI agents.

Individual actor attributes include:

-   Origin type
-   Sponsor type
-   Hardware substrate
-   Cognitive architecture
-   Lineage
-   Alignment posture
-   Strategic objective
-   Emergence year
-   Capability share
-   Autonomy level

The system calculates:

-   Pairwise interaction networks.
-   Cooperative, deterrent, competitive, asymmetric, and conflictual relationships.
-   Capability concentration through the Herfindahl-Hirschman Index (HHI).
-   Ecosystem regime classifications.
-   Continuous ecosystem parameter mappings.

Supported regime classifications include:

-   `cooperative_federation`
-   `competitive_deterrence`
-   `asymmetric_hegemony`
-   `cognitive_ecology`
-   `recursive_conflict`

----------

# 4. Scenario Generation Pipeline

All four generation approaches share a unified downstream validation, temporal modeling, and persistence pipeline.

text

```
EXPERIMENT CONFIGURATION
          |
   PARAMETER GENERATION
   (Speculative | Evidence | Genetic | Multi-ASI)
          |
   PARAMETER VALIDATION & REPAIR
          |
   PARAMETER MAPPING
   UNCERTAINTY QUANTIFICATION
   TEMPORAL TRAJECTORY MODELING
          |
   NARRATIVE GENERATION
   (Deterministic Template v2 or Optional Ollama LLM)
          |
   SCENARIO ASSEMBLY
   STRUCTURED WILDCARDS
          |
   THREE-STAGE VALIDATION
   (Structural -> Semantic -> Consistency)
          |
   TARGETED REPAIR
          |
   BATCH & DIAGNOSTIC GATE CHECKS
          |
   DATA STORAGE & PROVENANCE
          |
   EXPERIMENT ANALYSIS
   COUNTERFACTUAL WILDCARD BRANCHING

```

## 4.1 Pipeline Components

Component

Responsibility

Parameter Generation

Creates typed 30-parameter configurations across four methodologies.

Parameter Validation

Enforces Draft-07 schema bounds and cross-field invariants.

Parameter Mapping

Derives target horizons, emergence profiles, and regime tags.

Uncertainty & Trajectory

Quantifies epistemic and speculative uncertainty and models time-stepped causal dynamics.

Narrative Generation

Produces scenario narratives deterministically or through optional local Ollama inference.

Structured Wildcards

Attaches reusable shock definitions for counterfactual branching.

Three-Stage Validation

Evaluates structural, semantic, and parameter/text consistency.

Targeted Repair

Repairs parameter-derived fields and conflicting prose segments.

Diagnostic Gates

Evaluates evidence effective sample size, provenance concentration, and batch boilerplate.

Data Storage

Persists scenarios, trajectories, provenance, and validation histories.

Experiment Analysis

Computes comparative metrics, phase-space representations, and foresight calibration.

Scenarios that fail terminal validation checks are flagged as `rejected`. Validation histories and repair attempts are retained for auditability.

----------

# 5. Signal Intelligence

Signal Intelligence operates as an independent subsystem (`server/signalEngine.ts`, `server/feedConnectors.ts`) that collects, clusters, and analyzes external weak signals for evidence-based parameter synthesis.

## 5.1 Signal Processing Pipeline

text

```
LIVE FEEDS (arXiv, HN, RSS/Atom) / MANUAL INGESTION
          |
   SIGNAL NORMALIZATION
   SHA-256 DEDUPLICATION
          |
   CROSS-FEED EVENT CLUSTERING
          |
   DOMAIN CLASSIFICATION
   DIRECTIONAL POLARITY EXTRACTION
          |
   RELEVANCE & CREDIBILITY SCORING
          |
   THEMATIC TREND DETECTION
   BENCHMARK EVALUATION
          |
   BOUNDED BAYESIAN LOG-ODDS PARAMETER MAPPING

```

## 5.2 Analytical Concepts

OASIOS distinguishes between four analytical concepts:

-   **Signal:** An individual observation or development with per-dimension directional polarity (`direction_profile`).
-   **Event Cluster:** Related or syndicated items grouped across feeds to prevent duplicate coverage from inflating trends or parameter shifts.
-   **Trend:** A recurring multi-label theme identified across distinct signal clusters.
-   **Uncertainty:** Parameter-level separation between empirical signal evidence, structural assumptions, and speculative priors.

Collected signals are stored independently of generated scenarios, allowing them to be reused across experiments and transferred between machines.

----------

# 6. Analysis and Visualization

The Analysis Engine (`server/analysisEngine.ts`) and frontend analytics workspace provide tools for investigating generated scenarios, temporal trajectories, and experimental results.

The application includes the following analytical components.

## 6.1 Comparative Analysis

Compares horizons, productivity multipliers, strategic decisiveness, and alignment maturity across:

-   Speculative generation
-   Evidence-based generation
-   Genetic generation
-   Multi-ASI synthesis

## 6.2 30D Phase Space and Diversity

Provides:

-   Interactive custom axes (`continuous_2d`, `mixed`, `categorical_grid`).
-   30-dimension Gower effective sample size (`n_eff`).
-   Bootstrap percentile confidence intervals.
-   Scenario diversity and clustering analysis.

## 6.3 Simulation Lab

The Simulation Lab (`server/simulationSweepEngine.ts`) supports:

-   Multi-seed replication envelopes.
-   Mean, median, and interquartile range statistics.
-   95% bootstrap confidence intervals.
-   Reproducible SweepManifest hashing.
-   Morris elementary-effect sensitivity analysis.
-   Two-dimensional parameter interaction and tipping-point slices.
-   Method-normalized deterministic comparisons.
-   Saved sweep summaries with JSON/CSV export.

## 6.4 Time-Series Research

The Time-Series Engine (`server/timeSeriesEngine.ts`) provides:

-   Event-cluster-deduplicated daily, weekly, and monthly aggregation.
-   Rolling windows (7, 14, and 30 days).
-   Linear velocity analysis.
-   Independence-group diversity adjustment.
-   Z-score and CUSUM changepoint detection.
-   Feed-coverage bias indicators.
-   Lagged Spearman/Pearson cross-correlation.

The system distinguishes `verified_external` observations from `illustrative_seed` observations.

## 6.5 Signal Phase Space and Diagnostics

The Signal Phase Space (`src/utils/signalPhaseSpaceCatalog.ts`) includes:

-   Interactive eight-dimension signal visualization.
-   Domain, tier, and source-group coloring.
-   Filtering and inline detail cards.
-   SVG/PNG export.
-   Source-Independence vs. Volume matrix.
-   Directional Polarity diverging bars.
-   Event Cluster syndication viewer.
-   Residual signal triage.

## 6.6 Temporal Trajectories and Causal Graphs

Visualizes:

-   Time-stepped regime progression.
-   Alignment lag.
-   Capability and governance curves.
-   Inflection events.
-   Scenario-specific causal relationships.

## 6.7 Multi-ASI Interaction Topology

Renders circular SVG actor-interaction networks representing ecosystems of 2–12 interacting artificial superintelligences.

## 6.8 Evolutionary Lineage and Selection

Tracks:

-   Parent/offspring phylogenies.
-   Fitness distributions.
-   NSGA-II multi-objective trade-offs.
-   Evolutionary population dynamics.

## 6.9 Empirical Baselines and Foresight Scorecards

Records quantitative real-world indicator time series and Brier-scored foresight calibration questions.

Empirical observations distinguish between:

-   `verified_external`: observations supported by external source URLs.
-   `illustrative_seed`: illustrative observations excluded from verified empirical adequacy metrics.

## 6.10 PDF and Report Exports

Generates downloadable scientific PDF dossiers through jsPDF, including:

-   Signal Phase Space visualizations.
-   Simulation Lab findings.
-   Time-Series and Signal Dynamics.
-   Provenance manifest hashes.
-   Analytical summaries and calibration information.

HTML and JSON calibration summaries are also supported.

## 6.11 Adding Quantitative Observations

Empirical adequacy is evaluated per indicator using verified external observations only. Illustrative seed observations are excluded.

Adequacy thresholds:

Status

Requirement

Partial

At least 3 verified external observations.

Adequate

At least 6 verified external observations spanning at least 2 distinct dates.

Import dated observations using:

`POST /api/empirical/observations/import`

Supported formats:

-   JSON `{ observations: [...] }`
-   CSV `{ csv: "..." }`

Required columns:

-   `indicator_id`
-   `observed_date` (`YYYY-MM-DD`)
-   `value`
-   `source_name`
-   `source_url` (required for `verified_external`)

Optional columns:

-   `unit`
-   `note`
-   `data_origin`

Valid indicator identifiers:

-   `ind_compute_elasticity`
-   `ind_alignment_eval_pass`
-   `ind_cognitive_labor_displacement`
-   `ind_compute_metering_verification`

----------

# 7. Technical Architecture

OASIOS is a full-stack TypeScript web application designed for deterministic local/offline execution, with optional local LLM inference and cloud synchronization.

## 7.1 Technology Stack

Component

Technology

Language and Runtime

TypeScript, Node.js >= 22.18, tsx

Backend HTTP Server

Express 5

Frontend

React 19

Bundler

Vite 8

Styling

Tailwind CSS v4

PDF Generation

jsPDF

Local LLM Runtime

Ollama

Primary Persistence

Atomic JSON store

Optional Cloud Persistence

Firebase Auth and Cloud Firestore

Schema Validation

Ajv Draft-07

Evolutionary Computation

Custom seeded NSGA-II engine

Multi-ASI Modeling

Custom interaction topology engine

Live Feed Connectors

RSS/Atom, arXiv, Hacker News and API connectors

Testing

Node.js built-in test runner and Firestore emulator

## 7.2 Hardware Requirements

**Deterministic / Offline Mode**

-   Modern Linux, macOS, or Windows machine.
-   Node.js >= 22.18.
-   Approximately 512 MB RAM.

**With Local Ollama LLM**

-   8–16 GB RAM recommended.
-   GPU optional.
-   Gemma3:4b is the default configured model.

## 7.3 Performance and Reproducibility

Core scenario synthesis, evolution, signal classification, event clustering, and statistical reporting run deterministically in Node.js using the Mulberry32 PRNG (`server/prng.ts`).

When Ollama inference is enabled:

-   Requests execute sequentially.
-   Configurable timeouts and temperature controls are applied.
-   Model digest tracking is supported.
-   Deterministic template fallback remains available.

Diagnostic publication gates evaluate evidence effective sample size, source-concentration ceilings, and semantic/boilerplate validation thresholds.

----------

# 8. Project Structure

text

```
oasios-observatory/
│
├── server.ts
├── index.html
├── package.json
├── tsconfig.json
├── vite.config.ts
├── eslint.config.mjs
├── .env.example
├── README.md
│
├── config/
│   ├── experiments.json
│   ├── ollama.json
│   ├── settings.json
│   ├── benchmarks/
│   └── schemas/
│
├── docs/
│   └── EVIDENCE_PATHWAY_DESIGN.md
│
├── prompts/
│   └── speculative_narrative.txt
│
├── server/
│   ├── analysisEngine.ts
│   ├── diagnosticGate.ts
│   ├── evolutionEngine.ts
│   ├── feedConnectors.ts
│   ├── multiAsiEngine.ts
│   ├── ollamaClient.ts
│   ├── parameterEngine.ts
│   ├── parameterRules.ts
│   ├── pipelineShared.ts
│   ├── pipelineStateless.ts
│   ├── prng.ts
│   ├── routes.ts
│   ├── routes/
│   ├── scenarioEngine.ts
│   ├── signalEngine.ts
│   ├── simulationSweepEngine.ts
│   ├── store.ts
│   ├── timeSeriesEngine.ts
│   ├── trajectoryEngine.ts
│   ├── transferEngine.ts
│   ├── types.ts
│   ├── validationEngine.ts
│   ├── wildcardEngine.ts
│   ├── wildcardShockBuilder.ts
│   └── __tests__/
│
├── src/
│   ├── App.tsx
│   ├── firebase.ts
│   ├── types.ts
│   ├── components/
│   ├── services/
│   ├── utils/
│   └── __tests__/
│
├── scripts/
│   ├── check-schemas.ts
│   ├── install.mjs
│   ├── start-local.mjs
│   ├── install-linux.sh
│   └── uninstall-linux.sh
│
├── data/
│   └── processed/
│
├── reports/
├── firestore.rules
├── firestore.rules.test.ts
└── security_spec.md

```

----------

# 9. Data Management and Reproducibility

OASIOS uses a local atomic JSON store (`data/processed/oasios_store.json`) for primary persistence.

On first startup, the store can be initialized from `data/seed/oasios_store.json`.

Optional authenticated cloud synchronization is provided through Firebase Auth and Cloud Firestore.

The database records:

-   Experiment configurations and execution history.
-   Generated parameter sets and evidence attribution.
-   Scenario narratives and structured payloads.
-   Uncertainty profiles and temporal trajectories.
-   Structured wildcards and counterfactual branches.
-   Weak signals, directional polarity annotations, and event clusters.
-   Evolutionary populations and lineage graphs.
-   Quantitative baseline observations and foresight scorecards.
-   Validation results and targeted repair histories.
-   Analytical summaries and experimental metrics.

## 9.1 Cross-Machine Export and Import

Researchers can transfer scenarios and signals through the `DatabaseTransferPanel` or the REST API:

-   `GET /api/database/export`
-   `POST /api/database/import`
-   `POST /api/pipeline/prepare-database-merge`

Supported transfer scopes:

-   `all`
-   `scenarios`
-   `signals`

The transfer system supports:

-   Duplicate and conflict detection.
-   SHA-256 signal content verification.
-   Scenario provenance signature checks.
-   Dry-run merge previews.
-   Referential integrity preservation.

Required parent experiments, parameter sets, and validation records are automatically included when necessary.

## 9.2 Scenario Provenance

Each generated scenario retains references to:

-   Experiment ID and corpus SHA-256 snapshot.
-   Parameter Set ID and originating parameter configuration.
-   Generation method and random seed, where applicable.
-   Model name, prompt version, and schema version.
-   Parent scenario IDs and wildcard branch lineage.
-   Uncertainty quantification profile.
-   Validation and repair history.

This supports traceability, reproducibility, and cross-experiment comparison.

----------

# 10. Installation and Running Locally

OASIOS runs as a full-stack Node.js, Express 5, and React/Vite application.

The default local address is:

`http://localhost:3000`

The application supports deterministic offline execution using local JSON persistence, with optional Ollama LLM inference and Firebase cloud synchronization.

## 10.1 Requirements

-   Node.js >= 22.18.
-   npm.
-   Git (recommended).

Node.js >= 24.12 is required for `npm run test:rules`.

## 10.2 Option A: Interactive Cross-Platform Setup

Supported operating systems:

-   Linux
-   macOS
-   Windows

Clone the repository and enter its directory:

bash

```
git clone YOUR-REPOSITORY-URL
cd YOUR-REPOSITORY-DIRECTORY

```

Run the setup process:

bash

```
npm run setup

```

The installer automatically:

1.  Verifies the Node.js version.
2.  Checks whether port 3000 is available.
3.  Creates `.env` from `.env.example`.
4.  Initializes the local data directories.
5.  Installs dependencies.
6.  Validates JSON schemas.
7.  Builds the production frontend.
8.  Smoke-tests the production server.
9.  Prints platform-specific launch instructions.

Useful commands:

bash

```
npm run doctor
npm run setup -- --with-ollama
npm run setup -- --port 3001 -y

```

Start the application:

bash

```
npm run start:local

```

Development mode:

bash

```
npm run dev

```

Run tests:

bash

```
npm test

```

Run Firestore security-rule tests:

bash

```
npm run test:rules

```

## 10.3 Option B: Linux One-Command Installer

bash

```
bash scripts/install-linux.sh

```

Install Node.js, Ollama, a local model, and an optional systemd user service:

bash

```
bash scripts/install-linux.sh --install-node --with-ollama --model Gemma3:4b --systemd

```

The installer provides an `oasios` CLI for managing the application:

bash

```
oasios start
oasios open
oasios status
oasios doctor
oasios logs
oasios stop
oasios uninstall

```

## 10.4 Option C: Manual Installation

Install dependencies:

bash

```
npm install

```

Create the environment file:

bash

```
cp .env.example .env

```

On Windows PowerShell:

powershell

```
Copy-Item .env.example .env

```

Build the application:

bash

```
npm run build

```

Start the production server:

bash

```
npm run start:local

```

Alternatively, start development mode:

bash

```
npm run dev

```

Open:

`http://localhost:3000`

## 10.5 Troubleshooting

**Server fails when running** **`node server.ts`**

Use:

bash

```
npm run start:local

```

or:

bash

```
npm run dev

```

**Port 3000 is already in use**

Use another port:

bash

```
npm run start:local -- --port 3001

```

**Blank page or missing frontend build**

Run:

bash

```
npm run build

```

**Run a complete environment diagnostic**

bash

```
npm run doctor

```

----------

# 11. Optional Local LLM Integration

OASIOS supports optional local LLM inference through Ollama.

Without Ollama, the platform can operate using its deterministic narrative-generation templates.

With Ollama, scenarios can use locally hosted language models for narrative synthesis.

Install Ollama according to the instructions for your operating system:

[https://ollama.com](https://ollama.com)

On Linux:

bash

```
curl -fsSL https://ollama.com/install.sh | sh

```

Start Ollama:

bash

```
ollama serve

```

Download the default model:

bash

```
ollama pull Gemma3:4b

```

Verify the installation:

bash

```
ollama list

```

Once configured, enable local LLM inference in the Experiments, Evolution, or Multi-ASI workspace.

The application retains deterministic template fallback functionality when LLM inference is unavailable or disabled.

----------

# 12. Development Roadmap and Implemented Milestones

Phase

Milestone

Status

1

Project infrastructure, configuration, atomic JSON store, and Ollama integration

Implemented

2

10-dimension / 30-parameter Draft-07 schemas and speculative generation

Implemented

3

Scenario generation, narrative synthesis, and deterministic template v2

Implemented

4

Structured scenario assembly and cross-field parameter invariants

Implemented

5

Three-stage structural, semantic, and consistency validation

Implemented

6

Experiment management, diagnostic gates, and provenance snapshots

Implemented

7

Signal Intelligence, live feed connectors, clustering, and bounded Bayesian priors

Implemented

8

NSGA-II genetic evolution and lineage tracking

Implemented

9

Multi-ASI interaction synthesis and topology visualization

Implemented

10

Temporal trajectory modeling, uncertainty quantification, and wildcard branching

Implemented

11

Comparative analytics, 30D phase space, PDF reporting, and database transfer/merge

Implemented

Ongoing research and development focus on:

-   Historical benchmark expansion.
-   External validity backtesting through Brier foresight scorecards.
-   Extended empirical baseline coverage.
-   Deeper sensitivity and robustness analysis.
-   Optional multi-model LLM narrative benchmarking.

----------

# 13. Design Principles

## Modularity

Each subsystem has a clearly defined responsibility and communicates through standardized interfaces.

## Reproducibility

Experiments, parameter sets, prompts, models, and generated scenarios retain metadata supporting repeatable investigations.

## Traceability

Generated scenarios can be traced to their originating parameters, evidence, experiments, and evolutionary histories.

## Resource Efficiency

The platform prioritizes local execution, lightweight models, deterministic computation, and controlled LLM usage.

## Extensibility

New generation methods, analytical techniques, models, and data sources can be incorporated without redesigning the entire system.

## Separation of Generation and Analysis

Scenario generation and scenario evaluation are treated as distinct processes, allowing generated outputs to be investigated independently.

## Methodological Transparency

Evidence, structural assumptions, speculative priors, and uncertainty are explicitly distinguished wherever possible.

----------

# 14. Project Status

**Development Stage:** Active development — principal TypeScript implementation.

The current implementation includes:

-   Four scenario-generation approaches.
-   A shared 10-dimension, 30-parameter ontology.
-   Draft-07 schema validation and parity checks.
-   Three-stage structural, semantic, and consistency validation.
-   Targeted repair mechanisms.
-   Diagnostic publication gates.
-   Weak-signal collection and analysis.
-   Bounded Bayesian log-odds evidence synthesis.
-   NSGA-II genetic evolution.
-   Multi-ASI ecosystem synthesis.
-   Temporal trajectories and uncertainty quantification.
-   Structured wildcard branching.
-   Cross-feed event clustering.
-   Interactive 30D phase-space visualization.
-   Simulation Lab and sensitivity analysis.
-   Time-Series Research.
-   PDF and HTML reporting.
-   Duplicate-checked database export/import and merge.
-   Local JSON persistence.
-   Optional Ollama LLM inference.
-   Optional Firebase Firestore synchronization.

The current test suite reports **165 automated tests passing**, with zero `todo` tests and 18/18 negative controls detected.

Testing is conducted through `npm test` across 21 backend test files and 3 frontend test files, with additional Firestore security-rule tests available through `npm run test:rules`.

These implementation and testing milestones describe software verification and should not be interpreted as empirical validation of generated ASI scenarios or their predictive accuracy.

----------

# 15. Scope and Limitations

OASIOS is an experimental computational foresight and research platform.

Its outputs should be interpreted within the following limitations:

-   **Exploration, not prediction:** Generated scenarios represent possible futures, not forecasts.
-   **No assigned probabilities:** Scenario generation does not establish the probability that a particular future will occur.
-   **Evidence-model assumptions:** Evidence-based parameter synthesis depends on explicitly defined influence models and should not be confused with a learned empirical causal model.
-   **Incomplete empirical coverage:** Weak-signal collection and quantitative baseline data are necessarily limited by source coverage and observation availability.
-   **Model dependence:** Narrative quality and consistency may vary according to the selected local language model.
-   **Statistical limitations:** Meaningful comparisons between generation methods require sufficient replications, multiple seeds, and appropriate statistical analysis.
-   **Structural validation is not factual validation:** A scenario passing structural, semantic, and consistency checks does not establish that its content is accurate or likely to occur.

OASIOS is intended to support critical investigation, methodological experimentation, and structured exploration of uncertainty surrounding Artificial Superintelligence.

----------

# 16. License and Attribution

**Author:** Mikhail Bukhtoyarov

**License:** MIT

Copyright (c) 2026 Mikhail Bukhtoyarov.

See LICENSE for the full license text.

----------

**OASIOS — Exploring the possibility space of Artificial Superintelligence.**
