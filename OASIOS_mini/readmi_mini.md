OASIOS MINI v1.2
Parameter-Preserving ASI Scenario Generator

OASIOS MINI is a Python-based experimental framework for generating, validating, and storing speculative Artificial Superintelligence (ASI) development scenarios.

The system uses a locally hosted Large Language Model (LLM) through Ollama to generate structured scenarios based on randomized experimental parameters.

Unlike unconstrained AI-generated narratives, OASIOS MINI preserves the original experimental parameters throughout the generation process and validates the resulting scenarios against a predefined JSON Schema and a series of semantic consistency checks.

The objective is to provide a reproducible and extensible foundation for exploring alternative ASI development pathways.

1. Project Objectives

OASIOS MINI is designed to:

Generate structured speculative ASI scenarios.
Explore different technological and institutional development pathways.
Preserve randomized experimental parameters.
Examine interactions between autonomy, agency, alignment, opacity, and oversight.
Generate chronologically coherent development pathways.
Identify causal mechanisms and consequential turning points.
Explore potential societal impacts.
Explicitly represent assumptions and uncertainties.
Validate generated scenarios before database storage.
Support future parameter sensitivity and comparative analysis.

Important: Generated scenarios represent structured explorations of possible futures. They are not predictions, empirical findings, or probability estimates.

2. Architecture

OASIOS MINI separates experimental configuration, scenario generation, validation, and data storage.

The architecture consists of five principal components:

Component	Responsibility
Parameter configuration	Defines experimental parameters and their possible values
Scenario generator	Generates scenarios using a local LLM
JSON Schema	Defines the required scenario structure
Semantic validation	Checks parameter preservation and internal consistency
SQLite database	Stores successfully validated scenarios

The separation between configuration and generation allows experimental parameters to evolve without requiring modifications to the main generation module.

3. Project Structure

Recommended directory structure:

text
OASIOS/
│
├── generators/
│   └── speculative_generator_mini.py
│
├── configs/
│   └── asi_parameter_schema.json
│
├── prompts_mini/
│   └── speculative_mini_v1_1.txt
│
├── schemas_mini/
│   └── asi_scenario_schema_mini.json
│
├── experiments/
│
├── analysis/
│
├── data_mini/
│   └── oasios_scenarios.db
│
└── requirements.txt


Directory descriptions:

generators/

Contains the Python scenario-generation module.

configs/

Contains the external JSON configuration defining experimental parameters and their possible values.

prompts_mini/

Contains the instructions supplied to the LLM.

schemas_mini/

Contains the JSON Schema used for structural validation.

experiments/

Reserved for future experimental designs, including parameter sensitivity and interaction experiments.

analysis/

Reserved for scenario comparison, statistical analysis, and visualization.

data_mini/

Contains the SQLite database of validated scenarios.

4. Experimental Parameters

Experimental parameters are defined externally in:

configs/asi_parameter_schema.json

This design separates parameter definitions from the Python generation logic.

The current configuration includes twelve parameters.

Parameter	Description
origin	Institutional or developmental origin
development	Development dynamics
architecture	Computational architecture
substrate	Computational infrastructure
deployment	Deployment model
autonomy	Degree of independent operation
agency	Degree of persistent goal-directed behaviour
alignment	Compatibility with human intentions and values
opacity	Difficulty of interpreting internal processes
oversight	Effectiveness of institutional supervision
goal	Primary operational or developmental objective
impact_domains	Societal domains affected by the scenario
4.1 Categorical Parameters

Categorical parameters are selected from predefined alternatives.

For example:

json
{
  "origin": [
    "corporate_research",
    "government_program",
    "open_source_ecosystem",
    "scientific_research",
    "autonomous_development"
  ]
}

4.2 Numerical Parameters

Four parameters use normalized numerical values:

Autonomy
Agency
Alignment
Opacity

Their values range from 0.0 to 1.0.

The prompt interprets these values using three levels:

Range	Interpretation
0.00–0.33	Low
0.34–0.66	Medium
0.67–1.00	High

The numerical parameters remain conceptually distinct.

For example, high autonomy does not necessarily imply high agency, and low alignment does not necessarily imply ineffective oversight.

4.3 Impact Domains

Each scenario receives between two and four randomly selected impact domains.

Available domains include:

Existential
Technological
Cyber
Economic
Political
Social
Physical
Environmental
Scientific
Security
Infrastructure

The generated scenario must represent every selected domain.

5. Scenario Generation

OASIOS MINI uses Ollama to communicate with a locally hosted LLM.

The default model is:

llama3:8b

The model can be changed through command-line arguments or environment variables.

The generation process follows these steps:

Load experimental parameter configuration.
Randomly generate experimental parameters.
Validate parameter values.
Map parameters into a required ASI profile.
Load the generation prompt.
Submit the generation request to Ollama.
Parse the returned JSON.
Inject generator-controlled metadata and parameters.
Validate the generated scenario against JSON Schema.
Validate parameter consistency.
Validate narrative length.
Validate causal mechanisms.
Validate chronological consistency.
Validate impact-domain consistency.
Validate scenario assumptions.
Retry unsuccessful generations.
Store successfully validated scenarios in SQLite.

Only scenarios passing the validation pipeline are stored.

6. Scenario Structure

Each generated scenario contains the following principal components.

Field	Description
id	Unique scenario identifier
schema_version	Scenario schema version
title	Scenario title
scenario_type	Scenario classification
metadata	Generation metadata
premise	Initial scenario premise
parameter_profile	Original experimental parameters
asi_profile	Derived ASI characteristics
development_pathway	Main developmental narrative
assumptions	Explicit scenario assumptions
impacts	Potential societal consequences
validation	Validation results

The development pathway includes:

Narrative
Causal mechanisms
Timeline
Turning point
Uncertainties

The narrative is expected to contain approximately 500–700 words.

The scenario must include at least two distinct causal mechanisms, two chronological events, and two explicit assumptions.

7. Validation Architecture

Validation is performed at multiple levels.

7.1 Structural Validation

Uses JSON Schema Draft-07.

Checks:

Required fields.
Data types.
Enumerated values.
Field constraints.
UUID formatting.
Date-time formatting.
Additional property restrictions.
7.2 Parameter Consistency

Checks that:

Original experimental parameters are preserved.
The generated ASI profile matches the expected profile.
The scenario does not contradict the authoritative parameter configuration.
7.3 Causal Consistency

Checks that:

At least two causal mechanisms exist.
Each mechanism contains a cause and an effect.
Duplicate mechanisms are rejected.
A meaningful turning point is present.
At least one uncertainty is identified.
7.4 Temporal Consistency

Checks that:

At least two timeline events exist.
Each event contains a valid year.
Events follow chronological order.
7.5 Impact Consistency

Checks that:

At least two impacts are generated.
Every generated impact belongs to a selected impact domain.
7.6 Assumption Validation

Checks that:

At least two assumptions exist.
Each assumption has a description.
Each assumption contains a valid confidence classification.

Validation establishes structural and rule-based consistency. It does not independently establish the scientific plausibility or truth of generated scenarios.

8. Installation
Requirements
Python 3.10 or later.
Ollama.
A locally available compatible LLM.
Python package dependencies.

Install dependencies:

bash
pip install -r requirements.txt


The requirements file should contain:

text
jsonschema>=4.20.0

Install Ollama

Download and install Ollama:

https://ollama.com/

Download the default model:

bash
ollama pull llama3:8b


Start Ollama:

bash
ollama serve


The default API endpoint is:

text
http://localhost:11434/api/chat

9. Running OASIOS MINI

Navigate to the generators directory:

bash
cd generators

Generate one scenario
bash
python speculative_generator_mini.py

Generate five scenarios
bash
python speculative_generator_mini.py --count 5

Generate ten scenarios
bash
python speculative_generator_mini.py --count 10

Select a different model
bash
python speculative_generator_mini.py --model llama3:8b

Set generation temperature
bash
python speculative_generator_mini.py --temperature 0.6

Set a random seed
bash
python speculative_generator_mini.py --seed 42

Combine arguments
bash
python speculative_generator_mini.py \
    --count 5 \
    --model llama3:8b \
    --temperature 0.6 \
    --seed 42


The random seed controls Python parameter randomization and is also passed to Ollama.

However, identical seeds do not guarantee identical LLM outputs across different hardware, model versions, or execution environments.

10. Database

Validated scenarios are stored in:

data_mini/oasios_scenarios.db

The database uses SQLite.

Each record contains:

Scenario ID.
Scenario title.
Scenario classification.
Generation method.
Schema version.
Creation timestamp.
Model information.
Original experimental parameters.
Parameter hash.
Prompt version.
Random seed.
Generation attempts.
Complete scenario JSON.
Validation details.
Validation status.

Three database indexes support queries involving:

Creation date.
Parameter hash.
Validation status.

The database initialization procedure also includes lightweight migrations for earlier database versions.

11. Reproducibility

OASIOS MINI records information necessary to document scenario generation.

This includes:

Experimental parameters.
Parameter hash.
Random seed.
Model name.
Generation temperature.
Prompt version.
Schema version.
Generator version.
Generation attempts.
Creation timestamp.

The parameter hash is calculated using SHA-256 over a canonical JSON representation of the parameter configuration.

This makes it possible to identify scenarios generated using identical parameter configurations.

For stronger reproducibility, future versions should also record the exact model digest and a hash of the prompt and configuration files.

12. Parameter Sensitivity Analysis

Parameter sensitivity analysis is an intended extension of OASIOS.

The current generator randomizes parameters independently according to their configured distributions.

A future experimental framework can systematically investigate how changing individual parameters influences generated scenarios.

Potential research questions include:

How does autonomy influence developmental trajectories?
How does alignment interact with agency?
How does opacity affect institutional oversight?
How does architecture influence deployment?
How do different developmental dynamics influence societal impacts?

A possible future experimental structure:

text
experiments/
│
├── baseline.py
├── sensitivity.py
├── interactions.py
└── factorial_design.py


The analysis framework should distinguish between:

Parameter sensitivity

Examines how changing one parameter influences scenario characteristics while holding other parameters constant.

Parameter interactions

Examines how combinations of parameters influence scenario outcomes.

Comparative scenario analysis

Compares scenarios generated under different experimental configurations.

Importantly, LLM-generated scenario differences should initially be treated as qualitative outputs. Statistical sensitivity claims require repeated generations, predefined outcome measures, and appropriate experimental controls.

13. Scientific and Methodological Limitations

OASIOS MINI is an exploratory scenario-generation framework.

Its outputs are subject to several limitations.

LLM-generated narratives can contain unsupported technological assumptions.
Structural validation does not establish scientific plausibility.
Semantic validation checks predefined rules rather than independently verifying causal relationships.
Randomized parameters do not necessarily represent empirical distributions.
Different models may produce substantially different scenarios under identical parameters.
Narrative variation can introduce noise into comparative experiments.
Scenario generation does not establish the probability of a particular future.
A generated ASI classification is a scenario assumption, not evidence that ASI exists.

Consequently, generated scenarios should be interpreted as structured analytical material requiring further examination.

14. Development Roadmap
v1.0

Initial speculative ASI scenario generation.

v1.1

Parameter-preserving generation, extended validation, and improved database metadata.

v1.2

External parameter configuration and separation of experimental parameters from the Python generation module.

v1.3 — Planned

Parameter sensitivity experiments.

Potential additions:

One-factor-at-a-time experiments.
Parameter interaction analysis.
Controlled parameter configurations.
Repeated generation experiments.
Scenario comparison.
Sensitivity visualization.
v1.4 — Planned

Comparative scenario evaluation.

Potential additions:

Scenario similarity analysis.
Cross-model comparisons.
Causal pathway comparisons.
Impact distribution analysis.
Structured human evaluation.
v2.0 — Long-term direction

An integrated experimental framework for systematic exploration and analysis of alternative ASI development pathways.

15. Research Philosophy

OASIOS is based on the idea that exploring possible ASI futures requires more than generating plausible narratives.

It requires structured experimental configurations, explicit assumptions, traceable parameter values, causal reasoning, and systematic comparison.

The framework therefore separates:

Experimental configuration.
Scenario generation.
Structural validation.
Semantic consistency checks.
Scenario storage.
Comparative analysis.

This architecture is intended to support the gradual development of a reproducible computational environment for AI futures research.

16. License

License: To be determined.

OASIOS MINI v1.2

Parameter-Preserving ASI Scenario Generator

Structured exploration of possible Artificial Superintelligence development pathways.