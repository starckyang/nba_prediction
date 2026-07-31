# AGENTS.md

## Project Philosophy

This project should be developed as a quantitative research project, not a quick machine learning demo.

Prioritize:

1. Correct methodology
2. Reproducibility
3. Clear separation of research and production code
4. Statistical validity
5. Explainability


Avoid:

- unnecessary complexity
- premature deployment
- over-engineering
- copying external repositories


---

# Architecture Rules

Use this separation:

src/
    reusable production code
notebooks/
    research exploration
scripts/
    execution entry points
data/
    datasets
models/
    trained artifacts


---

# Coding Style

## Python

Follow:

- PEP8
- type hints where useful
- meaningful variable names
- modular functions


Avoid:

- giant notebooks
- duplicated code
- hidden state
- hard-coded paths


---

# Data Rules

All data processing must be reproducible.

Preferred flow:

Raw Data
    |
    v
Cleaning
    |
    v
Feature Engineering
    |
    v
Model Dataset


Do not manually edit datasets.

---

# Machine Learning Rules

Every model must have:

- clear input features
- defined target variable
- reproducible training process
- saved evaluation results


Always compare against:

- majority baseline
- simple home-team baseline


---

# Validation Rules

Never use random train-test split for future prediction tasks.

Use:

- chronological split
- walk-forward validation when appropriate


Always check:

- leakage
- feature availability time
- missing values


---

# Notebook Rules

Notebooks are for:

- exploration
- visualization
- hypothesis testing
- experiments


Notebooks should NOT contain:

- core reusable functions
- long pipelines
- duplicated production code


Move reusable code into src/.

---

# Model Development Rules

Start simple:

1. Baseline
2. Logistic Regression
3. XGBoost


Do not add:

- deep learning
- complicated ensembles
- deployment systems

unless the simpler models are validated first.


---

# Documentation Rules

README must explain:

- what problem is solved
- why the approach is chosen
- how data is processed
- how models are evaluated
- limitations


Avoid claiming:

- guaranteed prediction accuracy
- guaranteed betting profitability


---

# External Repository Usage

Reference repositories are allowed for:

- understanding workflow
- finding data sources
- comparing approaches


Do not:

- copy code blindly
- preserve unnecessary complexity
- reproduce betting-specific features unless required


---

# Development Approach

Work incrementally:

Phase 1:
Understand data and create baseline.

Phase 2:
Build feature pipeline.

Phase 3:
Implement models.

Phase 4:
Evaluate and analyze.

Phase 5:
Refactor and document.


Before major architectural changes, explain the reasoning.