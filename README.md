# Autonomous Energy & Ops Investigator

An agentic analysis system that answers operational performance questions over a single industrial energy dataset using deterministic statistical computation, LLM-based planning, and traceable execution.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![Architecture: Agentic](https://img.shields.io/badge/Architecture-Agentic--Deterministic-red.svg)](#architecture)

---

## 🎯 Overview

The system bridges the gap between natural language flexibility and mathematical rigor by decoupling reasoning from calculation:

1.  **Natural Language Input:** Accepts complex, multi-part operational queries.
2.  **Planner Agent:** Decomposes queries into executable analysis steps.
3.  **Deterministic Engine:** Executes all statistical logic via Python (Pandas/NumPy) to eliminate hallucinations.
4.  **Report Agent:** Synthesizes computed evidence into structured Markdown insights.
5.  **Streaming UI:** Provides real-time visibility into the agent's "thought" process and computation trace.

> [!IMPORTANT]
> **Zero Math Hallucination Policy:** All numerical values in generated reports originate strictly from the deterministic computation layer. The LLM is prohibited from performing mental arithmetic.

---

## 🚀 Key Capabilities

* **Robust Anomaly Detection:** Utilizes Median Absolute Deviation (MAD) for high-fidelity outlier identification.
* **Statistical Baselines:** Automated extraction of mean, median, $P_{95}$, and $P_{99}$ metrics.
* **Global Rarity Scoring:** Contextualizes local spikes against historical global norms.
* **Window-to-Window Comparison:** Automated delta analysis for period-over-period performance (e.g., Nov vs Oct).
* **Driver Correlation Ranking:** Identifies variables (e.g., Reactive Power, CO2) most strongly correlated with energy spikes.

---

## 🏗 Architecture

The system utilizes a decoupled **Orchestrator Pattern** to maintain a strict boundary between the reasoning engine and the calculation engine.



```mermaid
graph TD
    A[Gradio UI] --> B[Orchestrator]
    B --> C[Planner Agent - LLM]
    C --> D[Metrics Engine - Python]
    D --> E[Report Agent - LLM]
    E --> B
    B --> F[Final Markdown Report]
```

### 📋 Design Principles

* **LLM Plans & Writes — Never Computes:** Prevents logic errors and hallucinations in mathematical reporting by isolating reasoning from calculation.
* **Schema Normalization:** Data is validated against strict guardrails before analysis begins to ensure structural integrity.
* **Explicit Filter Control:** Analysis is strictly bounded by time and category to prevent data leakage and ensure query relevance.
* **Deterministic Computation Layer:** All statistical outputs are generated via verified Python scripts rather than probabilistic model weights.
* **Traceable Execution:** Maintains a transparent link between every reported figure and its underlying data artifact.

---

### 🖥 UI Overview
#### Main Interface
<img src="docs/screenshots/ui_interface.png" width="900">
#### Features:

* Natural language question input

* Filter controls (date range, load type, weekday/weekend)

* Comparison mode selector

* Streaming progress panel

* Structured report output

* Downloadable artifacts

#### Generated Report Output
<img src="docs/screenshots/ui_interface_result_1.png" width="900">
<img src="docs/screenshots/ui_interface_result_1.1.png" width="900">
#### Includes:

* Executive summary

* Distribution analysis

* Top anomaly breakdown

* Driver correlation evidence

* Window comparison deltas

* “What was elevated during the top spikes”

All numerical values are computed deterministically.


### 📊 Deterministic Metrics Engine

#### Implemented in src/tools/metrics.py.

#### Core computations:

* MAD-based anomaly scoring

* Percentile baselines

* Group-level means

* Correlation ranking

* Cross-window deltas

* Spike driver elevation vs p95

* LLM never calculates any statistics.

### 📁 Repository Structure

```text
src/
  __main__.py
  orchestrator.py
  ui.py
  agents/
    planner_agent.py
    report_agent.py
  tools/
    data_tools.py
    metrics.py

tests/
docs/
data/
README.md
LICENSE
requirements.txt
```
## 📊 Dataset

**Target Dataset:** UCI Steel Industry Energy Consumption Dataset.

### Setup Data
1.  **Download** the source CSV.
2.  **Ensure** the directory exists:
    ```bash
    mkdir -p data/raw
    ```
3.  **Place** the file at: `data/raw/Steel_industry_data.csv`

---

## 🛠 Installation

### 1. Environment Setup
```bash
# Create and activate virtual environment
python -m venv .venv

# Mac/Linux:
source .venv/bin/activate  

# Windows:
# .venv\Scripts\activate  

# Install dependencies
pip install -r requirements.txt
```
### 2. Configuration
```bash
# Create a .env file in the project root:
OPENAI_API_KEY=your_key_here
```

---

## 💻 Execution

### Web Interface
```bash
python -m src ui
```
Accessible at http://127.0.0.1:7860

### CLI Mode
```bash
python -m src run "Investigate November 2018 performance. Compare it to October."
```

---

## 🛡 Engineering Focus & Guardrails
* Mandatory Spike-Elevation Section: Every report must explicitly explain variables present during peak usage.

* Evidence-First Reporting: LLMs are restricted from generating "facts" not present in the metrics.py output.

* Reproducibility: All plans are logged as JSON traces for auditability.

* Plan Clamping: The Orchestrator limits analysis steps to prevent infinite loops or excessive API usage.

* Deterministic Validation: Statistical outputs are verified against pre-defined schemas before being passed to the Report Agent.

---

## 📜 License
### Distributed under the MIT License.