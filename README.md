# 🤖 `ai_thesis`: PhD Thesis on AI Explainability

> Repository for my doctoral research focusing on XAI in Large Language Models (LLMs) and Reinforcement Learning (RL).

### 📜 Provisional Thesis Title

**Bridging the Gap: Enhancing Trust and Transparency via Explainable AI in Complex Sequential Decision-Making and Generative Models**

---

## 🎯 Project Goal

The primary objective of this research is to develop and rigorously evaluate novel methods for **Explainable Artificial Intelligence (XAI)**. The focus is on providing robust and actionable insights into the decision-making and generative processes of two critical modern AI architectures: **Large Language Models (LLMs)** and **Reinforcement Learning (RL) agents**.

---

## 🏗️ Repository Structure and Experimental Blocks

The work is organized into self-contained **Experimental Blocks** (`🧪 experiment_N_*`), each containing all necessary code, results, and specific documentation.

| Folder | Description | Status |
| :--- | :--- | :--- |
| 📁 `data/` | Datasets (raw/processed) used across all experiments. *Ensure large files use Git LFS.* | **Ready** |
| 📁 `notebooks/` | Jupyter notebooks for preliminary exploration, visualization, and prototyping. | **Ready** |
| 📊 `metrics_analysis/` | Shared scripts for post-processing, statistical analysis, and final visualizations. | **WIP** |
| 📄 `requirements.txt` | Environment dependencies. | **Ready** |
| **🧪 `experiment_1_rl_xai/`** | **Block 1: Explainability for RL Agents** (e.g., policy path tracing and reward attribution). | **In Progress** |
| **🧪 `experiment_2_llm_interpretability/`** | **Block 2: Interpretation and Transparency in LLMs** (e.g., activation steering and token attribution). | **To Be Started** |
| **🧪 `experiment_3_integration/`** | **Block 3: Unified XAI Evaluation/Comparison** across RL and LLM contexts. | **Design Phase** |

---

## ⚙️ Setup and Installation

### 📋 Prerequisites

* Python 3.14+
* A compatible environment manager (e.g., `venv`, `conda`).
* CUDA Toolkit (if using GPU resources).

### 🚀 Quick Start

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/andreagomar/ai_thesis.git](https://github.com/andreagomar/ai_thesis.git)
    cd ai_thesis
    ```

2.  **Set up the environment:**
    ```bash
    # Create and activate virtual environment
    python -m venv venv
    source venv/bin/activate

    # Install dependencies
    pip install -r requirements.txt
    ```
    > **Note:** Due to varying dependencies between experiments (e.g., specific RL or LLM libraries), some experiments may require additional, locally managed dependencies.

---

## 🔬 Running an Experiment

For detailed instructions, hypotheses, and expected results for a specific block, please consult the dedicated `README.md` file within its folder.

Algunos fragmentos de código fueron esbozados con ayuda de herramientas de autocompletado y asistentes de programación (Claude Code), y posteriormente corregidos y validados manualmente.

Example: **Running Experiment 1**

```bash
# Navigate to the experiment folder
cd experiment_1_rl_xai/

# Consult the local README for specific commands,
# but usually involves a main execution script:
python src/run_rl_experiment.py --xai_method [LIME/SHAP/etc.] --config config/exp_1.yaml
