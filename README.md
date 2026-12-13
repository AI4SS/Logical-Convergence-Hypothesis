# The Logical Convergence Hypothesis: From Latent Representations to Reasoning Behavior

<p align="center">
  <a href="https://ai4ss.github.io/Logical-Convergence-Hypothesis/">
    <img src="https://img.shields.io/badge/Project-Page-3153a4?style=flat-square" alt="Project Page">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-green?style=flat-square" alt="MIT License">
  </a>
</p>

<p align="center">
  <em><a href="https://ai4ss.github.io/Logical-Convergence-Hypothesis/#geometry">Explore the logical hexagon</a></em>
</p>

![Pipeline Overview](assets/Figure2_pipeline.png)

This repository contains the official implementation for the paper **"The Logical Convergence Hypothesis: From Latent Representations to Reasoning Behavior"**. 🧠

> **Abstract**: Do independently trained language models learn a common structure of logic? We propose the **Logical Convergence Hypothesis**. As models scale and pretraining progresses, their internal representations of logical relations become more alike. Yet models with similar representations can reach different conclusions from the same evidence. We trace this gap through attention heads and downstream readout.

---
## ✨ Highlight

- 📈 **Convergence** — During OLMo-2 pretraining, sample-level CKA with Llama-3-8B rose from **0.095 to 0.681**.
- 🧩 **Dissociation** — Across 17 model pairs on M0, mean CKA reached **0.877** while answer agreement averaged **κ = 0.222**.
- 🎯 **Intervention** — A two-dimensional logical subspace recovered **19–39%** of the full activation-patch effect.

---
## 🗓️ Timeline

- **[2026-12-13]** We released the **code** and [**interactive project page**](https://ai4ss.github.io/Logical-Convergence-Hypothesis/).

---

## 📂 Project Structure

- **`assets/`** — Paper figures.
- **`logical_convergence/`**
    - **`probes.py`**, **`extraction.py`** — Logical prompts and hidden states.
    - **`geometry.py`** — [Logical Representation Matrix](assets/lrm.png), CKA and truth directions.
    - **`readout.py`** — Linear probes and behavioral agreement.
    - **`circuits.py`**, **`hooks.py`**, **`interventions.py`** — Head patching, transplantation, calibration and steering.
- **`tests/`** — Offline checks with synthetic inputs.

---

## 🧪 Usage

### 1. Preparation

#### Environment Setup

```bash
pip install -r requirements.txt
```

#### Data Construction (Optional)

For your own model, save a JSON list of [scenarios](logical_convergence/probes.py) in `scenarios.json`. Each entry pairs three `worlds` (alpha, beta, gamma) with six fixed `claims` (A, I, Y, O, E, U).

### 2. Run

#### Synthetic Example

```bash
python -m logical_convergence
```

#### Local Model

```bash
python -m logical_convergence --model ./checkpoint --scenarios scenarios.json
```

### 3. Evaluation

#### Hexagon Analysis

Supply hidden states in `(scenarios, 3, 6, hidden_size)` order.

```bash
python -m logical_convergence --states states.npy
```

#### Offline Tests

```bash
python -m unittest discover -s tests -v
```

---

## 📖 Citation

To cite the code:

```bibtex
@misc{ai4ss2026logicalconvergence,
      author={{AI4SS}},
      title={The Logical Convergence Hypothesis: From Latent Representations to Reasoning Behavior},
      year={2026},
      howpublished={GitHub repository},
      url={https://github.com/AI4SS/Logical-Convergence-Hypothesis}
}
```

---

## 📜 License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
