# Assignment 2: Applied Diffusion Models

This repository contains the codebase and experiment results for Assignment 2, exploring the Hugging Face Diffusers library. The project investigates pipeline exploration, conditional generation using ControlNet, and domain adaptation (sketch-to-photo).

## 📁 Repository Structure

```text
assignment2/
├── README.md               # Setup instructions and environment info
├── requirements.txt        # Python dependencies
├── part1_exploration.py    # Code for Part 1: Pipeline & Scheduler Analysis
├── part2_controlled.py     # Code for Part 2: Controlled Generation (ControlNet)
├── part3_domain.py         # Code for Part 3: Domain Application (Sketch-to-Photo)
├── utils/                  # Shared utilities for metrics, logging, and visualization
├── data/                   # Curated datasets (Part 2 inputs and Part 3 sketch inputs)
├── outputs/                # Generated experiment results, grids, and metric logs
└── report/                 # LaTeX and Markdown files for the final report
```

## 🚀 Setup Instructions

1. **Python Environment**: It is recommended to use a virtual environment (`venv` or `conda`).
2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   *Note: This assignment requires PyTorch and Diffusers, alongside evaluation libraries like `torchmetrics`, `open-clip-torch`, and `clean-fid`.*

## 🏃‍♂️ How to Reproduce

All scripts are configured with a fixed random seed (`seed = 42`) within the `utils.seed` module to ensure deterministic and reproducible outputs. 

To run the experiments, simply execute the python scripts from the root directory:

**Part 1: Pipeline Exploration**
```bash
python part1_exploration.py
```
*Generates scheduler sweeps, step count sweeps, and CFG scale comparisons in `outputs/part1/`.*

**Part 2: Controlled Generation**
```bash
python part2_controlled.py
```
*Evaluates Canny ControlNet across multiple conditioning scales using the dataset in `data/part2_inputs/`. Outputs are saved in `outputs/part2/`.*

**Part 3: Domain Application (Sketch-to-Photo)**
```bash
python part3_domain.py
```
*Compares Canny and HED preprocessors on a curated sketch dataset located in `data/part3_data/`. Outputs and metrics are saved in `outputs/part3/`.*

## 📊 Evaluation & Metrics
The evaluation is automatically handled at the end of each script using the functions in `utils/metrics.py`. CLIP scores and Edge IoU metrics are compiled into `.csv` files inside the respective `outputs/` directories.
