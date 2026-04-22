# MedShield: A Privacy-Enhanced Threat Detection Framework for Secure Industrial IoT Healthcare

[![Python](https://img.shields.io/badge/Python-3.9.16-blue)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.12.2-orange)](https://tensorflow.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Dataset](https://img.shields.io/badge/Dataset-BoT--IoT-red)](https://research.unsw.edu.au/projects/bot-iot-dataset)

---

## Overview

**MedShield** is a multi-layered, privacy-preserving intrusion detection framework designed for Industrial Internet of Things (IIoT) healthcare environments. It integrates:

- **β-CVAE + AE (DAE)** — deep autoencoder-based privacy-preserving latent feature encoding
- **Meta-Ensemble (MEns)** — bagging-based Random Forest classifier for threat detection
- **Blockchain + IPFS** — tamper-proof decentralised storage and model coordination
- **Edge-Cloud Architecture** — microservice-based deployment across IIoT, edge, and cloud layers

> **Paper:** *MedShield: A Privacy-Enhanced Threat Detection Framework for Secure Industrial IoT Healthcare* — Under review at Springer.

---

## Repository Structure

```
medshield/
├── src/
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── data_loader.py          # BoT-IoT dataset loader and parser
│   │   ├── feature_selector.py     # 10-feature selection pipeline
│   │   ├── normalizer.py           # Min-max normalisation (F_norm)
│   │   └── smote_handler.py        # SMOTE class-imbalance handler
│   ├── encoding/
│   │   ├── __init__.py
│   │   ├── beta_vae.py             # β-VAE single-level encoder
│   │   ├── beta_cvae.py            # β-CVAE class-conditioned encoder
│   │   ├── autoencoder.py          # Second-stage AE (feature transfer)
│   │   └── dae_pipeline.py         # Full β-CVAE+AE (DAE) pipeline
│   ├── detection/
│   │   ├── __init__.py
│   │   ├── meta_ensemble.py        # MEns (Random Forest ensemble)
│   │   ├── trainer.py              # Distributed worker-master trainer
│   │   └── evaluator.py            # Metrics: ACC, PR, RC, F1, AUC, FPR
│   ├── blockchain/
│   │   ├── __init__.py
│   │   ├── contracts/
│   │   │   ├── DataSharing.sol     # DS smart contract
│   │   │   ├── EdgeIdentity.sol    # ESI smart contract
│   │   │   ├── AlertLogging.sol    # Alert logging contract
│   │   │   └── PaymentReward.sol   # PY reward contract
│   │   ├── ipfs_handler.py         # IPFS upload/download (Pinata/Infura)
│   │   └── web3_connector.py       # Web3.py ↔ Ganache connector
│   └── deployment/
│       ├── __init__.py
│       ├── edge_service.py         # Edge microservice orchestrator
│       └── cloud_service.py        # Cloud-layer backend service
├── configs/
│   ├── model_config.yaml           # Hyperparameters for all models
│   ├── blockchain_config.yaml      # Ganache / contract addresses
│   └── ipfs_config.yaml            # IPFS provider credentials
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_dae_training.ipynb
│   ├── 03_mens_training.ipynb
│   ├── 04_ablation_study.ipynb
│   └── 05_results_visualisation.ipynb
├── tests/
│   ├── test_preprocessing.py
│   ├── test_encoding.py
│   ├── test_detection.py
│   └── test_blockchain.py
├── scripts/
│   ├── download_dataset.sh         # BoT-IoT download instructions
│   ├── deploy_contracts.py         # Ganache contract deployment
│   ├── run_pipeline.py             # End-to-end pipeline runner
│   └── benchmark_ipfs.py           # IPFS latency benchmarking
├── docs/
│   ├── architecture.md
│   ├── notation_table.md
│   └── results_summary.md
├── requirements.txt
├── environment.yml
├── .env.example
├── .gitignore
└── README.md
```

---

## Dataset

MedShield is evaluated on the **BoT-IoT dataset** (University of New South Wales).

### Download

```bash
bash scripts/download_dataset.sh
```

Or download manually from:
> https://research.unsw.edu.au/projects/bot-iot-dataset

Place the CSV files in `data/raw/`:

```
data/
├── raw/
│   ├── UNSW_2018_IoT_Botnet_Full5pc_1.csv
│   ├── UNSW_2018_IoT_Botnet_Full5pc_2.csv
│   └── ...
└── processed/          # auto-generated after preprocessing
```

### Dataset Statistics

| Split    | Records   | DDoS  | DoS   | Recon | Normal | Theft |
|----------|-----------|-------|-------|-------|--------|-------|
| Training | 2,934,820 | 52.5% | 45.0% | 2.5%  | ~0.04% | ~0.001% |
| Testing  | 733,705   | 52.5% | 45.0% | 2.5%  | ~0.04% | ~0.001% |

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/medshield.git
cd medshield
```

### 2. Create environment

```bash
conda env create -f environment.yml
conda activate medshield
```

Or with pip:

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

```bash
cp .env.example .env
# Edit .env with your IPFS API keys and Ganache settings
```

### 4. Start Ganache local blockchain

```bash
ganache --port 8545 --deterministic
```

### 5. Deploy smart contracts

```bash
python scripts/deploy_contracts.py
```

---

## Quick Start

### Run full pipeline

```bash
python scripts/run_pipeline.py --config configs/model_config.yaml
```

### Step-by-step

```bash
# 1. Preprocess dataset
python -m src.preprocessing.data_loader --input data/raw/ --output data/processed/

# 2. Train DAE (β-CVAE+AE)
python -m src.encoding.dae_pipeline --mode train --config configs/model_config.yaml

# 3. Train MEns classifier
python -m src.detection.trainer --config configs/model_config.yaml

# 4. Evaluate
python -m src.detection.evaluator --model outputs/mens_model.pkl --data data/processed/test/
```

---

## Model Configuration

Key hyperparameters (`configs/model_config.yaml`):

| Component   | Parameter         | Value     |
|-------------|-------------------|-----------|
| β-VAE       | β                 | 0.0001    |
| β-VAE       | Hidden layers     | 50 → 25   |
| β-VAE       | Learning rate     | 0.005     |
| β-CVAE      | β                 | 0.01      |
| β-CVAE + AE | Hidden layers     | 64 → 32   |
| β-CVAE + AE | Learning rate     | 0.001     |
| MEns (RF)   | n_estimators      | 47        |
| MEns (RF)   | max_depth         | 37        |
| MEns (RF)   | max_features      | 0.5       |
| SMOTE       | Normal target     | 5,300     |
| SMOTE       | Theft target      | 2,065     |

---

## Results

### Ablation Study (Table 2)

| Configuration              | ACC (%) | PR (%) | RC (%) | F1 (%) |
|----------------------------|---------|--------|--------|--------|
| Baseline (VAE + Classifier)| 91.24   | 89.10  | 88.75  | 88.92  |
| β-CVAE + Classifier        | 94.83   | 93.72  | 92.95  | 93.33  |
| β-CVAE + AE + Classifier   | 96.11   | 95.48  | 95.02  | 95.25  |
| β-CVAE + MEns              | 97.42   | 96.90  | 96.35  | 96.62  |
| **β-CVAE + AE + MEns (MedShield)** | **98.96** | **98.73** | **98.41** | **98.57** |

### Class-wise Performance (Table 4)

| Method               | Metric | DDoS | DoS  | Normal | Recon | Theft |
|----------------------|--------|------|------|--------|-------|-------|
| VAE + A-DGRNN        | F1     | 88.17| 89.76| 97.30  | 99.28 | 5.00  |
| β-VAE + MEns         | F1     | 97.00| 97.00| 86.00  | 92.00 | 100.00|
| **(β-CVAE+AE)+MEns** | **F1** | **99.00**| **99.00**| **95.00**| **100.00**| **96.00**|

---

## Hardware & Software

| Component  | Specification                        |
|------------|--------------------------------------|
| GPU        | NVIDIA GeForce RTX 3090 (24 GB VRAM) |
| CPU        | Intel Xeon 2.4 GHz (8 vCPUs)        |
| RAM        | 48 GB                                |
| OS         | Ubuntu 20.04 LTS                     |
| Python     | 3.9.16                               |
| TensorFlow | 2.12.2                               |
| Blockchain | Ganache v2.5.4 + Solidity 8.0        |
| Web3       | Web3.py                              |

---

## Citation

If you use MedShield in your research, please cite:

```bibtex
@article{murala2025medshield,
  title     = {MedShield: A Privacy-Enhanced Threat Detection Framework
               for Secure Industrial IoT Healthcare},
  author    = {Murala, Dileep Kumar and K, Madhura and Adapa, Gopi and
               Balagoni, Yadaiah and Romeo, Bananeza},
  journal   = {Springer},
  year      = {2025}
}
```

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

## Contact

**Dileep Kumar Murala** — drdileepm@ifheindia.org
Department of CSE, IcfaiTech, ICFAI Foundation for Higher Education, Hyderabad, India
