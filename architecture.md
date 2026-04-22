# MedShield Architecture

## System Overview

MedShield operates across three interrelated layers:

```
IIoT Sensing Layer  →  Edge Layer (Blockchain-enabled)  →  Cloud Layer
```

## Data Flow

```
Raw traffic x
    │
    ▼
[Preprocessing]  ← SMOTE + Min-Max Normalisation
    │
    ▼
[β-CVAE]  ← Stage 1: class-conditioned latent z1   (β=0.01)
    │
    ▼
[AE]      ← Stage 2: feature transfer → refined z  (latent_dim=32)
    │
    ▼ z (shared — never x)
    │
    ├──→ [MEns Classifier]  → Threat label (DDoS/DoS/Normal/Recon/Theft)
    │         │
    │         ▼ (async)
    │    [IPFS upload] → CID
    │         │
    │         ▼
    │    [Blockchain] → AlertLogging.logAlert(CID, status)
    │
    └──→ [TCA aggregation] → global MEns update → IPFS + BC
```

## Latency Budget

| Stage                         | Latency        | Blocking |
|-------------------------------|----------------|----------|
| DAE Encoding (β-CVAE+AE)      | ~2.3 ms/batch  | Yes      |
| MEns Classification           | ~1.1 ms/batch  | Yes      |
| **Edge total (detection)**    | **~3.4 ms**    | Yes      |
| Blockchain Alert Logging      | 45–80 ms/event | No (async)|
| IPFS upload (latent batch)    | <2 s (~8 KB)   | No (async)|

## Trust Model

| Component       | Trust Level     |
|-----------------|-----------------|
| TCA / PrvMS     | Fully trusted   |
| Private edge    | Fully trusted   |
| Public edge     | Semi-trusted    |
| Cloud / IPFS    | Semi-trusted    |
| Blockchain      | Trustless       |
