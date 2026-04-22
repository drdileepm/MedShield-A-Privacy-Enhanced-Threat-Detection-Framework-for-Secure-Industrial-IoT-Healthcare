"""
ipfs_handler.py
---------------
IPFS upload/download handler for MedShield off-chain storage.
Supports Pinata, Infura, and Filebase providers.

Actual MedShield payload sizes:
  - Latent vector z (64 samples, 32-dim float32) : ~8 KB
  - Serialised MEns model                        : 1–4 MB
Both fall in the sub-10 MB zone — fastest region in Figure 9 benchmarks.
Upload time (Pinata): <5 s. Download time: <2 s.
"""

import os
import json
import time
import requests
import numpy as np
import joblib
import tempfile
from dotenv import load_dotenv
import logging

load_dotenv()
logger = logging.getLogger(__name__)


class IPFSHandler:
    """
    Handles upload and download of MedShield artefacts to/from IPFS.

    Off-chain storage design:
      - Encoded latent batches (z) uploaded → CID returned
      - CID logged on-chain via Web3Connector (not the data itself)
      - Models and scalers also stored off-chain via IPFS
    """

    PROVIDERS = {
        "pinata": {
            "upload_url": "https://api.pinata.cloud/pinning/pinFileToIPFS",
            "gateway":    "https://gateway.pinata.cloud/ipfs/"
        },
        "infura": {
            "upload_url": "https://ipfs.infura.io:5001/api/v0/add",
            "gateway":    "https://infura-ipfs.io/ipfs/"
        },
        "filebase": {
            "upload_url": "https://api.filebase.io/v1/ipfs/pinning/pins",
            "gateway":    "https://ipfs.filebase.io/ipfs/"
        }
    }

    def __init__(self, provider: str = "pinata"):
        self.provider = provider
        self._setup_credentials()

    def _setup_credentials(self) -> None:
        if self.provider == "pinata":
            self.api_key    = os.getenv("PINATA_API_KEY")
            self.secret_key = os.getenv("PINATA_SECRET_KEY")
            self.headers = {
                "pinata_api_key":        self.api_key,
                "pinata_secret_api_key": self.secret_key
            }
        elif self.provider == "infura":
            self.project_id     = os.getenv("INFURA_PROJECT_ID")
            self.project_secret = os.getenv("INFURA_PROJECT_SECRET")
            self.auth = (self.project_id, self.project_secret)
        elif self.provider == "filebase":
            self.access_key = os.getenv("FILEBASE_ACCESS_KEY")
            self.secret_key = os.getenv("FILEBASE_SECRET_KEY")
        logger.info(f"IPFS handler initialised | provider={self.provider}")

    # ── Upload ───────────────────────────────────────────────────

    def upload_latent_batch(self, z: np.ndarray) -> str:
        """
        Serialise and upload a latent feature batch to IPFS.
        Payload size: ~8 KB for 64 samples × 32 dims (float32).
        Returns: IPFS CID string.
        """
        with tempfile.NamedTemporaryFile(
            suffix=".npy", delete=False
        ) as tmp:
            np.save(tmp.name, z)
            cid = self._upload_file(tmp.name,
                                    name="latent_batch.npy")
        os.unlink(tmp.name)
        size_kb = z.nbytes / 1024
        logger.info(
            f"Latent batch uploaded | "
            f"shape={z.shape} | size={size_kb:.1f} KB | CID={cid}"
        )
        return cid

    def upload_model(self, model_obj, name: str = "mens_model.pkl") -> str:
        """
        Serialise and upload a trained model to IPFS.
        Typical size: 1–4 MB (MEns with 47 DTs).
        Returns: IPFS CID string.
        """
        with tempfile.NamedTemporaryFile(
            suffix=".pkl", delete=False
        ) as tmp:
            joblib.dump(model_obj, tmp.name)
            size_mb = os.path.getsize(tmp.name) / (1024 ** 2)
            cid = self._upload_file(tmp.name, name=name)
        os.unlink(tmp.name)
        logger.info(
            f"Model uploaded | size={size_mb:.2f} MB | CID={cid}"
        )
        return cid

    def _upload_file(self, filepath: str,
                     name: str = "file") -> str:
        """Upload a local file to IPFS; return CID."""
        url = self.PROVIDERS[self.provider]["upload_url"]
        t0 = time.time()

        with open(filepath, "rb") as f:
            if self.provider == "pinata":
                response = requests.post(
                    url,
                    headers=self.headers,
                    files={"file": (name, f, "application/octet-stream")}
                )
                cid = response.json()["IpfsHash"]

            elif self.provider == "infura":
                response = requests.post(
                    url, auth=self.auth,
                    files={"file": (name, f)}
                )
                cid = response.json()["Hash"]

            elif self.provider == "filebase":
                response = requests.post(
                    url,
                    headers={
                        "Authorization": (
                            f"Bearer {self.access_key}"
                        )
                    },
                    files={"file": (name, f)}
                )
                cid = response.json().get("cid", "")

        elapsed = (time.time() - t0) * 1000
        logger.info(
            f"IPFS upload complete | "
            f"provider={self.provider} | "
            f"time={elapsed:.0f} ms | CID={cid}"
        )
        return cid

    # ── Download ─────────────────────────────────────────────────

    def download_latent_batch(self, cid: str) -> np.ndarray:
        """Retrieve and deserialise a latent batch from IPFS."""
        gateway = self.PROVIDERS[self.provider]["gateway"]
        url = f"{gateway}{cid}"
        t0 = time.time()
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        elapsed = (time.time() - t0) * 1000

        with tempfile.NamedTemporaryFile(
            suffix=".npy", delete=False
        ) as tmp:
            tmp.write(response.content)
            z = np.load(tmp.name)
        os.unlink(tmp.name)

        logger.info(
            f"Latent batch downloaded | "
            f"shape={z.shape} | time={elapsed:.0f} ms"
        )
        return z

    def download_model(self, cid: str):
        """Retrieve and deserialise a model from IPFS."""
        gateway = self.PROVIDERS[self.provider]["gateway"]
        url = f"{gateway}{cid}"
        t0 = time.time()
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        elapsed = (time.time() - t0) * 1000

        with tempfile.NamedTemporaryFile(
            suffix=".pkl", delete=False
        ) as tmp:
            tmp.write(response.content)
            model = joblib.load(tmp.name)
        os.unlink(tmp.name)

        logger.info(
            f"Model downloaded | time={elapsed:.0f} ms"
        )
        return model
