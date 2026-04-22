"""
benchmark_ipfs.py
-----------------
Replicates the IPFS upload/download benchmark from Figure 9.
Tests Infura, Filebase, and Pinata across file sizes 10 MB–1,000 MB.
Also reports actual MedShield payload performance (sub-10 MB zone).
"""

import os
import time
import tempfile
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dotenv import load_dotenv

load_dotenv()

FILE_SIZES_MB = [10, 50, 100, 500, 1000]

PROVIDERS = {
    "Pinata": {
        "upload_url": "https://api.pinata.cloud/pinning/pinFileToIPFS",
        "gateway":    "https://gateway.pinata.cloud/ipfs/",
        "headers": {
            "pinata_api_key":        os.getenv("PINATA_API_KEY", ""),
            "pinata_secret_api_key": os.getenv("PINATA_SECRET_KEY", "")
        }
    },
    "Infura": {
        "upload_url": "https://ipfs.infura.io:5001/api/v0/add",
        "gateway":    "https://infura-ipfs.io/ipfs/",
        "auth": (os.getenv("INFURA_PROJECT_ID", ""),
                 os.getenv("INFURA_PROJECT_SECRET", ""))
    },
    "Filebase": {
        "upload_url": "https://api.filebase.io/v1/ipfs/pinning/pins",
        "gateway":    "https://ipfs.filebase.io/ipfs/",
        "headers": {
            "Authorization": f"Bearer {os.getenv('FILEBASE_ACCESS_KEY','')}"
        }
    }
}

RESULTS_DIR = "outputs/results/"
os.makedirs(RESULTS_DIR, exist_ok=True)


def generate_dummy_file(size_mb: int) -> str:
    """Create a temporary file of a given size for benchmarking."""
    path = tempfile.mktemp(suffix=".bin")
    with open(path, "wb") as f:
        f.write(os.urandom(size_mb * 1024 * 1024))
    return path


def benchmark_provider(name: str, config: dict) -> pd.DataFrame:
    rows = []
    for size_mb in FILE_SIZES_MB:
        path = generate_dummy_file(size_mb)
        try:
            # Upload
            t0 = time.time()
            with open(path, "rb") as f:
                if name == "Pinata":
                    r = requests.post(
                        config["upload_url"],
                        headers=config["headers"],
                        files={"file": ("test.bin", f,
                                        "application/octet-stream")},
                        timeout=300
                    )
                    cid = r.json().get("IpfsHash", "")
                elif name == "Infura":
                    r = requests.post(
                        config["upload_url"],
                        auth=config["auth"],
                        files={"file": ("test.bin", f)},
                        timeout=300
                    )
                    cid = r.json().get("Hash", "")
                else:
                    r = requests.post(
                        config["upload_url"],
                        headers=config["headers"],
                        files={"file": ("test.bin", f)},
                        timeout=300
                    )
                    cid = r.json().get("cid", "")
            upload_s = time.time() - t0

            # Download
            t0 = time.time()
            dl_url = config["gateway"] + cid
            requests.get(dl_url, timeout=300).raise_for_status()
            download_s = time.time() - t0

            rows.append({
                "Provider":    name,
                "Size_MB":     size_mb,
                "Upload_s":    round(upload_s, 2),
                "Download_s":  round(download_s, 2)
            })
            print(f"  {name} | {size_mb} MB | "
                  f"up={upload_s:.1f}s | dl={download_s:.1f}s")

        except Exception as e:
            print(f"  {name} | {size_mb} MB | ERROR: {e}")
            rows.append({
                "Provider": name, "Size_MB": size_mb,
                "Upload_s": None, "Download_s": None
            })
        finally:
            os.unlink(path)

    return pd.DataFrame(rows)


def plot_results(df: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    colors = {"Pinata": "#378ADD", "Infura": "#D85A30",
              "Filebase": "#1D9E75"}
    for provider, grp in df.groupby("Provider"):
        ax1.plot(grp["Size_MB"], grp["Upload_s"],
                 marker="o", label=provider,
                 color=colors.get(provider, "gray"))
        ax2.plot(grp["Size_MB"], grp["Download_s"],
                 marker="s", label=provider,
                 color=colors.get(provider, "gray"),
                 linestyle="--")

    for ax, title in [(ax1, "Upload Time"), (ax2, "Download Time")]:
        ax.set_xlabel("File Size (MB)")
        ax.set_ylabel("Time (s)")
        ax.set_title(title)
        ax.legend()
        ax.axvline(x=10, color="navy", linestyle=":",
                   alpha=0.6, label="MedShield payload zone")
        ax.set_xscale("log")
        ax.grid(True, alpha=0.3)

    plt.suptitle("Figure 9 — IPFS Upload/Download Benchmark\n"
                 "(Dashed zone = actual MedShield payload range, sub-10 MB)",
                 fontsize=12)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "figure9_ipfs_benchmark.png")
    plt.savefig(path, dpi=150)
    print(f"\nFigure saved to {path}")


def print_medshield_context(df: pd.DataFrame) -> None:
    """Report actual MedShield payload performance."""
    print("\n" + "=" * 55)
    print("MedShield Actual Payload Sizes (Section 4.8 context)")
    print("=" * 55)
    z_size_kb = 64 * 32 * 4 / 1024   # 64 samples × 32 dims × float32
    print(f"  Latent batch z (64 × 32 float32) : {z_size_kb:.1f} KB")
    print(f"  MEns model (47 DTs)              : ~1–4 MB")
    print(f"  Both fall in sub-10 MB zone      → fastest IPFS region")
    print("=" * 55 + "\n")


if __name__ == "__main__":
    print("MedShield — IPFS Benchmark (Figure 9 replication)")
    print("=" * 55)
    all_dfs = []
    for name, cfg in PROVIDERS.items():
        print(f"\nBenchmarking {name}...")
        df = benchmark_provider(name, cfg)
        all_dfs.append(df)

    full_df = pd.concat(all_dfs, ignore_index=True)
    csv_path = os.path.join(RESULTS_DIR, "ipfs_benchmark.csv")
    full_df.to_csv(csv_path, index=False)
    print(f"\nResults saved to {csv_path}")

    plot_results(full_df)
    print_medshield_context(full_df)
