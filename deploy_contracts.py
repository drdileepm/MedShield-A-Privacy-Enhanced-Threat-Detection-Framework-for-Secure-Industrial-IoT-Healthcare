"""
deploy_contracts.py
-------------------
Deploys all four MedShield smart contracts to the local Ganache testnet.
Saves deployed contract addresses to configs/blockchain_config.yaml.

Usage:
  python scripts/deploy_contracts.py
"""

import json
import os
import yaml
from web3 import Web3
from solcx import compile_source, install_solc
from dotenv import load_dotenv

load_dotenv()

CONTRACTS = {
    "DataSharing":  "src/blockchain/contracts/DataSharing.sol",
    "EdgeIdentity": "src/blockchain/contracts/EdgeIdentity.sol",
    "AlertLogging": "src/blockchain/contracts/AlertLogging.sol",
}

RPC_URL     = os.getenv("GANACHE_RPC_URL", "http://127.0.0.1:8545")
PRIVATE_KEY = os.getenv("PRIVATE_KEY")


def deploy_contract(w3, account, abi, bytecode,
                    constructor_args=None):
    contract = w3.eth.contract(abi=abi, bytecode=bytecode)
    args = constructor_args or []
    tx = contract.constructor(*args).build_transaction({
        "from":     account.address,
        "nonce":    w3.eth.get_transaction_count(account.address),
        "gas":      3000000,
        "gasPrice": w3.eth.gas_price
    })
    signed = w3.eth.account.sign_transaction(
        tx, private_key=PRIVATE_KEY
    )
    tx_hash = w3.eth.send_raw_transaction(signed.rawTransaction)
    receipt = w3.eth.wait_for_transaction_receipt(tx_hash)
    return receipt.contractAddress


def main():
    install_solc("0.8.0")
    w3      = Web3(Web3.HTTPProvider(RPC_URL))
    account = w3.eth.account.from_key(PRIVATE_KEY)
    print(f"Deploying from: {account.address}")
    print(f"Connected to:   {RPC_URL}\n")

    addresses = {}
    abis      = {}

    for name, sol_path in CONTRACTS.items():
        with open(sol_path) as f:
            source = f.read()

        compiled = compile_source(
            source,
            output_values=["abi", "bin"],
            solc_version="0.8.0"
        )
        key = f"<stdin>:{name}"
        abi      = compiled[key]["abi"]
        bytecode = compiled[key]["bin"]

        # PaymentReward needs PubCS address as constructor arg
        extra = []
        if name == "PaymentReward":
            extra = [account.address]

        addr = deploy_contract(w3, account, abi, bytecode, extra)
        addresses[name] = addr
        abis[name]      = abi

        # Save ABI
        abi_path = sol_path.replace(".sol", ".json")
        with open(abi_path, "w") as f:
            json.dump(abi, f, indent=2)

        print(f"  {name:20s} → {addr}")
        print(f"  ABI saved to {abi_path}")

    # Update blockchain_config.yaml with deployed addresses
    cfg_path = "configs/blockchain_config.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    for name, addr in addresses.items():
        key = name[0].lower() + name[1:]
        # convert CamelCase to snake_case
        snake = ''.join(
            ['_' + c.lower() if c.isupper() else c
             for c in name]
        ).lstrip('_')
        if snake in cfg.get("contracts", {}):
            cfg["contracts"][snake]["address"] = addr

    with open(cfg_path, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False)

    print(f"\nContract addresses saved to {cfg_path}")
    print("Deployment complete.")


if __name__ == "__main__":
    main()
