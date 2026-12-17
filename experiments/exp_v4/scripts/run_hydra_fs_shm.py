#!/usr/bin/env python3
"""Wrapper around fairseq_cli.hydra_train using file_descriptor MP sharing (avoids 64MB /dev/shm overflow)."""

import os
import torch.multiprocessing as mp

mp.set_sharing_strategy("file_descriptor")

os.environ.setdefault("NCCL_SHM_DISABLE", "1")
os.environ.setdefault("NCCL_IB_DISABLE", "1")

from fairseq_cli.hydra_train import cli_main


if __name__ == "__main__":
    cli_main()
