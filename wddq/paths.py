import os
from pathlib import Path

# Machine-specific locations, configurable through environment variables. Relative
# defaults are resolved against the working directory.

# Downloaded VPT contractor data ({version}/{episode}/), and pre-encoded autoencoder
# latents derived from it (latents/).
DATA_DIR = Path(os.environ.get("WDDQ_DATA_DIR", "data/contractorV6"))

# Training runs (checkpoints, wandb logs), in one subdirectory per training script.
RUNS_DIR = Path(os.environ.get("WDDQ_RUNS_DIR", "runs"))
