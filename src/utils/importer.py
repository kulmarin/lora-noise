import argparse
import importlib.util
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Import shared functions from NOISE-bert script

def _import_bert():
    spec = importlib.util.spec_from_file_location(
        "bert", str(PROJECT_ROOT / "src" / "model" / "NOISE_bert.py"),
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

# Import shared functions from NOISE-lora script

def _import_lora():
    spec = importlib.util.spec_from_file_location(
        "lora", str(PROJECT_ROOT / "src" / "model" / "NOISE_lora.py"),
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def parse_args_experiment():# -> argparse.Namespace:#, argparse.ArgumentParser:

    parser = argparse.ArgumentParser(
        description="Fine-tune BERT with LoRA under noisy labels"
    )

    # Data Paths
    parser.add_argument("--train-data-prefix", type=str, default=str(PROJECT_ROOT /"data"/"samples40000train"),
                        help="Path to train CSV.")
    parser.add_argument("--val-data-prefix", type=str, default=str(PROJECT_ROOT /"data"/"samples10000val"), help="Path to val CSV.")
    parser.add_argument("--test-data-path", type=str, default=str(PROJECT_ROOT /"data"/"samplesTest.csv"), help="Path to test CSV.")

    args = parser.parse_args()
    return args, parser