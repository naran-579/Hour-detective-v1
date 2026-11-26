"""Backward-compatible entry point for the TabPFN-free training pipeline.

Run ``python train_optimized.py`` for the CatBoost-only model. This alias keeps
the earlier command working without importing or running TabPFN.
"""

from train_optimized import main


if __name__ == "__main__":
    main()
