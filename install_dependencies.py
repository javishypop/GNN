#!/usr/bin/env python3
"""
Quick dependency installer for ISEF NDM-1 Pipeline
Run this first if you get ModuleNotFoundError
"""
import subprocess
import sys

def install_packages():
    """Install all required packages for the Ultimate ISEF Engine."""
    packages = [
        "biopython",
        "fair-esm", 
        "torch",
        "torchvision",
        "torchaudio",
        "torch-geometric",
        "scikit-learn",
        "umap-learn",
        "pandas",
        "matplotlib",
        "seaborn",
        "tqdm",
        "scipy",
        "numpy"
    ]
    
    print("🔧 Installing dependencies for Ultimate ISEF Engine...")
    print("=" * 60)
    
    for package in packages:
        print(f"Installing {package}...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", package])
            print(f"✓ {package} installed successfully")
        except subprocess.CalledProcessError:
            print(f"⚠️  Warning: {package} installation had issues (may already be installed)")
    
    print("=" * 60)
    print("✅ Installation complete!")
    print("\nYou can now run: python ndm_mutation_predictor.py")

if __name__ == "__main__":
    install_packages()
