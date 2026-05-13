# Mahjong Persona

This repository provides a framework for building Mahjong AI agents that imitate specific player personas through behavior cloning.

## Environment Setup

### 1. Create and Activate Conda Environment

Use the provided `environment.yml` to create and activate the environment. This will install Python 3.9, project dependencies, and all necessary tools.

```bash
conda env create -f environment.yml
conda activate mahjong-persona
```

### 2. Install mjx-convert

Clone and install our custom fork of the [official mjx-convert](https://github.com/mjx-project/mjx-convert), which is required for log conversion.

```bash
git clone -b mahjong-imitator --single-branch https://github.com/inusan-star/mjx-convert.git
cd mjx-convert
make install
pip install .
cd ..
```
