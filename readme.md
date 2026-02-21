# Protein Design Pipeline

Automated closed-loop pipeline for *de novo* protein binder design:

**RFdiffusion → Ligand MPNN → AlphaFold3**, with iterative  selection across partial-diffusion refinement cycles.

---

## What this repository does

Given a target structure (first chain must be the target), the pipeline:

1. **Generates binder backbones** with RFdiffusion 
2. **Designs amino acid sequences** for the binder chain with LigandMPNN.
3. **Validates structures and binding** with AlphaFold3.
4. **Filters and evolves** candidates across refinement cycles (partial diffusion with decreasing noise).

The main entrypoint (`main.py`) runs until it collects **250 final designs** (CIFs) in the `Finals` directory.

---

## Key features

- **Closed-loop evolutionary strategy**
  - Candidates must outperform their parent (higher ipTM and lower PAE) to advance.
- **Multi-stage refinement**
  - Cycle 1 / 2 / 3 partial diffusion with configurable noise (e.g., 20 → 10 → 5).
- **Automated filtering**
  - De novo thresholding (default): `ipTM > 0.8`, `PAE < 5.0`
  - Additional gates: `pTM > 0.7` and `has_clash == 0.0` (from AF3 summary JSON)
- **Containerized model execution**
  - Supports `docker` and `apptainer` runners (see `src/utils.py`).

---

## Repository layout (high level)

- `main.py` — Orchestrates the full loop (RFdiffusion → MPNN → AF3 → filter → iterate cycles)
- `src/models_functions.py` — Wrappers to run RFdiffusion/MPNN/AF3 and to filter AF3 results
- `src/bio_utils.py` — CIF→PDB preparation and AF3 JSON generation
- `src/utils.py` — Logging + container command helpers
- `configs/` — Example configuration files
- `environment.yaml` — Base Python environment for this repo (does **not** include the external model repos)

---

## Requirements

### Hardware
- NVIDIA GPU recommended 

### Software
- Linux
- Python 3.10 (see `environment.yaml`)
- Conda / Mamba
- Docker **or** Apptainer (depending on your environment)
- Local installations or containers for:
  - RFdiffusion
  - AlphaFold3
  - LigandMPNN

---

## Installation

### 1) Create the base environment for this repo
```bash
cd "/home/user/projects/Protein Design Pipeline"
conda env create -f environment.yaml
conda activate protein-design-pipeline
```

### 2) Ensure model runtimes are available
- **RFdiffusion + AlphaFold3** are executed via container runner (`docker` or `apptainer`).
- **ProteinMPNN/LigandMPNN** is executed via:
  ```bash
  conda run -n <mpnn_env> python run.py ...
  ```
  Make sure the configured environment exists and that `mpnn_home` points to the folder containing `run.py`.

---

## Configuration

The pipeline is configured via YAML passed with `--config`.

Important: **`main.py` expects a specific config schema**. If you use `configs/config_lab.yaml`, ensure its keys match what `main.py` reads (paths/models/images naming must align).

### Config schema expected by `main.py` (recommended)
```yaml
system:
  runner_type: "docker"   # "docker" or "apptainer"
  gpu_device: null        # e.g. "device=MIG-..." (docker), otherwise null for all GPUs

logging:
  level: "INFO"
  file: "pipeline.log"
  max_bytes: 26214400
  backup_count: 5
  format: "%(asctime)s - %(levelname)s - %(message)s"
  date_format: "%Y-%m-%d %H:%M:%S"

paths:
  base_dir: "./"
  input_dir: "./input"
  output:
    rf_diffusion: "./output/RFDiffusion"
    mpnn: "./output/MPNN"
    alphafold3: "./output/AlphaFold3"
    af3_json: "./output/AF3_JSON"
    final_designs: "./output/Finals"
    cycle_1: "./output/Cycle_1"
    cycle_2: "./output/Cycle_2"
    cycle_3: "./output/Cycle_3"
  external:
    af3_models: "/path/to/af3/models"
    af3_db: "/path/to/af3/public_databases"
    rf_models: "/path/to/RFdiffusion/models"
    mpnn_home: "/path/to/LigandMPNN"  # contains run.py

images:
  alphafold3: "alphafold3:latest"
  rfdiffusion: "rfdiffusion:latest"
  mpnn_env: "ligandmpnn_env"          # conda env name used by `conda run -n`

parameters:
  rfdiffusion:
    design_name: "FAP_run1"
    input_pdb: "FAP_mono_kurz.pdb"
    target_contigs: "A39-343"
    binder_length: "60-90"
    hotspots: "[A181,A185,A193]"
    denovo_design_number: 250
    partial_design_number: 20
    partial_diffusion_noise_1: 20
    partial_diffusion_noise_2: 10
    partial_diffusion_noise_3: 5

  protein_mpnn:
    temperature: 0.1
    model_type: "soluble_mpnn"
    batch_size: 1
    num_batches: 1
    file_ending: "_seq"
    design_chain: "B"

  alphafold3:
    dialect: "alphafold3"
    version: 1
```
