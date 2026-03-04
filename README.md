# Hybrid Diffusion Policies with Projective Geometric Algebra for Efficient Robot Manipulation Learning


## Setup
1. Build the container (CUDA host assumed):
   ```bash
   cd docker
   docker build -t hpga-dp:cu118 .
   ```
2. Launch the container with GPU access:
   ```bash
   docker run --gpus all -it --rm -v $(pwd):/workspace/hpga-dp hpga-dp:cu118
   ```
3. Datasets: generate robomimic-format rollouts via MimicGen. Point the `dataset.path` in the config to your generated HDF5 file.

## Training
Run from the repository root (inside the container or a local venv with the same requirements):
- Hybrid GATr Transformer (state, noise-simulation):
  ```bash
  python training/hybrid_gatr_transformer_state_nsim_training.py \
    training_session_name=hpga_gatr_transformer \
    dataset.path=/path/to/your_dataset.hdf5
  ```
- Hybrid GATr UNet (state, noise-simulation):
  ```bash
  python training/hybrid_gatr_unet_state_nsim_training.py \
    training_session_name=hpga_gatr_unet \
    dataset.path=/path/to/your_dataset.hdf5
  ```
Hydra will pick the matching config from `config/`; override other keys as needed.

