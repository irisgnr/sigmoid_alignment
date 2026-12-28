#!/bin/bash
#SBATCH -J hmc_wgplus
#SBATCH --partition=gpu
#SBATCH --time=00:30:00
#SBATCH --mem=10G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:v100-sxm2:1 
#SBATCH -o out/output_%j.txt
#SBATCH -e err/error_%j.txt
#SBATCH --mail-user=reed.ir@northeastern.edu
#SBATCH --mail-type=ALL

source /projects/blazek_group_storage/miniconda3/bin/activate
conda activate hmc

python HMC_wgplus.py
