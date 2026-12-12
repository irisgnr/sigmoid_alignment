#!/bin/bash
#SBATCH -J wgplus
#SBATCH --partition=short
#SBATCH --time=00:30:00
#SBATCH --mem=20G
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH -o out/output_%j.txt
#SBATCH -e err/error_%j.txt
#SBATCH --ntasks=1
#SBATCH --mail-user=reed.ir@northeastern.edu
#SBATCH --mail-type=ALL

source /projects/blazek_group_storage/miniconda3/bin/activate
conda activate diffsky_treecorr

python diff_wgplus.py