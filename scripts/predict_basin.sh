#!/bin/bash
#SBATCH -J merge
#SBATCH -p gpu2080
#SBATCH -o /home/jianzhipeng/CNN_LSTM/New_subregion/predict2/basin2016_2020.log
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --gres=gpu:n2080:1
source activate multifusion
# conda list
# python /home/jianzhipeng/CNN_LSTM/New_subregion/predict.py
python /home/jianzhipeng/CNN_LSTM/New_subregion/predict_basin.py