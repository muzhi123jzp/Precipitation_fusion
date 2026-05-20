#!/bin/bash
#SBATCH -J merge
#SBATCH -p gpu2080
#SBATCH --array=0-11  # 数组作业范围，对应1961-2019每5年一个区间
#SBATCH -o /home/jianzhipeng/CNN_LSTM/New_subregion/log/mape3_%x_%A_%a.log  # 标准输出文件路径
#SBATCH -e /home/jianzhipeng/CNN_LSTM/New_subregion/log/mape3_%x_%A_%a.log  # 标准错误文件路径
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=60G
#SBATCH --gres=gpu:n2080:1
source activate multifusion_new

data_index=$SLURM_ARRAY_TASK_ID
itr=3.2
batch_size=64
timestep=13
lr=3e-4

python /home/jianzhipeng/CNN_LSTM/New_subregion/precipitation_merge3.py \
    --data_index $data_index \
    --batch_size $batch_size \
    --timestep $timestep \
    --lr $lr \
    --itr $itr