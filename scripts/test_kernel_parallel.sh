#!/bin/bash

#SBATCH -J moe  # 作业名称
#SBATCH -p gpu4090  # 分区名称
#SBATCH --array=0-5  # 数组作业范围  
#SBATCH -o /home/yangjunran/PHD_work_move/work1/withdem_50factors/kfold=10/logfile/%x_%A_%a.log  # 标准输出文件路径
#SBATCH -e /home/yangjunran/PHD_work_move/work1/withdem_50factors/kfold=10/errfile/%x_%A_%a.log  # 标准错误文件路径
#SBATCH --ntasks-per-node=1  # 每个节点的任务数
#SBATCH --cpus-per-task=2  # 每个任务的CPU数
#SBATCH --mem=20G  # 每个节点的内存
#SBATCH --gres=gpu:0  # 使用GPU资源

# 加载conda环境

source .conda_init
conda init
conda activate py310

python /home/yangjunran/PHD_work_move/work1/code/test_kernel_parallel.py --network 'MAQU' --point_number ${SLURM_ARRAY_TASK_ID}
