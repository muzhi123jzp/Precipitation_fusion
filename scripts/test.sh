#!/bin/bash
#SBATCH -J merge
#SBATCH -p gpu2080
save_path='/home/jianzhipeng/CNN_LSTM/New_subregion/log/%A/'
if [ ! -d ${save_model_path} ];then
        mkdir ${save_model_path}
#SBATCH -o /home/jianzhipeng/CNN_LSTM/New_subregion/log/%A//1_%x_%A_%a.log  # 标准输出文件路径
#SBATCH -e /home/jianzhipeng/CNN_LSTM/New_subregion/log/%A//1_%x_%A_%a.log  # 标准错误文件路径
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=60G
#SBATCH --gres=gpu:n2080:1