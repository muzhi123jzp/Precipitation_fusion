#!/bin/bash
#SBATCH -J merge
#SBATCH -p gpu2080
#SBATCH --array=0-11  # 数组作业范围，对应1961-2019每5年一个区间
#SBATCH -o /home/jianzhipeng/CNN_LSTM/New_subregion/log/rmse_%x_%A_%a.log  # 标准输出文件路径
#SBATCH -e /home/jianzhipeng/CNN_LSTM/New_subregion/log/rmse_%x_%A_%a.log  # 标准错误文件路径
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=60G
#SBATCH --gres=gpu:n2080:1
source activate multifusion_new

data_index=$SLURM_ARRAY_TASK_ID
python /home/jianzhipeng/CNN_LSTM/New_subregion/precipitation_merge.py \
    --data_index $data_index \
    --batch_size 64 \
    --timestep 30 \
    --lr 3e-4 \
# path="/home/jianzhipeng/CNN_LSTM/data/subregion_data"
# for file_name in "${path}"/*
# do
#     save_path="/home/jianzhipeng/CNN_LSTM/New_subregion/predict/${file_name}"
#     save_model_path="/home/jianzhipeng/CNN_LSTM/New_subregion/model/${file_name}"
#     if [ ! -d ${save_model_path} ];then
#         mkdir ${save_model_path}
#     if [ ! -d ${save_path} ];then
#         mkdir ${save_path}

#     python /home/jianzhipeng/CNN_LSTM/New_subregion/merge.py \
#     --type_name ${file_name} \
#     --save_path ${save_path} \
#     --save_model_path ${save_model_path}
# done
# do
#     climatetypes=('ET' 'B' 'D' 'all')
#     for climatetype in ${climatetypes[*]}
#     do
#         python /home/yangjunran/share2_backup/soil_moisture_153/changed_cnnlstm/cnnlstm_transfer_forval.py --timestep ${timestep} --batchsize 32 \
#         --climatetype ${climatetype} \
#         --modeldir /home/yangjunran/final_result/dem_fit/${timerange}tune1519/${timerange}tune1519_${climatetype}_qtp,t=${timestep},rand=${rand} \
#         --savedir /home/yangjunran/final_result/dem_fit/${timerange}tune1519/${timerange}validation/

#     done
# done