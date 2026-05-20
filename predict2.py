import keras
from keras import backend
from keras.models import Model
from keras.callbacks import ModelCheckpoint, TensorBoard, EarlyStopping
from keras.constraints import non_neg
from keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
from matplotlib import pyplot
from scipy.stats import pearsonr
import tensorflow as tf
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from scipy import stats
# from attention.layers import AttentionLayer, AttentionLayer2
from AttentionMechanism import attention_3d_block, attention_3d
# import DataGenerator
from keras.models import load_model
# import pydot
from scipy import interpolate
import pylab as pl
from osgeo import gdal
from numpy.random import seed
seed(7)
from sklearn.utils import shuffle
import data_preprocess as dp
import cv2
import os
import numpy.ma as ma
from scipy import misc
from scipy.interpolate import griddata
import matplotlib.pyplot as plt
import os

os.environ["CUDA_VISIBLE_DEVICES"] = '1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

gpu_no = '0'  # or '1'
os.environ["CUDA_VISIBLE_DEVICES"] = gpu_no
# #
# # # 定义TensorFlow配置
# # config = tf.ConfigProto()
config=tf.compat.v1.ConfigProto() 
# #
# # # 配置GPU内存分配方式，按需增长，很关键
config.gpu_options.allow_growth = True
# #
# # # 配置可使用的显存比例
config.gpu_options.per_process_gpu_memory_fraction = 0.2
# #
# # # 在创建session的时候把config作为参数传进去
# # sess = tf.InteractiveSession(config=config)
sess=tf.compat.v1.Session(config=config)

def rolling_window(a, window):
    a_shape = a.shape
    ex_shape = (int(window / 2),) + a_shape[1:]
    extend_start = np.zeros(ex_shape)
    a = np.insert(a, 0, extend_start, 0)
    a = np.append(a, extend_start, 0)
    data = np.zeros((a_shape[0] * window,) + a_shape[1:])
    for i in range(0, a.shape[0] - int(window), 1):
        data[i*window:(i+1)*window] = a[i:window+i]
    return data

def rmse(y_true, y_pred):
    return backend.sqrt(backend.mean(backend.square(y_pred - y_true), axis=-1))

def mape2(y_true, y_pred):
    return backend.sqrt(backend.mean(backend.square(y_pred - y_true)))+0.8*backend.mean(backend.abs(y_pred - y_true))/(backend.mean(y_pred)+0.000001)

def readTif(fileName):
    dataset = gdal.Open(fileName)
    if dataset == None:
        print(fileName+"文件无法打开")
        return
    im_width = dataset.RasterXSize #栅格矩阵的列数
    im_height = dataset.RasterYSize #栅格矩阵的行数
    data = dataset.ReadAsArray(0, 0, im_width, im_height)
    # im_bands = dataset.RasterCount #波段数
    # im_data = dataset.ReadAsArray(0,0,im_width,im_height)#获取数据
    im_geotrans = dataset.GetGeoTransform()#获取仿射矩阵信息
    im_proj = dataset.GetProjection()#获取投影信息
    # im_blueBand =  im_data[0,0:im_height,0:im_width]#获取蓝波段
    # im_greenBand = im_data[1,0:im_height,0:im_width]#获取绿波段
    # im_redBand =   im_data[2,0:im_height,0:im_width]#获取红波段
    # im_nirBand = im_data[3,0:im_height,0:im_width]#获取近红外波段
    return data, im_width, im_height, im_geotrans, im_proj


def writeTiff(im_data, im_width, im_height, im_bands, im_geotrans, im_proj, path):
    if 'int8' in im_data.dtype.name:
        datatype = gdal.GDT_Byte
    elif 'int16' in im_data.dtype.name:
        datatype = gdal.GDT_UInt16
    else:
        im_data = im_data.astype(np.float32)
        datatype = gdal.GDT_Float32

    if len(im_data.shape) == 3:
        im_bands, im_height, im_width = im_data.shape
    elif len(im_data.shape) == 2:
        im_data = np.array(im_data)
    else:
        im_bands, (im_height, im_width) = 1, im_data.shape
        #创建文件
    driver = gdal.GetDriverByName("GTiff")
    dataset = driver.Create(path, im_width, im_height, im_bands, datatype)
    if(dataset!= None):
        dataset.SetGeoTransform(im_geotrans) #写入仿射变换参数
        dataset.SetProjection(im_proj) #写入投影
    # for i in range(im_bands):
    #     dataset.GetRasterBand(i+1).WriteArray(im_data[i])
    dataset.GetRasterBand(1).WriteArray(im_data)
    dataset.FlushCache()
    del dataset


def normalization(data1, Max, Min):
    _range = Max - Min
    data_N1 = (data1 - Min) / _range
    return data_N1


def conv2D_predict(month_pcp, month_grid, DEMdata,ts):
    res = np.zeros((month_pcp.shape[1], month_pcp.shape[2]))
    # res[:, :] = -1
    Pcp_row_coordinate = np.arange(41.950008392334, 32.150008392334, -0.050)  # -49.875:0.25:49.875;
    Pcp_column_coordinate = np.arange(95.7500152587891, 119.350015258789, 0.050)  # -179.875:0.25:179.875;
    '''
    Pcp_row_coordinate = Pcp_row_coordinate[cut_row[0]:cut_row[-1]+1]
    Pcp_column_coordinate = Pcp_column_coordinate[cut_column[0]:cut_column[-1]+1]
    '''
    Gird_row_coordinate = np.arange(41.950008392334, 32.150008392334, -0.050)  # -49.875:0.25:49.875;
    Grid_column_coordinate = np.arange(95.7500152587891, 119.350015258789, 0.050)  # -179.875:0.25:179.875;
    convArray = month_pcp

    for i in range(3, convArray.shape[1]-3):
        for j in range(3, convArray.shape[2]-3):
            # print(i, j)
            pcp_sub_data = convArray[:, i-3:i+4, j-3:j+4]
            dem_sub_data = DEMdata[i-3:i+4, j-3:j+4]
            dem_sub_data = normalization(dem_sub_data, 5606, 0)
            dem_sub_data = np.tile(dem_sub_data, (convArray.shape[0], 1, 1))
            grid_sub_data = month_grid[:, i-3:i+4, j-3:j+4]
            grid_sub_data = normalization(grid_sub_data, 327.17, 172.12)
            
            data_last2 = pcp_sub_data[:, 3, 3].reshape(-1, 1)
            # print(pcp_point)
            # month = 0
            # data_last2 = np.zeros(pcp_point.shape)
            # for d in range(30):
            #     if pcp_point[d] > 0:
            #         month = month + pcp_point[d]
            # data_last2[:,0] = month * 20
            '''
            pcp_sub_data = rolling_window(pcp_sub_data, 10)
            dem_sub_data = rolling_window(dem_sub_data, 10)
            grid_sub_data = rolling_window(grid_sub_data, 10)
            data_last2 = rolling_window(data_last2, 10)
            '''
            pcp_sub_data = pcp_sub_data.reshape(1, convArray.shape[0], 7, 7, 1)
            dem_sub_data = dem_sub_data.reshape(1, convArray.shape[0], 7, 7, 1)
            grid_sub_data = grid_sub_data.reshape(1, convArray.shape[0], 7, 7, 1)
            data_last2 = data_last2.reshape(1, convArray.shape[0], data_last2.shape[-1])

            pcp_sub_data = pcp_sub_data.reshape(1, convArray.shape[0], 7, 7, 1)[:,59-ts:59,:,:,:]
            dem_sub_data = dem_sub_data.reshape(1, convArray.shape[0], 7, 7, 1)[:,59-ts:59,:,:,:]
            grid_sub_data = grid_sub_data.reshape(1, convArray.shape[0], 7, 7, 1)[:,59-ts:59,:,:,:]
            data_last2 = data_last2.reshape(1, convArray.shape[0], data_last2.shape[-1])[:,59-ts:59,:]
            result = model.predict([pcp_sub_data, dem_sub_data, grid_sub_data, data_last2])
            # print(result.shape, result)
            # print((result.reshape(ts, 1, 1)).shape, res.shape)
            res[i, j] = result.reshape(1)
            # print(res[0:30, int(cut_row[i]), int(cut_column[j])])
            if j%100 == 0:
                print(i, j)


    return res

def conv2D_predict2(month_pcp, month_grid, DEMdata, ts, month_pcp_sum):
    res = np.zeros((month_pcp.shape[0], month_pcp.shape[1], month_pcp.shape[2]))
    # res[:, :, :] = -1

    convArray = month_pcp

    for i in range(3, convArray.shape[1]-3):
        for j in range(3, convArray.shape[2]-3):
            pcp_sub_data = convArray[:, i-3:i+4, j-3:j+4]
            dem_sub_data = DEMdata[i-3:i+4, j-3:j+4]
            dem_sub_data = normalization(dem_sub_data, 5606, 0)
            dem_sub_data = np.tile(dem_sub_data, (convArray.shape[0], 1, 1))
            grid_sub_data = month_grid[:, i-3:i+4, j-3:j+4]
            grid_sub_data = normalization(grid_sub_data, 327.17, 172.12)
            
            data_last2 = pcp_sub_data[:, 3, 3].reshape(-1, 1)
            # print(pcp_point)
            # month = 0
            # data_last2 = np.zeros(pcp_point.shape)
            # for d in range(30):
            #     if pcp_point[d] > 0:
            #         month = month + pcp_point[d]
            # data_last2[:,0] = month * 30
            '''
            pcp_sub_data = rolling_window(pcp_sub_data, 10)
            dem_sub_data = rolling_window(dem_sub_data, 10)
            grid_sub_data = rolling_window(grid_sub_data, 10)
            data_last2 = rolling_window(data_last2, 10)
            '''
            grid_sub_data = month_grid[:, i-3:i+4, j-3:j+4]
            grid_sub_data = normalization(grid_sub_data, 327.17, 172.12)
            # pcp_point = pcp_sub_data[:, 3, 3].reshape(-1, 1)
            # grid_point = grid_sub_data[:, 3, 3].reshape(-1, 1)
            pcp_point = month_pcp_sum[:, i, j].reshape(-1, 1)
            # data_last2 = np.concatenate((pcp_point, grid_point), axis=1)
            pcp_sub_data = rolling_window(pcp_sub_data, ts)
            dem_sub_data = rolling_window(dem_sub_data, ts)
            grid_sub_data = rolling_window(grid_sub_data, ts)
            data_last2 = rolling_window(pcp_point, ts)
            pcp_sub_data = pcp_sub_data.reshape(-1, ts, 7, 7, 1)
            dem_sub_data = dem_sub_data.reshape(-1, ts, 7, 7, 1)
            grid_sub_data = grid_sub_data.reshape(-1, ts, 7, 7, 1)
            data_last2 = data_last2.reshape(-1, ts, 1)
            # print(np.isnan(pcp_sub_data).sum(), np.isnan(dem_sub_data).sum(), np.isnan(grid_sub_data).sum(), np.isnan(data_last2).sum())
            result = model.predict([pcp_sub_data, dem_sub_data, grid_sub_data, data_last2])
            # print((result.reshape(30, 1, 1)).shape, res.shape)
            res[0:pcp_sub_data.shape[0], i, j] = result.reshape(pcp_sub_data.shape[0])
            # print(result.shape, result)

            if j % 100 == 0:
                print(i, j)
                # print(result)

    return res

model_path_file = '/home/jianzhipeng/CNN_LSTM/New_subregion/model/best/climate/'
model_name_files = os.listdir(model_path_file)
model_name_files.sort()

for k in range(len(model_name_files[:])):
    model_name = model_name_files[k]
    print(model_name)
    model_path_file = '/home/jianzhipeng/CNN_LSTM/New_subregion/model/best/climate/'
    model_path_file = model_path_file + model_name

    lats, lons = np.mgrid[49.975:-49.975:2000j, -179.975:179.975:7200j]
    
    DEMdata, im_width, im_height, im_geotrans, im_proj = readTif('/home/jianzhipeng/CNN_LSTM/data/predict/Re_YellowRiver_WGS2.tif')

    DEMdata, im_width025, im_height025, im_geotrans025, im_proj025 = readTif('/home/jianzhipeng/CNN_LSTM/data/predict/Re_YellowRiver_WGS2.tif')

    DEMdata[DEMdata > 10000] = 0
    GPM_filepath = '/home/jianzhipeng/CNN_LSTM/data/predict/IMAGE'
    GridSat_filepath = '/home/jianzhipeng/CNN_LSTM/data/predict/GridSat'

    GridSat_filename = os.listdir(GridSat_filepath)
    GridSat_filename.sort()
    data_filename = os.listdir(GPM_filepath)
    data_filename.sort()
    model = load_model(model_path_file, custom_objects={'mape2': mape2})

    count = 0
    count1 = 0
    day = 0
    day_pcp_save = np.zeros((len(data_filename), 196, 472))
    day_pcp = np.zeros((196, 472))
    month_pcp = np.zeros((len(data_filename), 196, 472))
    month_grid = np.zeros((len(data_filename), 196, 472))
    month_pcp_sum = np.zeros((len(data_filename),196, 472))

    pre_pcp = np.zeros((len(model_name_files),len(GridSat_filename), 196, 472))
    # cut_row = np.arange(0, 800)         # 选取行
    # cut_column = np.arange(4800, 6500)  # 选取列

    file_path_set = list()

    Pcp_row_coordinate = np.arange(41.950008392334, 32.150008392334, -0.050)  # -49.875:0.25:49.875;
    Pcp_column_coordinate = np.arange(95.7500152587891, 119.350015258789, 0.050)  # -179.875:0.25:179.875;

    month = '05'
    for i in range(len(data_filename)):
        GPM_dataset = gdal.Open(GPM_filepath + "/" + data_filename[i])
        # print(GPM_filepath + "/" + data_filename[i])
        GPM_data = GPM_dataset.ReadAsArray(0, 0, im_width, im_height)
        GPM_data[GPM_data < 0] = np.nan
        day_pcp = GPM_data
        
        GridSat_dataset = gdal.Open(GridSat_filepath + "/" +  GridSat_filename[i])
        GridSat_data = GridSat_dataset.ReadAsArray(0, 0, im_width, im_height)
        month_pcp[i, :, :] = GPM_data
        month_grid[i, :, :] = GridSat_data

        file_path_set.append(data_filename[i - 5][5:13])

        count = count + 1
        # print(data_filename[i][10:12])
        if data_filename[i][10:12] != month:
            month_pcp_sum[i-count+1:i] = np.expand_dims(month_pcp[i-count+1:i].sum(axis=0),0).repeat(count-1,axis=0)
            month = data_filename[i][10:12]
            count = 0
        elif i == len(data_filename)-1:
            month_pcp_sum[i-count+1:i+1] = np.expand_dims(month_pcp[i-count+1:i].sum(axis=0),0).repeat(count,axis=0)
        # if i>=1 and data_filename[i][10:12] != data_filename[i-1][10:12]:
        #     print(data_filename[i][10:12])
        #     month_pcp_sum[j:i] = np.expand_dims(month_pcp[j:i].sum(axis=0),0).repeat(i-j,axis=0)
        #     j = i
        # elif i == len(data_filename)-1:
        #     month_pcp_sum[j:i+1] = np.expand_dims(month_pcp[j:i].sum(axis=0),0).repeat(i-j+1,axis=0)

    # ts = int(model_name[11:13])
    ts = 13
    # print(month_pcp_sum[:,1,1])
        
    # pre_pcp[k,:,:] = conv2D_predict(month_pcp, month_grid, DEMdata, ts)
    pre_pcp[k,:,:,:] = conv2D_predict2(month_pcp, month_grid, DEMdata, ts, month_pcp)
    np.save("/home/jianzhipeng/CNN_LSTM/New_subregion/predict2/climate/climate_pre_pcp"+model_name[5:8]+".npy", pre_pcp[k])

print(pre_pcp.shape)
np.save("/home/jianzhipeng/CNN_LSTM/New_subregion/predict2/climate/climate_pre_pcp.npy", pre_pcp)
        
