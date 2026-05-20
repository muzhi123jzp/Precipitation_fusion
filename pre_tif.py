import numpy as np
from osgeo import gdal, osr, ogr
import  os
# /home/liuhongyuan/anaconda3/envs/multifusion/
# data = np.load('/home/jianzhipeng/data/predict/pre_pcp.npy')
# data = np.load('/home/jianzhipeng/CNN_LSTM/New_subregion/predict2/DEM/2_0DEM_pre_pcp.npy')
# data = np.load('/home/jianzhipeng/CNN_LSTM/New_subregion/predict2/climate/2climate_pre_pcp.npy')
data = np.load('/home/jianzhipeng/CNN_LSTM/New_subregion/predict2/basin_pre_pcp.npy')
dataset_ref = gdal.Open('/home/jianzhipeng/CNN_LSTM/data/predict/IMAGE/IMERG.20100601.tif')
row = dataset_ref.RasterXSize
col = dataset_ref.RasterYSize
im_geotrans = dataset_ref.GetGeoTransform()  # 获取仿射矩阵信息
im_proj = dataset_ref.GetProjection()
IMAGE_files = os.listdir('/home/jianzhipeng/CNN_LSTM/data/predict/IMAGE')
IMAGE_files.sort()
print(im_geotrans)
DEM = ['DEM1', 'DEM2', 'DEM3', 'DEM4', 'DEM5']
climate = ['BSk', 'BWk', 'Cwa', 'Dwa', 'Dwb', 'Dwc', 'ET']
# for i in range(len(IMAGE_files)):
# for i in range(len(DEM)):
# for i in range(len(climate)):
#     for j in range(len(IMAGE_files)):
#         pre = data[i, j, :, :]
#         print(pre)
#         # output_file = '/home/jianzhipeng/CNN_LSTM/New_subregion/predict2/predict_tif/DEM_pre_' + IMAGE_files[i][6:]
#         # output_file = '/home/jianzhipeng/CNN_LSTM/New_subregion/predict2/predict_tif2/'+DEM[i]+'_'+ IMAGE_files[j][6:]
#         output_file = '/home/jianzhipeng/CNN_LSTM/New_subregion/predict2/predict_tif2/'+climate[i]+'_'+ IMAGE_files[j][6:]
#         print(output_file)
#         driver = gdal.GetDriverByName('GTiff')
#         out_tif = driver.Create(output_file, row, col, 1, gdal.GDT_Float32)  # 创建框架
#         # 设置影像的显示范围
#         # -Lat_Res一定要是的
#         out_tif.SetGeoTransform(im_geotrans)
#         # 获取地理坐标系统信息，用于选取需要的地理坐标系统
#         out_tif.SetProjection(im_proj)  # 给新建图层赋予投影信息
#         # set band number
#         outband = out_tif.GetRasterBand(1)

#         # 数据写出
#         out_tif.GetRasterBand(1).WriteArray(pre)
#         out_tif.FlushCache()  # 将数据写入硬盘
#         del out_tif  # 注意必须关闭tif文件
        
for j in range(len(IMAGE_files)):
    pre = data[j, :, :]
    print(pre)
    # output_file = '/home/jianzhipeng/CNN_LSTM/New_subregion/predict2/predict_tif/DEM_pre_' + IMAGE_files[i][6:]
    # output_file = '/home/jianzhipeng/CNN_LSTM/New_subregion/predict2/predict_tif2/'+DEM[i]+'_'+ IMAGE_files[j][6:]
    output_file = '/home/jianzhipeng/CNN_LSTM/New_subregion/predict2/predict_tif2/basin_'+ IMAGE_files[j][6:]
    print(output_file)
    driver = gdal.GetDriverByName('GTiff')
    out_tif = driver.Create(output_file, row, col, 1, gdal.GDT_Float32)  # 创建框架
    # 设置影像的显示范围
    # -Lat_Res一定要是的
    out_tif.SetGeoTransform(im_geotrans)
    # 获取地理坐标系统信息，用于选取需要的地理坐标系统
    out_tif.SetProjection(im_proj)  # 给新建图层赋予投影信息
    # set band number
    outband = out_tif.GetRasterBand(1)

    # 数据写出
    out_tif.GetRasterBand(1).WriteArray(pre)
    out_tif.FlushCache()  # 将数据写入硬盘
    del out_tif  # 注意必须关闭tif文件