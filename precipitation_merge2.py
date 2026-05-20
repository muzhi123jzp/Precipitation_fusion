import keras.backend as K
import os
os.environ["CUDA_VISIBLE_DEVICES"] = '1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import numpy as np
from keras.layers import Dense, Dropout, Activation, LSTM, Input  # regularizers,Masking,BatchNormalization,Input
from keras import models, regularizers
from keras.layers import Lambda, Convolution2D, MaxPooling2D, Flatten,Bidirectional,AveragePooling2D, dot, multiply, add
from keras.layers import TimeDistributed
import keras
from keras.models import Model
from keras.callbacks import ModelCheckpoint, TensorBoard, EarlyStopping
from keras.constraints import non_neg
from keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
# from keras.utils import plot_model
from keras.utils.vis_utils import plot_model
from matplotlib import pyplot
from scipy.stats import pearsonr
import tensorflow as tf
import pandas as pd
from sklearn.model_selection import KFold
from scipy import stats
# from tensorflow.keras.utils import to_categorical
from AttentionMechanism import attention_3d_block, attention_3d
# import DataGenerator
# import pydot
import math
from numpy.random import seed
seed(7)
# from tensorflow import set_random_seed
# set_random_seed(2)
from sklearn.utils import shuffle
from keras import backend
import data_preprocess as dp
np.set_printoptions(suppress=True)


from keras.backend import set_session
from keras.backend import clear_session
from keras.backend import get_session
import tensorflow as tf
import gc

import argparse  # 导入argparse模块
# 用来装载参数的容器
parser = argparse.ArgumentParser(description='sub_region_name')
# 给这个解析对象添加命令行参数
parser.add_argument('--data_index', type=int, help='sub_region_name', default=0)
parser.add_argument('--batch_size', type=int, default=64)
parser.add_argument('--lr', type=float, default=3e-4)
parser.add_argument('--timesteps', type=int, default=10)
parser.add_argument('--itr', type=str, default='1')
# parser.add_argument('type_name', type=str, help='sub_region_name')
# parser.add_argument('save_path', type=str, help='save_path')
# parser.add_argument('save_mode_path', type=str, help='save_mode_path')
args = parser.parse_args()  # 获取所有参数

type_name_files = os.listdir('/home/jianzhipeng/CNN_LSTM/data/subregion_data/')

type_name = type_name_files[int(args.data_index)]
print(type_name)
save_path = '/home/jianzhipeng/CNN_LSTM/New_subregion/predict/' + type_name + '/'
save_mode_path = '/home/jianzhipeng/CNN_LSTM/New_subregion/model/' + type_name + '/'
if not os.path.exists(save_path):
    os.makedirs(save_path)
if not os.path.exists(save_mode_path):
    os.makedirs(save_mode_path)

gpu_no = '0, 1, 2'  # or '1'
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
config.gpu_options.per_process_gpu_memory_fraction = 0.6
# #
# # # 在创建session的时候把config作为参数传进去
# # sess = tf.InteractiveSession(config=config)
sess=tf.compat.v1.Session(config=config)

# def rmse(y_true, y_pred):
#     if tf.maximum(y_true, 5) == 5:
#         return 0.1 * backend.sqrt(backend.mean(backend.square(y_pred - y_true)))
#     else:
#         return backend.sqrt(backend.mean(backend.square(y_pred - y_true)))

def rmse(y_true, y_pred):
    return backend.sqrt(backend.mean(backend.square(y_pred - y_true)))

def mape2(y_true, y_pred):
    return backend.sqrt(backend.mean(backend.square(y_pred - y_true)))+0.5*backend.mean(backend.abs(y_pred - y_true))/(backend.mean(y_pred)+0.000001)

def get_r2_scipy(x, y):
    _, _, r_value, _, _ = stats.linregress(x, y)
    return r_value**2


number_of_samples = 1000
nb_samples = number_of_samples
frame_row = 7
frame_col = 7
channels = 1


timesteps = args.timesteps
nb_epoch = 20
batch_size = args.batch_size
learning_rate = args.lr
print('timesteps:', timesteps)
print('batch_size:', batch_size)
print('learning_rate:', learning_rate)
print('nb_epoch:', nb_epoch)

if type_name == 'DEM1' :
    batch_size = int(batch_size/2)

TestNum = 'MAPE2'+str(args.itr)
print(TestNum)


def reset_keras():
    sess = get_session()
    clear_session()
    sess.close()
    sess = get_session()
    try:
        del classifier # this is from global space - change this as you need
    except:
        pass
 
    print(gc.collect()) # if it does something you should see a number as output
 
    # use the same config as you used to create the session
    config = tf.compat.v1.ConfigProto()
    config.gpu_options.per_process_gpu_memory_fraction = 1
    config.gpu_options.visible_device_list = "0"
    set_session(tf.compat.v1.Session(config=config))


def MaxMinNormalization(x,Max,Min):
    x = (x - Min) / (Max - Min)
    return x

def pearson_r(y_true, y_pred):
    x = K.constant(y_true)
    y = K.constant(y_pred)
    mx = K.mean(x, axis=0)
    my = K.mean(y, axis=0)
    xm, ym = x - mx, y - my
    r_num = K.sum(xm * ym)
    x_square_sum = K.sum(xm * xm)
    y_square_sum = K.sum(ym * ym)
    r_den = K.sqrt(x_square_sum * y_square_sum)
    r = r_num / r_den
    return K.mean(r)

def normalization(data):
    _range = np.max(data) - np.min(data)
    return (data - np.min(data)) / _range

def normalization2(data1, data2):
    Max = max(np.max(data1), np.max(data2))
    Min = min(np.min(data1), np.min(data2))
    _range = Max - Min
    data_N1 = (data1 - Min) / _range
    data_N2 = (data2 - Min) / _range
    return data_N1, data_N2


def conv_pcp(input):
    conv1 = TimeDistributed(Convolution2D(8, (5, 5), padding='same'))(input)
    act = TimeDistributed(Activation('relu'))(conv1)
    drop = Dropout(0.1)(act)

    conv2 = TimeDistributed(Convolution2D(8, (3, 3), padding='same'))(drop)
    act2 = TimeDistributed(Activation('relu'))(conv2)
    conv3 = TimeDistributed(Convolution2D(4, (2, 2), padding='same'))(act2)
    act3 = TimeDistributed(Activation('relu'))(conv3)

    maxpool = TimeDistributed(MaxPooling2D(pool_size=(2, 2)))(act3)

    flatt = TimeDistributed(Flatten())(maxpool)
    return flatt

def conv_dem(input):
    conv1 = TimeDistributed(Convolution2D(6, (5, 5), padding='same'))(input)
    act = TimeDistributed(Activation('relu'))(conv1)
    drop = Dropout(0.1)(act)
    conv2 = TimeDistributed(Convolution2D(4, (3, 3), padding='same'))(drop)
    act2 = TimeDistributed(Activation('relu'))(conv2)
    conv3 = TimeDistributed(Convolution2D(2, (2, 2), padding='same'))(act2)
    act3 = TimeDistributed(Activation('relu'))(conv3)

    maxpool = TimeDistributed(MaxPooling2D(pool_size=(2, 2)))(act3)

    flatt = TimeDistributed(Flatten())(maxpool)
    return flatt


# def rolling_window(a, window):
#     shape = a.shape[:-1] + (a.shape[-1] - window + 1, window)
#     strides = a.strides + (a.strides[-1],)
#     return np.lib.stride_tricks.as_strided(a, shape=shape, strides=strides)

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


path = '/home/jianzhipeng/CNN_LSTM/data/subregion_data/'
data_path = path + type_name + '/' + 'IMAGE.npy'
label_path = path + type_name + '/' + 'label.npy'
dem_path = path + type_name + '/' + 'DEM.npy'
GridSat_path = path + type_name + '/' + 'Grid.npy'
# 选取训练集
label_s_path = path + type_name + '/' + type_name + '.csv'
label_s = pd.read_csv(label_s_path)[:]
# siteID = [59453, 59456, 59462, 59478, 59485, 59488]
# siteIndex = np.argwhere(label[:, 0] in siteID)
siteID = label_s.groupby('siteID')['siteID'].min()
siteID_shuffle = np.array(shuffle(siteID, random_state=2019))#[:132]

kf = KFold(n_splits=5)
output = pd.DataFrame()
kfold_num = 1
for train_site, test_site in kf.split(siteID_shuffle):
    print('kfold:', kfold_num)
    alreadyRun = []
    if kfold_num in alreadyRun:
        kfold_num = kfold_num + 1
        continue
    print("测试样本：", siteID_shuffle[test_site])
    train_set = label_s.groupby('siteID').filter(lambda x: x['siteID'].tail(1).isin(siteID_shuffle[train_site])).reset_index()
    test_set = label_s.groupby('siteID').filter(lambda x: x['siteID'].tail(1).isin(siteID_shuffle[test_site])).reset_index()

    print(len(train_set.groupby('siteID')))
    print(len(test_set.groupby('siteID')))

    train_index = train_set['index'].tolist()
    test_index = test_set['index'].tolist()
    
    data = np.load(data_path)[train_index, :]
    label = np.load(label_path)[train_index, :]
    dem = np.load(dem_path)[train_index, :]
    GridSat = np.load(GridSat_path)[train_index, :]
    print("输入数据形状：",data.shape, label.shape, dem.shape, GridSat.shape)


    index_cut0 = np.argwhere(label[:, 4] >= 0).ravel()
    print('大于0.5:', len(index_cut0))
    selectMonth = np.argwhere((label[:, 2] == 5) | (label[:, 2] == 6) | (label[:, 2] == 7) | (label[:, 2] == 8) | (label[:, 2] == 9)).ravel()
    print('雨季:', len(selectMonth))

    # selectMonth = np.argwhere((label[:, 2] != 5) & (label[:, 2] != 6) & (label[:, 2] != 7) & (label[:, 2] != 8) & (label[:, 2] != 9)).ravel()
    # print('旱季：', len(selectMonth))

    # index = np.intersect1d(index_cut0, selectMonth)
    index = index_cut0
    data = data[index, :]
    label = label[index, :].reshape(-1, 5)
    dem = dem[index, :]
    GridSat = GridSat[index, :]
    print(data.shape, label.shape, dem.shape, GridSat.shape)

    # 选取测试集
    data_test = np.load(data_path)[test_index, :]
    label_test = np.load(label_path)[test_index, :]
    dem_test = np.load(dem_path)[test_index, :]
    GridSat_test = np.load(GridSat_path)[test_index, :]
    print("训练集形状：", data_test.shape, label_test.shape, dem_test.shape, GridSat_test.shape)

    index_cut0_test = np.argwhere(label_test[:, 4] >= 0).ravel()
    print('大于0.5:', len(index_cut0_test))
    selectMonth_test = np.argwhere((label_test[:, 2] == 5) | (label_test[:, 2] == 6) | (label_test[:, 2] == 7) | (label_test[:, 2] == 8) | (label_test[:, 2] == 9)).ravel()
    print('雨季:', len(selectMonth_test))

    # selectMonth_test = np.argwhere((label_test[:, 2] != 5) & (label_test[:, 2] != 6) & (label_test[:, 2] != 7) & (label_test[:, 2] != 8) & (label_test[:, 2] != 9)).ravel()
    # print('旱季：', len(selectMonth_test))

    # index_test = np.intersect1d(index_cut0_test, selectMonth_test)
    index_test = index_cut0_test
    data_test = data_test[index_test, :]
    label_test = label_test[index_test, :].reshape(-1, 5)
    dem_test = dem_test[index_test, :]
    GridSat_test = GridSat_test[index_test, :]
    print(data_test.shape, label_test.shape, dem_test.shape, GridSat_test.shape)


    MEAN = np.mean(data)
    STD = np.std(data)
    print('IMAGE数据MEAN,STD', MEAN, STD)
    # data = normalization(data)
    # label = MaxMinNormalization(label,np.max(label),np.min(label))
    # data = (data-np.mean(data))/np.std(data)
    GridSat, GridSat_test = normalization2(GridSat, GridSat_test)
    dem, dem_test = normalization2(dem, dem_test)


    # 加入历史时刻信息
    data_point = data[:, 3, 3].reshape(-1, 1)
    GridSat_point = GridSat[:, 3, 3].reshape(-1, 1)
    # data_last = dp.getlastinfo(data_point, 1823, label)
    month_data = label[:, 2].reshape(-1, 1)
    # month_cos = np.cos(month_data * 2 * math.pi / 12)
    # month_sin = np.sin(month_data * 2 * math.pi / 12)
    # day_cos = np.cos(label[:, 3].reshape(-1, 1) * 2 * math.pi / 31)
    # day_sin = np.sin(label[:, 3].reshape(-1, 1) * 2 * math.pi / 31)
    # data_last2 = np.concatenate((data_point, GridSat_point), axis=1)
    data_last2 = dp.pre_month_accumulative(data_point, month_data)

    data_point_test = data_test[:, 3, 3].reshape(-1, 1)
    GridSat_point_test = GridSat_test[:, 3, 3].reshape(-1, 1)
    month_data_test = label_test[:, 2].reshape(-1, 1)
    CC = pearson_r(label_test, data_point_test)
    print("测试集相关系数：", CC)
    # month_cos_test = np.cos(month_data_test * 2 * math.pi / 12)
    # month_sin_test = np.sin(month_data_test * 2 * math.pi / 12)
    # day_cos_test = np.cos(label_test[:, 3].reshape(-1, 1) * 2 * math.pi / 31)
    # day_sin_test = np.sin(label_test[:, 3].reshape(-1, 1) * 2 * math.pi / 31)
    # data_last_test = dp.getlastinfo(data_point_test, 1823, label_test)
    # data_last_test2 = np.concatenate((data_point_test, GridSat_point_test), axis=1)
    data_last_test2 = dp.pre_month_accumulative(data_point_test, month_data_test)

    print("月降水数据形状：", data_last2.shape, data_last_test2.shape)

    data_test = rolling_window(data_test, timesteps)
    dem_test = rolling_window(dem_test, timesteps)
    GridSat_test = rolling_window(GridSat_test, timesteps)
    data_last_test2 = rolling_window(data_last_test2, timesteps)

    data_test = data_test.reshape(-1, timesteps, 7, 7, 1)
    dem_test = dem_test.reshape(-1, timesteps, 7, 7, 1)
    GridSat_test = GridSat_test.reshape(-1, timesteps, 7, 7, 1)
    label_test2 = label_test[:, 4].reshape(-1, 1)
    data_last_test2 = data_last_test2.reshape(-1, timesteps, data_last_test2.shape[-1])
    print(data_test.shape, label_test2.shape)

    data = rolling_window(data, timesteps)
    dem = rolling_window(dem, timesteps)
    GridSat = rolling_window(GridSat, timesteps)
    data_last2 = rolling_window(data_last2, timesteps)

    data = data.reshape(-1, timesteps, 7, 7, 1)
    label = label[:, 4].reshape(-1, 1)
    dem = dem.reshape(-1, timesteps, 7, 7, 1)
    GridSat = GridSat.reshape(-1, timesteps, 7, 7, 1)
    data_last2 = data_last2.reshape(-1, timesteps, data_last2.shape[-1])
    print('rolling后形状:', data.shape, label.shape)

    # 打乱训练顺序
    index = np.arange(data.shape[0])
    np.random.shuffle(index)
    data = data[index, :]
    label = label[index, :]
    dem = dem[index, :]
    GridSat = GridSat[index, :]
    data_last2 = data_last2[index, :]
    print('打乱训练顺序后形状', data.shape, label.shape, dem.shape, GridSat.shape)
    print('data-max', np.max(data), 'data-min', np.min(data))
    print('label-max', np.max(label), 'label-min', np.min(label))
    print('GridSat-max', np.max(GridSat), 'GridSat-min', np.min(GridSat))
    print('dem-max', np.max(dem), 'dem-min', np.min(dem))

    # data = data.reshape(200, timesteps, frame_row, frame_col, 1)
    # label = label.reshape(200,timesteps, 1)
    # print(data.shape, label.shape)

    count = int(data.shape[0]*1)
    X_train = data[0:count, :]
    dem_train = dem[0:count, :]
    y_train = label[0:count]
    gridsat_train = GridSat[0:count, :]

    X_test = data_test
    dem_test = dem_test
    y_test = label_test2
    gridsat_test = GridSat_test

    input_shape = (frame_row, frame_col, 1)
    # %% X_train.shape[1:]
    print(X_train.shape)
    print(y_train.shape)

    pcp_input = Input(shape=X_train.shape[1:])
    dem_input = Input(shape=X_train.shape[1:])
    gridsat_input = Input(shape=gridsat_train.shape[1:])
    data_last_input = Input(shape=data_last2.shape[1:])


    conv_result1 = conv_pcp(pcp_input)
    # conv_result1 = TimeDistributed(Flatten())(pcp_input)
    conv_result2 = conv_dem(dem_input)
    conv_result3 = conv_pcp(gridsat_input)
    merge = keras.layers.concatenate([conv_result1, conv_result2, conv_result3, data_last_input], axis=-1)
    print(merge.shape)
    # attention = attention_3d(merge, timesteps)
    # print(attention.shape)

    lstm1 = Bidirectional(LSTM(32, return_sequences=True, kernel_regularizer=regularizers.l2(0.05)))(merge)
    lstm2 = Bidirectional(LSTM(32))(lstm1)

    # attention = attention_3d_block(lstm2, timesteps)

    fc_layer1 = Dense(32, activation='elu', kernel_regularizer=regularizers.l2(0.05))(lstm2)
    drop2 = Dropout(0.25)(fc_layer1)
    fc_layer2 = Dense(32, activation='elu')(drop2)
    fc_layer3 = Dense(32, activation='elu', kernel_regularizer=regularizers.l2(0.05))(fc_layer2)
    drop3 = Dropout(0.25)(fc_layer3)
    fc_layer4 = Dense(32, activation='elu')(drop3)
    fc_layer5 = Dense(16)(fc_layer4)
    fc_layer6 = Dense(1, activation='relu')(fc_layer5)
    # attention = attention_3d_2(data_last_input, timesteps)
    # output_attention_mul = multiply([attention, fc_layer6])
    # output_add = add([output_attention_mul, fc_layer6])

    model = Model(inputs=[pcp_input, dem_input, gridsat_input, data_last_input], outputs=fc_layer6)
    # model = Model(inputs=[dem_input, gridsat_input], outputs=fc_layer6)

    # model = load_model('CNN_RNN_Model7-7-t8-dem-b450.h5')

    # model_name = str('weights-best7-7-N4.h5')
    modelname = str('Test_' + type_name + 'tt' + str(timesteps) +'bs_' + str(batch_size) + 'lr_' +  str(learning_rate) + TestNum + 'N_KF_' + str(kfold_num) + '.h5')
    checkpoint = ModelCheckpoint(save_mode_path+modelname, monitor='val_loss', verbose=0, save_best_only='True', mode='auto')
    earlyStopping = EarlyStopping(monitor='val_loss', patience=30, verbose=1, mode='auto')

    adam = tf.keras.optimizers.Adam(learning_rate=learning_rate, beta_1=0.9, beta_2=0.999, epsilon=None, decay=0.0, amsgrad=False)
    model.compile(optimizer=adam,
                  loss=mape2,
                  metrics=['mse', 'mae'])

    reset_keras()
    history = model.fit([X_train, dem_train, gridsat_train, data_last2], y_train,
              batch_size=batch_size,
              epochs=nb_epoch,
              shuffle=False,
              validation_split=0.2,
              verbose=1,
              callbacks=[checkpoint, earlyStopping])

    # validation_data=([X_test,dem_test], y_test)
    # model.load_weights('CNN_RNN_Model3-3_weights.h5')


    # dense1_layer_model = Model(inputs=model.input,
    #                            outputs=model.get_layer('concatenate_1').output)
    # # 以这个model的预测值作为输出
    # dense1_output = dense1_layer_model.predict([X_train, dem_train])
    #
    # print(dense1_output.shape)
    # print(dense1_output[21, :, :, :, :].shape)
    # print(dense1_output[21, 1, :, :, 0])
    # print(dense1_output[300, 1, :, :, 1])

    model.load_weights(save_mode_path+modelname)
    reset_keras()
    score = model.evaluate([X_test, dem_test, gridsat_test, data_last_test2], y_test)
    print('Test loss :', score[0])
    print('Test MSE :', score[1])

    result = model.predict([X_test, dem_test, gridsat_test, data_last_test2])
    predict = result.reshape(-1, 1)
    test_label = y_test.reshape(-1, 1)

    # satellite = X_test.reshape(-1, 7, 7)[:, 3, 3]
    satellite = X_test.reshape(-1, timesteps, 7, 7)[:, int(timesteps/2), 3, 3]
    print(satellite.shape)
    satellite = satellite.reshape(-1, 1)
    save = np.concatenate((satellite, predict, test_label), axis=1)

    print('sat-RMSE:', np.sqrt(np.mean(np.square(save[:, 0] - save[:, 2]))))
    print('pre-RMSE:', np.sqrt(np.mean(np.square(save[:, 1] - save[:, 2]))))
    print('sat-mae:', np.mean(np.abs(save[:, 0] - save[:, 2])))
    print('pre-mae:', np.mean(np.abs(save[:, 1] - save[:, 2])))

    print('sat-corr:',pearsonr(save[:, 0], save[:, 2]))
    print('pre-corr:',pearsonr(save[:, 1], save[:, 2]))

    print('sat-bias:',np.mean(save[:, 0] - save[:, 2]))
    print('pre-bias:',np.mean(save[:, 1] - save[:, 2]))

    print('sat-MAPE:', np.sum(np.abs(save[:, 0] - save[:, 2]))/np.sum(save[:, 2]))
    print('pre-MAPE:', np.sum(np.abs(save[:, 1] - save[:, 2]))/np.sum(save[:, 2]))

    print('sat-R:', get_r2_scipy(save[:, 0], save[:, 2]))
    print('pre-R:', get_r2_scipy(save[:, 1], save[:, 2]))
    """
    pyplot.plot(satellite[0:200, 0], 'y--', label='sat')
    pyplot.plot(y_test.reshape(-1, 1)[0:200, 0], '--', label='real')
    pyplot.title('kfold' + str(kfold_num))
    pyplot.legend()
    pyplot.savefig('/home/jianzhipeng/data/Result_process/'+'cnn_lstmkfold'+str(kfold_num)+'对比.jpg')
    pyplot.show()
    """
    datadf = pd.DataFrame(label_test)
    datadf.columns = ['siteID', 'year', 'month', 'day', 'pcp']
    datadf['sat'] = save[:, 0]
    datadf['pre'] = save[:, 1]
    datadf['real'] = save[:, 2]
    # output.append(datadf)
    output = pd.concat([output, datadf])
    kfold_num = kfold_num + 1
    print(modelname, 'has been finished!!!')


output = output.round(3)
# print(output.describe())
output['MAE'] = np.abs(output['pre'] - output['real'])


csv_name = str('pre_mergetest_' + type_name + 'tt' + str(timesteps) +'bs_' + str(batch_size) + 'lr_' +  str(learning_rate) + TestNum + '.csv')
output.to_csv(save_path + csv_name, index=False)
print('Test' + type_name + 'has been finished!!!')

result = Precipitation_Result = output

Precipitation_Result['sat-bias'] = Precipitation_Result['sat'] - Precipitation_Result['real']

print('sat-RMSE:', np.sqrt(np.mean(np.square(result['sat'] - result['real']))))
print('pre-RMSE:', np.sqrt(np.mean(np.square(result['pre'] - result['real']))))

print('sat-mae:', np.mean(np.abs(result['sat'] - result['real'])))
print('pre-mae:', np.mean(np.abs(result['pre'] - result['real'])))

print('sat-corr:',pearsonr(result['sat'], result['real']))
print('pre-corr:',pearsonr(result['pre'], result['real']))

print('sat-bias:',np.mean(result['sat'] - result['real']))
print('pre-bias:',np.mean(result['pre'] - result['real']))

print('sat-MAPE:', np.sum(np.abs(result['sat'] - result['real']))/np.sum(result['real']))
print('pre-MAPE:', np.sum(np.abs(result['pre'] - result['real']))/np.sum(result['real']))

print('sat-R:', get_r2_scipy(result['sat'], result['real']))
print('pre-R:', get_r2_scipy(result['pre'], result['real']))

print('sat_NSE:', 1 - np.sum(np.square(result['sat'] - result['real']))/np.sum(np.square(result['real'] - np.mean(result['real']))))
print('pre_NSE:', 1 - np.sum(np.square(result['pre'] - result['real']))/np.sum(np.square(result['real'] - np.mean(result['real']))))

print('sat_KGE:', 1 - np.sqrt(np.square(pearsonr(result['sat'], result['real'])[0] - 1) + np.square(np.std(result['sat'])/np.std(result['real']) - 1) + np.square(np.mean(result['sat'])/np.mean(result['real']) - 1)))
print('pre_KGE:', 1 - np.sqrt(np.square(pearsonr(result['pre'], result['real'])[0] - 1) + np.square(np.std(result['pre'])/np.std(result['real']) - 1) + np.square(np.mean(result['pre'])/np.mean(result['real']) - 1)))


def POD(result, Threshold):
    Hits = len(np.argwhere((result[:, 0] >= Threshold) & (result[:, 1] >= Threshold)))
    Misses = len(np.argwhere((result[:, 0] < Threshold) & (result[:, 1] >= Threshold)))
    False_alarms = len(np.argwhere((result[:, 0] >= Threshold) & (result[:, 1] < Threshold)))
    Correct_negatives = len(np.argwhere((result[:, 0] < Threshold) & (result[:, 1] < Threshold)))
    return Hits/(Hits+Misses), False_alarms/(Hits+False_alarms)

Threshold = 5
print('sat-POD, FAR:', POD(np.array(result[['sat', 'real']]), Threshold))
print('pre-POD, FAR:', POD(np.array(result[['pre', 'real']]), Threshold))

"""
sat = result['sat'] - result['real']
pre = result['pre'] - result['real']
pyplot.figure(figsize=(30, 4))
pyplot.plot(sat[0:2500], 'b--', label='sat', linewidth=0.5)
pyplot.plot(pre[0:2500], 'r--', label='real', linewidth=0.5)
pyplot.savefig('/home/jianzhipeng/data/Result_process/'+'cnn_lstmkfold'+str(TestNum)+'残差分布.jpg')
pyplot.show()
"""
