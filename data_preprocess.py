import numpy as np
import pandas as pd
from numpy.random import seed
seed(7)







def getlastinfo(data_point, T, label):
    num = data_point.shape[0]
    siteID = np.unique(label[:, 0])
    year = np.unique(label[:, 1])
    month = np.unique(label[:, 2])
    data_last = list()
    for i in siteID:
        siteIndex = np.argwhere(label[:, 0] == i).ravel()
        # start_year = np.zeros((T, 1))
        start_year = data_point[siteIndex[0:T]]
        data_last.extend(start_year)
        for j in year[0:4]:
            yearIndex = np.argwhere(label[:, 1] == j).ravel()
            for k in month:
                monthIndex = np.argwhere(label[:, 2] == k)
                index = np.intersect1d(siteIndex, yearIndex)
                index = np.intersect1d(index, monthIndex)
                lastyear_pcp = data_point[index]
                data_last.extend(lastyear_pcp)

    return np.array(data_last).reshape(-1, 1)

def pre_month_accumulative(data, month):
    output = np.zeros(data.shape)
    pre_sum = 0
    count = month[0]
    start = 0
    end = 0
    for i in range(month.shape[0]):
        if month[i] != count:
            output[start:end] = pre_sum
            pre_sum = 0
            start = end
        pre_sum += data[i]
        count = month[i]
        end += 1
    output[start:end] = pre_sum
    return output

def pre_month_accumulative2(data, timesteps):
    output = np.zeros(data.shape)
    pre_sum = 0
    count = 0
    start = 0
    end = 0
    for i in range(data.shape[0]):
        if count == timesteps:
            output[start:end] = pre_sum
            pre_sum = 0
            start = end
            count = 0
        pre_sum += data[i]
        count += 1
        end += 1
    output[start:end] = pre_sum
    return output

