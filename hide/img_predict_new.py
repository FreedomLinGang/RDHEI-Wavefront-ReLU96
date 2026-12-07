from collections import defaultdict
import numpy as np
from hide_utils import *
import cv2
from display_data_frequencies import *


from collections import defaultdict



def count_frequencies_2d(arr_2d):
    # 创建一个字典来统计频率
    frequency = defaultdict(int)
    data_len = arr_2d.size
    h,w = arr_2d.shape
    # 遍历二维数组统计每个值的出现次数
    for row in range(h):
        for col in range(w):
            tmep_value = arr_2d[row, col]
            frequency[tmep_value] += 1

    # 按频率从高到低排序
    sorted_frequency = sorted(frequency.items(), key=lambda x: x[1], reverse=True)

    # 输出结果
    k = 0

    index_eight_rate = 0
    for element, count in sorted_frequency:
        print(f"值: {element}, 出现次数: {round(count / data_len, 4)}")

        k += 1
        if k == 10:
            break


def recover_img(recover_err, predict_img):
    recover_err_copy = recover_err.copy()
    recover_yushu = recover_err % 2

    recover_mark_1 = recover_yushu == 0
    recover_mark_2 = recover_yushu == 1

    recover_err_copy[recover_mark_1] = recover_err_copy[recover_mark_1] // 2
    recover_err_copy[recover_mark_2] = (recover_err_copy[recover_mark_2] + recover_yushu[recover_mark_2]) // (-2)

    ori_img = recover_err_copy + predict_img
    return ori_img


def img_pixel_predict_new(image,pred_img):
    """处理单个图像"""
    height, width = image.shape
    prediction_errors = np.zeros((height, width))
    total_err_index = np.zeros((height, width))


    oriImage = image.copy().astype(np.float64)


    M, N = oriImage.shape
    gf = [25,25,25,25]
    first_over_256_coords = []

    pe = pred_img.astype(np.float16).copy()
    I = image.astype(np.float16).copy()

    pe[0, 1:] = I[0, :-1]
    pe[1:, 0] = I[:-1, 0]
    pe[0, 0] = I[0, 0]

    predicted = pe
    ori_errors = I - pe
    # count_frequencies_2d(ori_errors)

    for i in range(M):
        for j in range(N):
            error = ori_errors[i, j]

            processed_error = None
            if error > 0:
                processed_error = error * 2
            elif error < 0:
                processed_error = error * (-2) - 1
            else:
                processed_error = error

            if processed_error > 255:
                processed_error -= 256
                first_over_256_coords.append([i, j])

            first_non_zero, temp_remain_str = get_first_index(processed_error)
            total_err_index[i, j] = first_non_zero
            prediction_errors[i, j] = processed_error

    return prediction_errors, total_err_index, first_over_256_coords, predicted, gf












