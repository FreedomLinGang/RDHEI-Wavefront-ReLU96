import numpy as np
from collections import defaultdict
from bitarray import bitarray
from display_data_frequencies import *
from hide_utils import *


def block_hide_info(prediction_errors, d, yuzhi, auc_info_mark):
    height, width = prediction_errors.shape
    lens = height * width * 8

    if auc_info_mark is None:
        secret_info = np.random.randint(0, 2, size=lens)
    else:
        extra_secret_info = np.random.randint(0, 2, size=lens)
        need_hide_acu = [int(bit) for bit in auc_info_mark]
        secret_info = np.array(need_hide_acu + extra_secret_info.tolist())

    total_new_err = np.zeros((height, width))
    total_new_index = np.zeros((height, width))
    new_index_stats = defaultdict(int)
    new_remaining_info = ''
    hide_infor_str = ''

    mark_hide = d * d
    mark_count = 0
    total_hide_mark_dict = {}

    hide_over_1 = 0
    hide_over_2 = 0
    hide_over_3 = 0
    hide_info_len = 0
    total_hide_counts = 0

    # 预计算块索引
    blocks_h = height // d
    blocks_w = width // d

    k_mean_len = 2
    count_mean_len = 2
    corrd_mean_len = 6

    for i in range(blocks_h):
        for j in range(blocks_w):
            crop_img = prediction_errors[i * d:(i + 1) * d, j * d:(j + 1) * d]
            new_crop_img = crop_img.copy()
            hide_over_dict = {}


            for k in range(8):
                temp_hide_len = 0
                hide_secret_info = secret_info[mark_count * mark_hide:(mark_count + 1) * mark_hide]
                temp_hide_bit = hide_secret_info.reshape(d, d)
                new_crop_img = new_crop_img * 2 + temp_hide_bit

                mark_dayu_256 = new_crop_img > 255
                # 使用向量化操作替代循环
                new_crop_img_flat = new_crop_img.flatten()
                mark_over_256 = new_crop_img_flat > 255
                over_index = np.where(mark_over_256)
                len_over_count = len(over_index[0])

                temp_corrd = np.array(over_index).flatten()
                # print(temp_corrd)
                temp_len = len(temp_corrd)

                # temp_hide_len += k_mean_len
                # temp_hide_len += count_mean_len
                #
                # temp_hide_len += corrd_mean_len * temp_len
                # if j ==8 and k ==2:
                #     print("----------------")
                # if temp_hide_len >  (mark_hide - yuzhi) :
                if  temp_len > yuzhi:
                    hide_over_dict["k"] = k
                    new_crop_img = (new_crop_img - temp_hide_bit) / 2
                    break
                else:



                    temp_str = ''.join(map(str, hide_secret_info))
                    hide_infor_str += temp_str
                    hide_info_len += d * d
                    hide_over_dict[k] = len_over_count

                    # 向量化操作
                    new_crop_img[mark_dayu_256] -= 256

                    if len(temp_corrd) != 0:



                        diff_corrd = np.diff(temp_corrd)
                        new_diff_corrd = np.insert(diff_corrd, 0, temp_corrd[0])

                        hide_over_dict[str(k)] = list(new_diff_corrd)

                    if len(over_index) == 1:
                        hide_over_1 += 1
                    elif len(over_index) == 2:
                        hide_over_2 += 1
                    elif len(over_index) == 3:
                        hide_over_3 += 1

                    total_hide_counts += 1
                    hide_over_dict["k"] = k + 1
                    mark_count += 1

            # 向量化处理块
            temp_new_index = np.zeros((d, d))
            temp_new_err = np.zeros((d, d))

            # 使用向量化操作
            new_values = new_crop_img.flatten()
            for idx, new_value in enumerate(new_values):
                m, n = idx // d, idx % d
                new_first_non_zero, new_temp_remain_str = get_first_index(new_value)
                new_index_stats[new_first_non_zero] += 1
                temp_new_index[m, n] = new_first_non_zero
                new_remaining_info += new_temp_remain_str
                temp_new_err[m, n] = new_value

            total_new_index[i * d:(i + 1) * d, j * d:(j + 1) * d] = temp_new_index
            total_new_err[i * d:(i + 1) * d, j * d:(j + 1) * d] = temp_new_err
            total_hide_mark_dict[str((i, j))] = hide_over_dict

    #print("------------------------------------")
    #print("这是隐藏信息后的情况")
    #print("这是误差")
    # count_frequencies_2d(total_new_err, cal_hide_count=False)
    # print("这是索引")
    # count_frequencies_2d(total_new_index, cal_hide_count=False)
    #print("------------------------------------")

    return total_new_err, total_new_index, total_hide_mark_dict, new_index_stats, hide_info_len, new_remaining_info, hide_infor_str