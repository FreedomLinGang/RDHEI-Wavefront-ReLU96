from collections import defaultdict
import numpy as np


def count_frequencies_1d(arr_1d, need_data_dict=False):
    frequency = defaultdict(int)
    data_len = len(arr_1d)

    # 使用numpy的bincount提高性能
    if isinstance(arr_1d, np.ndarray):
        unique, counts = np.unique(arr_1d, return_counts=True)
        for val, count in zip(unique, counts):
            frequency[val] = count
    else:
        for value in arr_1d:
            frequency[value] += 1

    sorted_frequency = sorted(frequency.items(), key=lambda x: x[1], reverse=True)

    k = 0
    index_eight_rate = 0
    # for element, count in sorted_frequency:
    #     print(f"值: {element}, 出现次数: {round(count / data_len, 4)}")
    #     if element == 8:
    #         index_eight_rate = round(count / data_len, 4)
    #     k += 1
    #     if k == 10:
    #         break

    if need_data_dict:
        return frequency


def count_frequencies_2d(arr_2d, cal_hide_count=False):
    frequency = defaultdict(int)
    data_len = arr_2d.size

    # 使用numpy的bincount提高性能
    flattened = arr_2d.flatten()
    unique, counts = np.unique(flattened, return_counts=True)
    for val, count in zip(unique, counts):
        frequency[val] = count

    sorted_frequency = sorted(frequency.items(), key=lambda x: x[1], reverse=True)

    k = 0
    index_eight_rate = 0
    for element, count in sorted_frequency:
        print(f"值: {element}, 出现次数: {round(count / data_len, 4)}")
        if element == 8:
            index_eight_rate = round(count / data_len, 4)
        k += 1
        if k == 10:
            break

    if cal_hide_count:
        h, w = arr_2d.shape
        diff_count_index = {}
        count_index_list = []
        sorted_frequency_index = sorted(frequency.items(), key=lambda x: x[0], reverse=False)

        init_eight_rate = 0
        init_index_count = 0
        init_max_rate = 0
        init_max_count = 0
        for element_index, count_index in sorted_frequency_index:
            init_index_count += count_index
            init_eight_rate += index_eight_rate / (2 ** element_index)
            rate = round(init_eight_rate - 18 * init_index_count / (h * w), 4)
            diff_count_index[element_index + 1] = rate
            if rate > init_max_rate:
                init_max_rate = rate
                init_max_count = element_index + 1

            count_index_list.append(init_index_count)
        return init_max_rate, init_max_count