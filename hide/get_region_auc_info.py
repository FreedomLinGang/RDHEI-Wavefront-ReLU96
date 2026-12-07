from bitarray import bitarray
from huffman_mokuai import *
from display_data_frequencies import *


def bin2dec(binary_str):
    if isinstance(binary_str, list):
        temp_str = ''.join(map(str, binary_str))
        return int(temp_str, 2)
    else:
        return int(binary_str, 2)


def dec2bin_fixed_length(number, length):
    return f"{number:0{length}b}"


def data2bin(data_tongji_dict, data,d,mark_mark):
    if not data_tongji_dict:
        return '', 0, '', 0
    T = None

    if mark_mark == "k":

        T = 9
    elif mark_mark == "k_count":
        if d < 8:
            T = 10
        else:
            T = int(d * d / 6)

    elif mark_mark == "corrd":
        T = d * d

    elif mark_mark == "index":
        T = 9

    code_total_len = int(np.log2(d * d))


    # code_len = 12
    huffman_tree = build_huffman_tree(data_tongji_dict)
    # huffman_codes = build_huffman_codes(huffman_tree)
    huffman_codes_ori = build_huffman_codes(huffman_tree)

    huffman_codes = dict(sorted(huffman_codes_ori.items(), key=lambda x: x[0]))  # 按键排序
    print(f"当前{mark_mark},霍夫曼字典为{huffman_codes}")
    dict_bin = ''
    keys_len = len(huffman_codes.keys())
    keys_len_bin = dec2bin_fixed_length(keys_len, 10)
    init_bin = keys_len_bin

    mark_zero_list = [0] * int(T)
    print(f"当前的T值是{T},标记为:{mark_mark}")
    for key, value in huffman_codes.items():
        # if key == T:
        #     print("--------------")
        mark_zero_list[key] = 1
        # key_data_bin = dec2bin_fixed_length(key, code_total_len)
        if keys_len == 1 and value == "":
            value = '1'
        value_len = len(value)
        value_len_bin = dec2bin_fixed_length(value_len, 4)
        value_bin = value
        dict_bin += (value_len_bin + value_bin)
        huffman_codes[key] = value

    mark_zero_bin = ''.join([str(zero_list) for zero_list in mark_zero_list])

    total_dict_bin = init_bin + mark_zero_bin + dict_bin

    # 使用列表推导式提高性能
    encoded_indices = ''.join([huffman_codes[temp_data] for temp_data in data])

    huffman_codes_len = len(encoded_indices)
    dict_bin_len = len(total_dict_bin)

    print(huffman_codes)

    # our_dict = bin2data(dict_bin, d)
    # print(f"获取恢复之后的字典:{our_dict}")
    return encoded_indices, huffman_codes_len, total_dict_bin, dict_bin_len


def bin2data(bin_data,d,mark_mark):
    if isinstance(bin_data, list):
        bin_data = "".join(map(str, bin_data))

    T = None

    if mark_mark == "k":

        T = 9
    elif mark_mark == "k_count":
        if d < 8:
            T = 10
        else:
            T = int(d * d / 6)



    elif mark_mark == "corrd":
        T = d * d

    elif mark_mark == "index":
        T = 9

    code_total_len = int(np.log2(d * d))

    temp_index = 0
    code_len = 4
    keys_len_bin = bin_data[temp_index:temp_index + 10]
    temp_index += 10
    mark_zeros_bin = bin_data[temp_index:temp_index + T]
    temp_index += T
    mark_zeros_list = list(mark_zeros_bin)
    keys_len = bin2dec(keys_len_bin)
    our_dict = {}

    for i in range(T):
        key_value = mark_zeros_list[i]
        if key_value == '1':





            value_len_bin = bin_data[temp_index:temp_index + code_len]
            temp_index += code_len
            key_value_len = bin2dec(value_len_bin)

            value_bin = bin_data[temp_index:temp_index + key_value_len]
            temp_index += key_value_len
            our_dict[i] = value_bin

    return our_dict
    # sdf

def huffman_dict2data(huffman_dict, bin_data):
    if isinstance(bin_data, list):
        bin_data = ''.join(map(str, bin_data))

    code_to_value = set(huffman_dict.values())
    swapped_dict = {value: key for key, value in huffman_dict.items()}
    current_code = ''
    decoded_values = []

    for bit in bin_data:
        current_code += bit
        if current_code in code_to_value:
            decoded_values.append(swapped_dict[current_code])
            current_code = ""

    return decoded_values


def get_region_auc_info(A_index_tongji_dict, total_new_index, total_hide_mark_dict, d):
    height, width = total_new_index.shape
    all_k_list = []
    all_count_list = []
    all_coord_list = []
    all_split_coord_list = []
    all_same_coord = []

    blocks_h = height // d
    blocks_w = width // d

    for i in range(blocks_h):
        for j in range(blocks_w):
            # print(i,j)
            temp_block_info = total_hide_mark_dict[str((i, j))]
            temp_k_data = temp_block_info['k']
            all_k_list.append(temp_k_data)

            temp_same_block_coord = []
            for r in range(temp_k_data):
                temp_block_r_count = temp_block_info[r]
                all_count_list.append(temp_block_r_count)

                if temp_block_r_count > 0:
                    temp_block_r_coord = temp_block_info[str(r)]
                    temp_same_block_coord.extend(temp_block_r_coord)

                    for coord in temp_block_r_coord:
                        all_coord_list.append(coord)
                        all_split_coord_list.append(coord)

            all_same_coord.append(temp_same_block_coord)

    print(f"当前图像超过255所有坐标点为{all_count_list}")
    # print("这是每个d*d块中隐藏的轮数:")
    all_k_dict = count_frequencies_1d(all_k_list, need_data_dict=True)
    #print("这是每个d*d块中每一轮次超出255的个数:")
    all_count_dict = count_frequencies_1d(all_count_list, need_data_dict=True)
    # print("这是每个d*d块中每一轮次超出255的坐标值（包含横坐标和纵坐标）:")
    all_split_coord_dict = count_frequencies_1d(all_split_coord_list, need_data_dict=True)

    #print("这是k值的字典")
    all_k_bin, k_huffman_codes_len, k_dict_bin, k_dict_bin_len = data2bin(all_k_dict, all_k_list,d,"k")
    #print("这是每一轮隐藏的超出256的个数字典")
    all_count_bin, count_huffman_codes_len, count_dict_bin, count_dict_bin_len = data2bin(all_count_dict,
                                                                                          all_count_list,d,"k_count")
    #print("这是每一轮隐藏的超出256的坐标位置字典")

    if not all_split_coord_dict:
        all_split_coord_bin = ''
        split_coord_huffman_codes_len = 0
        split_coord_dict_bin = ''
        split_coord_dict_bin_len = 0
        # print("defaultdict为空")  # 会执行，因为初始为空
    else:
        # print("defaultdict不为空")
        all_split_coord_bin, split_coord_huffman_codes_len, split_coord_dict_bin, split_coord_dict_bin_len = data2bin(
            all_split_coord_dict, all_split_coord_list,d,"corrd")
    #print("这是隐藏多轮信息后的index字典")
    new_index_bin, new_index_huffman_codes_len, new_index_dict_bin, new_index_dict_bin_len = data2bin(
        A_index_tongji_dict, total_new_index.flatten(),d,"index")

    k_huffman_codes_len_bin = dec2bin_fixed_length(k_huffman_codes_len, 20)
    count_huffman_codes_len_bin = dec2bin_fixed_length(count_huffman_codes_len, 20)
    split_coord_huffman_codes_len_bin = dec2bin_fixed_length(split_coord_huffman_codes_len, 20)
    new_index_huffman_codes_len_bin = dec2bin_fixed_length(new_index_huffman_codes_len, 20)

    k_dict_bin_len_bin = dec2bin_fixed_length(k_dict_bin_len, 20)
    count_dict_bin_len_bin = dec2bin_fixed_length(count_dict_bin_len, 20)
    split_coord_dict_bin_len_bin = dec2bin_fixed_length(split_coord_dict_bin_len, 20)
    new_index_dict_bin_len_bin = dec2bin_fixed_length(new_index_dict_bin_len, 20)

    total_auc_bin = (
                k_dict_bin_len_bin + count_dict_bin_len_bin + split_coord_dict_bin_len_bin + new_index_dict_bin_len_bin +
                k_huffman_codes_len_bin + count_huffman_codes_len_bin + split_coord_huffman_codes_len_bin + new_index_huffman_codes_len_bin +
                k_dict_bin + count_dict_bin + split_coord_dict_bin + new_index_dict_bin +
                all_k_bin + all_count_bin + all_split_coord_bin + new_index_bin)

    total_auc_bin_no_index = (
            k_dict_bin_len_bin + count_dict_bin_len_bin + split_coord_dict_bin_len_bin + new_index_dict_bin_len_bin +
            k_huffman_codes_len_bin + count_huffman_codes_len_bin + split_coord_huffman_codes_len_bin + new_index_huffman_codes_len_bin +
            k_dict_bin + count_dict_bin + split_coord_dict_bin  +
            all_k_bin + all_count_bin + all_split_coord_bin)


    print(f"当前图像的超过255坐标辅助信息长度为:{split_coord_huffman_codes_len}")
    print(A_index_tongji_dict)


    count_all_k_list = len(all_k_list)

    count_all_count_list = len(all_count_list)
    count_split_coord_list = len(all_coord_list)



    mean_k_len = np.round(k_huffman_codes_len / count_all_k_list, 4) if count_all_k_list else 0
    mean_k_count_len = np.round(count_huffman_codes_len / count_all_count_list, 4) if count_all_count_list else 0
    mean_split_coord_count_len = (
        np.round(split_coord_huffman_codes_len / count_split_coord_list, 4) if count_split_coord_list else 0
    )

    print(f"当前图像隐藏的轮数k占用比特平均值为:{mean_k_len}")
    print(f"当前图像隐藏超过255值占用比特平均值为:{mean_k_count_len}")
    print(f"当前图像隐藏超过255值坐标值占用比特平均值为:{mean_split_coord_count_len}")





    return total_auc_bin, all_k_list,total_auc_bin_no_index,new_index_bin


def reverse_region_auc_info(decrypt_info, remain_bin, h, w, d, pre_errors_B, B_new_err, B_new_index, B_remaining_info,
                            B_hide_mark_dict, all_B_k_list):
    index = 0

    k_dict_bin_len_bin = decrypt_info[index:index + 20]
    count_dict_bin_len_bin = decrypt_info[index + 20:index + 40]
    split_coord_dict_bin_len_bin = decrypt_info[index + 40:index + 60]
    new_index_dict_bin_len_bin = decrypt_info[index + 60:index + 80]
    index += 80

    k_dict_bin_len = bin2dec(k_dict_bin_len_bin)
    count_dict_bin_len = bin2dec(count_dict_bin_len_bin)
    split_coord_dict_bin_len = bin2dec(split_coord_dict_bin_len_bin)
    new_index_dict_bin_len = bin2dec(new_index_dict_bin_len_bin)

    k_huffman_codes_len_bin = decrypt_info[index:index + 20]
    count_huffman_codes_len_bin = decrypt_info[index + 20:index + 40]
    split_coord_huffman_codes_len_bin = decrypt_info[index + 40:index + 60]
    new_index_huffman_codes_len_bin = decrypt_info[index + 60:index + 80]
    index += 80

    k_huffman_codes_len = bin2dec(k_huffman_codes_len_bin)
    count_huffman_codes_len = bin2dec(count_huffman_codes_len_bin)
    split_coord_huffman_codes_len = bin2dec(split_coord_huffman_codes_len_bin)
    new_index_huffman_codes_len = bin2dec(new_index_huffman_codes_len_bin)

    k_dict_bin = decrypt_info[index:index + k_dict_bin_len]
    index += k_dict_bin_len
    count_dict_bin = decrypt_info[index:index + count_dict_bin_len]
    index += count_dict_bin_len
    split_coord_dict_bin = decrypt_info[index:index + split_coord_dict_bin_len]
    index += split_coord_dict_bin_len
    new_index_dict_bin = decrypt_info[index:index + new_index_dict_bin_len]
    index += new_index_dict_bin_len

    k_dict = bin2data(k_dict_bin,d,"k")
    count_dict = bin2data(count_dict_bin,d,"k_count")
    split_coord_dict = []
    if split_coord_huffman_codes_len != 0:
        split_coord_dict = bin2data(split_coord_dict_bin,d,"corrd")
    new_index_dict = bin2data(new_index_dict_bin,d,"index")

    k_dict_bin = decrypt_info[index:index + k_huffman_codes_len]
    index += k_huffman_codes_len
    count_dict_bin = decrypt_info[index:index + count_huffman_codes_len]
    index += count_huffman_codes_len

    split_coord_dict_bin = decrypt_info[index:index + split_coord_huffman_codes_len]
    index += split_coord_huffman_codes_len
    new_index_dict_bin = decrypt_info[index:index + new_index_huffman_codes_len]
    index += new_index_huffman_codes_len

    k_value = huffman_dict2data(k_dict, k_dict_bin)
    count_value = huffman_dict2data(count_dict, count_dict_bin)
    split_coord_value = []
    if split_coord_huffman_codes_len != 0:
        split_coord_value = huffman_dict2data(split_coord_dict, split_coord_dict_bin)
    new_index_value = huffman_dict2data(new_index_dict, new_index_dict_bin)

    index_value_shape = np.array(new_index_value).reshape((h, w))
    B_value_array = np.zeros_like(index_value_shape)
    tongji_count = 0

    for i in range(h // d):
        for j in range(w // d):
            temp_crop_index = index_value_shape[i * d:(i + 1) * d, j * d:(j + 1) * d]
            temp_block_value = np.zeros((d, d))

            for m in range(d):
                for n in range(d):
                    temp_index = temp_crop_index[m, n]
                    get_lens = max(7 - temp_index, 0)
                    temp_remain_list = remain_bin[tongji_count:tongji_count + get_lens]

                    if temp_index == 8:
                        temp_block_value[m, n] = 0
                    else:
                        temp_remain_str = ''.join(map(str, temp_remain_list))
                        all_value_bin = "1" + temp_remain_str
                        temp_value = bin2dec(all_value_bin)
                        temp_block_value[m, n] = temp_value

                    tongji_count += get_lens

            B_value_array[i * d:(i + 1) * d, j * d:(j + 1) * d] = temp_block_value

    B_value = B_value_array.copy()
    ori_value = np.zeros_like(B_value)
    count_value_mark = 0
    count_coord_mark = 0
    total_hide_data_list = []

    k_value_array = np.array(k_value).reshape((h // d, w // d))

    print(f"当前图像解密后超过255所有坐标点为{count_value}")





    for i in range(h // d):
        for j in range(w // d):
            cankao_dict = B_hide_mark_dict[str((i, j))]
            temp_k_value = k_value_array[i, j]
            crop_value = B_value[i * d:(i + 1) * d, j * d:(j + 1) * d]

            temp_count_value = count_value[count_value_mark:count_value_mark + temp_k_value]
            temp_coord_count = sum(temp_count_value)

            temp_coord_value = []


            crop_corrd_value = split_coord_value[count_coord_mark:count_coord_mark + temp_coord_count]

            kkk_count = 0
            for kkk in temp_count_value:
                if kkk == 0:
                    pass
                else:
                    kkk_value = crop_corrd_value[kkk_count:kkk_count + kkk]
                    # kkk_sum_value = [kkk_value[0]] + [a + b for a, b in zip(kkk_value, kkk_value[1:])]
                    kkk_sum_value = np.cumsum(kkk_value)
                    temp_coord_value.extend(kkk_sum_value)
                    kkk_count += kkk



            temp_coord_value_reverse = list(reversed(temp_coord_value))
            singel_mark = 0
            temp_block_hide_str = []

            for k in range(len(temp_count_value) - 1, -1, -1):
                temp_k = temp_count_value[k]

                temp_over_reshap_256 = np.zeros_like(crop_value).flatten()
                for t in range(temp_k):
                    corrd_index = temp_coord_value_reverse[singel_mark :(singel_mark + 1)]

                    if corrd_index is not None:
                        # if corrd_index[0] >63:
                        #     print("------------")
                        temp_over_reshap_256[corrd_index] = 256

                        singel_mark += 1

                temp_over_dd_256 = temp_over_reshap_256.reshape(d,d)


                crop_value = crop_value + temp_over_dd_256
                temp_hide_info = (crop_value % 2).astype(int)
                hide_str_list = temp_hide_info.flatten().tolist()
                temp_block_hide_str = hide_str_list + temp_block_hide_str
                crop_value = (crop_value - temp_hide_info) / 2

            total_hide_data_list.extend(temp_block_hide_str)

            ori_value[i * d:(i + 1) * d, j * d:(j + 1) * d] = crop_value


            count_coord_mark += temp_coord_count
            count_value_mark += temp_k_value

    return ori_value, total_hide_data_list