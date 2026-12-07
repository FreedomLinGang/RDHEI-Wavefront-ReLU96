import os
import cv2
import numpy as np
from img_predict_new import *
from block_hide_info import *
from get_region_auc_info import *
import random
from first_over_256 import *



def process_image(image_path, yuzhi, d, save_base_path, angle,predict_base_path):
    random.seed(40)
    np.random.seed(40)

    filename = os.path.basename(image_path)
    img_names = filename.split('.')
    img_name = img_names[0].split("_")[-1]

    # 读取图像
    ori_image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if ori_image is None:
        return None

    image = ori_image.astype(np.float32)
    image_first_pix = int(image[0, 0])
    image_first_pix_bin = first_dec2bin(image_first_pix, 8)

    height, width = image.shape

    # 预测
    predict_img_path = os.path.join(predict_base_path,img_names[0]+"_pred."+img_names[-1])
    predict_ori = cv2.imread(predict_img_path)
    predict_img = cv2.cvtColor(predict_ori, cv2.COLOR_BGR2GRAY)

    prediction_errors, total_err_index, first_over_256_coords, predicted,gf = img_pixel_predict_new(image,predict_img)
    fisrt_over_256_bin = get_first_over_256_info(first_over_256_coords)




    # print("encode over_256 count:", len(first_over_256_coords))
    # print("encode sample coords:", first_over_256_coords[:10])

    gf_str = get_img_gradient_dec2bin(gf, angle)

    # 分割图像
    crop_mark = height // 8
    pre_errors_A = prediction_errors[:crop_mark, :]
    pre_errors_B = prediction_errors[crop_mark:, :]

    h_A, w_A = pre_errors_A.shape
    h_B, w_B = pre_errors_B.shape

    # 处理A区域
    auc_info_mark = None
    A_new_err, A_new_index, A_hide_mark_dict, A_index_tongji_dict, A_hide_len, A_remaining_info, A_hide_infor_str = block_hide_info(
        pre_errors_A, d, yuzhi, auc_info_mark)

    total_A_auc_bin, all_A_k_list, dict_A_bin, dict_A_bin_len = get_region_auc_info(A_index_tongji_dict, A_new_index, A_hide_mark_dict, d)
    total_all_A_bin = total_A_auc_bin + A_remaining_info
    total_A_auc_len = len(total_A_auc_bin)
    total_A_auc_len_bin = dec2bin_fixed_length(total_A_auc_len, 22)
    total_all_A_bin = total_A_auc_len_bin + total_all_A_bin
    total_A_remain_len = len(A_remaining_info)
    total_all_A_len = len(total_all_A_bin)
    totall_all_A_len_bin = dec2bin_fixed_length(total_all_A_len, 22)
    all_need_A_bin = gf_str+image_first_pix_bin + fisrt_over_256_bin + totall_all_A_len_bin + total_all_A_bin

    # 处理B区域
    all_need__A_info_len = len(all_need_A_bin)
    B_new_err, B_new_index, B_hide_mark_dict, B_index_tongji_dict, B_hide_len, B_remaining_info, B_hide_infor_str = block_hide_info(
        pre_errors_B, d, yuzhi, all_need_A_bin)

    total_B_auc_bin, all_B_k_list, dict_B_bin, dict_B_bin_len = get_region_auc_info(B_index_tongji_dict, B_new_index, B_hide_mark_dict, d)
    total_all_B_bin = total_B_auc_bin + B_remaining_info
    total_B_auc_len = len(total_B_auc_bin)
    total_B_auc_len_bin = dec2bin_fixed_length(total_B_auc_len, 22)
    total_all_B_bin = total_B_auc_len_bin + total_all_B_bin
    total_B_remain_len = len(B_remaining_info)
    total_all_B_len = len(total_all_B_bin)
    totall_all_B_len_bin = dec2bin_fixed_length(total_all_B_len, 22)
    all_need_info = totall_all_B_len_bin + total_all_B_bin
    all_need_info_len = len(all_need_info)

    # 嵌入额外信息
    extra_info_len = height * width * 8 - all_need_info_len
    extra_secret_info = np.random.randint(0, 2, extra_info_len).tolist()
    all_need_bin_list = [int(bit) for bit in all_need_info]
    all_hide_info_list = all_need_bin_list + extra_secret_info

    # 生成隐藏图像
    hide_screte_img, encrypt_hide_screte_img = bin2img(all_hide_info_list, height, width)

    # 保存图像
    hide_name = img_names[0] + "_hide." + img_names[-1]
    hide_img_path = os.path.join(save_base_path, hide_name)
    # cv2.imwrite(hide_img_path, hide_screte_img.astype(np.uint8))

    encrypt_hide_name = img_names[0] + "_hide_encryp." + img_names[-1]
    encrypt_hide_img_path = os.path.join(save_base_path, encrypt_hide_name)
    # cv2.imwrite(encrypt_hide_img_path, encrypt_hide_screte_img.astype(np.uint8))

    # 解密过程
    decrypt_img_list = img2bin(hide_screte_img)
    decrypt_auc_info_len_bin = decrypt_img_list[:22]
    decrypt_auc_info_len = bin2dec(decrypt_auc_info_len_bin)
    decrypt_B_auc_bin = decrypt_img_list[22:22 + decrypt_auc_info_len]
    decrypt_B_auc_len_bin = decrypt_B_auc_bin[:22]
    decrypt_B_auc_len = bin2dec(decrypt_B_auc_len_bin)
    decrypt_B_info = decrypt_B_auc_bin[22:22 + decrypt_B_auc_len]
    decrypt_B_remain_info_bin = decrypt_B_auc_bin[22 + decrypt_B_auc_len:]

    decrypt_all_infor = decrypt_img_list[22 + decrypt_auc_info_len:]


    # 这是二阶段还可以隐藏的信息长度。
    # fiall_remain_all_bool = extra_secret_info ==  decrypt_all_infor

    # 恢复B区域
    B_ori_err, B_hide_data_list = reverse_region_auc_info(
        decrypt_B_info, decrypt_B_remain_info_bin, h_B, w_B, d,
        pre_errors_B, B_new_err, B_new_index, B_remaining_info,
        B_hide_mark_dict, all_B_k_list)

    # 恢复A区域
    A_decrypt_data_list = B_hide_data_list.copy()
    # 首先得到秘密信息前30位，前两位位角度信息，后28位位四个角度的梯度信息
    A_decrypt_gf_bin = A_decrypt_data_list[:30]
    A_decrypt_first_pix_bin = A_decrypt_data_list[30:38]
    A_decrypt_first_pix = bin2dec(A_decrypt_first_pix_bin)
    A_decrypt_index = 38
    # 在得到图像的预测差值之后，有正有负，乘以2之后，超过255的部分标记，如果为0，没有超过255的，如果为1，则有超过255的
    A_decrypt_over_256_mark = B_hide_data_list[A_decrypt_index]
    A_decrypt_index += 1

    first_over_256_coord = None
    if A_decrypt_over_256_mark != 0:
        A_decrypt_over_256_len_bin = B_hide_data_list[A_decrypt_index:A_decrypt_index + 10]
        A_decrypt_index += 10
        A_decrypt_over_256_len = bin2dec(A_decrypt_over_256_len_bin)
        A_decrypt_over_corrd_len = A_decrypt_over_256_len * 18
        A_decrypt_over_corrd_bin = B_hide_data_list[A_decrypt_index:A_decrypt_index + A_decrypt_over_corrd_len]
        first_over_256_coord = get_first_over_256_bin2dec(A_decrypt_over_corrd_bin, A_decrypt_over_256_len)
        A_decrypt_index += A_decrypt_over_corrd_len



    remove_init_auc_info = A_decrypt_data_list[A_decrypt_index:]
    A_decrypt_auc_info_len_bin = remove_init_auc_info[:22]
    A_decrypt_auc_info_len = bin2dec(A_decrypt_auc_info_len_bin)
    A_decrypt_index += 22
    decrypt_A_auc_bin = A_decrypt_data_list[A_decrypt_index:A_decrypt_index + A_decrypt_auc_info_len]
    decrypt_A_auc_len_bin = decrypt_A_auc_bin[:22]
    decrypt_A_auc_len = bin2dec(decrypt_A_auc_len_bin)
    decrypt_A_info = decrypt_A_auc_bin[22:22 + decrypt_A_auc_len]
    decrypt_A_remain_info_bin = decrypt_A_auc_bin[22 + decrypt_A_auc_len:]

    # B区隐藏的信息长度，去除A区的信息长度
    fiall_decrypt_B_info = A_decrypt_data_list[A_decrypt_index + A_decrypt_auc_info_len:]
    B_hide_infor_data = list(map(int, B_hide_infor_str))
    fiall_hide_B_data = B_hide_infor_data[A_decrypt_index + A_decrypt_auc_info_len:]

    # fiall_decrypt_B_infor_bool =  fiall_encrypt_B_data == fiall_decrypt_B_info


    # 恢复A区域
    A_ori_err, A_decrypt_data_list = reverse_region_auc_info(
        decrypt_A_info, decrypt_A_remain_info_bin, h_A, w_A, d,
        pre_errors_A, A_new_err, A_new_index, A_remaining_info,
        A_hide_mark_dict, all_A_k_list)

    A_hide_infor_data = list(map(int, A_hide_infor_str))
    # 判断A区提取信息与隐藏的信息是否匹配
    # fiall_decrypt_A_infor_bool = A_hide_data_list ==  A_hide_infor_list


    # 合并图像
    all_A_B_err_img = np.vstack((A_ori_err, B_ori_err))

    if first_over_256_coord is not None:
        for coord in first_over_256_coord:
            over_row, over_col = coord
            all_A_B_err_img[over_row, over_col] += 256



    # 严格按照图像隐藏的图像四个方向梯度权重，得到预测图像。
    # 首先得到图像四个方向梯度权重
    # recover_gf, recover_angel = get_img_gradient_bin2dec(A_decrypt_gf_bin)
    # reverse_predicted = img_pixel_predict_reverse_new(all_A_B_err_img,A_decrypt_first_pix,recover_gf)


    # err_sum = np.sum(err_predict==False)

    # for i in range(height):
    #     for j in range(width):
    #         temp_pl = prediction_errors[i,j]
    #         temp_pk = all_A_B_err_img[i,j]
    #         err_predict =   temp_pl-temp_pk
    #         if err_predict != 0:
    #             print(f"恢复差值为:{temp_pk},实际差值为:{temp_pl}")

    # 为了节省时间，就直接用第一次预测的结果来恢复原始图像
    ori_recover_img = recover_img(all_A_B_err_img, predicted)
    recover_name = img_names[0] + "_recover." + img_names[-1]
    recover_img_path = os.path.join(save_base_path, recover_name)
    # cv2.imwrite(recover_img_path, ori_recover_img.astype(np.uint8))


    # 如果将前面为了提高像素预测准确性，将图像旋转一定角度，现在如果需要完全复原，则需要将获得的图像逆旋转回最原始图像的角度
    # recover_angle_ori_img = revover_rotate_image(ori_recover_img, recover_angel)




    # 计算嵌入率
    hide_able_len = height * width * 8 - total_all_A_len - total_all_B_len + A_hide_len + B_hide_len
    embedding_rate = round(hide_able_len / (height * width), 4)



    fiall_total_hide_data = fiall_hide_B_data + A_hide_infor_data + extra_secret_info

    fiall_total_hide_data = fiall_decrypt_B_info+A_decrypt_data_list + decrypt_all_infor

    # 验证结果
    # bool_img = ori_recover_img == image
    if np.array_equal(ori_recover_img, image):
        print(f"图像: {filename}完全恢复正确")
    else:
        print(f"图像: {filename}恢复有错误")


    if fiall_total_hide_data == fiall_total_hide_data:
        print(f"图像: {filename}秘密信息恢复完全正确")
    else:
        print(f"图像: {filename}秘密信息恢复有错误")

    print("---------------------------------------------")
    return embedding_rate