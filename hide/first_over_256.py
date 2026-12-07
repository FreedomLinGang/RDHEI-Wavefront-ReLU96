import numpy as np
import cv2

def first_bin2dec(binary_str):
    if isinstance(binary_str, list):
        temp_str = ''.join(map(str, binary_str))
        return int(temp_str, 2)
    else:
        return int(binary_str, 2)


def first_dec2bin(number, length):
    return f"{number:0{length}b}"


def get_first_over_256_info(first_over_256_coords):
    first_over_bin = ""
    len_over_count = len(first_over_256_coords)

    if len_over_count > 0:
        len_over_count_bin = first_dec2bin(len_over_count, 10)
        first_over_bin += '1' + len_over_count_bin

        # 使用列表推导式提高性能
        coord_bins = []
        for coord in first_over_256_coords:
            row, col = coord
            row_bin = first_dec2bin(row, 9)
            col_bin = first_dec2bin(col, 9)
            coord_bins.append(row_bin + col_bin)

        first_over_bin += ''.join(coord_bins)
    else:
        first_over_bin += '0'

    return first_over_bin


def get_first_over_256_bin2dec(bin_data, over_256_len):
    if isinstance(bin_data, list):
        bin_data = "".join(map(str, bin_data))

    temp_index = 0
    code_len = 9
    first_over_256_coord = []

    for i in range(over_256_len):
        row_bin = bin_data[temp_index:temp_index + code_len]
        temp_index += code_len
        col_bin = bin_data[temp_index:temp_index + code_len]
        temp_index += code_len

        row = first_bin2dec(row_bin)
        col = first_bin2dec(col_bin)
        first_over_256_coord.append([row, col])

    return first_over_256_coord




angles_bin_dict = {0:"00",90:"01",180:"10",270:"11"}
angles_angle_dict = {"00":0,"01":90,"10":180,"11":270}


def get_img_gradient_dec2bin(gf,angle):
    angle_str = angles_bin_dict[angle]
    gf_str = ''
    gf_str += angle_str

    for i in range(len(gf)):
        temp_v = gf[i]
        temp_v_bin = first_dec2bin(temp_v,7)
        gf_str += temp_v_bin

    return gf_str



def get_img_gradient_bin2dec(gf_bin):

    gf = []
    angel_bin_list = gf_bin[:2]
    angel_bin = f"{''.join(map(str, angel_bin_list))}"
    angel_dec = angles_angle_dict[angel_bin]
    remain_gf_list = gf_bin[2:]
    for i in range(4):
        temp_gf_list = remain_gf_list[i*7:(i+1)*7]
        binary_str = f"{''.join(map(str, temp_gf_list))}"
        temp_gf_value = first_bin2dec(binary_str)
        gf.append(temp_gf_value)
    return np.array(gf), angel_dec




def revover_rotate_image(image, angle):
    """旋转图像到指定角度"""
    if angle == 0:
        return image.copy()
    elif angle == 90:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)

    elif angle == 180:
        return cv2.rotate(image, cv2.ROTATE_180)
    elif angle == 270:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    else:
        raise ValueError("角度必须是0, 90, 180或270度")