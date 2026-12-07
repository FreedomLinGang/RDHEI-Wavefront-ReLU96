import numpy as np


def bin2img(all_bins, height, width):
    encrypt_len = height * width * 8
    encrypt_list = np.random.randint(0, 2, encrypt_len)
    encrypt_all_bins = np.bitwise_xor(all_bins, encrypt_list)

    # 使用向量化操作提高性能
    values = []
    encrypt_values = []

    for i in range(0, len(all_bins), 8):
        byte_bits = all_bins[i:i + 8]
        byte_str = ''.join(map(str, byte_bits))
        values.append(int(byte_str, 2))

        encrypt_byte_bits = encrypt_all_bins[i:i + 8]
        encrypt_byte_str = ''.join(map(str, encrypt_byte_bits))
        encrypt_values.append(int(encrypt_byte_str, 2))

    hide_screte_img = np.array(values, dtype=np.uint8).reshape(height, width)
    encrypt_hide_screte_img = np.array(encrypt_values, dtype=np.uint8).reshape(height, width)

    return hide_screte_img, encrypt_hide_screte_img


def img2bin(img):
    flattened = img.flatten()
    bin_list = []

    for pixel in flattened:
        binary = bin(pixel)[2:].zfill(8)
        bin_list.extend([int(bit) for bit in binary])

    return bin_list


def get_first_index(err_value):
    binary = bin(int(err_value))[2:].zfill(8)

    for i, bit in enumerate(binary):
        if bit != '0' and i < 7:
            first_non_zero = i
            temp_remain_str = binary[first_non_zero + 1:]
            return first_non_zero, temp_remain_str
        elif i == 7:
            if bit == '0':
                return 8, ''
            else:
                return 7, binary[8:] if len(binary) > 8 else ''

    return 8, ''