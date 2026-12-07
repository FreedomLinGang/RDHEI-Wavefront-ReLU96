"""与原 NZ-MSB 比特流一致的加速实现。

差值扩展、符号折叠和 8 比特打包都改成数组运算。
Huffman 码表仍走原来的 get_region_auc_info，输出的含密图逐字节相同。
"""
import contextlib
import io
import random
from collections import defaultdict

import numpy as np

from hide_utils import get_first_index
from get_region_auc_info import (
    bin2dec, bin2data, dec2bin_fixed_length, get_region_auc_info,
)
from first_over_256 import (
    get_first_over_256_info, get_img_gradient_dec2bin, first_dec2bin,
    get_first_over_256_bin2dec,
)

_IDX = np.empty(256, np.int16)
_REM = [''] * 256
for _v in range(256):
    _i, _s = get_first_index(_v)
    _IDX[_v] = _i
    _REM[_v] = _s
del _v, _i, _s

_BIT_W = np.array([128, 64, 32, 16, 8, 4, 2, 1], dtype=np.uint16)


def _quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def fold_errors(image, pred_u8):
    """符号折叠。整数误差在 float64 里可精确表示，扫描顺序与原双重循环一致。"""
    I = np.asarray(image, np.float64)
    pe = np.asarray(pred_u8, np.float64).copy()
    pe[0, 1:] = I[0, :-1]
    pe[1:, 0] = I[:-1, 0]
    pe[0, 0] = I[0, 0]
    err = I - pe
    folded = np.where(err > 0, err * 2, np.where(err < 0, err * -2 - 1, 0.0))
    over = folded > 255
    folded = folded.copy()
    folded[over] -= 256
    ys, xs = np.nonzero(over)
    coords = [[int(y), int(x)] for y, x in zip(ys.tolist(), xs.tolist())]
    return folded, coords


def _diffs(loc):
    loc = np.asarray(loc).reshape(-1)
    out = np.empty(loc.size, dtype=np.int64)
    out[0] = int(loc[0])
    if loc.size > 1:
        out[1:] = np.diff(loc)
    return out.tolist()


def block_hide_fast(prediction_errors, d, yuzhi, auc_info_mark):
    """分块差值扩展。秘密比特的消耗顺序与原来的逐块逐轮循环一致。"""
    height, width = prediction_errors.shape
    length = height * width * 8
    extra = np.random.randint(0, 2, size=length)
    if auc_info_mark is None:
        secret = extra
    else:
        head = np.frombuffer(auc_info_mark.encode('ascii'), dtype=np.uint8) - np.uint8(48)
        secret = np.concatenate((head, extra))

    blocks_h = height // d
    blocks_w = width // d
    src = np.asarray(prediction_errors, np.float64)
    err_out = np.empty((height, width), np.float64)
    idx_out = np.empty((height, width), np.float64)
    mark = {}
    stats = defaultdict(int)
    values = []
    cursor = 0
    span = d * d

    for i in range(blocks_h):
        rs = i * d
        for j in range(blocks_w):
            cs = j * d
            img = src[rs:rs + d, cs:cs + d].copy()
            done = 0
            rounds = []
            for k in range(8):
                bits = secret[cursor:cursor + span].reshape(d, d)
                trial = img * 2 + bits
                over = trial > 255
                n_over = int(over.sum())
                if n_over > yuzhi:
                    break
                cursor += span
                if n_over:
                    trial = trial.copy()
                    trial[over] -= 256
                    rounds.append((n_over, _diffs(np.flatnonzero(over))))
                else:
                    rounds.append((0, None))
                img = trial
                done = k + 1
            err_out[rs:rs + d, cs:cs + d] = img
            flat = np.ascontiguousarray(img, dtype=np.int32).reshape(-1)
            ind = _IDX[flat]
            idx_out[rs:rs + d, cs:cs + d] = ind.reshape(d, d)
            values.append(flat)
            info = {'k': done}
            for r, (cnt, diff) in enumerate(rounds):
                info[r] = cnt
                if cnt:
                    info[str(r)] = diff
            mark[str((i, j))] = info

    flat_idx = idx_out.astype(np.int32).reshape(-1)
    counts = np.bincount(flat_idx, minlength=9)
    first = []
    for sym in range(9):
        hit = np.flatnonzero(flat_idx == sym)
        if hit.size:
            first.append((int(hit[0]), sym, int(counts[sym])))
    for _pos, sym, cnt in sorted(first):
        stats[sym] = cnt
    joined = ''.join(_REM[v] for v in np.concatenate(values).tolist())
    return err_out, idx_out, mark, stats, cursor, joined, ''


def pack_image(bitstr, extra, height, width):
    """每 8 比特按高位在前装成一个像素。不生成后面不用的异或图。"""
    head = np.frombuffer(bitstr.encode('ascii'), dtype=np.uint8) - np.uint8(48)
    tail = np.asarray(extra, dtype=np.uint8).reshape(-1)
    bits = np.empty(head.size + tail.size, dtype=np.uint8)
    bits[:head.size] = head
    bits[head.size:] = tail
    pix = (bits.reshape(-1, 8).astype(np.uint16) * _BIT_W).sum(axis=1, dtype=np.uint16)
    return pix.astype(np.uint8).reshape(height, width)


def embed_fast(image_u8, pred_u8, d=16, yuzhi=33, seed=40):
    random.seed(seed)
    np.random.seed(seed)
    image = np.asarray(image_u8, np.float32)
    pred_u8 = np.asarray(pred_u8, np.uint8)
    height, width = image.shape
    first_pix_bin = first_dec2bin(int(image[0, 0]), 8)
    folded, over_coords = fold_errors(image, pred_u8)
    over_bin = get_first_over_256_info(over_coords)
    gf_str = get_img_gradient_dec2bin([25, 25, 25, 25], 0)
    crop = height // 8
    upper, lower = folded[:crop], folded[crop:]
    _ae, a_index, a_mark, a_stats, a_hide, a_rem, _ab = block_hide_fast(
        upper, d, yuzhi, None)
    a_auc, _, _, _ = _quiet(get_region_auc_info, a_stats, a_index, a_mark, d)
    total_a = dec2bin_fixed_length(len(a_auc), 22) + a_auc + a_rem
    need_a = (gf_str + first_pix_bin + over_bin
              + dec2bin_fixed_length(len(total_a), 22) + total_a)
    _be, b_index, b_mark, b_stats, b_hide, b_rem, _bb = block_hide_fast(
        lower, d, yuzhi, need_a)
    b_auc, _, _, _ = _quiet(get_region_auc_info, b_stats, b_index, b_mark, d)
    total_b = dec2bin_fixed_length(len(b_auc), 22) + b_auc + b_rem
    need_b = dec2bin_fixed_length(len(total_b), 22) + total_b
    extra_len = height * width * 8 - len(need_b)
    extra = np.random.randint(0, 2, extra_len)
    stego = pack_image(need_b, extra, height, width)
    bpp = (height * width * 8 - len(total_a) - len(total_b) + a_hide + b_hide) / (height * width)
    return stego, extra.tolist(), float(bpp)


def image_bits(img):
    """uint8 图像展开成高位在前的比特，与 img2bin 的顺序一致。"""
    return np.unpackbits(np.asarray(img, np.uint8).reshape(-1)).tolist()


def huff_decode(sym_to_code, data):
    if isinstance(data, list):
        data = ''.join(map(str, data))
    if not data:
        return []
    root = {}
    for sym, code in sym_to_code.items():
        node = root
        for ch in code:
            nxt = node.get(ch)
            if nxt is None:
                nxt = {}
                node[ch] = nxt
            node = nxt
        node['v'] = sym
    out = []
    node = root
    for ch in data:
        node = node[ch]
        if 'v' in node:
            out.append(node['v'])
            node = root
    return out


def expand_nz(index_map, remain, d):
    """剩余比特按块优先排列，下标按图像行优先排列。"""
    height, width = index_map.shape
    blocks_h, blocks_w = height // d, width // d
    ordered = (np.asarray(index_map, np.int32)
               .reshape(blocks_h, d, blocks_w, d)
               .transpose(0, 2, 1, 3)
               .reshape(-1))
    values = _nz_values(ordered, remain)
    return (values.reshape(blocks_h, blocks_w, d, d)
            .transpose(0, 2, 1, 3)
            .reshape(height, width))


def _nz_values(index_map, remain):
    """由非零最高位下标和剩余比特恢复 0–255 的扩展后数值。"""
    flat = np.asarray(index_map, np.int32).reshape(-1)
    width = np.maximum(7 - flat, 0)
    width[flat >= 8] = 0
    total = int(width.sum())
    values = np.zeros(flat.size, np.int32)
    active = flat < 8
    values[active] = np.left_shift(1, width[active])
    if total == 0:
        return values
    bits = np.asarray(remain[:total], np.int32)
    pixel = np.repeat(np.arange(flat.size, dtype=np.int32), width)
    ends = np.cumsum(width, dtype=np.int32)
    rank = np.arange(total, dtype=np.int32) - np.repeat(ends - width, width)
    shift = np.repeat(width, width) - 1 - rank
    contrib = bits << shift
    np.add.at(values, pixel, contrib)
    return values


def reverse_region_fast(decrypt_info, remain_bin, h, w, d):
    """从区域码流恢复折叠误差，并取出该区域嵌进去的比特。"""
    if isinstance(decrypt_info, list):
        decrypt_info = ''.join(map(str, decrypt_info))
    if isinstance(remain_bin, list):
        remain = np.asarray(remain_bin, dtype=np.uint8)
    else:
        remain = np.frombuffer(str(remain_bin).encode('ascii'), dtype=np.uint8) - np.uint8(48)

    p = 0
    lens = [bin2dec(decrypt_info[p + 20 * i:p + 20 * (i + 1)]) for i in range(4)]
    p += 80
    code_lens = [bin2dec(decrypt_info[p + 20 * i:p + 20 * (i + 1)]) for i in range(4)]
    p += 80
    dict_bits = []
    for n in lens:
        dict_bits.append(decrypt_info[p:p + n])
        p += n
    k_dict = bin2data(dict_bits[0], d, 'k')
    count_dict = bin2data(dict_bits[1], d, 'k_count')
    coord_dict = {}
    if code_lens[2] != 0:
        coord_dict = bin2data(dict_bits[2], d, 'corrd')
    index_dict = bin2data(dict_bits[3], d, 'index')
    payloads = []
    for n in code_lens:
        payloads.append(decrypt_info[p:p + n])
        p += n

    k_value = huff_decode(k_dict, payloads[0])
    count_value = huff_decode(count_dict, payloads[1])
    coord_value = huff_decode(coord_dict, payloads[2]) if code_lens[2] else []
    index_value = huff_decode(index_dict, payloads[3])

    index_map = np.asarray(index_value, np.int32).reshape(h, w)
    stored = expand_nz(index_map, remain, d)
    k_map = np.asarray(k_value, np.int32).reshape(h // d, w // d)
    coord_arr = np.asarray(coord_value, np.int32) if coord_value else np.empty(0, np.int32)
    count_arr = np.asarray(count_value, np.int32) if count_value else np.empty(0, np.int32)

    ori = np.zeros((h, w), np.float64)
    payload = []
    count_at = 0
    coord_at = 0
    blocks_h = h // d
    blocks_w = w // d
    for i in range(blocks_h):
        for j in range(blocks_w):
            k = int(k_map[i, j])
            counts = count_arr[count_at:count_at + k]
            count_at += k
            rounds = []
            for cnt in counts.tolist():
                if cnt == 0:
                    rounds.append(np.empty(0, np.int32))
                    continue
                diffs = coord_arr[coord_at:coord_at + cnt]
                coord_at += cnt
                rounds.append(np.cumsum(diffs).astype(np.int32))
            rs, cs = i * d, j * d
            crop = stored[rs:rs + d, cs:cs + d].astype(np.float64, copy=True)
            peeled = []
            for positions in reversed(rounds):
                flat = crop.reshape(-1)
                if positions.size:
                    bumped = flat.copy()
                    bumped[positions] += 256
                    flat = bumped
                bit = np.mod(flat, 2)
                peeled.append(bit.astype(np.uint8))
                crop = ((flat - bit) / 2).reshape(d, d)
            for bit in reversed(peeled):
                payload.extend(bit.tolist())
            ori[rs:rs + d, cs:cs + d] = crop
    return ori, payload


def extract_fast(stego, d, height, width):
    """只从含密图取出折叠误差、首像素和载荷。"""
    bits = image_bits(stego)
    b_len = bin2dec(bits[:22])
    b_body = bits[22:22 + b_len]
    b_auc_len = bin2dec(b_body[:22])
    b_info = b_body[22:22 + b_auc_len]
    b_remain = b_body[22 + b_auc_len:]
    tail = bits[22 + b_len:]
    crop = height // 8
    lower, payload = reverse_region_fast(b_info, b_remain, height - crop, width, d)
    side = payload
    first = bin2dec(side[30:38])
    idx = 38
    over_mark = side[idx]
    idx += 1
    wrap = None
    if over_mark != 0:
        nwrap = bin2dec(side[idx:idx + 10])
        idx += 10
        wrap = get_first_over_256_bin2dec(side[idx:idx + nwrap * 18], nwrap)
        idx += nwrap * 18
    a_len = bin2dec(side[idx:idx + 22])
    idx += 22
    a_body = side[idx:idx + a_len]
    a_auc_len = bin2dec(a_body[:22])
    a_info = a_body[22:22 + a_auc_len]
    a_remain = a_body[22 + a_auc_len:]
    upper, _payload_a = reverse_region_fast(a_info, a_remain, crop, width, d)
    folded = np.rint(np.vstack((np.asarray(upper), np.asarray(lower)))).astype(np.int32)
    if wrap is not None:
        for r, c in wrap:
            folded[int(r), int(c)] += 256
    signed = np.empty_like(folded)
    even = (folded % 2) == 0
    signed[even] = folded[even] // 2
    signed[~even] = (folded[~even] + 1) // np.int32(-2)
    return signed, tail, int(first)
