# main_new.py —— 修正版（无 verbose 参数调用）
import os
import multiprocessing as mp
from functools import partial
from natsort import natsorted
from process_image import process_image

def _process_single_image(args, yuzhi, d, save_base_path, predict_base_path):
    """子进程函数：输入 (image_path, angle)，输出 (filename, angle, rate)"""
    image_path, angle = args
    filename = os.path.basename(image_path)
    rate = process_image(image_path, yuzhi, d, save_base_path, angle, predict_base_path)
    return filename, angle, rate

def process_folder(
    folder_path,
    processes=None,
    chunksize=16,
    angles=None,
    # predict_ori_path='D:/datasets/paper2/pred_img/BOWS2OrigEp3_test_results'
    predict_ori_path='D:/datasets/paper2/pred_img/BOSSbase_1.01_test_results'
    # predict_ori_path='D:/datasets/paper2/pred_img/test_12_results'
    # predict_ori_path='D:/datasets/paper2/pred_img/UCID_test_results'
):
    """并行批量处理主函数（兼容原逻辑）"""
    if angles is None:
        angles = [0]  # 可改为 [0, 90, 180, 270] 跑四方向

    supported_formats = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.pgm')
    save_base_path = './result_img/save_imgs'
    os.makedirs(save_base_path, exist_ok=True)

    img_name_list = [f for f in os.listdir(folder_path) if f.lower().endswith(supported_formats)]
    img_name_list = natsorted(img_name_list)
    image_paths = [os.path.join(folder_path, n) for n in img_name_list]

    result_file = os.path.join(save_base_path, "rotation_results.txt")
    with open(result_file, "w", encoding="utf-8") as f:
        f.write("Image Name, 0°\n")

    for yuzhi in range(35, 36,1):
        print(f"[INFO] threshold(yuzhi)={yuzhi}")
        name_to_rates = {name: {} for name in img_name_list}

        args_all = [(p, a) for p in image_paths for a in angles]
        processes_use = max(1, mp.cpu_count() - 1) if processes is None else int(processes)

        worker = partial(
            _process_single_image,
            yuzhi=yuzhi,
            d=16,
            save_base_path=save_base_path,
            predict_base_path=predict_ori_path
        )

        # ✅ 一次性进程池处理所有任务
        with mp.Pool(processes=processes_use) as pool:
            for filename, angle, rate in pool.imap_unordered(worker, args_all, chunksize=chunksize):
                if rate is not None:
                    name_to_rates[filename][angle] = rate

        # 写出结果（与原格式完全一致）
        with open(result_file, "a", encoding="utf-8") as f:
            f.write(f"当前阈值为: {yuzhi}\n")

            for img_name in img_name_list:
                print(f"当前图像名称为:{img_name}")
                rates = name_to_rates.get(img_name, {})
                max_rate = max(rates.values()) if rates else 0.0
                f.write(
                    f"{img_name}, {rates.get(0, 0):.4f}\n"
                )


            # for img_name in img_name_list:
            #     print(f"当前图像名称为:{img_name}")
            #     rates = name_to_rates.get(img_name, {})
            #     max_rate = max(rates.values()) if rates else 0.0
            #     f.write(
            #         f"{img_name}, {rates.get(0, 0):.4f}, {rates.get(90, 0):.4f}, "
            #         f"{rates.get(180, 0):.4f}, {rates.get(270, 0):.4f}, {max_rate:.4f}\n"
            #     )

            # 计算平均值（保持原有格式）
            # denom = max(len(img_name_list), 1)
            # avg_0   = sum(name_to_rates[n].get(0,   0) for n in img_name_list) / denom
            # avg_90  = sum(name_to_rates[n].get(90,  0) for n in img_name_list) / denom
            # avg_180 = sum(name_to_rates[n].get(180, 0) for n in img_name_list) / denom
            # avg_270 = sum(name_to_rates[n].get(270, 0) for n in img_name_list) / denom
            # avg_max = sum((max(name_to_rates[n].values()) if name_to_rates[n] else 0.0)
            #               for n in img_name_list) / denom
            #
            # f.write("\nAverage Rates:\n")
            # f.write(f"0°: {avg_0:.4f}\n90°: {avg_90:.4f}\n180°: {avg_180:.4f}\n270°: {avg_270:.4f}\n")
            # f.write(f"Max: {avg_max:.4f}\n------------------------------------------\n")



            denom = max(len(img_name_list), 1)
            avg_0   = sum(name_to_rates[n].get(0,   0) for n in img_name_list) / denom


            # f.write("\nAverage Rates:\n")
            # f.write(f"0°: {avg_0:.4f}\n")
            f.write(f"Average Rates:: {avg_0:.4f}\n------------------------------------------\n")
        print(f"[DONE] yuzhi={yuzhi} processed. avg0={avg_0:.4f}")

    # 返回结果摘要
    return [(n, name_to_rates[n], (max(name_to_rates[n].values()) if name_to_rates[n] else 0.0))
            for n in img_name_list]

if __name__ == "__main__":
    # folder_path = "D:/datasets/BOWS2OrigEp3"
    folder_path = "D:/datasets/BOSSbase_1.01"
    # folder_path ="D:/datasets/imgs"
    # folder_path ="D:/datasets/UCID"
    results = process_folder(folder_path, processes=None, chunksize=16, angles=[0])

    print("\nSummary of Results:")
    print("Image Name, Rate")
    for img_name, rates, max_rate in results:
        print(f"{img_name}, {rates.get(0, 0):.4f}")

    # print("\nSummary of Results:")
    # print("Image Name, 0°, 90°, 180°, 270°, Max Rate")
    # for img_name, rates, max_rate in results:
    #     print(f"{img_name}, {rates.get(0, 0):.4f}, {rates.get(90, 0):.4f}, "
    #           f"{rates.get(180, 0):.4f}, {rates.get(270, 0):.4f}, {max_rate:.4f}")
