#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import re
import sys

def parse_args():
    parser = argparse.ArgumentParser(description='從訓練 log 中找出 3D AP 最佳的前三個 epoch')
    parser.add_argument(
        '--log_path', '-l',
        type=str, required=True,
        help='訓練輸出 log 檔的完整路徑（含檔名）'
    )
    return parser.parse_args()

def main():
    args = parse_args()
    logfile = args.log_path

    # 讀取 log 檔內容
    try:
        with open(logfile, "r", encoding="utf-8") as f:
            lines = f.readlines()
    except Exception as e:
        print(f"無法讀取檔案 {logfile}：{e}", file=sys.stderr)
        sys.exit(1)

    epoch_data = {}
    block_lines = []

    for line in lines:
        block_lines.append(line)
        # epoch_eval = re.search(r"Epoch\s+(\d+)\s+has been evaluated", line)
        epoch_eval = re.search(r"Epoch\s+(\d+)\s+(?:has been evaluated|evaluation done)", line)
        if epoch_eval:
            block_text = "".join(block_lines)
            epoch = int(epoch_eval.group(1))

            # Car AP_R40 3d 三個值
            m_car_3d = re.search(
                r"Car AP_R40@0\.70, 0\.70, 0\.70:.*?3d\s+AP:([\d\.]+),\s*([\d\.]+),\s*([\d\.]+)",
                block_text, re.DOTALL
            )
            # Pedestrian AP_R40 3d 三個值
            m_ped_3d = re.search(
                r"Pedestrian AP_R40@0\.50, 0\.50, 0\.50:.*?3d\s+AP:([\d\.]+),\s*([\d\.]+),\s*([\d\.]+)",
                block_text, re.DOTALL
            )
            # Cyclist AP_R40 3d 三個值
            m_cyc_3d = re.search(
                r"Cyclist AP_R40@0\.50, 0\.50, 0\.50:.*?3d\s+AP:([\d\.]+),\s*([\d\.]+),\s*([\d\.]+)",
                block_text, re.DOTALL
            )

            if m_car_3d and m_ped_3d and m_cyc_3d:
                car_3d_vals = [float(m_car_3d.group(i)) for i in range(1, 4)]
                ped_3d_vals = [float(m_ped_3d.group(i)) for i in range(1, 4)]
                cyc_3d_vals = [float(m_cyc_3d.group(i)) for i in range(1, 4)]

                # 計算 9 個 3d AP 的平均
                avg_3d_all9 = (sum(car_3d_vals) + sum(ped_3d_vals) + sum(cyc_3d_vals)) / 9.0

                epoch_data[epoch] = {
                    "car_3d_list": car_3d_vals,
                    "ped_3d_list": ped_3d_vals,
                    "cyc_3d_list": cyc_3d_vals,
                    "avg_3d_all9": avg_3d_all9
                }

            block_lines = []

    if not epoch_data:
        print("找不到符合條件的 epoch 資料。")
    else:
        # 依 avg_3d_all9 排序，取前三名
        top3 = sorted(epoch_data.items(), key=lambda x: x[1]["avg_3d_all9"], reverse=True)[:3]

        for rank, (epoch, info) in enumerate(top3, start=1):
            car = info['car_3d_list']
            ped = info['ped_3d_list']
            cyc = info['cyc_3d_list']
            avg = info['avg_3d_all9']
            print(f"第 {rank} 名 Epoch：{epoch}")
            print(f"  3d AP 值列表:")
            print(f"    Car AP   : {info['car_3d_list']}")
            print(f"    Pedestrian AP: {info['ped_3d_list']}")
            print(f"    Cyclist AP   : {info['cyc_3d_list']}")
            print(f"  9 個數值平均: {info['avg_3d_all9']:.4f}")
            print("-" * 40)
            # 加入適合 Word 表格複製的輸出
            word_row = ["Ours"] + car + ped + cyc + [avg]
            word_row_str = '\t'.join(f"{v:.2f}" if isinstance(v, float) else v for v in word_row)
            print("[Word 輸出格式]")
            print(word_row_str)

if __name__ == '__main__':
    main()
