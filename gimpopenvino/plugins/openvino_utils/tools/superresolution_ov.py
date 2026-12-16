#!/usr/bin/env python3
# Copyright(C) 2022-2023 Intel Corporation
# SPDX - License - Identifier: Apache - 2.0

import json
import os
import sys
import concurrent.futures

sys.path.extend([os.path.join(os.path.dirname(os.path.realpath(__file__)), "openvino_common")])
sys.path.extend([os.path.join(os.path.dirname(os.path.realpath(__file__)), "..","tools")])


import cv2
from superes_run_ov import run
import torch
from gimpopenvino.plugins.openvino_utils.tools.tools_utils import get_weight_path
import traceback
import numpy as np

def get_sr(img,s, model_name="sr_1033", weight_path=None,device="CPU"):
    if weight_path is None:
        weight_path = get_weight_path()
    
    if "esrgan" in model_name:
        with concurrent.futures.ThreadPoolExecutor() as executor:
            out_thread = executor.submit(run, img, 
                                        os.path.join(weight_path, "superresolution-ov", "realesrgan-x4-fp16.xml"), 
                                        device, 
                                        model_name
                                        )
    
        out = out_thread.result()

        out = cv2.resize(out, (0, 0), fx=s / 4, fy=s / 4)
    elif model_name == "gigagan":
        from gigagan_run_ov import run as run_gigagan
        # Nothing reads this process's output, so there is no point reporting progress.
        out = run_gigagan(np.ascontiguousarray(img), weight_path, device, status=lambda *args: None)
        if s != 4:
            out = cv2.resize(out, (0, 0), fx=s / 4, fy=s / 4, interpolation=cv2.INTER_AREA)
    elif model_name == "edsr":
        b, g, r = cv2.split(np.array(img))
        channel_list = [b, g, r]
        output_list = []
        for img_c in channel_list:
            output = run(img_c, os.path.join(weight_path, "superresolution-ov", "edsr.xml"), device, model_name)
            output_list.append(output)
        out = cv2.merge([output_list[0], output_list[1], output_list[2]], 3)
        out = cv2.resize(out, (0, 0), fx=s / 2, fy=s / 2)

    elif model_name == "sr_1032":
        # 1032 upscales 4x (1033 upscales 3x), so it has its own weights and its own scale factor.
        out = run(img, os.path.join(weight_path, "superresolution-ov", "single-image-super-resolution-1032.xml"), device, model_name)
        out = cv2.resize(out, (0, 0), fx=s / 4, fy=s / 4)
    else:
        out = run(img, os.path.join(weight_path, "superresolution-ov", "single-image-super-resolution-1033.xml"), device, model_name)
        out = cv2.resize(out, (0, 0), fx=s / 3, fy=s / 3)
    return out


if __name__ == "__main__":
    weight_path = get_weight_path()
    with open(os.path.join(weight_path, "..", "gimp_openvino_run.json"), "r") as file:
        data_output = json.load(file)

    device = data_output["device_name"]
    s = data_output["scale"]
    model_name = data_output["model_name"]


    image = cv2.imread(os.path.join(weight_path, "..", "cache.png"))[:, :, ::-1]
    try:
        output = get_sr(image, s, model_name=model_name, weight_path=weight_path, device=device)
        cv2.imwrite(os.path.join(weight_path, "..", "cache.png"), output[:, :, ::-1])
        data_output["inference_status"] = "success"
        with open(os.path.join(weight_path, "..", "gimp_openvino_run.json"), "w") as file:
            json.dump(data_output, file)
        # Remove old temporary error files that were saved
        my_dir = os.path.join(weight_path, "..")
        for f_name in os.listdir(my_dir):
            if f_name.startswith("error_log"):
                os.remove(os.path.join(my_dir, f_name))
  
    except Exception as error:
        with open(os.path.join(weight_path, "..", "gimp_openvino_run.json"), "w") as file:
            json.dump({"inference_status": "failed"}, file)
        with open(os.path.join(weight_path, "..", "error_log.txt"), "w") as file:
            traceback.print_exception("DEBUG THE ERROR", file=file)
            # Uncoment below lines to debug
            #e_type, e_val, e_tb = sys.exc_info()
            #traceback.print_exception(e_type, e_val, e_tb, file=file)

