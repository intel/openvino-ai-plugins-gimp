#!/usr/bin/env python3
# Copyright(C) 2022-2023 Intel Corporation
# SPDX - License - Identifier: Apache - 2.0

import os
import json
import sys
import socket
import cv2
import ast
import traceback
import logging as log
from pathlib import Path
import time 
import random
import torch
        
from PIL import Image
import numpy as np
import psutil
import threading
sys.path.extend([os.path.join(os.path.dirname(os.path.realpath(__file__)), "openvino_common")])
sys.path.extend([os.path.join(os.path.dirname(os.path.realpath(__file__)), "..","tools")])

from gimpopenvino.plugins.openvino_utils.tools.tools_utils import get_weight_path, SDOptionCache,config_path_dir
from gimpopenvino.plugins.openvino_utils.tools.genai_models import find_model
from gimpopenvino.plugins.openvino_utils.tools.openvino_common.models_ov.stable_diffusion_engine_genai import GenAIEngine
from gimpopenvino.install_utils import get_npu_architecture
import openvino as ov

from tools_utils import config_path_dir as fastsd_config_path_dir

from diffusers.schedulers import DDIMScheduler, LMSDiscreteScheduler, LCMScheduler, EulerDiscreteScheduler
from models_ov.stable_diffusion_engine import StableDiffusionEngineAdvanced, StableDiffusionEngine, LatentConsistencyEngine, StableDiffusionEngineReferenceOnly
from models_ov.stable_diffusion_engine_inpainting import StableDiffusionEngineInpainting
from models_ov.stable_diffusion_engine_inpainting_advanced import StableDiffusionEngineInpaintingAdvanced
from models_ov.controlnet_openpose import ControlNetOpenPose
from models_ov.controlnet_canny_edge import ControlNetCannyEdge
from models_ov.controlnet_scribble import ControlNetScribble, ControlNetScribbleAdvanced
from models_ov.controlnet_openpose_advanced import ControlNetOpenPoseAdvanced
from models_ov.controlnet_cannyedge_advanced import ControlNetCannyEdgeAdvanced

from models_ov import (
    stable_diffusion_engine,
    stable_diffusion_engine_inpainting,
    stable_diffusion_engine_inpainting_advanced,
    stable_diffusion_3,
    controlnet_openpose,
    controlnet_canny_edge,
    controlnet_scribble,
    controlnet_openpose_advanced,
    controlnet_cannyedge_advanced,
    stable_diffusion_engine_fastsd,
)

from models_ov.fastsd.model_config import ModelConfig

HOST = "127.0.0.1"  # Standard loopback interface address (localhost)
PORT = 65432  # Port to listen on (non-privileged ports are > 1023)

log.basicConfig(format='[ %(levelname)s ] %(message)s', level=log.DEBUG, stream=sys.stdout)
fast_sd_models_config = ModelConfig(os.path.join(fastsd_config_path_dir, "fastsd_models.json")).load()
fast_sd_models = fast_sd_models_config.get("models", [])
fast_sd_models_up = [model.lower() for model in fast_sd_models]
fast_sd_models_map = {model.lower(): model for model in fast_sd_models}
def progress_callback(i, conn):
    tosend = bytes(str(i), 'utf-8')
    conn.sendall(tosend)

def run(model_name, available_devices, power_mode, size=None):
    weight_path = get_weight_path()
    scheduler = EulerDiscreteScheduler(
        beta_start=0.00085,
        beta_end=0.012,
        beta_schedule="scaled_linear"
    )
    genai_model = find_model(weight_path, model_name) if model_name not in fast_sd_models_up else None
    if genai_model is not None:
        model_path = str(genai_model.path)
        profiles = genai_model.profiles(available_devices, get_npu_architecture(ov.Core()).value)
        devices = profiles.get(power_mode.lower(), profiles["best performance"])
        engine = GenAIEngine(genai_model, devices, size)
    elif model_name not in fast_sd_models_up:
        model_paths = {
            "sd_1.4": ["stable-diffusion-ov", "stable-diffusion-1.4"],
            "sd_1.5_portrait": ["stable-diffusion-ov", "stable-diffusion-1.5", "portrait"],
            "sd_1.5_square": ["stable-diffusion-ov", "stable-diffusion-1.5", "square"],
			"sd_1.5_square_fp8": ["stable-diffusion-ov", "stable-diffusion-1.5", "square_fp8"],
            "sd_1.5_square_int8": ["stable-diffusion-ov", "stable-diffusion-1.5", "square_int8"],
            "sd_1.5_square_int8a16": ["stable-diffusion-ov", "stable-diffusion-1.5", "square_int8"],
            "sd_1.5_landscape": ["stable-diffusion-ov", "stable-diffusion-1.5", "landscape"],
            "sd_1.5_portrait_512x768": ["stable-diffusion-ov", "stable-diffusion-1.5", "portrait_512x768"],
            "sd_1.5_landscape_768x512": ["stable-diffusion-ov", "stable-diffusion-1.5", "landscape_768x512"],
            "sd_1.5_inpainting_int8": ["stable-diffusion-ov", "stable-diffusion-1.5", "inpainting_int8"],
            "sd_2.1_square_base": ["stable-diffusion-ov", "stable-diffusion-2.1", "square_base"],
            "sd_2.1_square": ["stable-diffusion-ov", "stable-diffusion-2.1", "square"],
            "sd_3.0_square": ["stable-diffusion-ov", "stable-diffusion-3.0"],
            "controlnet_referenceonly": ["stable-diffusion-ov", "controlnet-referenceonly"],
            "controlnet_openpose": ["stable-diffusion-ov", "controlnet-openpose"],
            "controlnet_canny": ["stable-diffusion-ov", "controlnet-canny"],
            "controlnet_scribble": ["stable-diffusion-ov", "controlnet-scribble"],
            "controlnet_openpose_int8": ["stable-diffusion-ov", "controlnet-openpose-int8"],
            "controlnet_canny_int8": ["stable-diffusion-ov", "controlnet-canny-int8"],
            "controlnet_scribble_int8": ["stable-diffusion-ov", "controlnet-scribble-int8"],
        }

        if model_name not in model_paths:
            raise SystemExit(f"Unknown image generation model ID: {model_name!r}")

        if "GPU" in available_devices:
            default_config = {
            "power modes supported" : "no",
            "best performance" : ["GPU", "GPU", "GPU", "GPU"]
            }
        else:
            default_config = {
            "power modes supported" : "no",
            "best performance" : ["CPU", "CPU", "CPU", "CPU"]
            }
        
        model_path = os.path.join(weight_path, *model_paths[model_name])

        log.info('Initializing Inference Engine...')
        log.info('Model Path: %s', model_path)
        device_list = ["CPU"] * 5
        model_config_file_name = os.path.join(model_path, "config.json")

        try:
            if os.path.exists(model_config_file_name):
                with open(model_config_file_name, 'r') as file:
                    model_config = json.load(file)
                    if model_config['power modes supported'].lower() == "yes":
                        device_list = model_config[power_mode.lower()]
                    else:
                        device_list = model_config['best performance']   
            else:
                with open(model_config_file_name,  'w') as file:
                    json.dump(default_config, file, indent=4)
                    device_list = default_config['best performance']

            for device in available_devices:
                if device.lower() == 'gpu.1':
                    if power_mode.lower() == 'best power efficiency':
                        device_list = [d.replace('GPU', 'GPU.0') if isinstance(d, str) else d for d in device_list]
                    else:
                        device_list = [d.replace('GPU', 'GPU.1') if isinstance(d, str) else d for d in device_list]
        
        except (KeyError, FileNotFoundError, json.JSONDecodeError) as e:
            log.error(f"Error loading configuration: {e}. Only CPU will be used.")
        log.info('Initializing Image Generation engine...')
        engine = initialize_engine(model_name, model_path, device_list)
    else:
        model_path = ""
        log.info('Initializing FastSD engine...')
        engine = initialize_engine(fast_sd_models_map[model_name], model_name, available_devices)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        # Enable address reuse to avoid 'Address already in use' errors
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        retries = 15
        while( retries > 0):
            try:
                s.bind((HOST, PORT))
                break
            except Exception as e:
                traceback.print_exc()
                retries = retries - 1
                print("Error in server binding. Retries left = ", retries)

                if retries > 0:
                   print("Waiting 5 seconds until next retry")
                   time.sleep(5)
                else:
                   print("Image Generation server could not bind. Out of retries.")

                   # Trigger exit of this server
                   s.close()  # Explicitly close the socket
                   os._exit(1)

        s.listen()
        s2 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s2.connect((HOST, 65433))
        s2.sendall(b"Ready")
        #print("Ready")
        while True:
            conn, addr = s.accept()
            with conn:
                while True:
                    #print("Waiting")
                    data = conn.recv(1024)

                    if data.decode() == "kill":
                        s.close()  # Explicitly close the socket
                        os._exit(0)
                    if data.decode() == "ping":
                        conn.sendall(data)
                        continue
                    if data.decode() == "model_name":
                        tosend = bytes(model_name, 'utf-8')
                        conn.sendall(tosend)
                        continue

                    if not data:
                        break
                    handle_client_data(data, conn, engine, model_name, model_path, scheduler)

def initialize_engine(model_name, model_path, device_list):
    if model_name == "sd_1.5_square_int8":
        log.info('Device list: %s', device_list)
        return stable_diffusion_engine.StableDiffusionEngineAdvanced(model=model_path, device=device_list)
    if model_name == "sd_3.0_square":
        device_list = ["GPU"]
        log.info('Device list: %s', device_list)
        return stable_diffusion_3.StableDiffusionThreeEngine(model=model_path, device=device_list)
    if model_name == "sd_1.5_inpainting_int8":
        log.info('Advanced Inpainting Device list: %s', device_list)
        return stable_diffusion_engine_inpainting_advanced.StableDiffusionEngineInpaintingAdvanced(model=model_path, device=device_list)
    if model_name == "controlnet_openpose_int8":
        log.info('Device list: %s', device_list)
        return controlnet_openpose_advanced.ControlNetOpenPoseAdvanced(model=model_path, device=device_list)
    if model_name == "controlnet_canny_int8":
        log.info('Device list: %s', device_list)
        return controlnet_cannyedge_advanced.ControlNetCannyEdgeAdvanced(model=model_path, device=device_list)
    if model_name == "controlnet_scribble_int8":
        log.info('Device list: %s', device_list)
        return controlnet_scribble.ControlNetScribbleAdvanced(model=model_path, device=device_list)
    if model_name == "controlnet_canny":
        return controlnet_canny_edge.ControlNetCannyEdge(model=model_path, device=device_list)
    if model_name == "controlnet_scribble":
        return controlnet_scribble.ControlNetScribble(model=model_path, device=device_list)
    if model_name == "controlnet_openpose":
        return controlnet_openpose.ControlNetOpenPose(model=model_path, device=device_list)
    if model_name == "controlnet_referenceonly":
        return stable_diffusion_engine.StableDiffusionEngineReferenceOnly(model=model_path, device=device_list)
    if model_name in  fast_sd_models:
        return stable_diffusion_engine_fastsd.StableDiffusionEngineFastSD(
            model=model_path, device=device_list, model_name=model_name
        )
    return stable_diffusion_engine.StableDiffusionEngine(model=model_path, device=device_list, model_name=model_name)

def handle_client_data(data, conn, engine, model_name, model_path, scheduler):
    if data.decode() == "kill":
        os._exit(0)
    if data.decode() == "ping":
        conn.sendall(data)
        return
    if data.decode() == "model_name":
        tosend = bytes(model_name, 'utf-8')
        conn.sendall(tosend)
        return
    if model_name in fast_sd_models_up:
        try:
            weight_path = get_weight_path()
            option_cache_file = os.path.join(weight_path, "..", "gimp_openvino_run_fastsd.json")
            options = SDOptionCache(option_cache_file)
            prompt = options.get("prompt")
            negative_prompt = options.get("negative_prompt")
            init_image = options.get("initial_image")
            num_images = options.get("num_images")
            strength = options.get("strength")
            seed = options.get("seed")
            num_infer_steps = options.get("num_infer_steps")
            guidance_scale = options.get("guidance_scale")

            log.info('Starting FastSD inference... ')
            log.info('Prompt: %s', prompt)
            log.info('Inference Steps: %s', num_infer_steps)
            log.info('Guidance Scale: %s', guidance_scale)
            
            log.info('Init Image: %s', init_image)

            if seed is not None:
                np.random.seed(int(seed))
                log.info('Seed: %s', seed)
            else:
                seed = random.randrange(4294967294)
                np.random.seed(int(seed))
                log.info('Random Seed: %s', seed)

            start_time = time.time()
            height = options.get("src_height")
            width = options.get("src_width")
            output = engine(
                    prompt=prompt,
                    negative_prompt=None,
                    height=height,
                    width=width,
                    num_inference_steps=num_infer_steps,
                    guidance_scale=guidance_scale,
                    seed=seed,
                )
            end_time = time.time()
            elapsed_time = end_time - start_time    
            print(f"Image generated in {elapsed_time:.2f} seconds.")
            image = "sd_cache.png"

            output.save(os.path.join(weight_path, "..", image))
            src_width, src_height = output.size   

            options.set("src_height",src_height)
            options.set("src_width", src_width)
            options.set("inference_status", "success")
            options.save()

            # Remove old temporary error files that were saved
            my_dir = os.path.join(weight_path, "..")
            for f_name in os.listdir(my_dir):
                if f_name.startswith("error_log"):
                    os.remove(os.path.join(my_dir, f_name))
        except Exception as error:
            with open(os.path.join(weight_path, "..", "error_log.txt"), "w") as file:
                traceback.print_exception("DEBUG THE ERROR", file=file)
    else:
        try:
            weight_path = get_weight_path()
            option_cache_file = os.path.join(weight_path, "..", "gimp_openvino_run_sd.json")
            options = SDOptionCache(option_cache_file)

            prompt = options.get("prompt")
            negative_prompt = options.get("negative_prompt")
            init_image = options.get("initial_image")
            num_images = options.get("num_images")
            strength = options.get("strength")
            seed = options.get("seed")
            create_gif = False

            num_infer_steps = options.get("num_infer_steps")
            guidance_scale = options.get("guidance_scale")

            genai = isinstance(engine, GenAIEngine)
            if not genai and init_image is None:
                strength = 1.0
            log.info('Starting inference... ')
            log.info('Prompt: %s', prompt)

            log.info('Strength: %s', strength)
            log.info('Negative Prompt: %s', negative_prompt)
            log.info('Inference Steps: %s', num_infer_steps)
            log.info('Number of Images: %s', num_images)
            log.info('Guidance Scale: %s', guidance_scale)
            
            log.info('Init Image: %s', init_image)

            if seed is not None:
                np.random.seed(int(seed))
                log.info('Seed: %s', seed)
            else:
                seed = random.randrange(4294967294)
                np.random.seed(int(seed))
                log.info('Random Seed: %s', seed)

            start_time = time.time()
            
            if genai:
                inputs = {}
                if engine.spec["kind"] == "inpainting":
                    inputs = dict(image_path=os.path.join(weight_path, "..", "cache1.png"),
                                  mask_path=os.path.join(weight_path, "..", "cache0.png"),
                                  strength=strength)
                output = engine(prompt, negative_prompt=negative_prompt, seed=seed,
                                num_inference_steps=num_infer_steps, guidance_scale=guidance_scale,
                                callback=progress_callback, callback_userdata=conn, **inputs)
            elif "inpainting" in model_name:
                output = engine(
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    image=Image.open(os.path.join(weight_path, "..", "cache1.png")),
                    mask_image=Image.open(os.path.join(weight_path, "..", "cache0.png")),
                    scheduler=scheduler,
                    strength=strength,
                    num_inference_steps=num_infer_steps,
                    guidance_scale=guidance_scale,
                    callback=progress_callback,
                    callback_userdata=conn
                )
            elif model_name == "controlnet_referenceonly":
                output = engine(
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    image=Image.open(init_image),
                    scheduler=scheduler,
                    num_inference_steps=num_infer_steps,
                    guidance_scale=guidance_scale,
                    eta=0.0,
                    create_gif=bool(create_gif),
                    model=model_path,
                    callback=progress_callback,
                    callback_userdata=conn
                )
            elif "controlnet" in model_name: 
                output = engine(
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    image=Image.open(init_image),
                    scheduler=scheduler,
                    num_inference_steps=num_infer_steps,
                    guidance_scale=guidance_scale,
                    eta=0.0,
                    create_gif=bool(create_gif),
                    model=model_path,
                    callback=progress_callback,
                    callback_userdata=conn
                )        
            else:
                if model_name == "sd_2.1_square":
                    scheduler = EulerDiscreteScheduler(
                        beta_start=0.00085,
                        beta_end=0.012,
                        beta_schedule="scaled_linear",
                        prediction_type="v_prediction"
                    )
                model = model_path
                if "sd_2.1" in model_name:
                    model = model_name

                output = engine(
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    init_image=None if init_image is None else Image.open(init_image),
                    scheduler=scheduler,
                    strength=strength,
                    num_inference_steps=num_infer_steps,
                    guidance_scale=guidance_scale,
                    eta=0.0,
                    create_gif=bool(create_gif),
                    model=model,
                    callback=progress_callback,
                    callback_userdata=conn
                )
            

            end_time = time.time()
            print(f"Image generated in {end_time - start_time:.2f} seconds.")
            image = "sd_cache.png"

            if isinstance(output, Image.Image):
                output.save(os.path.join(weight_path, "..", image))
                src_width, src_height = output.size          
            else:
                cv2.imwrite(os.path.join(weight_path, "..", image), output)
                src_height, src_width, _ = output.shape

            options.set("model_name", model_name)
            # Report the seed actually used (including a randomly chosen one) so the
            # plug-in can record it with the generated layer.
            options.set("seed", int(seed))
            options.set("src_height",src_height)
            options.set("src_width", src_width)
            options.set("inference_status", "success")
            options.save()

            # Remove old temporary error files that were saved
            my_dir = os.path.join(weight_path, "..")
            for f_name in os.listdir(my_dir):
                if f_name.startswith("error_log"):
                    os.remove(os.path.join(my_dir, f_name))

        except Exception as error:
            options.set("inference_status","failed")
            options.save()
            with open(os.path.join(weight_path, "..", "error_log.txt"), "w") as file:
                traceback.print_exc(file=file)

    conn.sendall(b"done")

def start():
    model_name = sys.argv[1].lower()
    device_list = ast.literal_eval(sys.argv[2])
    power_mode = sys.argv[3]
    # Optional output size (width, height) for size-configurable GenAI models.
    size = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else None
    def exit_with_gimp(proc):
        proc.wait()
        os._exit(0)

    for proc in psutil.process_iter():
        if "gimp" in proc.name():
            threading.Thread(target=exit_with_gimp, args=(proc,), daemon=True).start()
            break
    run(model_name, device_list, power_mode, size)

if __name__ == "__main__":
   start()
