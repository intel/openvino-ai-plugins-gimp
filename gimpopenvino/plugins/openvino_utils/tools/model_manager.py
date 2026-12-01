import os
import json
import sys
import traceback
import openvino as ov
from enum import Enum
from huggingface_hub import snapshot_download, HfApi, HfFileSystem, hf_hub_url
import concurrent.futures
import platform
import shutil
import io
import requests
import fnmatch
import logging
import threading
import subprocess
from tempfile import TemporaryDirectory
from dataclasses import replace
from pathlib import Path
from tqdm import tqdm
import time
from gimpopenvino.plugins.openvino_utils.tools.model_install_state import (
    ModelInstallState,
    is_terminal_install_state,
)

logging.basicConfig(format='%(message)s', level=logging.INFO, stream=sys.stdout)

sys.path.extend([os.path.join(os.path.dirname(os.path.realpath(__file__)), "openvino_common")])
sys.path.extend([os.path.join(os.path.dirname(os.path.realpath(__file__)), "..","tools")])
from gimpopenvino.plugins.openvino_utils.tools import genai_models
from gimpopenvino.plugins.openvino_utils.tools.openvino_common.models_ov.stable_diffusion_engine_genai import GenAIEngine
from gimpopenvino.install_utils import *


# This dictionary is used to populate the drop-down model selection list.
# It's a map from model-id -> model_details.
# 'install_id' is the key used for the 'installable model map'
#  Note that two models in this map may have the same install_id -- this just
#   means a single 'Install' entry in the Model Manager UI will install both of them.
#  If 'install_id' is None, it means that we don't (yet) support installing this model
#   from the Model Manager UI (but we'll still populate the model selection drop-down
#   with this model, if we detect that it is available).
g_supported_model_map = {
    "sd_1.5_square":
    {
        "name": "Stable Diffusion 1.5 [Square] [FP16]",
        "install_id": "sd_15_square",
        "install_subdir": ["stable-diffusion-ov", "stable-diffusion-1.5", "square"]
    },
    
    "sd_1.5_square_fp8":
    {
        "name": "Stable Diffusion 1.5 [Square] [FP8]",
        "install_id": "sd_15_square",
        "install_subdir": ["stable-diffusion-ov", "stable-diffusion-1.5", "square_fp8"]
    },

    "sd_1.5_square_int8":
    {
        "name": "Stable Diffusion 1.5 [Square] [INT8]",
        "install_id": "sd_15_square",
        "install_subdir": ["stable-diffusion-ov", "stable-diffusion-1.5", "square_int8"]
    },

    "sd_1.5_square_int8a16":
    {
        "name": "Stable Diffusion 1.5 [Square] [INT8A16]",
        "install_id": "sd_15_square",
        "install_subdir": ["stable-diffusion-ov", "stable-diffusion-1.5", "square_int8"]
    },

    "sd_1.5_portrait":
    {
        "name": "Stable Diffusion 1.5 [Portrait 360x640] [INT8]",
        "install_id": None,
        "install_subdir": ["stable-diffusion-ov", "stable-diffusion-1.5", "portrait"]
    },

    "sd_1.5_portrait_512x768":
    {
        "name": "Stable Diffusion 1.5 [Portrait 512x768] [INT8]",
        "install_id": None,
        "install_subdir": ["stable-diffusion-ov", "stable-diffusion-1.5", "portrait_512x768"],
    },

    "sd_1.5_landscape":
    {
        "name": "Stable Diffusion 1.5 [Landscape 640x360] [INT8]",
        "install_id": None,
        "install_subdir": ["stable-diffusion-ov", "stable-diffusion-1.5", "landscape"],
    },

    "sd_1.5_landscape_768x512":
    {
        "name": "Stable Diffusion 1.5 [Landscape 768x512] [INT8]",
        "install_id": None,
        "install_subdir": ["stable-diffusion-ov", "stable-diffusion-1.5", "landscape_768x512"],
    },

    "controlnet_openpose":
    {
        "name": "Stable Diffusion 1.5 [Controlnet OpenPose] [FP16]",
        "install_id": "sd_15_openpose",
        "install_subdir": ["stable-diffusion-ov", "controlnet-openpose"],
    },

    "controlnet_canny":
    {
        "name": "Stable Diffusion 1.5 [Controlnet Canny] [FP16]",
        "install_id": "sd_15_canny",
        "install_subdir": ["stable-diffusion-ov", "controlnet-canny"],
    },

    "controlnet_scribble":
    {
        "name": "Stable Diffusion 1.5 [Controlnet Scribble] [FP16]",
        "install_id": "sd_15_scribble",
        "install_subdir": ["stable-diffusion-ov", "controlnet-scribble"],
    },

    "controlnet_referenceonly":
    {
        "name": "Stable Diffusion 1.5 [Controlnet Reference-Only] [FP16]",
        "install_id": "sd_15_Referenceonly",
        "install_subdir": ["stable-diffusion-ov", "controlnet-referenceonly"],
    },

}

# add these to above dictionary for UI testing
'''
    "test.1":
    {
        "name": "Test 1 Model",
        "install_id": "test1",
        "install_subdir": ["stable-diffusion-ov", "test1"],
    },

    "test.2":
    {
        "name": "Test 2 Model",
        "install_id": "test2",
        "install_subdir": ["stable-diffusion-ov", "test2"],
    },
'''


# The thing used to populate the Model Manager UI (or model_setup.py console selections)
# Each model in g_supported_model_map defines 'install_id', which is the key to use.
#
# It's called 'base' model map, since it's meant to be
#  an initializer.. not something to use as-is. For example,
#  ModelManager makes a copy of it, and actually adds
#  more details to each entry.
# name: The name/title to be displayed in the Model Manager UI
# repo_id: HF repo id -- used by download routine.
# download_exclude_filters: an array of glob patterns. This is used to exclude downloading
#                           unnecessary files.
g_installable_base_model_map = {
    "sd_15_square":
    {
        "name": "Stable Diffusion 1.5 Square",
        "repo_id": "Intel/sd-1.5-square-quantized",
        "download_exclude_filters": ["*.blob"],
        "npu_compilation_routine": True,
    },

    "sd_15_portrait":
    {
        "name": "Stable Diffusion 1.5 Portrait",
        "repo_id": "Intel/sd-1.5-portrait-quantized",
        "download_exclude_filters": ["*.blob"],
    },

    "sd_15_landscape":
    {
        "name": "Stable Diffusion 1.5 Landscape",
        "repo_id": "Intel/sd-1.5-landscape-quantized",
        "download_exclude_filters": ["*.blob"],
    },

    "sd_15_openpose":
    {
        "name": "Stable Diffusion 1.5 Controlnet: OpenPose",
        "repo_id": "Intel/sd-1.5-controlnet-openpose-quantized",
        "download_exclude_filters": ["*.blob", "INT8*"],
    },

    "sd_15_canny":
    {
        "name": "Stable Diffusion 1.5 Controlnet: Canny",
        "repo_id": "Intel/sd-1.5-controlnet-canny-quantized",
        "download_exclude_filters": ["*.blob", "INT8*"],
    },

    "sd_15_scribble":
    {
        "name": "Stable Diffusion 1.5 Controlnet: Scribble",
        "repo_id": "Intel/sd-1.5-controlnet-scribble-quantized",
        "download_exclude_filters": ["*.blob", "INT8*"],
    },

    "sd_15_Referenceonly":
    {
        "name": "Stable Diffusion 1.5 Controlnet: Reference-Only",
        "repo_id": "Intel/sd-reference-only",
        "download_exclude_filters": ["*.blob", "INT8*"],
    },

}

# add these to above dictionary for UI testing
'''
    "test1":
    {
        "name": "Test Model 1",
        "repo_id": None,
        "download_exclude_filters": [],
    },

    "test2":
    {
        "name": "Test Model 2",
        "repo_id": None,
        "download_exclude_filters": [],
    }

'''


access_token = None

def does_filename_match_patterns(filename, patterns):
    for pattern in patterns:
        if fnmatch.fnmatch(filename, pattern):
            return True
    return False

def is_subdirectory(child_path, parent_path):
    # Convert to absolute paths
    child_path = Path(child_path).resolve()
    parent_path = Path(parent_path).resolve()

    # Check if the parent path is a prefix of the child path
    return parent_path in child_path.parents

def compile_and_export_model(core, model_path, output_path, device='NPU', config=None):
    try:
        # Compile the model for the specified device
        model = core.compile_model(model_path, device, config=config)

        # Export the compiled model to a binary blob
        with io.BytesIO() as model_blob:
            model.export_model(model_blob)

            # Write the binary blob to the output path
            temp_output_path = str(output_path) + ".tmp"
            with open(temp_output_path, 'wb') as f:
                f.write(model_blob.getvalue())

            # Remove the existing file if it exists
            if os.path.exists(output_path):
                os.remove(output_path)

            # Rename the temporary file to the final output path
            os.rename(temp_output_path, output_path)

        logging.info(f"Model compiled and exported successfully to {output_path}")

    except Exception as e:
        logging.error(f"Failed to compile and export model: {str(e)}")
        tb_str = traceback.format_exc()
        raise RuntimeError(f"Model compilation or export failed for {model_path} on device {device}.\nDetails: {tb_str}")

def download_file_with_progress(url, local_filename, callback, total_bytes_downloaded, total_file_list_size, total_file_size):
    response = requests.get(url, stream=True)
    response.raise_for_status()
    total_size = int(total_file_size)
    downloaded_size = 0
    percent_complete = 0
    percent_complete_last = -1.0;
    with open(local_filename, 'wb') as file:
        for data in response.iter_content(chunk_size=4096):
            file.write(data)
            downloaded_size += len(data)
            total_bytes_downloaded += len(data)
            if total_size != 0:
                percent_complete = (downloaded_size / total_size) * 100

            if percent_complete - percent_complete_last > 1:
               percent_complete_last = percent_complete
               #print(percent_complete,  "%")
               if callback:
                  # if the callback returns True, the user cancelled. So just return right now.
                  if callback(total_bytes_downloaded, total_file_list_size):
                      return downloaded_size

    time.sleep(0.5) # give large files a chance to sync in their target directory. 
    return downloaded_size

def get_npu_driver_version(core):
    try:
        available_devices = core.get_available_devices()
        if 'NPU' in available_devices:
            driver_version = str(core.get_property('NPU', 'NPU_DRIVER_VERSION'))
            return driver_version
    except Exception as e:
        logging.error(f"Error retrieving NPU driver version: {str(e)}")
        return None

    return None

def get_npu_config(core, architecture):
    try:
        if architecture == NPUArchitecture.ARCH_4000:
            return core.get_property("NPU", "NPU_MAX_TILES")
        else:
            return None
    except Exception as e:
        logging.error(f"Error retrieving NPU configuration: {str(e)}")
        return None
    
class ModelManager:
    def __init__(self, weight_path, npu_arch=None, npu_is_available=None):
        self._core = ov.Core()
        if npu_arch is not None:
            self._npu_arch = npu_arch
        else:
            self._npu_arch = get_npu_architecture(self._core)
        self._npu_config = get_npu_config(self._core, self._npu_arch)
        self._npu_driver_version = get_npu_driver_version(self._core)
        self._weight_path = weight_path
        self._install_location = os.path.join(self._weight_path, "stable-diffusion-ov")
        if npu_is_available is not None:
            self._npu_is_available = npu_is_available
        else:
            self._npu_is_available = self._npu_arch is not NPUArchitecture.ARCH_3700 and self._npu_arch is not NPUArchitecture.ARCH_NONE
        self.show_hf_download_tqdm = False

        self.hf_api = HfApi()
        self.hf_fs = HfFileSystem()

        # This is a map from model_install_id -> install progress details.
        # If a particular model_install_id is not present in the map, then it's not currently getting installed.
        self.model_install_status = {}
        self.model_install_status_lock = threading.Lock()

        # If an error occurs during install, the installation routine will write details of the error to this map.
        # If a particular model_install_id is not present in the map, then no error occurred during install.
        # The values of this map is a dictionary with the following entries:
        # "summary": "A high level description of the error. e.g. 'Download Failed', 'NPU Compilation Routine Failed', etc."
        # "details": "Some detailed description, usually a traceback. Something meaningful to a developer"
        self.model_install_error_condition = {}

        self.install_lock = threading.Lock()

        # make a copy of the base map
        self.installable_model_map = {key: value.copy() for key, value in g_installable_base_model_map.items()}

        # first, add empty array as 'supported_model_ids' key (so that we can simply append in next looop)
        for install_details in self.installable_model_map.values():
            install_details["supported_model_ids"] = []

        # for each supported model, append id to the 'supported_model_ids' array.
        for supported_model_id, supported_model_details in g_supported_model_map.items():
            install_id =  supported_model_details["install_id"]

            # Note: This is not an error condition. It just means that we don't want the installation
            #  of this model to be controlled by the model management UI.
            if not install_id:
                continue

            if install_id not in self.installable_model_map:
                logging.error(f"Unexpected error: install_id={install_id} not present in installable model map..")
                continue

            if "fp8" in supported_model_details["name"].lower() and not self._npu_arch.is_at_least(NPUArchitecture.ARCH_5000):
                logging.debug(f"Skipping addition of {supported_model_id} to installable model map -- FP8 models are only supported on NPU5000+ architectures.")
                continue

            self.installable_model_map[install_id]["supported_model_ids"].append(supported_model_id)

        for key, entry in genai_models.CATALOG.items():
            if "repo" in entry:
                self.installable_model_map[entry.get("install_id", key)] = {
                    "name": entry["name"], "supported_model_ids": [key], "genai_id": key,
                }

    def _begin_install(self, model_id):
        with self.model_install_status_lock:
            current = self.model_install_status.get(model_id)
            if current and not is_terminal_install_state(current["state"]):
                return False

            self.model_install_status[model_id] = {
                "state": ModelInstallState.QUEUED.value,
                "status": "Queued",
                "percent": 0.0,
                "install_info": {},
            }
            self.model_install_error_condition.pop(model_id, None)
            return True

    def start_install(self, model_id):
        if not self._begin_install(model_id):
            return False

        install_thread = threading.Thread(
            target=self._run_install,
            args=(model_id,),
            name=f"model-install-{model_id}",
        )
        try:
            install_thread.start()
        except Exception:
            traceback.print_exc()
            self._record_install_error(
                model_id,
                "Model Installation Failed to Start",
                traceback.format_exc(),
            )
            self._finish_install(model_id, ModelInstallState.FAILED, "Installation failed")
            return False
        return True

    def get_install_status(self, model_id):
        with self.model_install_status_lock:
            install_status = self.model_install_status.get(model_id)
            if install_status is None:
                return {
                    "state": ModelInstallState.UNKNOWN.value,
                    "status": "No installation in progress",
                    "percent": 0.0,
                }

            return {
                "state": install_status["state"],
                "status": install_status["status"],
                "percent": install_status["percent"],
            }

    def _update_install_status(self, model_id, state, status, percent=None):
        with self.model_install_status_lock:
            install_status = self.model_install_status.get(model_id)
            if install_status is None:
                return

            install_status["state"] = state.value
            install_status["status"] = status
            if percent is not None:
                install_status["percent"] = percent

    def _increment_install_percent(self, model_id, increment):
        with self.model_install_status_lock:
            install_status = self.model_install_status.get(model_id)
            if install_status is not None:
                install_status["percent"] += increment

    def _set_install_info(self, model_id, install_info):
        with self.model_install_status_lock:
            install_status = self.model_install_status.get(model_id)
            if install_status is not None:
                install_status["install_info"] = install_info

    def _update_install_info(self, model_id, key, value):
        with self.model_install_status_lock:
            install_status = self.model_install_status.get(model_id)
            if install_status is not None:
                install_status["install_info"][key] = value

    def _get_install_info(self, model_id):
        with self.model_install_status_lock:
            install_status = self.model_install_status.get(model_id)
            if install_status is None:
                return {}
            return dict(install_status["install_info"])

    def _is_install_cancelled(self, model_id):
        with self.model_install_status_lock:
            install_status = self.model_install_status.get(model_id)
            return bool(install_status and install_status.get("cancel_requested"))

    def _record_install_error(self, model_id, summary, details):
        with self.model_install_status_lock:
            self.model_install_error_condition[model_id] = {
                "summary": summary,
                "details": details,
            }

    def get_error_details(self, model_id):
        with self.model_install_status_lock:
            error = self.model_install_error_condition.get(model_id, {})
            return error.get("summary", "None"), error.get("details", "None")

    # Given a model_id, read install_info.json from the installed directory (if it exists).
    # Returns the dictionary of info if the file exists.
    # Otherwise, returns None
    def get_installed_info(self, model_id):
        try:
            if model_id not in g_supported_model_map:
                return None

            install_subdir = g_supported_model_map[model_id]["install_subdir"]

            full_install_path = os.path.join(self._weight_path, *install_subdir)

            if not os.path.isdir(full_install_path):
                return None

            json_path = os.path.join(full_install_path, "install_info.json")

            if not os.path.isfile(json_path):
                return None

            with open(json_path, "r") as file:
                installed_info = json.load(file)

            return installed_info

        except Exception as e:
            print(f"Exception in get_installed_info(.., {model_id})")
            traceback.print_exc()
            return None

    # Given a model_id, is it installed? This is a fairly simple check right now.
    # Basically, if the install directory exists, and install_info.json exists within
    # it, then we consider the model to be installed.
    def is_model_installed(self, model_id):
        if model_id in genai_models.CATALOG:
            model = genai_models.catalog_model(self._weight_path, model_id)
            if not (model.path / "model_index.json").is_file():
                return False
            return genai_models.installed_spec(model) is not None
        try:
            installed_info = self.get_installed_info(model_id)

            if installed_info is None:
                return False

            # sd_1.5_square_int8a16 is a newer model that has same install directory as sd_1.5_square / sd_1.5_square_int8
            #  For this model, we add a specific check for one of the files to make sure this model has actually been installed.
            if model_id == "sd_1.5_square_int8a16":
                install_subdir = g_supported_model_map[model_id]["install_subdir"]
                full_install_path = os.path.join(self._weight_path, *install_subdir)
                required_bin_path = os.path.join(full_install_path, "unet_int8a16.bin")
                if not os.path.isfile(required_bin_path):
                    print(f"{model_id} installation folder exists, but it is missing {required_bin_path}")
                    return False
            
            if model_id == "sd_1.5_square_fp8" and self._npu_arch.is_at_least(NPUArchitecture.ARCH_5000):
                install_subdir = g_supported_model_map[model_id]["install_subdir"]
                full_install_path = os.path.join(self._weight_path, *install_subdir)
                required_bin_path = os.path.join(full_install_path, "unet_fp8.bin")
                if not os.path.isfile(required_bin_path):
                    print(f"{model_id} installation folder exists, but it is missing {required_bin_path}")
                    return False
                
            return True

        except Exception as e:
            print(f"Exception in is_model_installed(.., {model_id}")
            traceback.print_exc()
            return False

    # Given a model_id, is there an update available? This is what is used to determine whether installted models
    #  show up as a greyed-out 'Installed' button, or as a clickable 'Update' button.
    # Right now we only return True if we detect that a driver update has occurred since the model was installed.
    def is_model_update_available(self, model_id):
        try:
            # For platforms without NPUs, no updates are necessary (for now).
            if self._npu_is_available is False:
                return False

            installed_info = self.get_installed_info(model_id)

            if installed_info is None:
                return False


            install_id = g_supported_model_map[model_id]["install_id"]

            if install_id is None:
                return False

            installable_map_entry = self.installable_model_map[install_id]

            # If this install routine has no NPU compilation routine, return False
            if "npu_compilation_routine" not in installable_map_entry:
                return False

            if installable_map_entry["npu_compilation_routine"] is not True:
                return False

            # Kind of a weird case -- the model was installed, but somehow the NPU compilation routine was skipped.
            # In this case, return True to give user the ability to click 'Update'
            if "npu_blob_driver_version" not in installed_info:
                return True

            installed_npu_driver_version = str(installed_info["npu_blob_driver_version"])
            current_system_npu_driver_version = str(self._npu_driver_version)

            # If these NPU driver versions do not match, then it means that the driver has been updated since these blobs were installed.
            if installed_npu_driver_version != current_system_npu_driver_version:
                logging.debug(f"is_model_update_available: model_id={model_id}, returning True because NPU driver update detected {installed_npu_driver_version} -> {current_system_npu_driver_version}")
                return True

            return False

        except Exception as e:
            print(f"Exception in is_model_update_available(.., {model_id}")
            traceback.print_exc()
            return False


    # This function returns 2 things:
    # 1. The list of (individual) models that are installed. Essentially, this is used to populate the model selection drop-down list.
    #    For each model, it will send:
    #       - the model id. e.g. "sd_1.5_square"
    #       - the 'full' model name. e.g. "Stable Diffusion 1.5 (Square 512x512)(FP16)"
    #
    # 2. The list of installable models. Essentially, this is used to populate rows for the model manager ui window.
    #    For each installable model, it will send:
    #       - the installable model id. e.g. "sd_15_square"
    #       - the full name. e.g. "Stable Diffusion 1.5 (Square)"
    #       - the state of installation ('installed', 'not_installed', or 'installing')
    def _genai_details(self, model):
        spec = genai_models.installed_spec(model)
        if spec is None:
            return None
        profiles = model.profiles(self._core.available_devices, self._npu_arch.value)
        return {"id": model.id, "name": model.name,
                "spec": dict(spec, power_modes=list(profiles))}

    def get_all_model_details(self):

        # okay, first we need to create a list of models that we detect as being installed.
        installed_models = []
        for model_id, model_details in g_supported_model_map.items():
            if self.is_model_installed(model_id):
                controlnet = model_id.startswith("controlnet")
                split = ("sd_1.5_square" in model_id or "int8" in model_id) and self._npu_is_available
                installed_models.append({"id": model_id, "name": model_details["name"], "spec": {
                    "kind": "controlnet" if controlnet else "legacy",
                    "initial_image": True, "negative_prompt": True, "steps": 20,
                    "guidance": 7.5, "max_guidance": 20.0,
                    "power_modes": ["best performance", "balanced", "best power efficiency"]
                    if split else ["best performance"],
                }})

        for model in genai_models.discover(self._weight_path):
            details = self._genai_details(model)
            if details is not None:
                installed_models.append(details)
        installed_ids = {model["id"] for model in installed_models}

        installable_model_details = []
        for install_id, install_details in self.installable_model_map.items():

            lifecycle = self.get_install_status(install_id)
            if not is_terminal_install_state(lifecycle["state"]):
                install_status = "installing"
            elif lifecycle["state"] == ModelInstallState.FAILED.value:
                install_status = "install_error"
            else:
                # If this install_id doesn't have any supported model id's,
                #  don't populate the model UI with this option.
                if len(install_details["supported_model_ids"]) == 0:
                    continue

                all_are_installed = True

                for model_id in install_details["supported_model_ids"]:
                    if model_id not in installed_ids:
                        all_are_installed = False
                        break

                if all_are_installed:
                    install_status = "installed"

                    any_updates_available = False

                    #Now, check if there are any updates available..
                    for model_id in install_details["supported_model_ids"]:
                        if "genai_id" not in install_details and self.is_model_update_available(model_id):
                            any_updates_available = True
                            break

                    if any_updates_available is True:
                        install_status = "installed_updates_available"

                else:
                    install_status = "not_installed"

            model_detail_entry = {}
            model_detail_entry["name"] = install_details["name"]
            model_detail_entry["description"] = "Some unused description"
            model_detail_entry["id"] = install_id
            model_detail_entry['install_status'] = install_status

            installable_model_details.append(model_detail_entry)

        return installed_models, installable_model_details

    def _generate_file_list_from_hf_repo_path(self, repo_id_path, file_list):
        repo_list = self.hf_fs.ls(repo_id_path, detail=True)
        #print("repo_list  = ", repo_list)
        for item in repo_list:
            item_name: str = item.get("name")
            item_type: str = item.get("type")
            if item_type == "directory":
                self._generate_file_list_from_hf_repo_path(item_name, file_list)
            else:
                if( item_type == "file" ):
                    file_list.append(item)


    # Download a given HF repo to the given download_folder.
    # This function returns true if the download was cancelled, otherwise it returns False upon success.
    # All errors are raised as exceptions, so it's recommended to wrap this in a try/except clause.
    def _download_hf_repo(self, repo_id, model_id, download_folder, exclude_filters = None):
        retries_left = 5
        while retries_left > 0:
            try:
                file_list = []
                if os.path.isdir(download_folder):
                    shutil.rmtree(download_folder)

                os.makedirs(download_folder)

                self._update_install_status(
                    model_id,
                    ModelInstallState.DOWNLOADING,
                    "Downloading...",
                    0.0,
                )

                # get the commit-id for the huggingface repo that we will be downloading files from.
                repo_info = self.hf_api.repo_info(repo_id)
                commit_id = repo_info.sha

                # save the HF repo information to the install_info for this model_id. This information will
                #  get written into a json file at the end of the install procedure.
                self._update_install_info(model_id, "hf_repo_id", repo_id)
                self._update_install_info(model_id, "hf_commit_id", commit_id)

                self._generate_file_list_from_hf_repo_path(repo_id, file_list)
                download_list = []
                total_file_list_size = 0
                for file in file_list:
                    file_name: str = file.get("name")
                    file_size: int = file.get("size")
                    file_checksum: int = file.get("sha256")
                    relative_path = os.path.relpath(file_name, repo_id)

                    if exclude_filters:
                        if does_filename_match_patterns(relative_path, exclude_filters):
                            print(relative_path, ": Skipped due to exclude filters")
                            continue

                    total_file_list_size += file_size

                    subfolder = os.path.dirname(relative_path).replace("\\", "/")
                    relative_filename = os.path.basename(relative_path)
                    url = hf_hub_url(
                            repo_id=repo_id, subfolder=subfolder, filename=relative_filename
                        )
                    download_list_item = {"filename": relative_path, "subfolder": subfolder, "size": file_size, "sha256": file_checksum, "url": url }
                    download_list.append( download_list_item )

                if self.show_hf_download_tqdm is True:
                    bar_format = '{desc}: |{bar}| {percentage:3.0f}% [elapsed: {elapsed}, remaining: {remaining}]'
                    total_bytes_to_download_gb = total_file_list_size / 1073741824.0
                    total_bytes_to_download_gb = f"{total_bytes_to_download_gb:.2f}"
                    progress_bar = tqdm(total = 1000, desc=f'Downloading Repo ({repo_id}, {total_bytes_to_download_gb} GiB)', bar_format=bar_format)


                # define a callback. returns True if download is cancelled.
                def bytes_downloaded_callback(total_bytes_downloaded, total_bytes_to_download):
                    total_bytes_to_download_gb = total_bytes_to_download / 1073741824.0
                    total_bytes_to_download_gb = f"{total_bytes_to_download_gb:.2f}"
                    total_bytes_downloadeded_gb = total_bytes_downloaded / 1073741824.0
                    total_bytes_downloadeded_gb = f"{total_bytes_downloadeded_gb:.2f}"
                    status = "Downloading... (" + total_bytes_downloadeded_gb + " / " + total_bytes_to_download_gb + ") GiB"
                    if total_bytes_to_download > 0:
                        percent = (total_bytes_downloaded / total_bytes_to_download) * 100.0
                        self._update_install_status(
                            model_id,
                            ModelInstallState.DOWNLOADING,
                            status,
                            percent,
                        )

                        if self.show_hf_download_tqdm is True:
                           progress_bar.n = percent * 10
                           progress_bar.refresh()

                        return self._is_install_cancelled(model_id)

                total_bytes_downloaded = 0
                #okay, let's download the files one by one.
                for download_list_item in download_list:
                   local_filename = os.path.join(download_folder, download_list_item["filename"])

                   # create the subfolder (it may already exist, which is ok)
                   subfolder=os.path.join(download_folder, download_list_item["subfolder"])
                   os.makedirs(subfolder,  exist_ok=True)

                   print("Downloading", download_list_item["url"], " to ", local_filename)
                   downloaded_size = download_file_with_progress(download_list_item["url"], local_filename, bytes_downloaded_callback, total_bytes_downloaded, total_file_list_size,download_list_item["size"])

                   if self._is_install_cancelled(model_id):
                       return True

                   total_bytes_downloaded += downloaded_size

                return False
            except Exception as e:
                    print("Error retry:" + str(e))
                    retries_left -= 1
                    if self._is_install_cancelled(model_id):
                       return True

                    if retries_left <= 0:
                        raise e

        # There shouldn't be any way to get here..
        raise RuntimeError(f"Unexpected exit from _download_hf_repo..")

    def _install_genai(self, install_id, key):
        model = genai_models.catalog_model(self._weight_path, key)
        if not is_subdirectory(model.path, self._weight_path):
            raise ValueError(f"Refusing to install outside the weights directory: {model.path}")
        model.path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".genai-install-", dir=model.path.parent) as tmp:
            stage = Path(tmp)
            source = stage / "download"
            if self._download_hf_repo(model.entry["repo"], install_id, source, model.entry.get("exclude")):
                return False
            _, kind = genai_models.pipeline_kind(source, model.entry)
            if genai_models.has_openvino_components(source):
                export = source
            else:
                self._update_install_status(install_id, ModelInstallState.CONVERTING, "Converting model")
                export = stage / "export"
                export.mkdir()
                command = [sys.executable, str(Path(__file__).with_name("optimum_cli_compat.py")),
                           "export", "openvino", "--model", str(source), "--weight-format", "fp16",
                           "--task", "image-to-image" if kind == "inpainting" else "stable-diffusion",
                           str(export)]
                output = export / "export_output.log"
                with output.open("w") as log_file:
                    result = subprocess.run(command, stdout=log_file, stderr=subprocess.STDOUT)
                if result.returncode:
                    tail = output.read_text(errors="replace").splitlines()[-12:]
                    raise RuntimeError(f"Optimum export failed ({result.returncode}):\n" + "\n".join(tail))

            if self._is_install_cancelled(install_id):
                return False
            self._update_install_status(install_id, ModelInstallState.COMPILING, "Compiling model")
            devices = model.profiles(self._core.available_devices, self._npu_arch.value)["best performance"]
            GenAIEngine(replace(model, path=export), devices)
            (export / "install_info.json").write_text(json.dumps(self._get_install_info(install_id), indent=2))
            # Cancellation and publication must agree on whether this installation committed.
            with self.model_install_status_lock:
                status = self.model_install_status[install_id]
                if status.get("cancel_requested"):
                    return False
                backup = stage / "previous"
                if model.path.exists():
                    model.path.rename(backup)
                try:
                    export.rename(model.path)
                except OSError:
                    if backup.exists():
                        backup.rename(model.path)
                    raise
                status["published"] = True
        return True

    def _download_model(self, model_id):
        try:
            if model_id not in self.installable_model_map:
                raise RuntimeError(f"Error! model_id={model_id} not found in installable_map!")

            installable_details = self.installable_model_map[model_id]

            if "repo_id" not in installable_details:
                raise RuntimeError(f"Error! 'repo_id' key not found in installable_details for model_id={model_id}")

            if "supported_model_ids" not in installable_details:
                raise RuntimeError(f"Error! 'supported_model_ids' key not found in installable_details for model_id={model_id}")

            if "download_exclude_filters" not in installable_details:
                raise RuntimeError(f"Error! 'download_exclude_filters' key not found in installable_details for model_id={model_id}")

            repo_id = installable_details["repo_id"]

            if repo_id is None:
                raise RuntimeError(f"Error! 'repo_id' value is None for model_id={model_id}")

            download_folder = 'hf_download_folder'

            download_exclude_filters = installable_details["download_exclude_filters"]

            # download the hf repo.
            # Note that by design, we want exceptions to be caught by outer try/catch in this function...
            #  so don't be tempted to add another here..
            download_cancelled = self._download_hf_repo(repo_id, model_id, download_folder, download_exclude_filters)

            if not download_cancelled:
                # A given install_id may install multiple models. So, iterate through these.
                for supported_model in installable_details["supported_model_ids"]:

                    # The 'supported_model' here, is the key to use for g_supported_model_map, which
                    #  we will retrieve to get further installation location details.
                    if supported_model not in g_supported_model_map:
                        raise RuntimeError(f"Error! supported_model={supported_model} not found in supported model map. Installation model_id={model_id}")

                    supported_model_details = g_supported_model_map[supported_model]

                    if "install_subdir" not in supported_model_details:
                        raise RuntimeError(f"Error! 'install_subdir' not in supported_model_details for supported_model={supported_model}. model_id={model_id}")

                    install_subdir = supported_model_details["install_subdir"]

                    # We expect the subdir to have *at least* 2 entries.. e.g. ["stable-diffusion-ov", "some-model-specific-folder"],
                    #  so double check that
                    if len(install_subdir) < 2:
                        raise RuntimeError(f"Error! 'install_subdir' for supported_model={supported_model}. is array of less than 2 entries...")

                    full_install_path = os.path.join(self._weight_path, *install_subdir)


                    # get 'right-most' folder in the subdir.
                    leaf_folder = install_subdir[-1]

                    # If <download_folder>/<leaf_folder> exists, then *that* is the folder we will copy
                    #  to <full_install_path>
                    # Otherwise, we will copy <download_folder> itself to <full_install_path>
                    if os.path.isdir(os.path.join(download_folder, leaf_folder)):
                        copy_from_folder = os.path.join(download_folder, leaf_folder)
                    else:
                        copy_from_folder = download_folder

                    # double check that 'copy_from_folder' exists..
                    if not os.path.isdir(copy_from_folder):
                        raise RuntimeError(f"Error! copy_from_folder={copy_from_folder} doesn't exist.")

                    # double check that full_install_path is a subdirectory of our weight path.
                    # (As we don't want to touch anything outside of our top-level 'weights' folder)
                    if not is_subdirectory(full_install_path, self._weight_path):
                        raise RuntimeError(f"Error! full_install_path={full_install_path} is not a subdirectory of the top-level weights folder.")

                    # if it already exists, delete it first
                    if os.path.isdir(full_install_path):
                        shutil.rmtree(full_install_path)

                    # okay, copy it!
                    # (the ignore_patterns were added to pull logic of 'download_quantized_models' into here. See below)
                    shutil.copytree(copy_from_folder, full_install_path, ignore=shutil.ignore_patterns('FP16', 'INT8'))

                    # The following logic was addeded so that we could call this function in place of 'download_quantized_models'
                    # (as so much of the logic was the same.. just this INT8 / FP16 folder thing differed).
                    # We should probably find a better way to handle it, but it beats having a completely separate function (I think)
                    # hmm, double check INT8A16... I think it may just get copied twice in this case?
                    if os.path.isdir(os.path.join(download_folder, 'FP16')):
                        #if the 'right-most' installation directory *doesn't* contain 'int8',
                        # then this is the FP16 model.
                        if not 'int8' in leaf_folder:
                            if "fp8" in leaf_folder:
                                # special case where we need to skip copying some unet files.
                                shutil.copytree(os.path.join(download_folder, 'FP16'), 
                                                full_install_path, 
                                                dirs_exist_ok=True, 
                                                ignore=shutil.ignore_patterns("unet.xml",
                                                                              "unet.bin",
                                                                              "unet_bs1.xml",
                                                                              "unet_bs1.bin"))
                            else:
                                # copy the FP16 collateral
                                shutil.copytree(os.path.join(download_folder, 'FP16'), 
                                                full_install_path, 
                                                dirs_exist_ok=True,
                                                ignore=shutil.ignore_patterns("unet_fp8.xml",
                                                                              "unet_fp8.bin"))
                            
                        else:
                            if os.path.isdir(os.path.join(download_folder, 'INT8')):
                                # copy the INT8 collateral
                                shutil.copytree(os.path.join(download_folder, 'INT8'), full_install_path, dirs_exist_ok=True)

            # we redefine this, just to be sure it didn't somehow get changed/corrupted during the
            # download method.
            download_folder = 'hf_download_folder'
            if os.path.isdir(download_folder):
                shutil.rmtree(download_folder, ignore_errors=True)

            if download_cancelled:
                return False

        except Exception as e:
            # print it:
            traceback.print_exc()

            # .. but also capture it as a string
            tb_str = traceback.format_exc()

            self._record_install_error(model_id, "Model Download Routine Failed", tb_str)

            return False

        return True

    def install_test(self, model_id):
        states = [
            (ModelInstallState.DOWNLOADING, "Downloading..."),
            (ModelInstallState.COMPILING, "Prepping NPU Models.."),
        ]

        for state, message in states:
            percent_complete = 0.0
            self._update_install_status(model_id, state, message, percent_complete)

            last_perc_complete_printed = 0.0

            while percent_complete < 100:
                time.sleep(0.1)

                if self._is_install_cancelled(model_id):
                    return False

                percent_complete += 1

                self._update_install_status(
                    model_id,
                    state,
                    message,
                    percent_complete,
                )

                if( percent_complete - last_perc_complete_printed > 10 ):
                    print("install_test %: ", percent_complete)
                    last_perc_complete_printed = percent_complete

        return True

    def cancel_install(self, model_id):
        print("cancel_install: model_id=", model_id)

        with self.model_install_status_lock:
            install_status = self.model_install_status.get(model_id)
            if (install_status is None or install_status.get("published")
                    or is_terminal_install_state(install_status["state"])):
                return False

            install_status["cancel_requested"] = True
            install_status["status"] = "Cancelling..."
            return True

    def install_model(self, model_id):
        if not self._begin_install(model_id):
            logging.warning(f"{model_id} is already being installed.")
            return False

        return self._run_install(model_id)

    def _run_install(self, model_id):
        try:
            with self.install_lock:
                if self._is_install_cancelled(model_id):
                    self._finish_install(model_id, ModelInstallState.CANCELLED, "Cancelled")
                    return False

                self._update_install_status(
                    model_id,
                    ModelInstallState.PREPARING,
                    "Preparing installation",
                )

                simply_download_models = [
                "sd_15_portrait",
                "sd_15_landscape",
                "sd_15_openpose",
                "sd_15_canny",
                "sd_15_scribble",
                "sd_15_Referenceonly"]

                only_npu_recompilation = False
                install_succeeded = True

                install_details = self.installable_model_map.get(model_id)
                if install_details is None:
                    raise ValueError(f"Unknown model installation id: {model_id}")

                all_are_installed = all(
                    self.is_model_installed(ind_model_id)
                    for ind_model_id in install_details["supported_model_ids"]
                )

                genai_id = install_details.get("genai_id")
                if all_are_installed and not genai_id:
                    if self._npu_arch is not None:
                        print(f"{model_id}: Recompiling NPU models")
                    else:
                        print(f"{model_id}: Model is already installed. Skipping download. ")

                    only_npu_recompilation = True

                    installed_info = self.get_installed_info(install_details["supported_model_ids"][0])
                    self._set_install_info(model_id, installed_info or {})

                if genai_id:
                    install_succeeded = all_are_installed or self._install_genai(model_id, genai_id)
                elif model_id in simply_download_models:
                    if only_npu_recompilation is False:
                        install_succeeded = self._download_model(model_id)
                    else:
                        print("only_npu_recompilation is unexpectedly set to True for a 'download-only' model.. skipping")
                elif model_id == "sd_15_square":
                    install_succeeded = self.dl_sd_15_square(model_id, only_npu_recompilation)
                elif model_id in ("test1", "test2"):
                    install_succeeded = self.install_test(model_id)
                else:
                    raise ValueError(f"Unsupported model installation id: {model_id}")

                if not install_succeeded and not self._is_install_cancelled(model_id):
                    with self.model_install_status_lock:
                        has_error = model_id in self.model_install_error_condition
                    if not has_error:
                        self._record_install_error(
                            model_id,
                            "Model Installation Failed",
                            "The model installation routine did not complete successfully.",
                        )

                if install_succeeded and not genai_id and not self._is_install_cancelled(model_id):
                    try:
                        install_info = self._get_install_info(model_id)
                        for supported_model in install_details["supported_model_ids"]:
                            install_subdir = g_supported_model_map[supported_model]["install_subdir"]
                            full_install_path = os.path.join(self._weight_path, *install_subdir)

                            if is_subdirectory(full_install_path, self._weight_path) and install_info:
                                file_name = "install_info.json"
                                os.makedirs(full_install_path, exist_ok=True)
                                with open(os.path.join(full_install_path, file_name), "w") as json_file:
                                    json.dump(install_info, json_file, indent=4)
                    except Exception:
                        traceback.print_exc()
                        tb_str = traceback.format_exc()
                        self._record_install_error(model_id, "Post Install Routine Failed", tb_str)

                if self._is_install_cancelled(model_id):
                    self._finish_install(model_id, ModelInstallState.CANCELLED, "Cancelled")
                    return False

                with self.model_install_status_lock:
                    install_failed = model_id in self.model_install_error_condition
                if install_failed:
                    self._finish_install(model_id, ModelInstallState.FAILED, "Installation failed")
                    return False

                self._finish_install(model_id, ModelInstallState.COMPLETED, "Installation complete", 100.0)
                print("Done!")
                return True
        except Exception:
            print("Exception within install_model routine:")
            traceback.print_exc()
            tb_str = traceback.format_exc()
            self._record_install_error(model_id, "General Install Routine Failed", tb_str)
            self._finish_install(model_id, ModelInstallState.FAILED, "Installation failed")
            return False

    def _finish_install(self, model_id, state, status, percent=None):
        self._update_install_status(model_id, state, status, percent)

    def dl_sd_15_square(self, model_id, only_npu_recompilation=False):
        repo_id = "Intel/sd-1.5-square-quantized"
        model_fp16 = os.path.join("stable-diffusion-1.5", "square")
        model_int8 = os.path.join("stable-diffusion-1.5", "square_int8")
        model_fp8  = os.path.join("stable-diffusion-1.5", "square_fp8")
        install_location=self._install_location
        core = self._core
        npu_arch = self._npu_arch
        npu_config = self._npu_config
        npu_is_available = self._npu_is_available

        download_success = True
        
        # Default config is that everything should be on GPU, if we have it. 
        if "GPU" in core.get_available_devices():
            config_fp_16 = { 	"power modes supported": "No",
                    "best performance" : ["GPU","GPU","GPU","GPU"]
                 }
        else:
            config_fp_16 = { 	"power modes supported": "No",
                    "best performance" : ["CPU","CPU","CPU","CPU"] }
            
        config_int8 = config_fp_16.copy()
        config_fp8  = config_fp_16.copy()
            
        # If we are only recompiling the NPU models, don't download.
        if only_npu_recompilation is False:
            print("Downloading Intel/sd-1.5-square-quantized Models")
            download_success = self._download_model(model_id)

        if not download_success or self._is_install_cancelled(model_id):
            return False
        
        if npu_is_available: 
            if download_success:
                try:
                    self._update_install_status(
                        model_id,
                        ModelInstallState.COMPILING,
                        "Compiling models for NPU...",
                        0.0,
                    )
                    text_future = None
                    unet_int8_future = None
                    unet_int8a16_future = None
                    unet_fp8_future = None
                    unet_future = None
                    vae_de_future = None
                    vae_en_future = None

                    if npu_arch == NPUArchitecture.ARCH_3720:
                        # larger model should go first to avoid multiple checking when the smaller models loaded / compiled first
                        models_to_compile = [ "unet_int8a16", "unet_int8", "unet_bs1", "text_encoder"]
                        shared_models = ["text_encoder.blob"]
                        sd15_futures = {
                            "text_encoder" : text_future,
                            "unet_int8" : unet_int8_future,
                            "unet_int8a16" : unet_int8a16_future,
                            "unet_bs1" : unet_future,
                            
                        }
                    elif npu_arch.is_at_least(NPUArchitecture.ARCH_5000): 
                        # only support FP8 for PTL and beyond... 
                        models_to_compile = [ "unet_int8a16", "unet_int8", "unet_bs1", "unet_fp8", "text_encoder", "vae_encoder" , "vae_decoder" ]
                        shared_models = ["text_encoder.blob", "vae_encoder.blob", "vae_decoder.blob"]
                        sd15_futures = {
                            "text_encoder" : text_future,
                            "unet_bs1" : unet_future,
                            "unet_int8a16" : unet_int8a16_future,
                            "unet_int8" : unet_int8_future,
                            "unet_fp8"  : unet_fp8_future,
                            "vae_encoder" : vae_en_future,
                            "vae_decoder" : vae_de_future
                        }
                    else:
                        # also modified the model order for less checking in the future object when it gets result
                        models_to_compile = [ "unet_int8a16", "unet_int8", "unet_bs1", "text_encoder", "vae_encoder" , "vae_decoder" ]
                        shared_models = ["text_encoder.blob", "vae_encoder.blob", "vae_decoder.blob"]
                        sd15_futures = {
                            "text_encoder" : text_future,
                            "unet_bs1" : unet_future,
                            "unet_int8a16" : unet_int8a16_future,
                            "unet_int8" : unet_int8_future,
                            "vae_encoder" : vae_en_future,
                            "vae_decoder" : vae_de_future
                        }


                    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
                        for model_name in models_to_compile:
                            config = None
                            logging.info(f"Creating NPU model for {model_name}")

                            if "unet" in model_name:
                                config = { "NPU_COMPILATION_MODE_PARAMS" : "performance-hint-override=latency" } 


                            if "unet_fp8" in model_name and npu_arch.is_at_least(NPUArchitecture.ARCH_5000):
                                model_path_fp8  = os.path.join(install_location, model_fp8, model_name + ".xml")
                                output_path_fp8 = os.path.join(install_location, model_fp8, model_name + ".blob")
                                sd15_futures[model_name] = executor.submit(compile_and_export_model, 
                                                                           core, 
                                                                           model_path_fp8, 
                                                                           output_path_fp8, 
                                                                           config=config) if os.path.exists(model_path_fp8) else None
                            elif "unet_int8" not in model_name:
                                model_path_fp16 = os.path.join(install_location, model_fp16, model_name + ".xml")
                                output_path_fp16 = os.path.join(install_location, model_fp16, model_name + ".blob")
                                # there is currently a race condition where the FP8 model won't exist the first time SD 1.5 is installed
                                sd15_futures[model_name] = executor.submit(compile_and_export_model, 
                                                                           core, 
                                                                           model_path_fp16, 
                                                                           output_path_fp16, 
                                                                           config=config) if os.path.exists(model_path_fp16) else None
                            else:
                                model_path_int8 = os.path.join(install_location, model_int8, model_name + ".xml")
                                output_path_int8 = os.path.join(install_location, model_int8, model_name + ".blob")
                                sd15_futures[model_name] = executor.submit(compile_and_export_model, core, model_path_int8, output_path_int8, config=config)


                        num_futures = len(sd15_futures)
                        perc_increment = 100.0 / num_futures

                        self._update_install_status(
                            model_id,
                            ModelInstallState.COMPILING,
                            "Compiling models for NPU...",
                            0.0,
                        )
                        for model_name, model_future in sd15_futures.items():
                            if model_future is not None:
                                model_future.result() 
                                self._increment_install_percent(model_id, perc_increment)

                    # Copy shared models to INT8 and FP8 directories
                    for blob_name in shared_models:
                        shutil.copy(
                            os.path.join(install_location, model_fp16, blob_name),
                            os.path.join(install_location, model_int8, blob_name)
                        )
                        if npu_arch.is_at_least(NPUArchitecture.ARCH_5000):
                            shutil.copy(
                                os.path.join(install_location, model_fp16, blob_name),
                                os.path.join(install_location, model_fp8, blob_name)
                            )

                    # Record the npu_driver version that we used to create the blobs.
                    self._update_install_info(
                        model_id,
                        "npu_blob_driver_version",
                        self._npu_driver_version,
                    )

                    config_fp_16 = { 	"power modes supported": "yes",
                                            "best performance" : ["GPU","GPU","GPU","GPU"],
                                                    "balanced" : ["NPU","NPU","GPU","GPU"],
                                       "best power efficiency" : ["NPU","NPU","NPU","GPU"]
                    }
                    config_int8 = { 	"power modes supported": "yes",
                                            "best performance" : ["NPU","NPU","GPU","GPU"],
                                                    "balanced" : ["GPU","NPU","NPU","GPU"],
                                       "best power efficiency" : ["NPU","NPU","NPU","GPU"]
                    }
                    config_fp8  = { 	"power modes supported": "yes",
                                            "best performance" : ["GPU","NPU","NPU","GPU"],
                                                    "balanced" : ["NPU","NPU","GPU","GPU"],
                                       "best power efficiency" : ["NPU","NPU","NPU","GPU"]
                    }
                    

                except Exception:
                    traceback.print_exc()
                    tb_str = traceback.format_exc()
                    self._record_install_error(
                        model_id,
                        "NPU Compilation Routine Failed",
                        tb_str,
                    )
                    return False
        # Specify the file name
        file_name = "config.json"

        # Write the data to a JSON file
        with open(os.path.join(install_location, model_fp16, file_name), 'w') as json_file:
            json.dump(config_fp_16, json_file, indent=4)
        # Write the data to a JSON file
        with open(os.path.join(install_location, model_int8, file_name), 'w') as json_file:
            json.dump(config_int8, json_file, indent=4)
        if npu_arch.is_at_least(NPUArchitecture.ARCH_5000):
            with open(os.path.join(install_location, model_fp8, file_name), 'w') as json_file:
                json.dump(config_fp8, json_file, indent=4)
        return True
