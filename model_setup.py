import sys
import os
import traceback
import shutil
from pathlib import Path

from gimpopenvino.plugins.openvino_utils.tools.model_manager import ModelManager
from gimpopenvino.plugins.openvino_utils.tools.openvino_common.sam_run_ov import (
    SAM_MODELS, convert_model as convert_sam_model, is_model_converted as is_sam_model_converted,
)
from gimpopenvino.plugins.openvino_utils.tools.openvino_common.gigagan_run_ov import (
    convert_model as convert_gigagan_model, is_model_converted as is_gigagan_model_converted,
)

from gimpopenvino.install_utils import base_model_dir

def sam_model_details(weight_path):
    """Image segmentation (SAM) models, in the same form as ModelManager's installable model details."""
    return [{
        "id": name,
        "name": f"Image Segmentation: {model['name']}",
        "install_status": "installed" if is_sam_model_converted(weight_path, name) else "not_installed",
        "sam": True,
    } for name, model in SAM_MODELS.items()]


def gigagan_model_details(weight_path):
    """GigaGAN super resolution model, in the same form as ModelManager's installable model details."""
    return [{
        "id": "gigagan",
        "name": "Super Resolution: GigaGAN (AuraSR-v2, 4x)",
        "install_status": "installed" if is_gigagan_model_converted(weight_path) else "not_installed",
        "gigagan": True,
    }]


def main():
    try:
        weight_path = os.path.join(base_model_dir,"weights")

        #Move to a temporary working directory in a known place.
        # This is where we'll be downloading stuff to, etc.
        tmp_working_dir=os.path.join(weight_path, '..', 'mms_tmp')

        #if this dir doesn't exist, create it.
        if not os.path.isdir(tmp_working_dir):
            os.mkdir(tmp_working_dir)

        # go there.
        os.chdir(tmp_working_dir)

        model_manager = ModelManager(weight_path)

        # we want to display progress bars in the running terminal.
        model_manager.show_hf_download_tqdm = True

        while True:
            installed_models, installable_model_details = model_manager.get_all_model_details()
            installable_model_details = installable_model_details + sam_model_details(weight_path)
            installable_model_details = installable_model_details + gigagan_model_details(weight_path)

            user_choice_to_model_id = {}
            for i in range(0, len(installable_model_details)):
                install_details = installable_model_details[i]
                user_choice_to_model_id[str(i + 1)] = install_details

            print("=========Choose models to download=========")
            for user_choice_val, install_details in user_choice_to_model_id.items():
                install_detail_full_name = install_details["name"]
                install_status = install_details["install_status"]
                if install_status == "installed":
                    install_status = "(Installed)"
                else:
                    install_status = ""
                print(f"{user_choice_val}  - {install_detail_full_name} {install_status}")

            print("0  - Exit model setup")
            choice = input("Enter the number for the model you want to download.\nSpecify multiple options using spaces: ")

            choices = choice.split()

            for ch in choices:
                if ch == "0":
                    print("Exiting Model setup...")
                    return

                if ch in user_choice_to_model_id:
                    install_details = user_choice_to_model_id[ch]
                    model_id = install_details["id"]
                    if install_details.get("sam"):
                        # Like sam_ov.py --convert, don't download and convert an installed model again.
                        if is_sam_model_converted(weight_path, model_id):
                            print(f"{install_details['name']} is already installed.")
                            continue
                        try:
                            convert_sam_model(weight_path, model_id)
                        except Exception:
                            print(f"Failed to install {install_details['name']}:")
                            traceback.print_exc()
                    elif install_details.get("gigagan"):
                        if is_gigagan_model_converted(weight_path):
                            print(f"{install_details['name']} is already installed.")
                            continue
                        try:
                            convert_gigagan_model(weight_path)
                        except Exception:
                            print(f"Failed to install {install_details['name']}:")
                            traceback.print_exc()
                    elif not model_manager.install_model(model_id):
                        summary, details = model_manager.get_error_details(model_id)
                        print(f"Failed to install {install_details['name']}: {summary}")
                        if details != "None":
                            print(details)
                else:
                    print(f"Invalid choice: {ch.strip()}")
    except Exception as e:
        traceback.print_exc()
        return

if __name__ == "__main__":
    main()
