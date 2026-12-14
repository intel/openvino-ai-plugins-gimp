

# User guide for Windows Users

## Install GIMP AI plugins with OpenVINO™ 

>__Notes:__ 
>This set of plugins only supports Intel® devices. Non-Intel GPUs and NPUs are not supported. 
>NPU is supported on all Intel® Core™ Ultra series processors. 

### Prerequisites

The plugins run inside GIMP (the host application) on the CPU. Model inference is executed by OpenVINO™ and can use the Intel® CPU, Intel® integrated/discrete GPU, or the NPU on Intel® Core™ Ultra processors when the corresponding drivers are installed.

- Hardware:
  - Intel® CPU. For NPU execution, an Intel® Core™ Ultra platform
  - 16GB system memory as minimum requirement. A workstation-class system is recommended for the [Qwen-Image models](./GIMP_ImageGeneration_Usage.md#qwen-image-and-z-image-turbo): they need at least 32GB system memory, 32GB virtual memory (page file) and 100GB of free disk space for model conversion
  - internet connection is required for installation
- Driver:
  - Intel® GPU driver (for GPU execution): Use the most recent driver you have available, e.g. from [Intel® Driver & Support Assistant](https://www.intel.com/content/www/us/en/support/detect.html).
  - Intel® NPU driver (for NPU execution): Use the most recent driver you have available. 
- Software and Package:
  - git
  - python 3.10-3.14
  - VC runtime
  - GIMP 3.0 or newer, e.g. [GIMP 3.2.8](https://download.gimp.org/gimp/v3.2/windows/gimp-3.2.8-setup.exe)
  - [GIMP AI plugins with OpenVINO™ Backend](https://github.com/intel/openvino-ai-plugins-gimp) from Github.

Install the GPU and NPU drivers **before** installing the plugins: the install script records which devices are available. If you install or update a driver later, re-run the install script (see [Updating](#updating)).


### Install Python

>__Notes:__ Use Python `3.12.10` as an example.

Please download the prebuilt Windows x64 package from [link](https://www.python.org/downloads/windows/). After downloading, please following below steps to install the Python package.

- Check "Add Python 3.x to PATH", then click "Install Now"

    ![](figs/python_installation_setup.png)
    ![](figs/python_installation_processing.png)


- Click "Close"

    ![](figs/python_installation_close.png)


### Install Git

>__Notes:__ Use Git `2.43.0` as an example.

Please download the prebuilt Windows x64 package from [link](https://github.com/git-for-windows/git/releases/download/v2.43.0.windows.1/Git-2.43.0-64-bit.exe). After downloading, please following below steps to install the Git.

- Click "Next", then click "Install"

    ![](figs/git_installation_setup_1.png) 

    ![](figs/git_installation_setup_2.png) 

    ![](figs/git_installation_setup_3.png) 

-  Check out "View Release Notes", then click "Close"

    ![](figs/git_installation_close.png) 


### Install Microsoft Visual C++ Redistributable

Please download the latest Visual C++ Redistributable package from MSFT [site](https://aka.ms/vs/17/release/vc_redist.x64.exe). Then, install this package.

![](figs/VC_runtime_intallation.png) 

![](figs/VC_runtime_processing.png) 

![](figs/VC_runtime_close.png) 


### Install GIMP 3.2.8

Please download [GIMP 3.2.8](https://download.gimp.org/gimp/v3.2/windows/gimp-3.2.8-setup.exe) and follow below steps to install GIMP. The GIMP version from the Microsoft Store also works.

- Click "Install for all users (recommended)"

    ![](figs/gimp_installation_install_for_all.png)

- Click "Install"

    ![](figs/gimp_installation_install.png)
    ![](figs/gimp_installation_processing.png)

- Click "Finish" to complete the installation of GIMP

    ![](figs/gimp_installation_finish.png)



### Install GIMP AI plugins
 - Open command prompt and download the latest release from Github by git with below instruction.

    ```sh
    cd C:\Users\Public\
    mkdir GIMP
    cd GIMP
    git clone https://github.com/intel/openvino-ai-plugins-gimp.git
    ```
    > __Notes__:
    > This is an example that will create a `GIMP` folder in `C:\Users\Public\`, and then download the package to `C:\Users\Public\GIMP`, you still can define where to place this package by yourself.

 - Use same command prompt that used in previous steps and follow the command below to install it.

    ```sh
    openvino-ai-plugins-gimp\install.bat
    ```

    This step will take time for downloading necessary packages. It creates the Python virtual environment `gimpenv3` in `C:\Users\Public\GIMP` (next to the cloned repo), installs the required packages and copies the plugins into GIMP's plugin folder. From PowerShell, run `openvino-ai-plugins-gimp\install.ps1` instead; it takes the same options.

    The script detects the installed GIMP version (including the Microsoft Store version) and copies the plugins into that version's plugin folder, e.g. `%APPDATA%\GIMP\3.2\plug-ins` for GIMP 3.2. If it can't find GIMP, it assumes 3.2. Options:
    - `-i` (or `--install_models`): also start the interactive model downloader so you can pick models for **Image Generation** and **Image Segmentation**.
    - `--gimp-version X.Y` (e.g. `--gimp-version 3.0`): install for a specific GIMP version. Run the script once per version to install for several versions side by side.

    The Super Resolution models are included with the plugins. FastSD downloads its models the first time you use them. Image Segmentation models are not bundled, and the Image Segmentation dialog only lists installed models: pick them in the `-i` model setup, or install them later with the **Model** button in the Image Segmentation dialog (see [Downloading more models later](#downloading-more-models-later)).

    > __Important__:
    > The plugins record the location of `gimpenv3`. Don't move or rename `gimpenv3` or the repo after installing. If you do, run `install.bat` again from the folder that contains the repo.

- After creating python environment, gimpenv3, and downloaded necessary packages, you can now launch GIMP application. See the [Usage Guide](GIMP_ImageGeneration_Usage.md) for Running Image Generation example.

### Verify Installation
Open or create an image. **Layer → OpenVINO-AI-Plugins** should list Image Segmentation, Super Resolution, Image Generation and FastSD.

If the menu is missing:
* Check that the plugins are in `%APPDATA%\GIMP\<version>\plug-ins` for your GIMP version, e.g. `%APPDATA%\GIMP\3.2\plug-ins` (folders `sam_ov`, `superresolution_ov`, `stable_diffusion_ov`, `fastsd_ov` and `openvino_utils`). **Help → About GIMP** shows your GIMP version.
* If the install script installed for the wrong version, run it again with `--gimp-version X.Y`.

To check which devices OpenVINO can use:
```sh
C:\Users\Public\GIMP\gimpenv3\Scripts\python.exe -c "import openvino as ov; print(ov.Core().available_devices)"
```
This should print e.g. `['CPU', 'GPU', 'NPU']`. If GPU or NPU is missing, install or update the driver (see [Prerequisites](#prerequisites)) and run `install.bat` again.

### Downloading more models later
You can install models for **Image Generation** at any time from the **Model** button in the Image Generation dialog (see the [Usage Guide](GIMP_ImageGeneration_Usage.md)), or with the console model downloader:
```sh
C:\Users\Public\GIMP\gimpenv3\Scripts\python.exe C:\Users\Public\GIMP\openvino-ai-plugins-gimp\model_setup.py
```
Both offer the same Image Generation models, including [FLUX](./GIMP_ImageGeneration_Usage.md#flux-text-to-image-models) and [Qwen-Image and Z-Image-Turbo](./GIMP_ImageGeneration_Usage.md#qwen-image-and-z-image-turbo).

Install models for **Image Segmentation** with the **Model** button in the Image Segmentation dialog, or with the console model downloader, where they are the entries named "Image Segmentation: ...". The Image Generation **Model** window does not list them. See [Image Segmentation](../README.md#openvino-image-segmentation-plugin) for the available models.

Models are stored in `%USERPROFILE%\openvino-ai-plugins-gimp\weights`, separate from the cloned repo, and are kept when you update or reinstall the plugins. To change the model base directory, set `GIMP_OPENVINO_MODELS_PATH` before installing and keep it set when running the downloader or starting GIMP.

### Model server logs
The Image Generation, FastSD and model management plugins each start a Python model server in the background. On Windows its console window is hidden, and its output goes to a log file in the models folder: `stable_diffusion_server.log`, `fastsd_server.log` or `model_management_server.log`. Each file is overwritten when its server starts. Check these logs if a model fails to load or install.

To show the console windows instead, set `GIMP_OPENVINO_SHOW_CONSOLE` to `1` and restart GIMP:
```sh
setx GIMP_OPENVINO_SHOW_CONSOLE 1
```
To hide them again, run `reg delete HKCU\Environment /v GIMP_OPENVINO_SHOW_CONSOLE /f` and restart GIMP.

### Updating
```sh
cd C:\Users\Public\GIMP\openvino-ai-plugins-gimp
git pull
cd C:\Users\Public\GIMP
openvino-ai-plugins-gimp\install.bat
```
Models you already downloaded are kept. When updating from a version with the old **Semantic Segmentation** plugin, `install.bat` removes that plugin (`semseg_ov`) and its models (`weights\semseg-ov`); use **Image Segmentation** instead and install its models with `install.bat -i` or `model_setup.py`. Also run `install.bat` again after upgrading GIMP to a new minor version (e.g. 3.0 to 3.2), so the plugins are copied to the new version's plugin folder.

### Uninstalling
Run these in a command prompt, with `GIMP_VER` set to the GIMP version the plugins were installed for:
```sh
set GIMP_VER=3.2
for %d in (openvino_utils sam_ov stable_diffusion_ov superresolution_ov fastsd_ov) do rmdir /s /q "%APPDATA%\GIMP\%GIMP_VER%\plug-ins\%d"
rmdir /s /q C:\Users\Public\GIMP\gimpenv3
rmdir /s /q "%USERPROFILE%\openvino-ai-plugins-gimp"
```
If the plugins were installed before Image Segmentation replaced Semantic Segmentation, also run `rmdir /s /q "%APPDATA%\GIMP\%GIMP_VER%\plug-ins\semseg_ov"`. The last command deletes the downloaded models, not the cloned repo. If you set `GIMP_OPENVINO_MODELS_PATH`, delete that folder instead. To remove the repo too, also run `rmdir /s /q C:\Users\Public\GIMP\openvino-ai-plugins-gimp`.
