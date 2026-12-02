

# User guide for Windows Users

## Install GIMP AI plugins with OpenVINO™ 

>__Notes:__ 
>This set of plugins only supports Intel® devices. Non-Intel GPUs and NPUs are not supported. 
>NPU is supported on all Intel® Core™ Ultra series processors. 

### Pre-requisite for execution on Intel® NPU

- Hardware:
  - Intel® Core™ Ultra platform
  - 16GB system memory as minimum requirement
  - internet connection is required for installation
- Driver:
  - Intel® NPU driver: Use the most recent driver you have available. 
- Software and Package:
  - git
  - python 3.10-3.14
  - VC runtime
  - [GIMP 3.2.8](https://download.gimp.org/gimp/v3.2/windows/gimp-3.2.8-setup.exe)
  - [GIMP AI plugins with OpenVINO™ Backend](https://github.com/intel/openvino-ai-plugins-gimp) from Github.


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

Please download [GIMP 3.2.8](https://download.gimp.org/gimp/v3.2/windows/gimp-3.2.8-setup.exe) and follow below steps to install GIMP.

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

    This step will take time for downloading necessary packages.

    The script detects the installed GIMP version and copies the plugins into that version's plugin folder, e.g. `%APPDATA%\GIMP\3.2\plug-ins` for GIMP 3.2. Add `-i` to also download models for **Image Generation**, or `--gimp-version X.Y` (e.g. `--gimp-version 3.0`) to install for a specific GIMP version. If you later upgrade GIMP to a new minor version (e.g. 3.0 to 3.2), run `install.bat` again.

    To install a model later, use the **Model** button in the Image Generation dialog, or run `gimpenv3\Scripts\python.exe openvino-ai-plugins-gimp\model_setup.py` from `C:\Users\Public\GIMP` for the layout above. Both offer the same models, including [FLUX](./GIMP_StableDiffusion_Usage.md#flux-text-to-image-models) and [Qwen-Image and Z-Image-Turbo](./GIMP_StableDiffusion_Usage.md#qwen-image-and-z-image-turbo).

- After creating python environment, gimpenv3, and downloaded necessary packages, you can now launch GIMP application. See the [Usage Guide](GIMP_StableDiffusion_Usage.md) for Running Image Generation example.