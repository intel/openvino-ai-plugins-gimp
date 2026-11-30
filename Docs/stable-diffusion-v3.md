# Image generation with Stable Diffusion 3.0 Medium & Stable Diffusion 3.5 Medium Turbo

## Stable Diffusion 3.0 Medium

Stable Diffusion 3 Medium is a Multimodal Diffusion Transformer (MMDiT) text-to-image model that features greatly improved performance in image quality, typography, complex prompt understanding, and resource-efficiency.


More details about model can be found in [model card](https://huggingface.co/stabilityai/stable-diffusion-3-medium-diffusers), [research paper](https://stability.ai/news/stable-diffusion-3-research-paper) and [Stability.AI blog post](https://stability.ai/news/stable-diffusion-3-medium).

## Stable Diffusion 3.5 Medium Turbo

TensorArt Stable Diffusion 3.5 Medium Turbo (SD3.5M Turbo) is a high-performance text-to-image model distilled from StabilityAI's stable-diffusion-3.5-medium. This model emphasizes stability and efficiency, making it suitable for a wide range of art styles and creative expression scenarios.
More details about model can be found in [model card](https://huggingface.co/tensorart/stable-diffusion-3.5-medium-turbo)



## Enabling SD3 Medium in GIMP
These models can't be installed from the Model Manager; convert them yourself with `optimum-cli` as shown below. The commands are for the Windows command prompt; Linux equivalents are given where they differ.

### Converting the Models Using optimum-cli

The steps below use the OpenVINO™ GenAI 2026.5 release. Models exported with a newer OpenVINO™ than the plugins use may not load, so check the plugins' OpenVINO™ version with `gimpenv3\Scripts\python.exe -m pip show openvino` (`gimpenv3/bin/python3 -m pip show openvino` on Linux). If it is older than 2026.5, upgrade it with `gimpenv3\Scripts\python.exe -m pip install --upgrade openvino openvino-genai`. Re-running the install script doesn't upgrade an existing OpenVINO™.

Download the requirements files:
```
powershell -Command "Invoke-WebRequest -Uri 'https://raw.githubusercontent.com/openvinotoolkit/openvino.genai/refs/heads/releases/2026/5/samples/deployment-requirements.txt' -OutFile deployment-requirements.txt"
powershell -Command "Invoke-WebRequest -Uri 'https://raw.githubusercontent.com/openvinotoolkit/openvino.genai/refs/heads/releases/2026/5/samples/export-requirements.txt' -OutFile export-requirements.txt"
powershell -Command "Invoke-WebRequest -Uri 'https://raw.githubusercontent.com/openvinotoolkit/openvino.genai/refs/heads/releases/2026/5/samples/requirements.txt' -OutFile requirements.txt"
```
On Linux:
```
for f in deployment-requirements.txt export-requirements.txt requirements.txt; do
    wget https://raw.githubusercontent.com/openvinotoolkit/openvino.genai/refs/heads/releases/2026/5/samples/$f
done
```

Create & activate a python virtual env (on Linux: `python3 -m venv sd_env` and `source sd_env/bin/activate`):
```
python -m venv sd_env
sd_env\Scripts\activate
```
Install pip packages:
```
pip install -r requirements.txt
```

Note: For Stable Diffusion 3, you may need to log into Hugging Face using a token that has access to SD3 gated repo:
```
hf auth login --token <your_hf_token>
```

The commands below write the models into the plugins' models folder, `%userprofile%\openvino-ai-plugins-gimp\weights` (`~/openvino-ai-plugins-gimp/weights` on Linux). If you set `GIMP_OPENVINO_MODELS_PATH`, use the `weights` folder under that path instead.

### Stable Diffusion 3 Medium Diffusers (FP16):

```
optimum-cli export openvino --model stabilityai/stable-diffusion-3-medium-diffusers --task stable-diffusion --weight-format fp16 %userprofile%\openvino-ai-plugins-gimp\weights\stable-diffusion-ov\stable-diffusion-3.0-medium\square_diffusers
```
On Linux:
```
optimum-cli export openvino --model stabilityai/stable-diffusion-3-medium-diffusers --task stable-diffusion --weight-format fp16 ~/openvino-ai-plugins-gimp/weights/stable-diffusion-ov/stable-diffusion-3.0-medium/square_diffusers
```

### Stable Diffusion 3.5 Medium Turbo (FP16):

```
optimum-cli export openvino --model tensorart/stable-diffusion-3.5-medium-turbo --task stable-diffusion --weight-format fp16 %userprofile%\openvino-ai-plugins-gimp\weights\stable-diffusion-ov\stable-diffusion-3.5-medium\square_turbo
```
On Linux:
```
optimum-cli export openvino --model tensorart/stable-diffusion-3.5-medium-turbo --task stable-diffusion --weight-format fp16 ~/openvino-ai-plugins-gimp/weights/stable-diffusion-ov/stable-diffusion-3.5-medium/square_turbo
```


### Model Installation

After the above models are created, create a file called  `install_info.json` inside the square_turbo & square_diffusers directory. This will ensure that the GIMP plugin will recognize this as a valid model. It should contain the following text:
```
{
    "hf_repo_id": "none",
    "hf_commit_id": "none"
}
```
The plugin writes the model's `config.json` (the devices used for each Power Mode) itself when it detects the model.

Verify that the copied files and directory structure looks as follows:

![](figs/sd3_med_directory.png) 

### Running with GIMP
After completing model installation steps, SD3.5 Medium - Diffuser & Turbo will now be available in the Stable Diffusion UI. 
Note that for SD3.5 Medium Turbo - Select Guidance Scale between 0.0 - 1.0, as anything greater than 1.0 will result in a failure. Also, with the Turbo version one can generate valid images in as few as 4 iterations. 
See the screenshot below:
![](figs/sd3_med_turbo_gimp.png)
