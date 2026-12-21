# OpenVINO™ AI Plugins for GIMP [![Mentioned in Awesome OpenVINO](https://awesome.re/mentioned-badge-flat.svg)](https://github.com/openvinotoolkit/awesome-openvino)

<br>Dedicated for GIMP 3 (3.0 or newer, tested with 3.2), Python 3.10 - 3.14 and OpenVINO™.<br> :star: :star: :star: :star: are welcome.<br>

## Current list of plugins:
1. Super-Resolution 
2. Image Segmentation (SAM, SlimSAM, SAM 2.1)
3. Image Generation
    * SD 1.5
    * SD 1.5 LCM
    * SD 1.5 Inpainting 
    * SD 1.5 Controlnet-OpenPose 
    * SD 1.5 Controlnet-CannyEdge 
    * SD 1.5 Controlnet-Scribble 
    * SD 1.5 Controlnet-Reference-Only 
    * SDXL (Turbo, Base)
    * SDXL Inpainting 
    * SD 3.0 Medium
    * SD 3.5 Medium Turbo
    * FLUX.1 Schnell [INT4]
    * [FLUX.2 Klein 4B [FP16]](./Docs/GIMP_ImageGeneration_Usage.md#flux-text-to-image-models)
    * [Qwen-Image [INT4], Qwen-Image-2.1 [INT4] and Z-Image-Turbo [FP16]](./Docs/GIMP_ImageGeneration_Usage.md#qwen-image-and-z-image-turbo) (⚠️ a workstation-class system is recommended for the Qwen models: they need at least 32 GB of system memory, 32 GB of virtual memory and 100 GB of free disk space for model conversion)
    * [Other locally exported OpenVINO GenAI image models](./Docs/GIMP_ImageGeneration_Usage.md#adding-a-genai-image-model)
    
4. [FastSD](https://github.com/rupeshs/fastsdcpu) 
    * rupeshs/sd-turbo-openvino
    * rupeshs/sdxs-512-0.9-openvino
    * rupeshs/SDXL-Lightning-2steps-openvino-int8
    * rupeshs/sdxl-turbo-openvino-int8
    * rupeshs/LCM-dreamshaper-v7-openvino
    * rupeshs/sd15-lcm-square-openvino-int8
    * OpenVINO/FLUX.1-schnell-int4-ov
    * rupeshs/sana-sprint-0.6b-openvino-int4
    * rupeshs/flux2-klein-4b-int4-ov
    * rupeshs/flux3-image-klein-int4-ov
    * rupeshs/iris-3b-int8-ov
5. [AI Chat](#openvino-ai-chat-plugin) (experimental): type what you want and it runs Image Generation, Super Resolution or Image Segmentation

# Objectives
1. Provides a set of OpenVINO™ based plugins that add AI features to GIMP. 
2. Serve as a reference code for how to make use of OpenVino in GIMP application for inferencing on Intel® Devices. 
3. Add AI to routine image editing workflows. 

# Contribution
Welcome people interested in contribution!
Please raise a PR for any new features, modifications, or bug fixes.

# Use with GIMP
![gimp-screenshot](gimp-screenshot.PNG)

## Installation Steps
### Windows
For detailed steps and tips please refer [User guide for Windows](./Docs/user_guide_for_windows_users.md).

### Linux
The plugins require GIMP 3.0 or newer. This plugin is tested on Ubuntu 24.04. On distributions that support snaps you can install GIMP and the plugins from the Snap Store. Otherwise, use GIMP from your distribution's packages if it provides 3.0 or newer, or build it from source. Flatpak is not supported.<br>
For detailed steps and tips please refer to [Linux Installation Guide](./Docs/linux_install_guide.md).

# OpenVINO™ Image Generation Plugin
Open **Model** to install a model before generating. The [Image Generation guide](./Docs/GIMP_ImageGeneration_Usage.md) covers the shared GUI/CLI catalog, local OpenVINO exports, and installation errors. FastSD uses a separate model manager.

#### A. Prompt to Image
1. You can start with a blank canvas or create/choose a layer
2. Select **Layer → OpenVINO-AI-Plugins → Image Generation**.
3. Choose an installed model. Under **Advanced Settings**, **Power Mode** appears only if the model and available devices offer more than one profile.
4. Click **Load Models** and wait for it to finish. Load again if you change the model or power mode; otherwise, use **Generate** for subsequent prompts.
5. Enter prompt and other parameters
6. Click on “Generate”. Wait for the total inference steps to get completed.

Each generated layer records the model, prompt, seed and other settings that produced it. Select that layer and open **Image Generation** again to load them; see [Regenerate an image](./Docs/GIMP_ImageGeneration_Usage.md#regenerate-an-image).

#### B. Image to Image
These steps apply to models that show **Use Initial Image**, such as the SD 1.5 Square models. Models that run through OpenVINO GenAI (SD 1.5 LCM, SDXL, SD 3, FLUX, Qwen-Image, Z-Image-Turbo and local exports) generate from the text prompt only.
1. Create or choose a layer or open an image
2. Follow steps 2,3,4,5 from section A.
3. Select "Use Initial Image"
4. By default the opened image in canvas will be used as initial image to the model. You can also select a different image by browsing from files.
5. Click on “Generate”. Wait for the total inference steps to get completed.

#### C. Stable-Diffusion-1.5 / SDXL Inpainting - Make sure to download and convert the model during install process.
1. Choose a layer or Open an image of size 512x512. (Currently works best with this resolution)
2. Use "Free select tool" to select the area in your image that you wish to change.
3. Right click on your image and click on "Add layer mask". Then choose "Selection" in "Initialize layer Mask to". This should create a mask with your selection.
4. Follow steps 2,3,4,5 from section A. Please note that you will only see the inpainting models in the drop down menu, if you added a mask layer to your image.
5. Click on “Generate”. Wait for the total inference steps to get completed.

#### D. Stable-Diffusion-1.5 Controlnet-Openpose - Make sure to download and convert the model during install process.
1. Open an image with some pose that you want to see in new image.
2. Select **Layer → OpenVINO-AI-Plugins → Image Generation**.
3. Choose the Stable Diffusion 1.5 [Controlnet OpenPose] [FP16] model from the drop down list.
4. "Use Initial Image" is selected automatically for ControlNet models and cannot be cleared. The image open in the canvas is used unless you browse to a different file.
5. Follow steps 4,5 from section A.
6. Click on “Generate”. Wait for the total inference steps to get completed.

#### E. Stable-Diffusion-1.5 Controlnet-CannyEdge - Make sure to download and convert the model during install process.
1. Open an image that you want to use for generating the new image.
2. Select **Layer → OpenVINO-AI-Plugins → Image Generation**.
3. Choose the Stable Diffusion 1.5 [Controlnet Canny] [FP16] model from the drop down list.
4. "Use Initial Image" is selected automatically for ControlNet models and cannot be cleared. The image open in the canvas is used unless you browse to a different file.
5. Follow steps 4,5 from section A.
6. Click on “Generate”. Wait for the total inference steps to get completed.


#### F. Stable-Diffusion-1.5 Controlnet-Scribble - Make sure to download and convert the model during install process.
1. Open an image that you want to use for generating the new image.
2. Select **Layer → OpenVINO-AI-Plugins → Image Generation**.
3. Choose the Stable Diffusion 1.5 [Controlnet Scribble] [FP16] model from the drop down list.
4. "Use Initial Image" is selected automatically for ControlNet models and cannot be cleared. The image open in the canvas is used unless you browse to a different file.
5. Follow steps 4,5 from section A.
6. Click on “Generate”. Wait for the total inference steps to get completed.

#### G. Stable-Diffusion-1.5 Controlnet-Reference-Only - Make sure to download and convert the model during install process.
The generated image follows the style and content of a reference image.
1. Open the image that you want to use as the reference.
2. Select **Layer → OpenVINO-AI-Plugins → Image Generation**.
3. Choose the Stable Diffusion 1.5 [Controlnet Reference-Only] [FP16] model from the drop down list.
4. "Use Initial Image" is selected automatically for ControlNet models and cannot be cleared. The image open in the canvas is used unless you browse to a different file.
5. Follow steps 4,5 from section A.
6. Click on “Generate”. Wait for the total inference steps to get completed.

#### H. Stable-Diffusion-3.0 Medium & Stable-Diffusion-3.5 Medium Turbo
Please see [Stable Diffusion 3 User Guide](./Docs/stable-diffusion-v3.md) for details
_With Advanced Setting and Power Mode_
For SD3.5 Medium Turbo - The dialog limits Guidance Scale to 0.0 - 1.0. Also, with the Turbo version one can generate valid images in as few as 4 iterations.<br>
⚠️ **Disclaimer**  
The very first time you do "Load Models", it may take a few minutes. Subsequent runs will be much faster once the model is cached.

#### I. SDXL 
For SDXL Turbo - The dialog limits Guidance Scale to 0.0 - 1.0. Also, for number of inference steps use between 2-5 for best result.<br>
⚠️ **Disclaimer**  
The very first time you do "Load Models", it may take a few minutes. Subsequent runs will be much faster once the model is cached.

![](gifs/stable-diffusion2.png)

### OpenVINO™ Image Segmentation Plugin
**Layer → OpenVINO-AI-Plugins → Image Segmentation** segments objects with [Segment Anything (SAM)](https://segment-anything.com/) and [SAM 2](https://ai.meta.com/sam2/) models. It replaces the earlier Semantic Segmentation plugin (deeplabv3 and semantic-segmentation-adas-0001); reinstalling the plugins removes that plugin and its models.

**Installing models.** Image Segmentation models are not bundled with the plugins, and the dialog only lists models that are installed. Install them in either of these ways:
- In GIMP: click the **Model** button in the Image Segmentation dialog. The model installer lists every model with its download size; click **Install** to download and convert a model (with a progress bar and **Cancel**) or **Remove** to delete one. Installs run one at a time and further installs wait in a queue. The installer opens in its own window, so you can keep using the Image Segmentation dialog while models install; the **Model** list updates as soon as a model is installed or removed. Closing the installer, or the Image Segmentation dialog, asks before stopping a running install. If no model is installed yet, the installer opens by itself when you start the plugin.
- While installing the plugins: the model setup that `install.sh -i` / `install.bat -i` starts (or `model_setup.py` later, see the install guides) lists the "Image Segmentation" models in the same menu as the Image Generation models.

Each model is downloaded from Hugging Face and converted to OpenVINO™ into `weights/sam-ov` in the models folder, which takes a few minutes and several GB of memory for the larger models. If an install fails, the installer shows the error and keeps its log (`sam_install_<model>_<id>.log`) in the models folder. Available models:

| Model | Notes |
| --- | --- |
| SlimSAM-77 (fast) | Pruned SAM; the fastest model |
| SAM ViT-Base, ViT-Large, ViT-Huge | Original SAM; larger is more accurate and slower |
| SAM 2.1 Hiera-Tiny, Small, Base+, Large | SAM 2.1 gives cleaner whole-object masks; Tiny or Small is a good balance of quality and speed |

Models can also be installed from a script with the plug-in's Python environment: `python <plug-ins folder>/openvino_utils/tools/sam_ov.py --convert slimsam-77,sam2.1-hiera-small` (or `all`; `--list` shows the model names, `--force` converts a model again).

**Using the plugin.** The dialog has these options:
- **Model** - pick one of the installed models from the list. The **Model** button next to it opens the model installer.
- **Device Name** - CPU, GPU or NPU for the image encoder. The mask decoder runs on CPU when NPU is chosen.
- **Mode**
  - **Selection box / path points** - before running the plugin, draw a rough selection around the object and/or use the Paths tool to place anchors on the object, and keep that path selected. The bounding box of the selection and the anchors of the selected paths are the prompts. Anchors of a selected path whose name starts with `-` (e.g. `-exclude`) mark areas to leave out.
  - **Everything (automatic)** - segments every object it finds and adds a color-coded "Image Segmentation" layer at 60% opacity.
- **Output** (selection mode) - **Selection** replaces the selection with the segmented object and also saves it as an "Image Segmentation" channel; **Cutout layer** adds the object as a new "Image Segmentation" layer.
- **Points per side** (everything mode) - how many prompt points are tried (16 means a 16x16 grid). More points find smaller objects but take longer.

The image is encoded once; running the plugin again on an unchanged image with the same model reuses it, so refining prompts is fast. When the plugin is called from a script (non-interactively), a model that is not installed yet is downloaded and converted on first use.

### OpenVINO™ Super Resolution Plugin
![](gifs/super-res.webp)

Models: `esrgan`, `sr_1033` and `sr_1032` are included with the plugins. **GigaGAN (AuraSR-v2, 4x)** is a GAN upsampler that restores more detail. Adobe has not released GigaGAN weights, so it uses [fal/AuraSR-v2](https://huggingface.co/fal/AuraSR-v2) (Apache 2.0), an open GigaGAN-based model. The first time it is used, about 2.4 GB is downloaded and converted to OpenVINO (a ~400 MB model); you can also install it ahead of time with the `-i` model setup or `python -m gimpopenvino.plugins.openvino_utils.tools.openvino_common.gigagan_run_ov`. It runs on CPU, GPU and NPU and always upscales 4x; smaller scales are downsampled from the 4x result.

### FastSD Plugin
![FastSD plugin screenshot](gifs/fastsd-plugin.png)

FastSD is a faster version of stable diffusion based on Latent Consistency Models and Adversarial Diffusion Distillation. It Supports CPU/GPU/NPU faster inference using OpenVINO.
- FastSD models can be edited by using the FastSD Model Manager, see [Using a custom FastSD model](#using-a-custom-fastsd-model)
- ⚠️ Models are downloaded at runtime, the first time the model is used, hence the initial generation may take some time. Subsequent image generation will be more performant.

Note: For NPU usage please use the `rupeshs/sd15-lcm-square-openvino-int8` model.

#### Using a custom FastSD model
Besides the default models, you can add your own model, either from Hugging Face or from a folder on your computer.

1. Open the plugin from Layer -> OpenVINO-AI-Plugins -> FastSD
2. Click "Edit", next to the model drop down list, to open the FastSD Model Manager
3. Enter one of the following and click "Add"
    * A Hugging Face model ID, for example `your-username/LCM-dreamshaper-7-openvino`
    * The full path of a local model folder, for example `E:\models\juggernaut-sdxl_lightning-lcm-ov` or `/home/user/models/juggernaut-sdxl_lightning-lcm-ov`. Enter the path without quotes or a trailing slash.

    ![FastSD Model Manager](gifs/fastsd-model-manager.png)

4. Click "Close", then reopen the FastSD plugin when prompted
5. Choose your model and device from the drop down lists and click "Load". Wait for it to complete.
6. Enter a prompt, set the number of inference steps and a guidance scale of 1.0, and click "Generate"

To remove a model from the list click "Delete" next to it. This does not delete the model files. "Reset" restores the default list. On Windows, running `install.bat` again also restores the default list.

**Model requirements**
- Only Stable Diffusion 1.5 and SDXL custom models with LCM merged are supported.
- Models must be in OpenVINO format. Use [lcm-openvino-converter](https://github.com/rupeshs/lcm-openvino-converter) to merge LCM and convert your model.
- For SDXL models, the model folder name must contain `xl`, for example `my-sdxl-lcm-ov`.


### OpenVINO™ AI Chat Plugin
> ⚠️ **Experimental.** AI Chat is a new feature. It uses a small language model that can misread a request, and it has only been tested on Windows 11 with GIMP 3.2. Check the card before you click **Run**, and expect behavior and settings to change. Feedback and bug reports are welcome.

**Layer → OpenVINO-AI-Plugins → AI Chat (Experimental)** opens a chat window. Instead of opening a plugin dialog and setting its options, you type what you want, for example `generate a watercolor fox in a forest, use LCM, seed 42` or `upscale this 2x on the GPU`. A small language model works out which plugin to run and with which settings, then shows what it will do as a card. Click **Run** to start it; nothing runs, and no model is downloaded, before you confirm. AI Chat works with the **Image Generation**, **Super Resolution** and **Image Segmentation** plugins; the FastSD plugin is not available from chat. Everything runs on your computer.

The first time the chat opens, it downloads its language model (Qwen2.5 1.5B, INT4) if it is missing.

**What you can ask for**

| You say | What runs |
| --- | --- |
| `generate a dog on a bench` | Image Generation, text to image, with any installed model. Settings such as `use sdxl turbo`, `20 steps`, `seed 42` or `1024x1024` are read from the sentence. The result opens as a new image |
| `make this look like a painting` | Image Generation, image to image, on the selected layer |
| `inpaint the selection with a red door` | Inpainting (SD 1.5, SDXL or FLUX.1 Fill). The selection is the mask, and the result is added as a new top layer |
| `upscale this 2x on the GPU` | Super Resolution with any installed model, including GigaGAN. The result opens as a new image |
| `segment this image`, `cut out the dog as a layer` | Image Segmentation. Your selection or path is the hint, and the result is a selection or a layer |
| `install sdxl turbo`, `install gigagan`, `install slimsam` | Downloads and installs a model, with progress shown in the chat. You can keep chatting while it downloads |
| `what models do I have?`, `which models suit my PC?` | Lists the installed models, or advises which models your CPU, GPU, NPU and memory can run. Nothing is run |
| `how do I update the plugins?` | Answers from this README and the user guides, with a link to the section |

For Super Resolution and Image Segmentation you can add `on the CPU`, `on the GPU` or `on the NPU`; CPU is the default. For Image Generation the power mode decides the devices. The model, power mode, upscaling model and segmentation model you pick are remembered for the rest of the chat; steps, seed, size and device apply to one request only. If the model you ask for is missing, the chat lists what is installed.

**Using the window**
- **Target image** - the target dropdown in the chat window picks the image the action works on. GIMP does not tell plugins which image is active, so choose it here. New images appear in the list.
- **Up / Down** in the message box step through earlier messages, as in a shell. The history is kept between sessions.
- **New chat** clears the conversation and the remembered settings.
- **Settings** picks the chat model and the device it runs on. The button next to the model reads **Installed** or **Install selected model**.

**Your messages stay on your computer.** The chat model is a small OpenVINO GenAI model that runs in a separate process on your computer. There is no cloud service and no API key: your messages and images are never sent anywhere. The only downloads are the models themselves (from Hugging Face), and only after you confirm them.

**Limits**
- Tested on Windows 11 with GIMP 3.2. The chat model is small, so unusual wording may be misread; check the card before you click **Run**.
- One action runs at a time. FastSD and ControlNet are not available from chat, and Stable Diffusion cannot be pointed at a device from chat.
- Hardware advice uses estimated memory needs, not measurements.

# Acknowledgements
* Plugin architecture inspired from GIMP-ML - https://github.com/kritiksoman/GIMP-ML/tree/GIMP3-ML
* Stable Diffusion Engine - https://github.com/bes-dev/stable_diffusion.openvino
* GigaGAN upsampler - AuraSR by fal.ai: https://huggingface.co/fal/AuraSR-v2, https://github.com/fal-ai/aura-sr
* Rupesh Sreeraman for his contribution of FastSD to the repo, and for being an Intel&reg; Software Innovator for OpenVINO&trade; champion! - https://github.com/rupeshs

# License
Apache 2.0

# Disclaimer
Stable Diffusion’s data model is governed by the Creative ML Open Rail M license, which is not an open source license.
https://github.com/CompVis/stable-diffusion. Users are responsible for their own assessment whether their proposed use of the project code and model would be governed by and permissible under this license.
