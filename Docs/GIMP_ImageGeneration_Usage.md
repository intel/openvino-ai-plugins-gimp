

# Using Image Generation in GIMP

After installing GIMP and the GIMP AI plugins with OpenVINO™, you can now start GIMP application from Start Menu on Windows, or from the Application Launcher on Linux. If you built GIMP from source on Linux, start it with the launcher script instead (see [Start GIMP](linux_install_guide.md#start-gimp)). 

>Notes: This section runs `SD-1.5 Square (512x512)` as an example. 

## Install Image Generation models
- Open **Layer → OpenVINO-AI-Plugins → Image Generation**.
- Click the **Model** button at the top left. Older screenshots may show the former plug-in name, **Stable Diffusion**.

    ![](figs/stable-diffusion_model1.png)
- In **Image Generation Model Management**, click **Install** next to the model you want.

    ![](figs/stable-diffusion_model2.png)  

 - Download Stable Diffusion 1.5 Square as an instance. 

    ![](figs/stable-diffusion_model3.png)
 
 - You can select multiple models at once, and the Model Manager will queue them for installation.

   ![](figs/stable-diffusion_model3_1.png)
  
 - Once installation process is completed, you will see the "Install" button is updated to "Installed" and you will find the models in the drop-down list

    ![](figs/stable-diffusion_model4.png)
    
    >**Notes:**
    > - The SD 1.5 Square installer provides INT8, INT8A16, and FP16 precision. On systems with an NPU 5000 series or newer (e.g. Intel® Core™ Ultra Series 3, Panther Lake), an FP8 model is also available. The ControlNet entries install FP16. Other entries install the precision shown in their name.
    > - Weights are saved at `C:\Users\<user_name>\openvino-ai-plugins-gimp\weights` on Windows and `~/openvino-ai-plugins-gimp/weights` on Linux, or in the `weights` folder under `GIMP_OPENVINO_MODELS_PATH` if you set that environment variable.
    > - After an NPU driver update, the "Installed" button of models that are compiled for the NPU changes to "Update". Click it to recompile the model for the new driver.

You can also run `python model_setup.py` from the repository root in the plug-in's Python environment. It uses the same catalog as the **Model** window, and also lists the models for the [Image Segmentation plugin](../README.md#openvino-image-segmentation-plugin) (entries named "Image Segmentation: ..."), which the **Model** window does not show (in GIMP, install those with the **Model** button in the Image Segmentation dialog). Enter the number next to the model name in *your* menu; enter `0` to exit.

### FLUX text-to-image models

| Select in Model Manager | Model ID (for the CLI) | What gets installed | Default steps / guidance |
| --- | --- | --- | --- |
| FLUX.1 Schnell [INT4] | `flux_1_schnell_int4` | [OpenVINO's INT4 export](https://huggingface.co/OpenVINO/FLUX.1-schnell-int4-ov); no conversion needed | 4 / 0.0 |
| FLUX.2 Klein 4B [FP16] | `flux_2_klein_4b` | [Black Forest Labs' Diffusers checkpoint](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B); converted locally to FP16 with Optimum Intel | 4 / 1.0 |

For **Klein**, allow about **16 GB for the source download**, plus space for the FP16 export and compilation cache. The installer skips the duplicate root checkpoint but downloads the components needed for conversion. You do not need to run an export command yourself.

After installation, open **Layer → OpenVINO-AI-Plugins → Image Generation** without a layer mask. Select **FLUX.2 Klein 4B [FP16]**, click **Load Models**, enter a prompt, then click **Generate**. Its preset is 512×512; see [Choose the image size](#choose-the-image-size) to change it. On systems with an Intel® Core™ Ultra Series 3 (Panther Lake) or newer NPU and a GPU, Klein also offers **Balanced** (the transformer runs on the NPU) and **Best power efficiency** (the text encoder and transformer run on the NPU) under **Advanced Settings → Power Mode**. Click **Load Models** after changing the power mode. Both FLUX entries hide the negative prompt and initial-image controls. In contrast, SDXL Base accepts a negative prompt, and GenAI inpainting models appear when the layer has a mask. **Advanced Settings** lets you adjust steps and guidance within the selected model's range.

For other models, start with **Advanced Settings** off to use their presets: SD 1.5 LCM uses four steps and SDXL Turbo uses two. When you generate with advanced settings on, the dialog remembers your steps and guidance for that model without applying them to other models.

### Qwen-Image and Z-Image-Turbo

> ⚠️ **Warning:** A **workstation-class system is recommended** for Qwen-Image and Qwen-Image-2.1. They need at least **32 GB of system memory (DDR)** and **32 GB of virtual memory** (page file on Windows, swap on Linux), plus at least **100 GB of free disk space** on the weights drive for model conversion. Check these before you start the install.

Install these text-to-image models from **Model Manager** or `python model_setup.py`. The installer converts the original Diffusers checkpoint locally, using INT4 weights for both Qwen models and FP16 for Z-Image-Turbo. INT4 does not reduce the source download sizes shown below. Allow additional disk space for the export and compilation cache. The plug-in requires OpenVINO and OpenVINO GenAI 2026.5 or newer.

| Select in Model Manager | Model ID | Source download | Default size | Steps | Guidance |
| --- | --- | --- | --- | --- | --- |
| Qwen-Image [INT4] | `qwen_image` | [Qwen/Qwen-Image](https://huggingface.co/Qwen/Qwen-Image), about 58 GB | 1024 x 1024 | 50 | 4.0 |
| Qwen-Image-2.1 [INT4] | `qwen_image_2_1` | [Qwen/Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1), about 33 GB | 1024 x 1024 | 40 | 1.0 |
| Z-Image-Turbo [FP16] | `z_image_turbo` | [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo), about 33 GB | 1024 x 1024 | 9 | 0.0 |

If you already installed a Qwen FP16 export, select the **[INT4]** entry to install the new version alongside it. Your FP16 files are not overwritten. If a previous conversion failed, the installer reuses its saved source checkpoint.

During INT4 conversion, Optimum writes a temporary floating-point export before compressing it. Allow room on the weights drive for that intermediate model as well as the downloaded checkpoint and final export. The installer uses the weights drive rather than the system temp directory for this step.

Open **Image Generation** on a layer without a mask, select the installed model, and click **Load Models**. Both Qwen models accept a negative prompt when guidance is above 1.0; leaving it blank does not disable guidance. Z-Image-Turbo is distilled for unguided generation and does not use a negative prompt.

**Qwen-Image-2.1** uses the [Qwen Research License](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE). This entry supports text-to-image generation, not image editing. Use at least two inference steps; one step can produce a fully transparent image.

### Choose the image size

For the FLUX text-to-image models, Qwen-Image, Qwen-Image-2.1 and Z-Image-Turbo, the dialog shows **Image Size** below the prompts. Set **Width** and **Height** from 256 to 2048 pixels, in steps of 16, then click **Load Models**. These models are compiled for one size at a time, so **Generate** stays unavailable after you change the size until the model is loaded again. Each model remembers the last size you loaded it with. Inpainting models, such as FLUX.1 Fill, use the size of the image you paint on, and other models use their fixed size.

Generation time grows quickly with size. On an Intel® Arc™ Pro B65 with 32 GB, one Qwen-Image-2.1 step took 0.9 s at 1024×1024 and 8.1 s at 2048×2048. Both Qwen models default to 1024×1024.

The first load at a new size compiles the model for that size, which takes longer. The compiled result is kept in the model's `cache` folder, in a subfolder per size. Only the three most recently used sizes are kept, because each can take several gigabytes. For Qwen-Image-2.1, each size takes about 4 GB.

### If installation or startup fails

- If an install fails or is cancelled, select the same model again in the **Model** window or `model_setup.py`. Completed files are reused, even after a restart. An interrupted file resumes from the saved byte when the server supports it; otherwise only that file restarts.
- If GenAI conversion or compilation fails, check the error details, correct the problem, and retry. When Optimum exits with an error, the details include the path to its full `export_output.log`. Conversion uses the saved checkpoint without downloading it again. The previous installation stays in place until the new model is ready.
- The installer removes the download cache after a successful install. To reclaim space from an abandoned install, close the installers and delete only that model's folder under `.model-downloads` in your weights tree. Your next attempt will download it from scratch.
- If an updated catalog or dialog does not appear, reinstall the plug-ins from the updated checkout and fully quit and restart GIMP. An older model-manager process may still be serving the previous version. GIMP's **Windows → Dockable Dialogs → Error Console** shows GIMP messages; on Linux, launch GIMP from a terminal with `gimp --verbose --console-messages` to see Python startup errors as well.

## Adding a GenAI image model

Contributors using Copilot can ask it to **use the `add-genai-model` skill** with a Hugging Face URL or local export path. The [skill](../.github/skills/add-genai-model/SKILL.md) walks through checking the source, adding a catalog entry if needed, and testing generation.

**Already have an OpenVINO export?** Place the entire exported folder under your configured `weights` directory, for example `weights/stable-diffusion-ov/my-model/`. Keep `model_index.json`, the scheduler, tokenizers and component IR files together. Reopen the Image Generation dialog. No catalog entry or `install_info.json` is needed. A raw Diffusers checkout, a standalone `.safetensors` file, or an export the installed OpenVINO GenAI cannot open is not a runnable model. Inpainting entries appear when the active layer has a mask.

**To offer a model in the installer**, add one entry to [genai_models.json](../gimpopenvino/plugins/openvino_utils/tools/genai_models.json). For example:

```json
"flux_1_schnell_int4": {
  "name": "FLUX.1 Schnell [INT4]",
  "repo": "OpenVINO/FLUX.1-schnell-int4-ov",
  "defaults": {"steps": 4, "guidance": 0.0, "max_guidance": 1.0, "negative_prompt": false}
}
```

Use a unique lowercase ID. By default it is also the install ID and the directory name under `weights/stable-diffusion-ov`. Use `install_id` and `path` to preserve an existing installation. `exclude` lists optional download globs; do not exclude the XML or BIN files of a pre-exported repo. Omit `repo` for local-only entries. `kind` can explicitly select `inpainting` or `text-to-image` when the export class name is ambiguous. `weight_format` sets the precision used when converting a Diffusers repo (default `fp16`; the Qwen entries use `int4`); it does not change a pre-exported repo.

Both `model_setup.py` and the GIMP Model Manager use this catalog. They use exported IR directly or convert a Diffusers repo with Optimum, compile for the default device, and publish the finished model. Generation settings come from GenAI unless overridden in `defaults`, which accepts `width`, `height`, `steps`, `min_steps`, `guidance`, `max_guidance`, `negative_prompt` (`false` hides the field) and `default_negative_prompt` (used when the field is blank and guidance is above 1.0). New entries use GPU if present, otherwise CPU; use `split_devices` (and, if needed, `exclude_npu` or `min_npu`) only for models tested with mixed-device inference. `exclude_npu` lists NPU architectures to skip, such as `"3720"`; `min_npu` sets the oldest supported one, such as `"5000"` for Panther Lake. Restart GIMP after installing a new plug-in version.

To check an install without opening GIMP, follow the [standalone examples](../testcases/StableDiffusion/README.md#try-a-genai-model). `--list` reports installed models and the IDs assigned to discovered local exports.

## Generate an image with Stable Diffusion 1.5 INT8A16

Follow these steps to run the Stable Diffusion 1.5 INT8A16 model. For other workflows, see the [Image Generation plug-in overview](../README.md#openvino-image-generation-plugin).

- Following previous section to launch GIMP

    ![](figs/gimp_launch.png)

- Open **Layer → OpenVINO-AI-Plugins → Image Generation**.

    ![](figs/gimp_execute_SD.png)

- Select the model and desired **Power Mode**, then click **Load Models**.

  The progress bar pulses while the model loads or compiles; it does not estimate a percentage. When the model is ready, the bar disappears and **Generate** becomes available. During generation, the bar tracks inference steps.

    ![](figs/gimp_load_model.png)

    > **Notes:** It takes time in this step. 

- Finally, you can optionally enter any text or changes the parameters in the selected field, then click "Generate" to generate image.

    ![](figs/gimp_sd_ui.png)

    >**Notes:**
    > - Only Intel® devices are supported (CPU, NPU, integrated GPU, Intel® discrete GPUs)
    > - Power Mode appears under **Advanced Settings** when the model and available devices offer more than one profile (for SD 1.5 Square, when an NPU is available). Users can select between the following options depending on their use case:
    >   - Best Performance
    >   - Best Power Efficiency
    >   - Balanced
    > - If you wish to generate more images in single run, please modify the Number of Images section.

## Regenerate an image

Each image you generate opens as a new image whose layer is named **Image Generation - _seed_**. The layer also records the settings that produced it:

- Model
- Prompt and negative prompt
- Seed, including a randomly chosen one
- Inference steps and guidance scale
- Strength and initial image
- Output size and power mode
- Plug-in version

The settings are stored with the layer as soon as it is created, before you save. Save as `.xcf` to keep them with the file. PNG and JPEG files do not keep layer data.

To generate the same image again:

1. Select the generated layer.
2. Open **Layer → OpenVINO-AI-Plugins → Image Generation**. The dialog fills in the recorded settings, turns on **Advanced Settings** so the seed and steps are used, and sets **Number of Images** to 1. A message at the bottom of the dialog confirms that settings were loaded from the layer, and notes anything it could not restore.
3. Click **Load Models** if a different model is loaded, then click **Generate**.

You can also change the prompt or another setting before you click **Generate**, to make a variation that keeps the same seed.

If no layer is selected, or the selected layer has no recorded settings, the dialog opens with your last-used settings as usual. Layers generated with older versions of the plug-in have no recorded settings.

The same settings also appear as text in **Image → Image Properties → Comment**. This comment can be included when you export: check **Save comment** in the PNG or JPEG export dialog. Non-ASCII characters in the prompt appear as escape codes there, for example `caf\xe9`. The settings recorded on the layer keep the prompt exactly.

>**Notes:**
> - An identical image needs the same model files, device and OpenVINO version. CPU and GPU results can differ slightly.
> - The original image and mask used for inpainting are not stored. Inpainting models only appear for a layer with a mask, so open the original image, add the same mask, and copy the prompt and seed from the generated image's comment.
> - An initial image chosen from a file is restored if the file still exists. An initial image taken from a canvas layer is not stored, so run from the original image to use it again.
> - This applies to the **Image Generation** plug-in. FastSD does not record settings.
