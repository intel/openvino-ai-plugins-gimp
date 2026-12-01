

# Using Stable Diffusion in GIMP

After installing GIMP and the GIMP AI plugins with OpenVINO™, you can now start GIMP application from Start Menu on Windows, or from the Application Launcher in Ubuntu. 

>Notes: This section runs `SD-1.5 Square (512x512)` as an example. 

## Download & Install Stable Diffusion Models
- Once GIMP application is started, Click "__Layer__" \> "__OpenVINO-AI-Plugins__" \> "__Stable diffusion__".
- Once Stable Diffusion Plugin UI opens up, click on Model Button on the top left corner as show in the below picture:

    ![](figs/stable-diffusion_model1.png)
- This now opens the Stable Diffusion Model Management window from where you can install the required models by clicking on "Install" button next to the model name. 

    ![](figs/stable-diffusion_model2.png)  

 - Download Stable Diffusion 1.5 Square as an instance. 

    ![](figs/stable-diffusion_model3.png)
 
 - You can select multiple models at once, and the Model Manager will queue them for installation.

   ![](figs/stable-diffusion_model3_1.png)
  
 - Once installation process is completed, you will see the "Install" button is updated to "Installed" and you will find the models in the drop-down list

    ![](figs/stable-diffusion_model4.png)
    
    >**Notes:**
    > - The downloaded models include INT8, INT8A16, and FP16 precision
    > - Weights is saved at `C:\Users\<user_name>\openvino-ai-plugins-gimp\weights`.



## Adding a GenAI image model

Contributors using Copilot can ask it to **use the `add-genai-model` skill** with a Hugging Face URL or local export path. The [skill](../.github/skills/add-genai-model/SKILL.md) walks through checking the source, adding a catalog entry if needed, and testing generation.

**Already have an OpenVINO export?** Place the entire exported folder under your configured `weights` directory, for example `weights/stable-diffusion-ov/my-model/`. Keep `model_index.json`, the scheduler, tokenizers and component IR files together. Reopen the Stable Diffusion dialog. No catalog entry or `install_info.json` is needed. A raw Diffusers checkout, a standalone `.safetensors` file, or an export the installed OpenVINO GenAI cannot open is not a runnable model. Inpainting entries appear when the active layer has a mask.

**To offer a model in the installer**, add one entry to [genai_models.json](../gimpopenvino/plugins/openvino_utils/tools/genai_models.json). For example:

```json
"flux_1_schnell_int4": {
  "name": "FLUX.1 Schnell [INT4]",
  "repo": "OpenVINO/FLUX.1-schnell-int4-ov",
  "defaults": {"steps": 4, "guidance": 0.0, "max_guidance": 1.0, "negative_prompt": false}
}
```

Use a unique lowercase ID. By default it is also the install ID and the directory name under `weights/stable-diffusion-ov`. Use `install_id` and `path` to preserve an existing installation. `exclude` lists optional download globs; do not exclude the XML or BIN files of a pre-exported repo. Omit `repo` for local-only entries. `kind` can explicitly select `inpainting` or `text-to-image` when the export class name is ambiguous.

Both `model_setup.py` and the GIMP Model Manager use this catalog. They use exported IR directly or convert a Diffusers repo with Optimum, compile for the default device, and publish the finished model. Generation settings come from GenAI unless overridden in `defaults`. New entries use GPU if present, otherwise CPU; use `split_devices` (and, if needed, `exclude_npu`) only for models tested with mixed-device inference. Restart GIMP after installing a new plug-in version.

To check a model without opening GIMP, run `python testcases/StableDiffusion/stable_diffusion_engine_tc.py --list` in the installed environment, then `python testcases/StableDiffusion/stable_diffusion_engine_tc.py -m MODEL_ID -d CPU -niter 1 -si`. For inpainting also supply `--init-image` and `--mask-image`.

## Execute Stable-Diffusion – Stable Diffusion 1.5 INT8A16

Please follow below steps to execute Stable-Diffusion - Stable Diffusion 1.5 INT8A16. For other features, please refer to [OpenVINO™ Image Generator Plugin with Stable Diffusion](https://github.com/intel/openvino-ai-plugins-gimp/tree/main?tab=readme-ov-file#openvino-image-generator-plugin-with-stable-diffusion) section.

- Following previous section to launch GIMP

    ![](figs/gimp_launch.png)

- Click "__Layer__" \> "__OpenVINO-AI-Plugins__" \> "__Stable diffusion__".

    ![](figs/gimp_execute_SD.png)

- Change the selected fields to set "Stable Diffusion" configuration and choose the desired "Power Mode" you want, then click "Load Models" to the load models into the target devices based on your power mode selection. 

    ![](figs/gimp_load_model.png)

    > **Notes:** It takes time in this step. 

- Finally, you can optionally enter any text or changes the parameters in the selected field, then click "Generate" to generate image.

    ![](figs/gimp_sd_ui.png)

    >**Notes:**
    > - Only Intel® devices are supported (CPU, NPU, integraged GPU, Intel® discrete GPUs)
    > - Power Mode is now enabled- Users can select between the following options depending on their use case:
    >   - Best Performance
    >   - Best Power Efficiency
    >   - Balanced
    > - If you wish to generate more images in single run, please modify the Number of Images section.

