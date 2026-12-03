---
name: add-genai-model
description: Add or evaluate a Hugging Face model or local OpenVINO export for the GIMP Image Generation plug-in. Use when choosing between a pre-exported GenAI pipeline and a Diffusers download-and-convert flow, setting catalog defaults, or verifying text-to-image or inpainting support. Excludes FastSD.
---

# Add a GenAI image model

Start with the exact Hugging Face repo ID, URL, or local export path and the intended task. For an installer entry, aim for a change to the [catalog](../../../gimpopenvino/plugins/openvino_utils/tools/genai_models.json), not a new engine or model-name check. For a local-only export, a catalog edit usually isn't needed.

## 1. Check the source before downloading weights

Read `model_index.json`, the model card, and the actual file listing. For Hugging Face, `https://huggingface.co/api/models/OWNER/MODEL?blobs=true` lists filenames and sizes. Record the revision inspected. Check the pipeline class, supported tasks, precision, license/access requirements, and recommended generation settings. A Hub tag or a successful Diffusers example does **not** establish OpenVINO GenAI support.

| What the source contains | Action |
| --- | --- |
| Complete OpenVINO export | Use the repo directly. Check for the referenced denoiser (`unet` or `transformer`), text encoder(s), VAE, scheduler, and tokenizers. Verify the required IR XML files have matching BIN weights, including tokenizer IR where required. |
| Original Diffusers checkpoint | Verify that the Optimum Intel revision in [setup.py](../../../setup.py) exports this family and the installed GenAI runtime can open the result. Keep component configs, shards, shard indexes and tokenizer assets. Exclude only confirmed duplicates or irrelevant files. |
| Partial export, single-file checkpoint, or unsupported task | Stop before adding an install button that will fail. Name the missing component or unsupported task. If another source is viable, explain the difference and get agreement before substituting it. |
| Complete local export, no installer requested | Point the user to [local discovery](../../../Docs/GIMP_ImageGeneration_Usage.md#adding-a-genai-image-model). No `install_info.json` is required. |

The [installer](../../../gimpopenvino/plugins/openvino_utils/tools/model_manager.py) treats **any** `*/openvino_model.xml` as a pre-export: it will not repair an incomplete IR repo by converting the remaining components. For raw Diffusers sources, reuse its staged export through `optimum_cli_compat.py`. The default weight format is `fp16`; set `weight_format` in the catalog entry for models that need `int4`. Check disk space for source, export and compile cache; confirm before starting a multi-GB download.

## 2. Make the smallest catalog change

- Check for an existing ID, repo, install ID or path first. Add one unique lowercase key with `name` and `repo`. Leave existing IDs and paths intact; use `path` or `install_id` only when necessary.
- Use `defaults` only for justified overrides: `steps`, `min_steps`, `guidance`, `max_guidance`, `negative_prompt`, `default_negative_prompt`, `width`, `height`. Match the specific variant (base vs. distilled); do not infer settings from a similar name. Set `kind` only if `text-to-image` vs. `inpainting` would otherwise be ambiguous. Do not label image editing as inpainting.
- For example, for the original FLUX.2 Klein 4B Diffusers repo, exclude the duplicate root file `flux-2-klein-4b.safetensors`, **not** `*.safetensors`: that wildcard also removes the required component weights. Do not exclude `*.bin` from an IR repo.
- Use the default GPU/CPU profile unless mixed-device inference was tested. Keep FastSD and legacy engines untouched. Update the Image Generation model list in the [README](../../../README.md) when adding a user-facing installer entry.

## 3. Verify and report what actually ran

From the repository root, with the project environment active:

```sh
python -m json.tool gimpopenvino/plugins/openvino_utils/tools/genai_models.json > /dev/null
python -m unittest discover -s testcases -p "test_genai_models.py"
```

These are offline checks; they do not prove that the weights load. When an export is available, use the [standalone runner](../../../testcases/StableDiffusion/stable_diffusion_engine_tc.py) from the checkout:

```sh
python -m testcases.StableDiffusion.stable_diffusion_engine_tc --list -bp "/path/to/weights"
python -m testcases.StableDiffusion.stable_diffusion_engine_tc -bp "/path/to/weights" -m MODEL_ID -d CPU -seed 42 -n 1 -si
```

Use the weights **root**, not the individual export directory. For inpainting, supply `--init-image` and `--mask-image` with same-size inputs. Check the saved image and its dimensions; don't commit it, downloaded weights, or caches. If only a tiny upstream fixture is practical, exercise conversion **and** GenAI inference with that fixture and explicitly distinguish it from the full model.

Report the chosen repo, install ID, source type, defaults and their basis, plus the runtime version, device and outcome of any smoke test. If testing stopped at metadata inspection or offline tests, say so.
