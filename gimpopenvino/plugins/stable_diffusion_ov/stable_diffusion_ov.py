#!/usr/bin/env python3
# Copyright(C) 2022-2023 Intel Corporation
# SPDX - License - Identifier: Apache - 2.0

# coding: utf-8
"""
Generate an image using a prompt and, for supported models, the current layer.
"""

import gi

gi.require_version("Gimp", "3.0")
gi.require_version("GimpUi", "3.0")
gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
from gi.repository import Gimp, GimpUi, GObject, GLib, Gio, Gtk, Gdk
import gettext
import subprocess
import json
# import pickle
import os
import sys
import socket
from enum import IntEnum

import glob
from pathlib import Path

HOST = "127.0.0.1"  # The server's hostname or IP address
PORT = 65432  # The port used by the server

sys.path.extend([os.path.join(os.path.dirname(os.path.realpath(__file__)), "..","openvino_utils")])
from plugin_utils import *
from model_management_window import (ModelManagementWindow, ensure_model_management_server,
                                     fetch_model_details, model_management_server_running)
from tools.tools_utils import (base_model_dir, config_path_dir, SDOptionCache, start_model_server,
    server_log_path, show_server_console)

_ = gettext.gettext
image_paths = {
    "logo": os.path.join(
        os.path.dirname(os.path.realpath(__file__)), "..", "openvino_utils", "images", "plugin_logo.png"
    ),
    "error": os.path.join(
        os.path.dirname(os.path.realpath(__file__)), "..", "openvino_utils", "images", "error_icon.png"
    ),
}

# Generation settings are stored on each generated layer as a persistent parasite,
# so they live with the image in memory and are saved inside XCF files.
GENERATION_PARASITE = "openvino-sd-params"
GENERATION_KEYS = ("model_name", "prompt", "negative_prompt", "seed", "num_infer_steps",
                   "guidance_scale", "strength", "src_width", "src_height", "power_mode",
                   "initial_image")
INIT_LAYER_IMAGE = "layer_init_image.png"


def _ascii_bytes(text):
    # Parasite data is kept ASCII-only so it is valid whether the binding treats
    # the buffer as signed or unsigned bytes.
    return list(text.encode("ascii", "backslashreplace"))


def store_generation_params(image, layer, sd_data, plugin_version):
    params = {key: sd_data.get(key) for key in GENERATION_KEYS}
    params["plugin_version"] = plugin_version
    try:
        blob = json.dumps(params)  # ensure_ascii keeps non-ASCII prompts round-trippable
        layer.attach_parasite(
            Gimp.Parasite.new(GENERATION_PARASITE, Gimp.PARASITE_PERSISTENT, _ascii_bytes(blob)))
    except Exception as e:
        print(f"Could not store generation settings on the layer: {e}")

    # Human-readable copy in Image > Image Properties > Comment (also exportable to PNG/JPEG).
    comment = "\n".join(f"{key}: {value}" for key, value in params.items()
                        if value not in (None, ""))
    try:
        image.attach_parasite(
            Gimp.Parasite.new("gimp-comment", Gimp.PARASITE_PERSISTENT, _ascii_bytes(comment) + [0]))
    except Exception as e:
        print(f"Could not store the image comment: {e}")


def read_generation_params(drawable):
    try:
        parasite = drawable.get_parasite(GENERATION_PARASITE)
        if parasite is None:
            return None
        data = parasite.get_data()
        if isinstance(data, tuple):
            data = data[0]
        params = json.loads(bytes(b & 0xFF for b in data).decode("ascii"))
        return params if isinstance(params, dict) else None
    except Exception as e:
        print(f"Could not read generation settings: {e}")
        return None


# Set once the dialog has loaded its model list in this GIMP session. Each dialog runs in a
# new plug-in process, so this is kept in GIMP as a global parasite. It is not persistent,
# so GIMP forgets it on exit.
SESSION_PARASITE = "openvino-sd-session"

# Length of the fade from the first-open logo to the form, in milliseconds.
FADE_MS = 300
# On later opens the model server is already running and returns the model list in
# milliseconds. Wait this long for it before showing the dialog, so the form is drawn once
# in its final state; if the list takes longer, show the logo as on the first open.
LATER_OPEN_WAIT_S = 0.5


def opened_earlier_this_session():
    try:
        return Gimp.get_parasite(SESSION_PARASITE) is not None
    except Exception as e:
        print(f"Could not check the session marker: {e}")
        # Without the marker, a running model server means the dialog was used before.
        return model_management_server_running()


def mark_opened_this_session():
    try:
        Gimp.attach_parasite(Gimp.Parasite.new(SESSION_PARASITE, 0, [1]))
    except Exception as e:
        print(f"Could not set the session marker: {e}")


def find_generation_params(image, drawables):
    """Settings recorded on the selected layer, or None if there are none."""
    if not image:
        return None
    if drawables is None:
        drawables = []
    elif not isinstance(drawables, (list, tuple)):
        drawables = [drawables]
    candidates = list(drawables)
    if not candidates:
        try:
            candidates = list(image.get_selected_layers())
        except Exception:
            candidates = []
    for drawable in candidates:
        params = read_generation_params(drawable)
        if params:
            return params
    return None


class StringEnum:
    """
    Helper class for when you want to use strings as keys of an enum. The values would be
    user facing strings that might undergo translation.

    The constructor accepts an even amount of arguments. Each pair of arguments
    is a key/value pair.
    """

    def __init__(self, *args):
        self.keys = []
        self.values = []

        for i in range(len(args) // 2):
            self.keys.append(args[i * 2])
            self.values.append(args[i * 2 + 1])

    def get_tree_model(self):
        """Get a tree model that can be used in GTK widgets."""
        tree_model = Gtk.ListStore(GObject.TYPE_STRING, GObject.TYPE_STRING)
        for i in range(len(self.keys)):
            tree_model.append([self.keys[i], self.values[i]])
        return tree_model


class ModelsEnum:
    def __init__(self, model_list):
        self.keys = []
        self.values = []
        for model in model_list:
            self.keys.append(model["id"])
            self.values.append(model["name"])

    def get_tree_model(self):
        """Get a tree model that can be used in GTK widgets."""
        tree_model = Gtk.ListStore(GObject.TYPE_STRING, GObject.TYPE_STRING)
        for i in range(len(self.keys)):
            tree_model.append([self.keys[i], self.values[i]])
        return tree_model


class DeviceEnum:
    def __init__(self, supported_devices):
        self.keys = []
        self.values = []
        for i in supported_devices:
            self.keys.append(i)
            self.values.append(i)


    def get_tree_model(self):
        """Get a tree model that can be used in GTK widgets."""
        tree_model = Gtk.ListStore(GObject.TYPE_STRING, GObject.TYPE_STRING)
        for i in range(len(self.keys)):
            tree_model.append([self.keys[i], self.values[i]])
        return tree_model

    def get_tree_model_no_npu(self):
        """Get a tree model that can be used in GTK widgets."""
        tree_model = Gtk.ListStore(GObject.TYPE_STRING, GObject.TYPE_STRING)

        for i in range(len(self.keys)):
            if self.keys[i] != "NPU":
                tree_model.append([self.keys[i], self.values[i]])
        return tree_model

class SDDialogResponse(IntEnum):
    LoadModelComplete = 777
    RunInferenceComplete = 778
    ProgressUpdate = 779
    LoadModelFailed = 780
    ModelListReady = 781

def check_files_exist(dir_path, files):
    return all(os.path.isfile(Path(dir_path) / file) for file in files)




class SDRunner:
    def __init__ (self, procedure, image, drawable, progress_bar, config_path_output):
        self.procedure = procedure
        self.image = image
        self.drawable = drawable
        self.progress_bar = progress_bar
        self.config_path_output = config_path_output
        self.result = None
        self.sd_data = SDOptionCache(os.path.join(config_path_output["weight_path"], "..", "gimp_openvino_run_sd.json"))
        self.saved_seed = self.sd_data.get("seed")
        self.seed = self.saved_seed
        
    def run(self, dialog):
        procedure = self.procedure
        image = self.image
        progress_bar = self.progress_bar
        config_path_output = self.config_path_output

        # Save inference parameters and layers
        weight_path = config_path_output["weight_path"]
        
        Gimp.context_push()

        if image:
            image.undo_group_start()

        #save_image(image, drawable, os.path.join(weight_path, "..", "cache.png"))
        if self.seed is None:
            self.sd_data.set("seed",None)
            self.sd_data.save()
                
        self.current_step = 0
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.connect((HOST, PORT))
            s.sendall(b"go")
            while True:
                data = s.recv(1024)
                response = data.decode()
                if response == "done":
                    break
                elif response.isdigit():
                    iteration = int(response)
                    self.current_step = iteration
                    dialog.response(SDDialogResponse.ProgressUpdate)

        self.sd_data.load()

        if image:
            image.undo_group_end()
        Gimp.context_pop()

        if self.sd_data.get("inference_status")== "success":
            image_new = Gimp.Image.new(
            self.sd_data.get("src_width"), self.sd_data.get("src_height"), 0
        )
            display = Gimp.Display.new(image_new)
            cache_image = "sd_cache.png"
            result = Gimp.file_load(
                Gimp.RunMode.NONINTERACTIVE,
                Gio.file_new_for_path(os.path.join(weight_path, "..", cache_image)),
            )
            result_layer = result.get_layers()[0]
            
            copy = Gimp.Layer.new_from_drawable(result_layer, image_new)
            set_name = _("Image Generation") + " - " + str(self.sd_data.get("seed"))
            copy.set_name(set_name)
            copy.set_mode(Gimp.LayerMode.NORMAL_LEGACY)  # DIFFERENCE_LEGACY
            image_new.insert_layer(copy, None, -1)
            # sd_data now holds the settings the server used, including the actual seed.
            store_generation_params(image_new, copy, self.sd_data,
                                    config_path_output.get("plugin_version"))

            Gimp.displays_flush()
            if image:
                image.undo_group_end()
            Gimp.context_pop()


            # Remove temporary layers that were saved
            my_dir = os.path.join(weight_path, "..")
            for f_name in os.listdir(my_dir):
                if f_name.startswith("sd_cache"):
                    os.remove(os.path.join(my_dir, f_name))

            self.result = procedure.new_return_values(Gimp.PDBStatusType.SUCCESS, GLib.Error())
            self.sd_data.set("seed",self.saved_seed) # restore original seed to cache. 
            self.sd_data.save()
            return self.result

        else:
            show_dialog(
                "Inference not successful. See error_log.txt in GIMP-OpenVINO folder.",
                "Error !",
                "error",
                image_paths
            )

            return procedure.new_return_values(Gimp.PDBStatusType.SUCCESS, GLib.Error())

def current_server_model():
    try:
        with socket.create_connection((HOST, PORT), timeout=0.25) as s:
            s.sendall(b"model_name")
            return s.recv(1024).decode()
    except OSError:
        return None

def wait_for_model_load(dialog, progress_bar):
    # The server reports readiness, not a compilation percentage.
    def pulse():
        progress_bar.pulse()
        return GLib.SOURCE_CONTINUE

    progress_bar.show()
    pulse()
    timer = GLib.timeout_add(100, pulse)
    try:
        return dialog.run()
    finally:
        GLib.source_remove(timer)
        progress_bar.set_fraction(0.0)
        progress_bar.hide()

def async_load_models(python_path, server_path, model_name, supported_devices, device_power_mode, show_console, dialog,
                      size=None):
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.connect((HOST, PORT))
        s.sendall(b"kill")

        print("Image Generation model server stopped")
    except:
        print("No Image Generation model server found to stop")

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind((HOST, 65433))
            s.listen()
            s.settimeout(1.0)
            size_args = [str(size[0]), str(size[1])] if size else []
            process = start_model_server([python_path, server_path, model_name,
                                          str(supported_devices), device_power_mode, *size_args],
                                         "stable_diffusion_server.log",
                                         close_fds=True)
            while True:
                try:
                    conn, addr = s.accept()
                except socket.timeout:
                    if process.poll() is not None:
                        GLib.idle_add(dialog.response, SDDialogResponse.LoadModelFailed)
                        return
                    continue
                with conn:
                    if conn.recv(1024) == b"Ready":
                        break
    except OSError as error:
        print(f"Could not start the model server for {model_name}: {error}", file=sys.stderr)
        GLib.idle_add(dialog.response, SDDialogResponse.LoadModelFailed)
        return

    GLib.idle_add(dialog.response, SDDialogResponse.LoadModelComplete)

def async_sd_run_func(runner, dialog,num_images):
    print("Running Image Generation")
    for i in range(num_images):
        if i != 0:
            runner.seed = None
        runner.run(dialog)
        i += 1
    print("Image Generation complete")
    dialog.response(SDDialogResponse.RunInferenceComplete)

#
# This is what brings up the UI
#
def run(procedure, run_mode, image, layer, config, data):
    if run_mode == Gimp.RunMode.INTERACTIVE:
        # Get all paths
        with open(os.path.join(config_path_dir, "gimp_openvino_config.json"), "r") as file:
            config_path_output = json.load(file)

        python_path = config_path_output["python_path"]
        plugin_version = config_path_output["plugin_version"]

        client = "test-client.py"
        config_path_output["plugin_path"] = os.path.join(
            os.path.dirname(os.path.realpath(__file__)), 
            "..", 
            "openvino_utils", 
            "tools", 
            client)
        
        supported_devices = []
        for device in config_path_output["supported_devices"]:
           if 'GNA' not in device:
                supported_devices.append(device)

        if not image:
            n_layers = 0
        else:
            list_layers = []

            try:
                list_layers = image.get_layers()
            except:
                list_layers = image.list_layers()


            if list_layers[0].get_mask() == None:
                n_layers = 1
                save_image(image, list_layers, os.path.join(config_path_output["weight_path"], "..", "layer_init_image.png"))
            else:
                n_layers = 2
                mask = list_layers[0].get_mask()
                mask_image = Gimp.Image.new(image.get_width(), image.get_height(), 0)
                mask_layer = Gimp.Layer.new_from_drawable(mask, mask_image)
                mask_image.insert_layer(mask_layer, None, 0)

              
                save_image(mask_image, mask_layer, os.path.join(config_path_output["weight_path"], "..", "cache0.png"))

                list_layers[0].remove_mask(Gimp.MaskApplyMode.DISCARD)

                save_image(image, list_layers, os.path.join(config_path_output["weight_path"], "..", "cache1.png"))
                #print("Adding mask back")
                #list_layers[0].add_mask(mask)
                #print("mask added back")


           

        if "NPU" in supported_devices:
            supported_modes = ["Best power efficiency", "Balanced", "Best performance"]
        else:
            supported_modes = ["Best performance"]
        device_name_enum = DeviceEnum(supported_modes)

        config = procedure.create_config()
    
        sd_option_cache = SDOptionCache(os.path.join(config_path_output["weight_path"], "..", "gimp_openvino_run_sd.json"))
        
        GimpUi.init("stable_diffusion_ov.py")
        use_header_bar = Gtk.Settings.get_default().get_property(
            "gtk-dialogs-use-header"
        )
        title_bar_label = _("Image Generation") + " : " + plugin_version

        dialog = GimpUi.Dialog(use_header_bar=use_header_bar, title=title_bar_label)
        help_button = dialog.add_button("_Help", Gtk.ResponseType.HELP)
        cancel_button = dialog.add_button("_Cancel", Gtk.ResponseType.CANCEL)
        load_model_button = dialog.add_button("_Load Models", Gtk.ResponseType.APPLY)
        run_button = dialog.add_button("_Generate", Gtk.ResponseType.OK)
        run_button.set_sensitive(False)

        vbox = Gtk.Box(
            orientation=Gtk.Orientation.VERTICAL, homogeneous=False, spacing=10
        )
        dialog.get_content_area().add(vbox)
        vbox.show()

        # GTK grows the window when options appear but never shrinks it when they are hidden.
        # Ask for the smallest size once layout has settled; GTK keeps it large enough to show
        # everything that is visible.
        fit_pending = False

        def fit_to_contents():
            nonlocal fit_pending
            if fit_pending:
                return
            fit_pending = True

            def shrink():
                nonlocal fit_pending
                fit_pending = False
                dialog.resize(1, 1)
                return GLib.SOURCE_REMOVE

            GLib.idle_add(shrink)

        # The form is a page in a stack so the first-open logo can cross-fade into it. The
        # stack is as large as its largest page, so the window opens at the form's size and
        # does not jump when the pages swap.
        form_stack = Gtk.Stack()
        form_stack.set_homogeneous(True)
        form_stack.set_transition_type(Gtk.StackTransitionType.CROSSFADE)
        form_stack.set_transition_duration(FADE_MS)
        vbox.add(form_stack)
        form_stack.show()

        # Create grid to set all the properties inside.
        grid = Gtk.Grid()
        grid.set_column_homogeneous(False)
        grid.set_border_width(10)
        grid.set_column_spacing(10)
        grid.set_row_spacing(10)
        form_stack.add_named(grid, "form")
        grid.show()

        # Model Name parameter
        label = Gtk.Button(label="Model")
        grid.attach(label, 0, 0, 1, 1)
        label.show()

        #number of images
        num_images_label = Gtk.Label.new_with_mnemonic(_("_Number of Images"))
        num_images_spin = GimpUi.prop_spin_button_new(
            config, "num_images", step_increment=1, page_increment=0.1, digits=0
        )
        # load value from option cache
        num_images_spin.set_value(int(sd_option_cache.get("num_images")))

        #number of steps
        steps_label = Gtk.Label.new_with_mnemonic(_("_Number of Inference steps"))
        steps_spin = GimpUi.prop_spin_button_new(
            config, "num_infer_steps", step_increment=1, page_increment=0.1, digits=0
        )
        steps_spin.set_value(int(sd_option_cache.get("num_infer_steps")))

        # guidance_scale parameter
        gscale_label = Gtk.Label.new_with_mnemonic(_("_Guidance Scale"))
        gscale_spin = GimpUi.prop_spin_button_new(
            config, "guidance_scale", step_increment=0.1, page_increment=0.1, digits=1
        )
        gscale_spin.set_value(float(sd_option_cache.get("guidance_scale")))


        # seed
        seed = Gtk.Entry.new()
        seed.set_width_chars(40)
        seed.set_placeholder_text(_("If left blank, random seed will be set.."))
        cached_seed = sd_option_cache.get("seed")
        seed.set_buffer(Gtk.EntryBuffer.new(None if cached_seed is None else str(cached_seed), -1))
        seed_text = _("Seed")
        seed_label = Gtk.Label(label=seed_text)


        # Output size, for models that can generate at any size (spec "size_configurable").
        size_label = Gtk.Label.new_with_mnemonic(_("Image Si_ze"))
        width_spin = Gtk.SpinButton.new_with_range(256, 2048, 16)
        height_spin = Gtk.SpinButton.new_with_range(256, 2048, 16)
        for size_spin in (width_spin, height_spin):
            size_spin.set_numeric(True)
            size_spin.set_snap_to_ticks(True)  # sizes must be multiples of the model's step
            size_spin.show()
        size_label.set_mnemonic_widget(width_spin)
        size_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        size_box.set_halign(Gtk.Align.CENTER)  # centred under the prompt box, which shares its column
        # "H" is taken by Help, so Height uses Alt+E.
        for text, size_spin in ((_("_Width"), width_spin), (_("H_eight"), height_spin)):
            part_label = Gtk.Label.new_with_mnemonic(text)
            part_label.set_mnemonic_widget(size_spin)
            if size_spin is height_spin:
                part_label.set_margin_start(12)  # separate the two pairs
            part_label.show()
            size_box.pack_start(part_label, False, False, 0)
            size_box.pack_start(size_spin, False, False, 0)

        adv_power_mode_label = Gtk.Label.new_with_mnemonic(_("_Power Mode"))
        adv_power_mode_combo = GimpUi.prop_string_combo_box_new(
            config, "power_mode", device_name_enum.get_tree_model(), 0, 1
        )
        cached_mode = sd_option_cache.get("power_mode").lower()
        adv_power_mode_combo.set_active(next((m for m in supported_modes if m.lower() == cached_mode), "Best performance"))

        adv_checkbox = GimpUi.prop_check_button_new(config, "advanced_setting",
                                                  _("_Advanced Settings                                                       "))
        adv_checkbox.show()
        adv_checkbox.set_active(True) if sd_option_cache.get("advanced_setting") == "True" else adv_checkbox.set_active(False) 
            
        grid.attach(adv_checkbox, 3, 0, 1, 1)

        # Hiding the console is WIP
        show_console_checkbox = GimpUi.prop_check_button_new(config, "show_console",
                                                  _("_Show Console "))        
        #show_console_checkbox.show()
        show_console_checkbox.set_active(True) #if sd_option_cache.get("show_console") == "True" else show_console_checkbox.set_active(False)             
        #grid.attach(show_console_checkbox, 3, 1, 1, 1)


        # Prompt text
        prompt_text = Gtk.Entry.new()
        grid.attach(prompt_text, 1, 1, 1, 1)
        prompt_text.set_width_chars(60)

        prompt_text.set_buffer(Gtk.EntryBuffer.new(sd_option_cache.get("prompt"), -1))
        add_text_editor_on_double_click(prompt_text, _("Edit Prompt"), dialog)
        prompt_text.show()

        prompt_text_label = _("Enter text to generate image")
        prompt_label = Gtk.Label(label=prompt_text_label)
        grid.attach(prompt_label, 0, 1, 1, 1)

        prompt_label.show()

        negative_prompt_text_label = _("Negative Prompt")
        negative_prompt_label = Gtk.Label(label=negative_prompt_text_label)
        grid.attach(negative_prompt_label, 0, 2, 1, 1)

        negative_prompt_label.show()

        # Negative Prompt text
        negative_prompt_text = Gtk.Entry.new()
        grid.attach(negative_prompt_text, 1, 2, 1, 1)
        negative_prompt_text.set_width_chars(60)
        negative_prompt_text.set_buffer(Gtk.EntryBuffer.new(sd_option_cache.get("negative_prompt"), -1))
        add_text_editor_on_double_click(negative_prompt_text, _("Edit Negative Prompt"), dialog)
        negative_prompt_text.show()


        # UI to browse Initial Image
        def choose_file(widget):
            if file_chooser_dialog.run() == Gtk.ResponseType.OK:
                if file_chooser_dialog.get_file() is not None:
                    # config.set_property("file", file_chooser_dialog.get_file())
                    file_entry.set_text(file_chooser_dialog.get_file().get_path())

            file_chooser_dialog.hide()

        file_chooser_button = Gtk.Button.new_with_mnemonic(label=_("_Init Image from File (Optional)"))

        file_chooser_button.connect("clicked", choose_file)

        file_entry = Gtk.Entry.new()


        file_entry.set_width_chars(40)
        file_entry.set_placeholder_text(_("Choose path..."))
        initial_image = sd_option_cache.get("initial_image")
        if initial_image is not None:
            file_entry.set_text(initial_image)

        file_chooser_dialog = Gtk.FileChooserDialog(
            use_header_bar=use_header_bar,
            title=_("Initial Image path..."),
            action=Gtk.FileChooserAction.OPEN,
        )
        file_chooser_dialog.add_button("_Cancel", Gtk.ResponseType.CANCEL)
        file_chooser_dialog.add_button("_OK", Gtk.ResponseType.OK)

        # Initial_image strength parameter
        strength_label = Gtk.Label.new_with_mnemonic(_("_Strength of Initial Image"))

        spin = GimpUi.prop_spin_button_new(
            config, "strength", step_increment=0.1, page_increment=0.1, digits=1
        )

        initialImage_checkbox = GimpUi.prop_check_button_new(config, "use_initial_image",
                                    _("_Use Initial Image (Default: Selected layer in Canvas)"))


        grid.attach(initialImage_checkbox, 3, 1, 1, 1)
        grid.attach(file_chooser_button, 0, 9, 1, 1)
        grid.attach(file_entry, 1, 9, 1, 1)
        grid.attach(strength_label, 0, 10, 1, 1)
        grid.attach(spin, 1, 10, 1, 1)


        # status label
        sd_run_label = Gtk.Label(label="Running Image Generation...")
        grid.attach(sd_run_label, 1, 12, 1, 1)

        # spinner
        spinner = Gtk.Spinner()
        # grid.attach_next_to(spinner, sd_run_label, Gtk.PositionType.BOTTOM, 1, 1)
        grid.attach(spinner, 3,3, 1, 1)

        # Show Logo
        logo = Gtk.Image.new_from_file(image_paths["logo"])
        grid.attach(logo, 3, 3, 2, 3)
        #vbox.pack_start(logo, False, False, 1)
        logo.show()

        progress_bar = Gtk.ProgressBar()
        vbox.add(progress_bar)

        advanced_rows = ((num_images_label, num_images_spin), (steps_label, steps_spin),
                         (gscale_label, gscale_spin), (seed_label, seed),
                         (adv_power_mode_label, adv_power_mode_combo))
        grid.attach(size_label, 0, 3, 1, 1)
        grid.attach(size_box, 1, 3, 1, 1)
        for row, (title, control) in enumerate(advanced_rows, start=4):
            grid.attach(title, 0, row, 1, 1)
            grid.attach(control, 1, row, 1, 1)

        model_combo = None
        specs = {}
        selected = None
        loaded = None
        busy = False
        cached_load = sd_option_cache.get("loaded_profile")
        if cached_load and current_server_model() == cached_load[0]:
            loaded = tuple(cached_load)
        settings = sd_option_cache.get("model_settings")

        def power_mode(spec):
            choice = (config.get_property("power_mode") or "").lower()
            return choice if adv_checkbox.get_active() and choice in spec["power_modes"] else "best performance"

        def chosen_size(spec):
            if not spec.get("size_configurable"):
                return None
            return (int(width_spin.get_value()), int(height_spin.get_value()))

        def load_profile(key, spec):
            # What the server must have loaded for Generate: model, power mode and, for
            # size-configurable models, the size it was compiled for.
            return (key, power_mode(spec), *(chosen_size(spec) or ()))

        shown_options = None

        def refresh_controls(*_args):
            nonlocal selected, shown_options
            key = config.get_property("model_name")
            spec = specs.get(key)
            load_model_button.set_sensitive(bool(spec) and not busy)
            if not spec:
                run_button.set_sensitive(False)
                return
            advanced = adv_checkbox.get_active()
            if key != selected:
                saved = settings.get(key, {})
                steps_spin.get_adjustment().set_lower(spec.get("min_steps", 1))
                steps_spin.set_value(saved.get("steps", spec["steps"]))
                gscale_spin.set_range(0, spec["max_guidance"])
                gscale_spin.set_value(saved.get("guidance", spec["guidance"]))
                selected = key
                if spec.get("size_configurable"):
                    step = spec["size_step"]
                    for size_spin, name in ((width_spin, "width"), (height_spin, "height")):
                        size_spin.set_range(spec["min_size"], spec["max_size"])
                        size_spin.set_increments(step, step * 4)
                        # Saved sizes may predate a stricter step, so round to the model's step.
                        size_spin.set_value(round(saved.get(name, spec[name]) / step) * step)
                initialImage_checkbox.set_active(spec["kind"] == "controlnet")
            for idx, (title, control) in enumerate(advanced_rows):
                visible = advanced and (idx != 4 or len(spec["power_modes"]) > 1)
                title.set_visible(visible)
                control.set_visible(visible)
            negative_prompt_label.set_visible(spec["negative_prompt"])
            negative_prompt_text.set_visible(spec["negative_prompt"])
            size_label.set_visible(bool(spec.get("size_configurable")))
            size_box.set_visible(bool(spec.get("size_configurable")))
            initialImage_checkbox.set_visible(n_layers != 2 and spec.get("initial_image", False))
            initialImage_checkbox.set_sensitive(n_layers == 1 and spec["kind"] != "controlnet")
            use_image = initialImage_checkbox.get_active() and spec.get("initial_image", False)
            file_chooser_button.set_visible(use_image)
            file_entry.set_visible(use_image)
            strength_label.set_visible(use_image or (advanced and spec["kind"] == "inpainting"))
            spin.set_visible(strength_label.get_visible())
            # A new size needs Load Models again: the model is compiled for one size.
            run_button.set_sensitive(not busy and loaded == load_profile(key, spec))

            # Only resize when options were shown or hidden, so a size the user chose is kept
            # while they change other settings.
            now_shown = tuple(w.get_visible() for w in (
                *(w for row in advanced_rows for w in row), negative_prompt_text, size_box,
                initialImage_checkbox, file_entry, spin))
            if now_shown != shown_options:
                shown_options = now_shown
                fit_to_contents()

        def populate_model_combo(installed_models):
            nonlocal model_combo
            model_list = [m for m in installed_models
                          if (m["spec"]["kind"] == "inpainting") == (n_layers == 2)
                          and (m["spec"]["kind"] != "controlnet" or n_layers == 1)]
            specs.clear()
            specs.update((m["id"], m["spec"]) for m in model_list)
            model_name_enum = ModelsEnum(model_list)

            if model_combo is not None:
                model_combo.hide()
                grid.remove(model_combo)

            model_combo = GimpUi.prop_string_combo_box_new(
                config, "model_name", model_name_enum.get_tree_model(), 0, 1
            )
            preferred = selected or sd_option_cache.get("model_name")
            if model_list:
                model_combo.set_active(preferred if preferred in specs else model_list[0]["id"])

            grid.attach(model_combo, 1, 0, 1, 1)
            model_combo.show()
            model_combo.set_sensitive(not busy)


            model_combo.connect("changed", refresh_controls)
            refresh_controls()

        # The model list comes from the model management server, which may need to start first.
        # Show the dialog straight away with an empty list and fill it in when the list arrives
        # (see SDDialogResponse.ModelListReady). Model, Load Models and Generate stay disabled
        # until then.
        model_management_window = None
        model_list_result = {}
        populate_model_combo([])
        label.set_sensitive(False)

        def model_management_launch_button_clicked(widget):
            if model_management_window is not None:
                model_management_window.display()

        label.connect("clicked", model_management_launch_button_clicked)

        adv_checkbox.connect("toggled", refresh_controls)
        initialImage_checkbox.connect("toggled", refresh_controls)
        adv_power_mode_combo.connect("changed", refresh_controls)
        width_spin.connect("value-changed", refresh_controls)
        height_spin.connect("value-changed", refresh_controls)

        # Fill the dialog from the settings recorded on the selected layer, if it has any.
        # With no image, no selected layer, or a layer without settings, keep the cached settings.
        def apply_generation_params(params):
            notes = []
            adv_checkbox.set_active(True)  # seed and steps are only used in advanced mode
            model_id = params.get("model_name")
            if model_id in specs:
                model_combo.set_active(model_id)
            else:
                notes.append(_("Model '{}' is not installed or does not fit this image "
                               "(inpainting models need a layer with a mask).").format(model_id))
            refresh_controls()  # applies model defaults first; recorded values override them below

            if specs.get(model_id, {}).get("size_configurable"):
                if params.get("src_width") and params.get("src_height"):
                    width_spin.set_value(int(params["src_width"]))
                    height_spin.set_value(int(params["src_height"]))
            if params.get("num_infer_steps") is not None:
                steps_spin.set_value(int(params["num_infer_steps"]))
            if params.get("guidance_scale") is not None:
                gscale_spin.set_value(float(params["guidance_scale"]))
            if params.get("strength") is not None:
                spin.set_value(float(params["strength"]))
            num_images_spin.set_value(1)
            prompt_text.set_text(params.get("prompt") or "")
            negative_prompt_text.set_text(params.get("negative_prompt") or "")
            seed.set_text("" if params.get("seed") is None else str(params["seed"]))
            mode = (params.get("power_mode") or "").lower()
            match = next((m for m in supported_modes if m.lower() == mode), None)
            if match:
                adv_power_mode_combo.set_active(match)

            init_image = params.get("initial_image")
            if init_image:
                if os.path.basename(init_image) == INIT_LAYER_IMAGE:
                    # Not re-enabled automatically: the canvas now holds the generated image.
                    notes.append(_("It was generated from a canvas layer; run from the original "
                                   "image to use the same initial image."))
                elif os.path.isfile(init_image):
                    file_entry.set_text(init_image)
                    initialImage_checkbox.set_active(True)
                else:
                    notes.append(_("Its initial image is no longer available: {}").format(init_image))
            refresh_controls()
            return notes

        generation_params = find_generation_params(image, layer)

        def apply_layer_settings():
            if not generation_params:
                return
            try:
                notes = apply_generation_params(generation_params)
            except Exception as e:  # a damaged record must not stop the dialog from working
                print(f"Could not apply the layer's generation settings: {e}")
                return
            params_label = Gtk.Label(label=" ".join(
                [_("Settings loaded from the selected layer.")] + notes))
            params_label.set_line_wrap(True)
            params_label.set_xalign(0.0)
            grid.attach(params_label, 0, 13, 4, 1)
            params_label.show()

        # The first time in a GIMP session the model server has to start, which takes a few
        # seconds. Show only the logo until the model list is ready, instead of a form filled
        # with the last session's settings. Later opens build the form before the dialog
        # appears (see LATER_OPEN_WAIT_S).
        action_buttons = (help_button, cancel_button, load_model_button, run_button)
        splash = None

        def show_splash():
            nonlocal splash
            splash = Gtk.Image.new_from_file(image_paths["logo"])
            form_stack.add_named(splash, "splash")
            splash.show()
            form_stack.set_visible_child_full("splash", Gtk.StackTransitionType.NONE)
            # Transparent rather than hidden, so the button row keeps its space and the
            # window does not change size when the buttons appear.
            for button in action_buttons:
                button.set_opacity(0.0)
            help_button.set_sensitive(False)
            cancel_button.set_sensitive(False)

        def fade_in(widgets):
            start = GLib.get_monotonic_time()

            def step():
                t = min(1.0, (GLib.get_monotonic_time() - start) / (FADE_MS * 1000))
                eased = 1 - (1 - t) ** 3  # ease out, like the stack's cross-fade
                for widget in widgets:
                    widget.set_opacity(eased)
                return GLib.SOURCE_CONTINUE if t < 1.0 else GLib.SOURCE_REMOVE

            GLib.timeout_add(16, step)

        def reveal_form():
            nonlocal splash
            if splash is None:
                return
            logo_page, splash = splash, None
            help_button.set_sensitive(True)
            cancel_button.set_sensitive(True)
            form_stack.set_visible_child_name("form")  # cross-fades from the logo
            fade_in(action_buttons)

            def drop_logo_page():
                logo_page.destroy()
                return GLib.SOURCE_REMOVE

            GLib.timeout_add(FADE_MS + 100, drop_logo_page)
            fit_to_contents()

        import threading
        run_inference_thread = None
        run_load_model_thread = None

        runner = None

        def fetch_model_list():
            # Background thread: no GTK calls except handing the result back to the dialog loop.
            try:
                ensure_model_management_server(python_path)
                model_list_result["details"] = fetch_model_details()
            except Exception as e:
                model_list_result["error"] = e
            GLib.idle_add(dialog.response, SDDialogResponse.ModelListReady)

        model_list_handled = False

        def handle_model_list():
            """Fill in the form from the fetched model list, then show it. Runs once."""
            nonlocal model_list_handled, model_management_window
            if model_list_handled:
                return
            model_list_handled = True
            error = model_list_result.get("error")
            if error is not None:
                print(f"Could not load the model list: {error}", file=sys.stderr)
                if sys.platform == "win32" and not show_server_console():
                    details = _("See {} for details.").format(server_log_path("model_management_server.log"))
                else:
                    details = _("Check the console for details.")
                reveal_form()  # so the dialog can still be closed normally
                show_dialog(_("Could not start the model manager.") + " " + details,
                            _("Model list unavailable"), "error", image_paths)
                return
            model_management_window = ModelManagementWindow(
                config_path_dir, python_path, populate_model_combo,
                model_details=model_list_result["details"], parent=dialog)
            # 'populate_model_combo' is also called by the model manager window after an install.
            populate_model_combo(model_management_window.get_installed_model_list())
            label.set_sensitive(True)
            apply_layer_settings()
            mark_opened_this_session()
            reveal_form()
            fit_to_contents()

        # Decide before starting the server: the fallback check looks for a running server.
        first_open = not opened_earlier_this_session()
        fetch_thread = threading.Thread(target=fetch_model_list, name="model-list", daemon=True)
        fetch_thread.start()
        if not first_open:
            fetch_thread.join(LATER_OPEN_WAIT_S)
        if not first_open and not fetch_thread.is_alive():
            handle_model_list()  # the form is complete before the dialog is first drawn
        else:
            show_splash()

        # Wait for user to click
        dialog.show()

        while True:
            if run_load_model_thread is None:
                response = dialog.run()
            else:
                response = wait_for_model_load(dialog, progress_bar)
                fit_to_contents()  # the progress bar is hidden again

            if response == Gtk.ResponseType.OK:
                busy = True
                model_combo.set_sensitive(False)

                #adv_checkbox.set_sensitive(False)
                sd_option_cache.set("prompt",prompt_text.get_text())
                sd_option_cache.set("negative_prompt",negative_prompt_text.get_text())
                sd_option_cache.set("show_console", show_console_checkbox.get_active())

                spec = specs[selected]
                advanced = adv_checkbox.get_active()
                steps = int(steps_spin.get_value()) if advanced else spec["steps"]
                guidance = gscale_spin.get_value() if advanced else spec["guidance"]
                sd_option_cache.set("num_infer_steps", steps)
                sd_option_cache.set("guidance_scale", guidance)
                sd_option_cache.set("advanced_setting", str(advanced))
                sd_option_cache.set("power_mode", power_mode(spec))
                if adv_checkbox.get_active():
                    settings[selected] = dict(settings.get(selected, {}), steps=steps, guidance=guidance)
                    sd_option_cache.set("model_settings", settings)
                    sd_option_cache.set("num_images", config.get_property("num_images"))
                    

                    sd_option_cache.set("strength", config.get_property("strength"))
                    if len(seed.get_text()) != 0:
                        sd_option_cache.set("seed", seed.get_text())
                    else:
                        sd_option_cache.set("seed", None)

                else:
                    sd_option_cache.set("num_images", 1)
         
                    sd_option_cache.set("seed", None)
                    sd_option_cache.set("strength", 1.0)

                if initialImage_checkbox.get_active() and n_layers == 1:
                    if len(file_entry.get_text()) != 0:
                        initial_image = file_entry.get_text()
                    else:
                        initial_image = os.path.join(config_path_output["weight_path"], "..", "layer_init_image.png")
                else:
                    initial_image = None

                sd_option_cache.set("initial_image", initial_image)
                
                sd_option_cache.save() 
                                
                runner = SDRunner(procedure, image, layer, progress_bar, config_path_output)

                progress_bar.set_fraction(0.0)
                progress_bar.show()
                sd_run_label.set_label("Running Image Generation...")
                sd_run_label.show()
                spinner.start()
                spinner.show()

                run_inference_thread = threading.Thread(target=async_sd_run_func, args=(runner, dialog,int(sd_option_cache.get("num_images"))))
                run_inference_thread.start()
                run_button.set_sensitive(False)
                load_model_button.set_sensitive(False)
                continue
            elif response == Gtk.ResponseType.APPLY:
                busy = True
                model_combo.set_sensitive(False)

                #grey-out load & run buttons, show label & start spinner
                load_model_button.set_sensitive(False)
                run_button.set_sensitive(False)
                sd_run_label.set_label("Loading Models...")
                sd_run_label.show()
                spinner.start()
                spinner.show()

                model_name = config.get_property("model_name")

                device_power_mode = power_mode(specs[model_name])
                load_size = chosen_size(specs[model_name])

                server = "stable_diffusion_ov_server.py"
                server_path = os.path.join(
                    os.path.dirname(os.path.realpath(__file__)), 
                    "..",
                    "openvino_utils",
                    "tools", 
                    server)

                run_load_model_thread = threading.Thread(target=async_load_models, args=(python_path, server_path, model_name, str(supported_devices), device_power_mode, show_console_checkbox.get_active(), dialog, load_size))
                run_load_model_thread.start()

                continue
            elif response == Gtk.ResponseType.HELP:
                url = "https://github.com/intel/openvino-ai-plugins-gimp.git"
                Gio.app_info_launch_default_for_uri(url, None)
                continue
            elif response in (SDDialogResponse.LoadModelComplete, SDDialogResponse.LoadModelFailed):
                busy = False
                if run_load_model_thread:
                    run_load_model_thread.join()
                    run_load_model_thread = None

                #re-enable load & run buttons, hide label & stop spinner
                spinner.stop()
                spinner.hide()
                sd_run_label.hide()
                fit_to_contents()  # the status row is gone
                loaded = ((model_name, device_power_mode, *(load_size or ()))
                          if response == SDDialogResponse.LoadModelComplete else None)
                sd_option_cache.set("loaded_profile", loaded)
                if loaded:
                    sd_option_cache.set("model_name", model_name)
                    if load_size:  # remember the size per model
                        settings[model_name] = dict(settings.get(model_name, {}),
                                                    width=load_size[0], height=load_size[1])
                        sd_option_cache.set("model_settings", settings)
                else:
                    if sys.platform == "win32" and not show_server_console():
                        details = _("See {} for details.").format(server_log_path("stable_diffusion_server.log"))
                    else:
                        details = _("Check the inference console for details.")
                    show_dialog(_("Could not load the model.") + " " + details,
                                _("Model load failed"), "error", image_paths)
                sd_option_cache.save()
                refresh_controls()
                model_combo.set_sensitive(True)

            elif response == SDDialogResponse.ModelListReady:
                handle_model_list()  # does nothing if it already ran before the dialog appeared

            elif response == SDDialogResponse.RunInferenceComplete:
                print("run inference complete.")
                if run_inference_thread:
                    run_inference_thread.join()
                    result = runner.result
                    return result
            elif response == SDDialogResponse.ProgressUpdate:
                progress_string=""
                num_steps = sd_option_cache.get("num_infer_steps")

                if runner.current_step == num_steps:
                    progress_string = "Running Image Generation... Finalizing Generated Image"
                else:
                    progress_string = "Running Image Generation... (Inference Step " + str(runner.current_step + 1) +  " / " + str(num_steps) + ")"

                sd_run_label.set_label(progress_string)
                if num_steps > 0:
                    perc_complete = runner.current_step / num_steps
                    progress_bar.set_fraction(perc_complete)
             

            else:
                if model_management_window is not None:
                    model_management_window.stop_poll_thread()

#                dialog.destroy()
                return procedure.new_return_values(
                    Gimp.PDBStatusType.CANCEL, GLib.Error()
                )


def edit_text_in_window(parent, title, text):
    """Edit text in a larger, resizable window. Returns the edited text, or None if cancelled."""
    use_header_bar = Gtk.Settings.get_default().get_property("gtk-dialogs-use-header")
    editor = GimpUi.Dialog(use_header_bar=use_header_bar, title=title, transient_for=parent, modal=True)
    editor.add_button(_("_Cancel"), Gtk.ResponseType.CANCEL)
    editor.add_button(_("_OK"), Gtk.ResponseType.OK)
    editor.set_default_size(640, 320)

    view = Gtk.TextView()
    view.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
    for side in ("left", "right", "top", "bottom"):
        getattr(view, f"set_{side}_margin")(6)
    text_buffer = view.get_buffer()
    text_buffer.set_text(text)
    text_buffer.place_cursor(text_buffer.get_end_iter())

    def on_key(_widget, event):
        # Enter starts a new line, as in any text editor; Ctrl+Enter accepts the text.
        if (event.keyval in (Gdk.KEY_Return, Gdk.KEY_KP_Enter)
                and event.state & Gdk.ModifierType.CONTROL_MASK):
            editor.response(Gtk.ResponseType.OK)
            return True
        return False

    view.connect("key-press-event", on_key)
    scrolled = Gtk.ScrolledWindow()
    scrolled.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
    scrolled.set_shadow_type(Gtk.ShadowType.IN)
    scrolled.set_hexpand(True)
    scrolled.set_vexpand(True)
    scrolled.add(view)
    hint = Gtk.Label(label=_("Ctrl+Enter to accept, Esc to cancel"))
    hint.set_xalign(0.0)
    hint.get_style_context().add_class("dim-label")
    content = editor.get_content_area()
    content.set_spacing(6)
    content.set_border_width(10)
    content.pack_start(scrolled, True, True, 0)
    content.pack_start(hint, False, False, 0)
    editor.show_all()
    view.grab_focus()

    response = editor.run()
    edited = text_buffer.get_text(text_buffer.get_start_iter(), text_buffer.get_end_iter(), False)
    editor.destroy()
    return edited if response == Gtk.ResponseType.OK else None


def add_text_editor_on_double_click(entry, title, parent):
    """Open a larger editor for a one-line entry when it is double-clicked."""
    entry.set_tooltip_text(_("Double-click to edit in a larger window"))
    double_click = getattr(Gdk.EventType, "DOUBLE_BUTTON_PRESS", None) or Gdk.EventType._2BUTTON_PRESS

    def open_editor():
        edited = edit_text_in_window(parent, title, entry.get_text())
        if edited is not None:
            entry.set_text(edited)
        return GLib.SOURCE_REMOVE

    def on_press(_widget, event):
        if event.type == double_click and event.button == 1:
            # Open once this click has been handled, so the entry is not left mid-selection.
            GLib.idle_add(open_editor)
            return True  # instead of selecting the clicked word
        return False

    entry.connect("button-press-event", on_press)


class StableDiffusion(Gimp.PlugIn):
    ## GimpPlugIn virtual methods ##
    def do_query_procedures(self):
        return ["stable-diffusion-ov"]

    def do_set_i18n(self, procname):
        return True, 'gimp30-python', None

    def do_create_procedure(self, name):
        procedure = None
        if name == "stable-diffusion-ov":
            procedure = Gimp.ImageProcedure.new(
                self, name, Gimp.PDBProcType.PLUGIN, run, None
            )
            procedure.set_image_types("*")
            procedure.set_documentation(
                N_("Generate an image from a prompt."),
                globals()[
                    "__doc__"
                ],  # This includes the docstring, on the top of the file
                name,
            )
            procedure.set_menu_label(N_("Image Generation"))
            procedure.set_attribution("Arisha Kumar", "OpenVINO-AI-Plugins", "2023")
            procedure.add_menu_path("<Image>/Layer/OpenVINO-AI-Plugins/")

            

            # procedure.add_argument_from_property(self, "initial_image")
            procedure.add_int_argument("num_images",_("_Number of Images (Default:1)"),
                                       "Number of Images to generate", 1, 200, 1,
                                        GObject.ParamFlags.READWRITE)
            procedure.add_int_argument("num_infer_steps",_("_Number of Inference steps (Default:20)"), 
                                       "Number of Inference steps (Default:20)", 1, 200, 20,
                                        GObject.ParamFlags.READWRITE)
            procedure.add_int_argument("num_infer_steps_turbo",_("_Number of Inference steps (Default:2)"), 
                                       "Number of Inference steps (Default:2)", 1, 200, 2,
                                        GObject.ParamFlags.READWRITE)            
            procedure.add_double_argument("guidance_scale",_("_Guidance Scale (Default:7.5)"), 
                                          "Guidance Scale (Default:7.5)", 0.0, 1000.0, 7.5,
                                          GObject.ParamFlags.READWRITE)
            
            procedure.add_double_argument("guidance_scale_turbo",_("_Guidance Scale Turbo (Default:0.5)"), 
                                          "Guidance Scale Turbo (Default:0.5)", 0.0, 1.0, 0.5,
                                          GObject.ParamFlags.READWRITE)
            procedure.add_double_argument("strength",_("_Strength of Initial Image (Default:0.8)"), 
                                          "_Strength of Initial Image (Default:0.8)", 0.0, 1.0, 0.8,
                                           GObject.ParamFlags.READWRITE)
            procedure.add_string_argument("model_name",_("Model Name"),
                                         "Current Model. Click on the Model button to the left to install new models.",
                                         "sd_1.5_square",
                                        GObject.ParamFlags.READWRITE)
            procedure.add_boolean_argument("advanced_setting", _("_Advanced Settings"),
                                           "Advanced Settings",
                                           False,
                                           GObject.ParamFlags.READWRITE)
            procedure.add_boolean_argument("show_console", _("_Show Console"),
                                           "Show Console",
                                           False,
                                           GObject.ParamFlags.READWRITE)
            procedure.add_string_argument("power_mode", _("Power Mode"),
                                          "Power Mode: 'Balanced', 'Best performance'",
                                          "Best performance",
                                          GObject.ParamFlags.READWRITE)
            procedure.add_boolean_argument("use_initial_image",
                                            _("_Use Initial Image (Default: Open Image in Canvas"),
                                           "Use Initial Image (Default: Open Image in Canvas",
                                           False,
                                           GObject.ParamFlags.READWRITE) 
            procedure.set_sensitivity_mask (Gimp.ProcedureSensitivityMask.ALWAYS)

        return procedure


Gimp.main(StableDiffusion.__gtype__, sys.argv)
