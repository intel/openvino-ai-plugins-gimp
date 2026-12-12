#!/usr/bin/env python3
# Copyright(C) 2026 Intel Corporation
# SPDX - License - Identifier: Apache - 2.0

# coding: utf-8
"""
Image segmentation with Segment Anything (SAM and SAM 2) models.

Prompt mode uses the bounding box of the current selection and/or the anchors of the
selected paths as prompts. Anchors of paths whose name starts with "-" are background
(exclude) points. Everything mode segments all objects automatically.
"""
import gi
gi.require_version("Gimp", "3.0")
gi.require_version("GimpUi", "3.0")
gi.require_version("Gtk", "3.0")
from gi.repository import Gimp, GimpUi, GObject, GLib, Gio, Gtk
import gettext
import subprocess
import json
import os
import shutil
import sys
import tempfile
import time
sys.path.extend([os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "openvino_utils")])
from plugin_utils import *
from tools.tools_utils import config_path_dir
from sam_model_window import SamModelDialog, installed_sam_models

_ = gettext.gettext
HELP_URL = "https://github.com/intel/openvino-ai-plugins-gimp/blob/main/README.md"
image_paths = {
    "logo": os.path.join(
        os.path.dirname(os.path.realpath(__file__)), "..", "openvino_utils", "images", "plugin_logo.png"
    ),
    "error": os.path.join(
        os.path.dirname(os.path.realpath(__file__)), "..", "openvino_utils", "images", "error_icon.png"
    ),
}

LAYER_NAME = "Image Segmentation"
CANCELLED = "cancelled"


class StringEnum:
    """Pairs of key / user-facing value, usable as a GTK combo box model."""

    def __init__(self, *args):
        self.keys = list(args[0::2])
        self.values = list(args[1::2])

    def get_tree_model(self):
        tree_model = Gtk.ListStore(GObject.TYPE_STRING, GObject.TYPE_STRING)
        for key, value in zip(self.keys, self.values):
            tree_model.append([key, value])
        return tree_model


def installed_model_enum(weight_path):
    """The image segmentation models that have been downloaded and converted."""
    return StringEnum(*[item for name, title in installed_sam_models(weight_path) for item in (name, _(title))])


mode_enum = StringEnum(
    "prompt", _("Selection box / path points"),
    "everything", _("Everything (automatic)"),
)

output_enum = StringEnum(
    "selection", _("Selection"),
    "layer", _("Cutout layer"),
)


def get_prompts(image):
    """Collect SAM prompts from the image: selection bounding box and selected path anchors."""
    points, labels = [], []
    for path in image.get_selected_paths() or []:
        label = 0 if path.get_name().startswith("-") else 1
        for stroke_id in path.get_strokes():
            _type, control_points, _closed = path.stroke_get_points(stroke_id)
            # Bezier control points come in (handle, anchor, handle) triples of x, y pairs.
            for i in range(2, len(control_points) - 1, 6):
                points.append([control_points[i], control_points[i + 1]])
                labels.append(label)

    box = None
    _ok, non_empty, x1, y1, x2, y2 = Gimp.Selection.bounds(image)
    whole_canvas = (x1, y1, x2, y2) == (0, 0, image.get_width(), image.get_height())
    # A box around the whole canvas adds nothing to path points, and is usually a leftover Select All.
    if non_empty and not (whole_canvas and points):
        box = [x1, y1, x2 - 1, y2 - 1]
    return points, labels, box


def open_help(parent):
    open_url(HELP_URL, parent)


def run_sam(image, request, config_path_output, work_dir, progress_bar=None, dialog=None):
    """Runs the SAM tool in a subprocess. Returns (result dict, error message)."""
    run_file = os.path.join(work_dir, "gimp_openvino_run.json")
    status_file = os.path.join(work_dir, "sam_status.json")

    save_image(image, None, os.path.join(work_dir, "cache.png"))
    request["inference_status"] = "started"
    with open(run_file, "w") as file:
        json.dump(request, file)

    creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    proc = subprocess.Popen(
        [config_path_output["python_path"], config_path_output["plugin_path"], "--work-dir", work_dir],
        creationflags=creationflags,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    cancelled = []
    handler = None
    if dialog is not None:
        def on_response(_dialog, response):
            if response == Gtk.ResponseType.APPLY:
                open_help(dialog)
            elif response in (Gtk.ResponseType.CANCEL, Gtk.ResponseType.DELETE_EVENT):
                cancelled.append(True)

        handler = dialog.connect("response", on_response)
    while proc.poll() is None:
        if cancelled:
            proc.terminate()
            proc.wait()
            break
        if progress_bar is not None:
            try:
                with open(status_file, "r") as file:
                    status = json.load(file)
            except (OSError, ValueError):
                status = {"message": _("Starting...")}
            progress_bar.set_text(status.get("message") or "")
            if status.get("progress") is None:
                progress_bar.pulse()
            else:
                progress_bar.set_fraction(status["progress"])
        while Gtk.events_pending():
            Gtk.main_iteration()
        time.sleep(0.1)
    if handler is not None:
        dialog.disconnect(handler)

    if cancelled:
        return None, CANCELLED
    try:
        with open(run_file, "r") as file:
            result = json.load(file)
    except (OSError, ValueError):
        result = {"inference_status": "failed"}
    if result.get("inference_status") != "success":
        error = result.get("error") or _("Inference not successful.")
        if result.get("error_log"):
            error += "\n" + _("See {} for details.").format(result["error_log"])
        return None, error
    return result, None


def add_result(image, request, work_dir):
    cache_png = os.path.join(work_dir, "cache.png")
    loaded = Gimp.file_load(Gimp.RunMode.NONINTERACTIVE, Gio.file_new_for_path(cache_png))
    layer = Gimp.Layer.new_from_drawable(loaded.get_layers()[0], image)
    loaded.delete()

    image.undo_group_start()
    layer.set_name(LAYER_NAME)
    image.insert_layer(layer, None, -1)
    if request["mode"] == "everything":
        layer.set_opacity(60)
    elif request.get("output") == "selection":
        image.select_item(Gimp.ChannelOps.REPLACE, layer)
        image.remove_layer(layer)
        channel = Gimp.Selection.save(image)
        channel.set_name(LAYER_NAME)
        channel.set_visible(False)
    image.undo_group_end()
    Gimp.displays_flush()


def segment(image, config, config_path_output, progress_bar=None, dialog=None):
    """Returns an error message, or None on success."""
    request = {
        "device_name": config.get_property("device_name"),
        "model_name": config.get_property("model_name"),
        "mode": config.get_property("mode"),
        "output": config.get_property("output"),
        "points_per_side": config.get_property("points_per_side"),
    }
    if request["mode"] != "everything":
        points, labels, box = get_prompts(image)
        if not points and box is None:
            return _("Make a selection around the object, or select a path whose anchors\n"
                     "mark points on the object, then run Image Segmentation again.")
        request.update(points=points, labels=labels, box=box)

    # Each run has its own work folder, so runs from several images at the same time
    # (or another plugin's files in the GIMP-OpenVINO folder) cannot mix up their files.
    work_dir = tempfile.mkdtemp(prefix="sam_run_", dir=os.path.join(config_path_output["weight_path"], ".."))
    try:
        _result, error = run_sam(image, request, config_path_output, work_dir, progress_bar, dialog)
        if error:
            return error
        add_result(image, request, work_dir)
        return None
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def load_config_paths():
    with open(os.path.join(config_path_dir, "gimp_openvino_config.json"), "r") as file:
        config_path_output = json.load(file)
    config_path_output["plugin_path"] = os.path.join(
        os.path.dirname(os.path.realpath(__file__)), "..", "openvino_utils", "tools", "sam_ov.py"
    )
    return config_path_output


def run(procedure, run_mode, image, drawables, config, data):
    config_path_output = load_config_paths()

    if run_mode != Gimp.RunMode.INTERACTIVE:
        error = segment(image, config, config_path_output)
        if error:
            return procedure.new_return_values(Gimp.PDBStatusType.EXECUTION_ERROR, GLib.Error(error))
        return procedure.new_return_values(Gimp.PDBStatusType.SUCCESS, GLib.Error())

    GimpUi.init("sam_ov.py")

    weight_path = config_path_output["weight_path"]

    use_header_bar = Gtk.Settings.get_default().get_property("gtk-dialogs-use-header")
    dialog = GimpUi.Dialog(
        use_header_bar=use_header_bar,
        title=_("Image Segmentation : ") + config_path_output["plugin_version"],
    )
    dialog.add_button("_Cancel", Gtk.ResponseType.CANCEL)
    dialog.add_button("_Help", Gtk.ResponseType.APPLY)
    run_button = dialog.add_button("_Segment", Gtk.ResponseType.OK)

    vbox = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, homogeneous=False, spacing=10)
    dialog.get_content_area().add(vbox)

    grid = Gtk.Grid()
    grid.set_column_homogeneous(False)
    grid.set_border_width(10)
    grid.set_column_spacing(10)
    grid.set_row_spacing(10)
    vbox.add(grid)

    device_enum = StringEnum(*[v for d in config_path_output["supported_devices"] for v in (d, d)])
    output_combo = GimpUi.prop_string_combo_box_new(config, "output", output_enum.get_tree_model(), 0, 1)
    points_spin = GimpUi.prop_spin_button_new(config, "points_per_side", 1, 8, 0)
    model_combo = Gtk.ComboBox()  # replaced by update_model_combo()
    rows = [
        (None, model_combo),
        (_("_Device Name"), GimpUi.prop_string_combo_box_new(config, "device_name", device_enum.get_tree_model(), 0, 1)),
        (_("M_ode"), GimpUi.prop_string_combo_box_new(config, "mode", mode_enum.get_tree_model(), 0, 1)),
        (_("O_utput"), output_combo),
        (_("_Points per side"), points_spin),
    ]
    # The first row's label is a button that opens the model installer.
    model_button = Gtk.Button.new_with_mnemonic(_("_Model"))
    model_button.set_tooltip_text(_("Install or remove image segmentation models"))
    grid.attach(model_button, 0, 0, 1, 1)
    for row, (text, widget) in enumerate(rows):
        if text is not None:
            label = Gtk.Label.new_with_mnemonic(text)
            label.set_xalign(0.0)
            label.set_mnemonic_widget(widget)
            grid.attach(label, 0, row, 1, 1)
        grid.attach(widget, 1, row, 1, 1)

    installer = None
    segmenting = False
    model_in_use = None

    def update_model_combo():
        """List only the installed models; called again whenever the model installer changes them."""
        nonlocal model_combo
        installed = installed_model_enum(weight_path)
        if installed.keys and config.get_property("model_name") not in installed.keys:
            config.set_property("model_name", installed.keys[0])
        grid.remove(model_combo)
        model_combo = GimpUi.prop_string_combo_box_new(config, "model_name", installed.get_tree_model(), 0, 1)
        grid.attach(model_combo, 1, 0, 1, 1)
        model_combo.show()
        if not segmenting:
            run_button.set_sensitive(bool(installed.keys))

    update_model_combo()

    def open_installer(*_args):
        """Show the model installer next to this dialog; both stay usable."""
        nonlocal installer
        if installer is None:
            installer = SamModelDialog(dialog, config_path_output, on_change=update_model_combo,
                                       model_in_use=model_in_use)

            def forget(_window):
                nonlocal installer
                installer = None

            installer.connect("destroy", forget)
        installer.present()

    def close_installer():
        """Close the installer before this dialog closes. Returns False if the user keeps it installing."""
        return installer is None or installer.request_close()

    model_button.connect("clicked", open_installer)

    def update_mode_widgets(*_args):
        everything = config.get_property("mode") == "everything"
        output_combo.set_sensitive(not everything)
        points_spin.set_sensitive(everything)

    config.connect("notify::mode", update_mode_widgets)
    update_mode_widgets()

    logo = Gtk.Image.new_from_file(image_paths["logo"])
    vbox.pack_start(logo, False, False, 1)

    progress_bar = Gtk.ProgressBar()
    progress_bar.set_show_text(True)
    vbox.add(progress_bar)
    vbox.show_all()

    def set_model_in_use(name):
        """Tell the installer which model is segmenting, so it cannot be removed meanwhile."""
        nonlocal model_in_use
        model_in_use = name
        if installer is not None:
            installer.set_model_in_use(name)

    def reset_controls():
        nonlocal segmenting
        segmenting = False
        grid.set_sensitive(True)
        run_button.set_sensitive(bool(installed_sam_models(weight_path)))
        progress_bar.set_fraction(0.0)
        progress_bar.set_text("")

    dialog.show()
    if not installed_sam_models(weight_path):
        # Nothing to segment with yet: open the model installer straight away.
        open_installer()
    while True:
        response = dialog.run()
        if response == Gtk.ResponseType.OK:
            segmenting = True
            grid.set_sensitive(False)
            run_button.set_sensitive(False)
            set_model_in_use(config.get_property("model_name"))
            try:
                error = segment(image, config, config_path_output, progress_bar, dialog)
            finally:
                set_model_in_use(None)
            if error and error != CANCELLED:
                reset_controls()
                show_dialog(error, "Image Segmentation", "error", image_paths)
                continue
            status = Gimp.PDBStatusType.CANCEL if error == CANCELLED else Gimp.PDBStatusType.SUCCESS
            if not close_installer():
                reset_controls()
                continue
            dialog.destroy()
            return procedure.new_return_values(status, GLib.Error())
        elif response == Gtk.ResponseType.APPLY:
            open_help(dialog)
            continue
        else:
            if not close_installer():
                continue
            dialog.destroy()
            return procedure.new_return_values(Gimp.PDBStatusType.CANCEL, GLib.Error())


class SegmentAnything(Gimp.PlugIn):
    def do_query_procedures(self):
        return ["sam-ov"]

    def do_set_i18n(self, procname):
        return True, 'gimp30-python', None

    def do_create_procedure(self, name):
        procedure = None
        if name == "sam-ov":
            procedure = Gimp.ImageProcedure.new(self, name, Gimp.PDBProcType.PLUGIN, run, None)
            procedure.set_image_types("*")
            procedure.set_sensitivity_mask(Gimp.ProcedureSensitivityMask.DRAWABLE
                                           | Gimp.ProcedureSensitivityMask.DRAWABLES)
            procedure.set_documentation(
                N_("Segments objects in the image."),
                globals()["__doc__"],
                name,
            )
            procedure.set_menu_label(N_("Image Segmentation"))
            procedure.set_attribution("OpenVINO-AI-Plugins", "OpenVINO-AI-Plugins", "2026")
            procedure.add_menu_path("<Image>/Layer/OpenVINO-AI-Plugins/")
            procedure.add_string_argument("device_name", _("Device Name"),
                                          "Device Name: 'CPU', 'GPU', 'NPU'",
                                          "CPU", GObject.ParamFlags.READWRITE)
            procedure.add_string_argument("model_name", _("Model Name"),
                                          "Model Name: 'slimsam-77', 'sam-vit-base', 'sam-vit-large', 'sam-vit-huge', "
                                          "'sam2.1-hiera-tiny', 'sam2.1-hiera-small', 'sam2.1-hiera-base-plus', "
                                          "'sam2.1-hiera-large'",
                                          "slimsam-77", GObject.ParamFlags.READWRITE)
            procedure.add_string_argument("mode", _("Mode"),
                                          "Mode: 'prompt' (selection box / path points) or 'everything'",
                                          "prompt", GObject.ParamFlags.READWRITE)
            procedure.add_string_argument("output", _("Output"),
                                          "Prompt mode output: 'selection' or 'layer'",
                                          "selection", GObject.ParamFlags.READWRITE)
            procedure.add_int_argument("points_per_side", _("Points per side"),
                                       "Grid of points per image side used by the 'everything' mode",
                                       4, 64, 16, GObject.ParamFlags.READWRITE)
        return procedure


Gimp.main(SegmentAnything.__gtype__, sys.argv)
