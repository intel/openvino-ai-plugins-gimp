#!/usr/bin/env python3
# Copyright(C) 2022-2026 Intel Corporation
# SPDX - License - Identifier: Apache - 2.0

# coding: utf-8
"""
Natural-language chat panel that drives the other OpenVINO-AI-Plugins
(Stable Diffusion, Super Resolution, Image Segmentation) from plain
English requests, using a local OpenVINO GenAI LLM. Nothing leaves this computer.
"""

import gi

gi.require_version("Gimp", "3.0")
gi.require_version("GimpUi", "3.0")
gi.require_version("Gtk", "3.0")
from gi.repository import Gimp, GimpUi, GObject, GLib, Gtk
import gettext
import json
import os
import sys

sys.path.extend([os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "openvino_utils")])
sys.path.extend([os.path.dirname(os.path.realpath(__file__))])

from tools.tools_utils import config_path_dir
from ai_chat_window import AIChatWindow, chat_server_running

_ = gettext.gettext


def run(procedure, run_mode, image, layer, config, data):
    if run_mode == Gimp.RunMode.INTERACTIVE:
        with open(os.path.join(config_path_dir, "gimp_openvino_config.json"), "r") as file:
            config_path_output = json.load(file)

        GimpUi.init("ai_chat_ov.py")

        # Each menu click is a new plug-in process; windows can't be shared across processes.
        if chat_server_running():
            Gimp.message("AI Chat is already open. Close the existing AI Chat window first.")
            return procedure.new_return_values(Gimp.PDBStatusType.SUCCESS, GLib.Error())

        window = AIChatWindow(image, config_path_output)
        window.connect("destroy", Gtk.main_quit)
        Gtk.main()

    return procedure.new_return_values(Gimp.PDBStatusType.SUCCESS, GLib.Error())


class AIChat(Gimp.PlugIn):
    ## GimpPlugIn virtual methods ##
    def do_query_procedures(self):
        return ["ai-chat-ov"]

    def do_set_i18n(self, procname):
        return True, 'gimp30-python', None

    def do_create_procedure(self, name):
        procedure = None
        if name == "ai-chat-ov":
            procedure = Gimp.ImageProcedure.new(
                self, name, Gimp.PDBProcType.PLUGIN, run, None
            )
            procedure.set_image_types("*")
            procedure.set_documentation(
                N_("Chat with an AI assistant to drive OpenVINO-AI-Plugins actions."),
                globals()["__doc__"],
                name,
            )
            procedure.set_menu_label(N_("AI Chat (Experimental)"))
            procedure.set_attribution("Arisha Kumar", "OpenVINO-AI-Plugins", "2026")
            procedure.add_menu_path("<Image>/Layer/OpenVINO-AI-Plugins/")
            procedure.set_sensitivity_mask(Gimp.ProcedureSensitivityMask.ALWAYS)

        return procedure


def N_(message):
    return message


Gimp.main(AIChat.__gtype__, sys.argv)
