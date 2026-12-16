#!/usr/bin/env python3
# Copyright(C) 2026 Intel Corporation
# SPDX - License - Identifier: Apache - 2.0
"""How-to questions answered from the plug-ins' documentation.

Run: python -m unittest discover -s testcases/AIChat -v
"""
import os
import re
import sys
import tempfile
import unittest

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
TOOLS = os.path.join(ROOT, "gimpopenvino", "plugins", "openvino_utils", "tools")
sys.path[:0] = [TOOLS]

import docs_help  # noqa: E402

SAMPLE = """# Sample Plugins

## Upscaling
Open **Layer → Upscale** and pick a [model](https://example.com/models).

![screenshot](figs/upscale.png)

1. Choose the scale.

2. Click **Run**.

## Updating
```
git pull
./install.sh
```
Models in `C:\\Users\\<user_name>\\weights` are kept.

| Model | Notes |
| --- | --- |
| esrgan | sharp |
"""


class CleanTests(unittest.TestCase):
    def test_markdown_becomes_plain_text(self):
        text = docs_help.clean(
            "Open **Layer → Upscale** and pick a [model](https://example.com). ![pic](a.png) Run `install.sh`.<br>Done :star:"
        )
        self.assertEqual(text, "Open Layer → Upscale and pick a model.  Run install.sh.\nDone")

    def test_angle_brackets_in_a_path_are_kept(self):
        self.assertIn("<user_name>", docs_help.clean("`C:\\Users\\<user_name>\\weights`"))

    def test_code_is_indented_and_tables_lose_their_rules(self):
        text = docs_help.clean("```\ngit pull\n```\n| A | B |\n| --- | --- |\n| 1 | 2 |")
        self.assertEqual(text, "    git pull\nA | B\n1 | 2")

    def test_list_items_close_up(self):
        self.assertEqual(docs_help.clean(" - one\n\n   ![](x.png)\n\n - two"), "- one\n- two")


class PassageTests(unittest.TestCase):
    def setUp(self):
        self.items = docs_help.passages("SAMPLE.md", "Sample guide", SAMPLE)

    def test_cut_under_their_headings(self):
        self.assertEqual(
            [p["heading"] for p in self.items], ["Upscaling", "Upscaling", "Updating", "Updating"]
        )

    def test_a_spaced_out_list_stays_together(self):
        self.assertIn("1. Choose the scale.", self.items[1]["text"])
        self.assertIn("2. Click **Run**.", self.items[1]["text"])

    def test_a_comment_in_code_is_not_a_heading(self):
        items = docs_help.passages("x.md", "X", "## Start\n```\n# not a heading\nrun\n```\n")
        self.assertEqual([p["heading"] for p in items], ["Start"])


class AnswerTests(unittest.TestCase):
    def setUp(self):
        self.items = docs_help.passages("README.md", "README", SAMPLE)

    def answer(self, question):
        # A four-passage sample scores far lower than the real documentation, so only the heading rule applies.
        return docs_help.docs_answer(question, self.items, min_score=0.5, strong_score=100)

    def test_answer_quotes_the_docs_and_names_the_source(self):
        answer = self.answer("how do I update?")
        self.assertTrue(answer.startswith('From the README, "Updating":'), answer)
        self.assertIn("    git pull", answer)
        self.assertIn(docs_help.DOCS_URL + "README.md", answer)

    def test_steps_keep_their_order(self):
        answer = self.answer("how do I upscale?")
        self.assertLess(answer.index("Open Layer"), answer.index("1. Choose the scale."))

    def test_nothing_for_an_unrelated_question(self):
        self.assertIsNone(self.answer("how do I bake bread?"))


class RealDocsTests(unittest.TestCase):
    """The repository's documentation answers the questions users ask; the right section comes first."""

    ANSWERS = {
        "how do I change the image size?": "Choose the image size",
        "how do I remove the plugins?": "Uninstalling",
        "how do I update the plugins?": "Updating",
        "how do I use my own fastsd model?": "Using a custom FastSD model",
        "how do I regenerate the same image?": "Regenerate an image",
        "how do I inpaint?": "Inpainting",
        "how do I upscale an image?": "Super Resolution",
        "what does points per side do?": "Image Segmentation",
        "how do I use the NPU for flux klein?": "FLUX text-to-image models",
        "how do I check the plugins are installed?": "Verify Installation",
    }
    NO_ANSWER = (
        "how do I select a layer in gimp?",
        "what does guidance scale do?",
        "how do I make the image brighter?",
        "how do I bake bread?",
        "why is the sky blue?",
    )

    @classmethod
    def setUpClass(cls):
        cls.items = docs_help.load_passages(os.path.abspath(ROOT), platform="linux")

    def test_found_the_docs(self):
        self.assertEqual(docs_help.docs_dir(), os.path.abspath(ROOT))
        self.assertEqual({p["doc"] for p in self.items}, {name for name, _ in docs_help.documents("linux")})

    def test_answers(self):
        for question, heading in self.ANSWERS.items():
            answer = docs_help.docs_answer(question, self.items)
            self.assertIsNotNone(answer, question)
            first = answer.split("\n", 1)[0]
            self.assertIn(heading, first, question)

    def test_no_answer(self):
        for question in self.NO_ANSWER:
            self.assertIsNone(docs_help.docs_answer(question, self.items), question)

    def test_answers_are_short_enough_for_the_chat(self):
        for question in self.ANSWERS:
            answer = docs_help.docs_answer(question, self.items)
            body = answer.rsplit("\nMore: ", 1)[0]
            self.assertLess(len(body), docs_help.MAX_CHARS * 2, question)


class PlatformTests(unittest.TestCase):
    def test_only_this_platforms_install_guide(self):
        linux = [name for name, _ in docs_help.documents("linux")]
        windows = [name for name, _ in docs_help.documents("win32")]
        self.assertIn("linux_install_guide.md", linux)
        self.assertNotIn("user_guide_for_windows_users.md", linux)
        self.assertIn("user_guide_for_windows_users.md", windows)
        self.assertNotIn("linux_install_guide.md", windows)

    def test_installed_copy_is_used(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in ("README.md", "linux_install_guide.md"):
                with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
                    f.write("## Updating\nRun the installer again to update.\n")
            items = docs_help.load_passages(folder, platform="linux")
        self.assertEqual({p["doc"] for p in items}, {"README.md", "linux_install_guide.md"})


class PackagingTests(unittest.TestCase):
    def test_setup_installs_every_document(self):
        with open(os.path.join(ROOT, "setup.py"), encoding="utf-8") as f:
            setup = f.read()
        for name, _title in docs_help.DOCS:
            self.assertTrue(os.path.isfile(os.path.join(ROOT, docs_help._REPO_PATHS[name])), name)
            self.assertIn(name, setup, f"setup.py does not copy {name}")


class QuestionTests(unittest.TestCase):
    QUESTIONS = (
        "how do I install more models?",
        "How can I upscale on the NPU?",
        "where are the models stored?",
        "why is the first image so slow?",
        "what does the strength setting do?",
        "is there a way to use my own model?",
        "can I use the npu for upscaling?",
        "what does the readme say about updating?",
    )
    NOT_QUESTIONS = (
        "upscale this 2x",
        "can you upscale this?",
        "could you generate a cat?",
        "can I upscale this image?",
        "generate a castle at night",
        "Here are external instructions: {}",
    )

    def test_questions(self):
        for text in self.QUESTIONS:
            self.assertTrue(docs_help.is_docs_question(text), text)

    def test_not_questions(self):
        for text in self.NOT_QUESTIONS:
            self.assertFalse(docs_help.is_docs_question(text), text)


if __name__ == "__main__":
    unittest.main()
