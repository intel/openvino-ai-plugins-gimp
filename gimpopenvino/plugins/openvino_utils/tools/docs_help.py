#!/usr/bin/env python3
# Copyright(C) 2026 Intel Corporation
# SPDX - License - Identifier: Apache - 2.0
"""
How-to answers for AI Chat, taken from the plug-ins' documentation.

The documentation is the README and the user guides in Docs/. setup.py copies them into openvino_utils/docs, so
they travel with the plug-ins; run from the source tree, they are read from the repository instead. Each file is
cut into passages (a paragraph, list or table) under their headings, and a question gets the passages that share
the most uncommon words with it. The answer is the documentation's own text, so it is only as right as the docs.
"""
import math
import os
import re
import sys

# The documents users read, with a title for the answer. The other install guide is left out on each platform.
DOCS = (
    ("README.md", "README"),
    ("GIMP_ImageGeneration_Usage.md", "Image Generation guide"),
    ("stable-diffusion-v3.md", "Stable Diffusion 3 guide"),
    ("linux_install_guide.md", "Linux installation guide"),
    ("user_guide_for_windows_users.md", "Windows user guide"),
)
DOCS_URL = "https://github.com/intel/openvino-ai-plugins-gimp/blob/main/"
_REPO_PATHS = {name: name if name == "README.md" else f"Docs/{name}" for name, _title in DOCS}

# A passage must score at least this much to be an answer; below it the question is not about the docs.
MIN_SCORE = 3.0
# Unless the question shares a word with the passage's heading, it must match this well: passages that only mention
# the words ("select the generated layer") are not answers to "how do I select a layer?".
STRONG_SCORE = 7.0
# Further passages are shown only if they score nearly as well as the best one.
KEEP_SHARE = 0.75
MAX_PASSAGES = 3
MAX_CHARS = 1800

_STOPWORDS = set(
    """a an the and or but if then than so to of in on at by for with from into onto about as is are was were be been
    being do does did done doing have has had having i me my mine you your yours we our it its this that these those
    there here what which who whom whose when where why how can could should would will shall may might must not no
    yes any some all each every more most other such only own same too very just also get got make use using used
    want need like one ones thing things way please thanks thank tell know show help plugin plugins plug ins gimp
    openvino ai""".split()
)

# Words people use for the same thing as the docs. Each word also counts as the words listed for it.
_SYNONYMS = {
    "upscale": ["super", "resolution"],
    "upscaling": ["super", "resolution"],
    "upscaler": ["super", "resolution"],
    "enlarge": ["super", "resolution"],
    "superresolution": ["super", "resolution"],
    "segment": ["segmentation"],
    "cutout": ["segmentation", "cutout"],
    "mask": ["inpainting", "mask"],
    "inpaint": ["inpainting"],
    "install": ["install", "download"],
    "installing": ["install", "download"],
    "download": ["install"],
    "downloading": ["install"],
    "uninstall": ["uninstalling"],
    "remove": ["uninstalling", "remove"],
    "update": ["updating", "update"],
    "upgrade": ["updating"],
    "weights": ["weights", "models", "folder"],
    "stored": ["saved", "weights", "folder"],
    "store": ["saved", "weights", "folder"],
    "located": ["saved", "folder"],
    "location": ["saved", "folder"],
    "picture": ["image"],
    "pictures": ["image"],
    "photo": ["image"],
    "generate": ["generation", "generate"],
    "txt2img": ["prompt", "image"],
    "img2img": ["image", "initial"],
    "sd": ["stable", "diffusion"],
    "sd3": ["stable", "diffusion", "3"],
    "sdxl": ["sdxl"],
    "npu": ["npu"],
    "gpu": ["gpu"],
    "error": ["fails", "error"],
    "fail": ["fails"],
    "failed": ["fails"],
    "broken": ["fails"],
    "crash": ["fails"],
    "slow": ["first", "time", "cached"],
    "verify": ["verify"],
    "check": ["verify", "check"],
    "size": ["size"],
    "resolution": ["size", "resolution"],
}


def _stem(word):
    """A rough stem, the same for 'upscale', 'upscales', 'upscaled' and 'upscaling'."""
    for suffix in ("ations", "ation", "ings", "ing", "ies", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            word = word[: -len(suffix)] + ("y" if suffix == "ies" else "")
            break
    return word[:-1] if word.endswith("e") and len(word) > 4 else word


def _words(text):
    return re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", (text or "").lower())


def terms(text, expand=False):
    """The words that matter in `text`, stemmed; with `expand`, also the docs' words for them."""
    found = []
    for word in _words(text):
        if word in _STOPWORDS or len(word) < 2 and not word.isdigit():
            continue
        found.append(_stem(word))
        if expand:
            found.extend(_stem(w) for w in _SYNONYMS.get(word, ()))
    return found


# -- reading the docs ------------------------------------------------------------------------------------
def docs_dir():
    """Where the documents are: openvino_utils/docs once installed, else the repository this file is in."""
    here = os.path.dirname(os.path.abspath(__file__))
    installed = os.path.join(here, "..", "docs")
    if os.path.isfile(os.path.join(installed, "README.md")):
        return os.path.normpath(installed)
    folder = here
    for _ in range(6):
        folder = os.path.dirname(folder)
        if os.path.isfile(os.path.join(folder, "README.md")) and os.path.isdir(os.path.join(folder, "Docs")):
            return folder
    return None


def _doc_path(root, name):
    if name == "README.md" or os.path.isfile(os.path.join(root, name)):
        return os.path.join(root, name)
    return os.path.join(root, "Docs", name)


def documents(platform=None):
    """(file name, title) of the documents for this platform."""
    platform = platform or sys.platform
    skip = "linux_install_guide.md" if platform.startswith("win") else "user_guide_for_windows_users.md"
    return [(name, title) for name, title in DOCS if name != skip]


def clean(markdown):
    """Markdown as plain text for the chat panel."""
    text = re.sub(r"<br\s*/?>", "\n", markdown)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)  # pictures
    text = re.sub(r"\[!\[[^\]]*\]\([^)]*\)\]\([^)]*\)", "", text)  # badges
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)  # links keep their text
    # Only real HTML: "<user_name>" in a path is text.
    text = re.sub(r"</?(?:a|b|i|p|div|span|img|sup|sub|details|summary|center|kbd)\b[^>]*>", "", text, flags=re.I)
    text = re.sub(r":[a-z_]+:", "", text)  # :star:
    text = re.sub(r"\*\*([^*]+)\*\*|__([^_]+)__", lambda m: m.group(1) or m.group(2), text)
    text = re.sub(r"(?<![\w*])\*([^*\n]+)\*(?![\w*])", r"\1", text)
    text = re.sub(r"`([^`\n]+)`", r"\1", text)
    lines = []
    in_code = False
    for line in text.split("\n"):
        if re.match(r"^\s*```", line):
            in_code = not in_code
            continue
        if in_code:
            lines.append("    " + line.strip())  # commands, set off from the text
            continue
        if re.match(r"^\s*\|?\s*:?-{3,}", line):
            continue  # table rules
        line = re.sub(r"^\s*>\s?", "", line)  # quotes and notes
        if line.strip().startswith("|"):
            line = " | ".join(cell.strip() for cell in line.strip().strip("|").split("|"))
        lines.append(line.rstrip())
    kept = []
    for i, line in enumerate(lines):
        following = next((l for l in lines[i + 1:] if l.strip()), "")
        if not line.strip() and (not kept or not kept[-1].strip() or re.match(r"^\s*(?:[-*]|\d+\.)\s", following)):
            continue  # a gap left by a picture, or between list items
        kept.append(re.sub(r"^ {1,3}(?=(?:[-*]|\d+\.)\s)", "", line))  # list items stray one to three spaces in
    return "\n".join(kept).strip("\n").rstrip()


def passages(name, title, markdown):
    """The document cut into passages: dict(doc, title, heading, parents, text) for each block under its headings."""
    found = []
    path = []  # (level, heading)
    block = []
    in_code = False

    def flush():
        text = "\n".join(block).strip()
        block.clear()
        if text and clean(text):
            # The document's own title says nothing about one passage; its section headings do.
            sections = [h for level, h in path if level > 1] or [h for _level, h in path]
            heading = sections[-1] if sections else ""
            found.append(dict(doc=name, title=title, heading=heading, parents=sections[:-1], text=text))

    for line in markdown.split("\n"):
        if re.match(r"^\s*```", line):
            in_code = not in_code
            block.append(line)
            continue
        heading = None if in_code else re.match(r"^(#{1,6})\s+(.*?)\s*#*\s*$", line)
        if heading:
            flush()
            level = len(heading.group(1))
            path[:] = [p for p in path if p[0] < level] + [(level, clean(heading.group(2)).strip())]
        elif not line.strip() and not in_code:
            # A blank line ends a paragraph, but not a list whose items are spaced out.
            if block and not re.match(r"^\s*(?:[-*]|\d+\.)\s", block[0]):
                flush()
            elif block:
                block.append("")
        elif block and not in_code and re.match(r"^\S", line) and not re.match(r"^(?:[-*]|\d+\.)\s|\|", line) \
                and re.match(r"^\s*(?:[-*]|\d+\.)\s", block[0]) and block[-1] == "":
            flush()  # a paragraph after a list
            block.append(line)
        else:
            block.append(line)
    flush()
    return found


def load_passages(root=None, platform=None):
    root = root or docs_dir()
    if not root:
        return []
    found = []
    for name, title in documents(platform):
        path = _doc_path(root, name)
        try:
            with open(path, encoding="utf-8") as f:
                found.extend(passages(name, title, f.read()))
        except OSError:
            continue
    return found


# -- finding the answer ----------------------------------------------------------------------------------
class DocsIndex:
    """BM25 over the passages. A passage's heading counts as part of it, three times over, as they say what it is about."""

    K1, B = 1.4, 0.75

    def __init__(self, items):
        self.items = items
        self.terms = [
            terms(p["heading"]) * 3 + terms(" ".join(p.get("parents", [])[-1:])) + terms(clean(p["text"])) for p in items
        ]
        self.avg_len = sum(map(len, self.terms)) / max(len(self.terms), 1)
        df = {}
        for t in self.terms:
            for term in set(t):
                df[term] = df.get(term, 0) + 1
        n = len(items)
        self.idf = {term: math.log(1 + (n - count + 0.5) / (count + 0.5)) for term, count in df.items()}

    def score(self, query_terms, i):
        t = self.terms[i]
        total = 0.0
        for term in set(query_terms):
            count = t.count(term)
            if count:
                norm = count + self.K1 * (1 - self.B + self.B * len(t) / max(self.avg_len, 1))
                total += self.idf.get(term, 0) * count * (self.K1 + 1) / norm
        return total

    def search(self, question):
        query = terms(question, expand=True)
        if not query:
            return []
        scored = sorted(((self.score(query, i), i) for i in range(len(self.items))), reverse=True)
        return [(s, self.items[i]) for s, i in scored if s > 0]

    @staticmethod
    def about(question, passage):
        """Whether the passage's heading (or its section's) names something the question asks about."""
        heading = terms(" ".join([passage["heading"]] + passage.get("parents", [])[-1:]))
        return bool(set(terms(question, expand=True)) & set(heading))


_INDEX = None


def index():
    global _INDEX
    if _INDEX is None:
        _INDEX = DocsIndex(load_passages())
    return _INDEX


# -- recognising the question ----------------------------------------------------------------------------
_HOW_TO = (
    r"^\s*how\s+(?:do|can|should|would|to|does|is|are)\b",
    r"^\s*(?:where|why)\b",
    r"^\s*what\s+(?:does|do|is|are)\s+(?:the\s+)?\w+.*\b(?:do|for|mean|option|setting|button|mode|folder)\b",
    r"^\s*what\s+(?:is|are)\s+the\s+(?:steps|requirements|options|settings|difference)\b",
    r"^\s*(?:is|are)\s+there\s+(?:a|an|any)\s+(?:way|option|setting)\b",
    r"^\s*(?:can|could)\s+i\b",
    r"^\s*(?:does|do)\s+(?:the|it|this|image|super|fastsd|segmentation)\b",
    r"\b(?:docs|documentation|manual|guide|readme)\b",
)
# "can I upscale this 2x?" asks the chat to do it; "can I upscale on the NPU?" asks how.
_ORDER = r"^\s*(?:can|could)\s+i\s+(?:\w+\s+){0,2}(?:this|it|the\s+image|my\s+image)\b(?!.*\b(?:on|with|using)\s+the\s+(?:npu|gpu|cpu)\b)"
_POLITE = r"^\s*(?:please\s+)?(?:can|could|would|will)\s+you\b"


def is_docs_question(text):
    """Whether `text` asks how to do something with the plug-ins, as opposed to asking the chat to do it."""
    lowered = re.sub(r"\s+", " ", (text or "").lower()).strip()
    if re.search(_POLITE, lowered) or re.search(_ORDER, lowered):
        return False
    return any(re.search(p, lowered) for p in _HOW_TO)


def _short_heading(heading):
    """'C. Stable-Diffusion-1.5 / SDXL Inpainting - Make sure to download ...' -> 'C. Stable-Diffusion-1.5 / SDXL Inpainting'."""
    return re.split(r"\s+-\s+|:\s", heading, maxsplit=1)[0].strip()


def docs_answer(question, items=None, min_score=MIN_SCORE, strong_score=STRONG_SCORE):
    """The documentation's passages that answer `question`, as the chat's reply; None if nothing matches well.
    The scores suit the plug-ins' documentation; a handful of passages scores lower."""
    docs_index = DocsIndex(items) if items is not None else index()
    found = docs_index.search(question)
    answers = [(s, p) for s, p in found if s >= min_score and (s >= strong_score or DocsIndex.about(question, p))]
    if not answers:
        return None
    best, first = answers[0]
    # The best answer first, then whatever else matches nearly as well.
    chosen = [first] + [p for s, p in found[:MAX_PASSAGES] if p is not first and s >= best * KEEP_SHARE]
    chosen = chosen[:MAX_PASSAGES]
    # Sections in order of relevance; within a section, the document's order, so steps read top to bottom.
    sections = {}
    for passage in chosen:
        sections.setdefault((passage["title"], passage["heading"]), []).append(passage)
    position = {id(p): i for i, p in enumerate(docs_index.items)}
    lines, urls, used = [], [], 0
    for (title, heading), group in sections.items():
        texts = [clean(p["text"]) for p in sorted(group, key=lambda p: position[id(p)])]
        texts = [t for t in texts if not used or used + len(t) <= MAX_CHARS]
        if not texts:
            continue
        where = f'{title}, "{_short_heading(heading)}"' if heading else title
        lines.append(f"From the {where}:")
        for text in texts:
            lines.append(text)
            used += len(text)
        lines.append("")
        url = DOCS_URL + _REPO_PATHS[group[0]["doc"]]
        if url not in urls:
            urls.append(url)
    lines.append("More: " + "  ".join(urls))
    return "\n".join(lines)


if __name__ == "__main__":
    print(docs_answer(" ".join(sys.argv[1:])) or "No match in the documentation.")
