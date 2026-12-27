from setuptools import setup, find_packages
from setuptools.command.build_py import build_py
import os
from pathlib import Path
import re
import subprocess

this_dir     = Path(__file__).resolve().parent
weights_dir  = this_dir.joinpath("weights")
readme       = this_dir.joinpath("README.md")

with open(readme, "r", encoding="utf8") as fh:
    long_description = fh.read()


def get_plugin_version(file_dir=None):
    """
    Retrieves the plugin version via git tags if available, ensuring
    the command is run from the directory where this Python file resides.

    Returns:
        str: Plugin version from git or "0.0.0dev0" if git is unavailable.

    Why use git describe for this? Because generates a human-readable string to 
    identify a particular commit in a Git repository, using the closest (most recent) 
    annotated tag reachable from that commit. Typically, it looks like:
    <tag>[-<number_of_commits_since_tag>-g<abbreviated_commit_hash>]
    
    For example, if your commit is exactly tagged 1.0.0, running 
    git describe might simply return 1.0.0. If there have been 10 
    commits since the v1.0.0 tag, git describe might return something like:
    1.0.0-10-g3ab12ef
    where:

    1.0.0 is the closest tag in the commit history.
    10 is how many commits you are ahead of that tag.
    g3ab12ef is the abbreviated hash of the current commit.

    we can then turn this into a PEP440 compliant string
    """
    try:
        raw_version = subprocess.check_output(
            ["git", "describe", "--tags"],
            cwd=file_dir,
            encoding="utf-8"
        ).strip()
        
        # Normalize the git version to PEP 440
        match = re.match(r"v?(\d+\.\d+\.\d+)(?:-(\d+)-g[0-9a-f]+)?", raw_version)

        if match:
            version, dev_count = match.groups()
            if dev_count:
                return f"{version}.dev{dev_count}"  # PEP 440 dev version
            return version
        else:
            raise ValueError(f"Invalid version format: {raw_version}")
    except Exception as e:
        print(f"Error obtaining version: {e}")
        return "0.0.0"  # Fallback version    

plugin_version = get_plugin_version(this_dir)

# The user documentation, which AI Chat answers how-to questions from (openvino_utils/tools/docs_help.py).
USER_DOCS = ["README.md"] + [
    f"Docs/{name}" for name in ("GIMP_ImageGeneration_Usage.md", "stable-diffusion-v3.md",
                                "linux_install_guide.md", "user_guide_for_windows_users.md")
]


class build_py_with_docs(build_py):
    """Copies the user documentation into openvino_utils/docs, so it is installed with the plug-ins."""

    def run(self):
        super().run()
        target = os.path.join(self.build_lib, "gimpopenvino", "plugins", "openvino_utils", "docs")
        self.mkpath(target)
        for doc in USER_DOCS:
            source = this_dir.joinpath(doc)
            if source.is_file():
                self.copy_file(str(source), os.path.join(target, source.name))


setup(
    name="gimpopenvino",  # Required
    version=plugin_version,  # Required
    description="OpenVINO™ AI Plugins for GIMP",  # Optional
    long_description=long_description,  # Optional
    long_description_content_type="text/markdown",  # Optional (see note above)
    url="http://github.com/intel/openvino-ai-plugins-gimp",  # Optional
    author="Arisha Kumar",  # Optional
    author_email="",  # Optional

    classifiers=[
        "Intended Audience :: Developers",
        "Topic :: Software Development :: Build Tools",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "Programming Language :: Python :: 3.14",
        "License :: OSI Approved :: Apache Software License",
    ],
    keywords="openvino gimp ai plugins",
    packages=find_packages(),
    # The pinned optimum-intel commit needs Python 3.11 or newer.
    python_requires=">=3.11",
    include_package_data=True,
    cmdclass={"build_py": build_py_with_docs},
    # Ranges here say what the code works with. install.sh and install.bat also apply
    # constraints.txt, the exact tested versions; update it with scripts/update_constraints.sh.
    install_requires=[
        "numpy",
        "scipy",
        "gdown",
        "requests",
        "httpx",
        "filelock",
        "opencv-python>=4.8.1.78",
        "scikit-image",
        "timm==0.4.5",
        # transformers <5.10 has a security vulnerability; <5.15.1 emits
        # spurious errors on Python 3.13+. optimum-intel main caps at <5.16.
        "transformers>=5.15.1,<5.16",
        "diffusers>=0.41.0,<0.42",
        "controlnet-aux>=0.0.6",
        "openvino>=2026.5",
        "openvino-genai>=2026.5",
        "torch<2.16.0",
        "protobuf",
        "psutil",
        "matplotlib",
        "sentencepiece",
        "optimum~=2.3.0",
        # No PyPI optimum-intel release supports transformers>=5.6 yet; pin main commit.
        "optimum-intel @ git+https://github.com/huggingface/optimum-intel.git@883580d3de55f8f54d857eda5a3dfed44e4c06d9",
        "peft",
        "pydantic",
        "tomesd",
        "hf_xet",
        # Model code used to convert GigaGAN (AuraSR) checkpoints to OpenVINO.
        "aura-sr",
    ],
)

