from pathlib import Path

from setuptools import find_namespace_packages, setup

setup(
    name="skim_rag",
    version="0.1.0",
    python_requires=">=3.10",
    packages=find_namespace_packages(
        include=["src", "src.*"],
        exclude=["src.__pycache__", "src.*.__pycache__", "src.*.egg-info"],
    ),
    install_requires=Path(__file__).with_name("requirements.txt").read_text().splitlines(),
)
