from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

d = {}
with open("SPACEL/_version.py") as f:
    exec(f.read(), d)

setup(
    name="SPACEL",
    version=d["__version__"],
    author="Hao Xu",
    author_email="xuhaoustc@mail.ustc.edu.cn",
    description="SPACEL: characterizing spatial transcriptome architectures by deep-learning",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/QuKunLab/SPACEL",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "pip",
        "squidpy",
        "scvi-tools",
        "scikit-learn>=1.1",
        "scanpy",
        "numba",
        "torch",
        "gpytorch",
        # Python 3.8 only has releases from before these packages changed.
        "squidpy<1.3; python_version < '3.9'",
        "scvi-tools<=0.20.3; python_version < '3.9'",
        "torch<=1.13; python_version < '3.9'",
        "optax<=0.1.7; python_version < '3.9'",
    ],
)