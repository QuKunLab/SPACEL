# Installation

## Requirements
SPACEL runs on Linux, MacOS and Windows with Python 3.8 or later. R is not needed any more.

To use a GPU, install [PyTorch](https://pytorch.org/get-started/locally/) with CUDA support before `SPACEL`. The CUDA version has to support your graphics card: GeForce RTX 50 series cards need CUDA 12.8 or later. For example
```
conda env create -f environment.yml
conda activate SPACEL
pip install torch --index-url https://download.pytorch.org/whl/cu128
```
On Windows, `pip install torch` without `--index-url` installs a build without GPU support.

Note: If you want to run 3D expression GPR model in Scube, you need to install the [Open3D](http://www.open3d.org/docs/release/) python library first.

## Installation
* Install `SPACEL`:
```
pip install SPACEL
```
* Test if [PyTorch](https://pytorch.org) can use the GPU:
```
python
>>> import torch
>>> torch.cuda.is_available()
>>> torch.ones(1).cuda()
```
If the first call returns `False`, check your graphics driver and that PyTorch was installed with CUDA support. If the second call reports `no kernel image is available`, this PyTorch build is too old for your card.

