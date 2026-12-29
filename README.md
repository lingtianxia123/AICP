# AICP
This is the official repository of "High-Resolution Image Harmonization with Adaptive-Interval Color Transformation".


## Requirements

To train our model, a GPU with CUDA support is required.

## Environment

We built the code using Python 3.9 on Linux with NVIDIA GPUs and CUDA 11.6. The required packages can be installed using the `requirements.txt` file.

```
pip install -r requirements.txt
```
We utilize the [iHarmony4](https://github.com/bcmi/Image-Harmonization-Dataset-iHarmony4) dataset for both training and testing. To use the dataset, the directory path must be updated in `config.yaml` and `config_test_FR.yml`. 
Since some images in the dataset have extremely high resolutions, we resize the HAdobe5k subset so that its largest dimension does not exceed 2048 pixels using `./notebooks/resize_dataset`.

Compile and install the custom transform CUDA extension:
```
python iharm/poslut_transform/setup.py install
```

## Training

To start training, simply run the shell file. 

```
runs/train_AICP.sh
```

## Testing

Our pretrained models are available in `weights`.
To evaluate our model, simply set `pretrain_path` in `runs/test_AICP.sh` and execute the following command:

```
runs/test_AICP.sh
```

## Citation
If this work is helpful for your research, please consider citing the following BibTeX entry.
```
@misc{meng2026highresolutionimageharmonizationadaptiveinterval,
      title={High-Resolution Image Harmonization with Adaptive-Interval Color Transformation}, 
      author={Quanling Meng and Qinglin Liu and Zonglin Li and Xiangyuan Lan and Shengping Zhang and Liqiang Nie},
      year={2026},
      eprint={2612.43679},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.43679}, 
}
```
