# Mask R-CNN for current Google Colab runtimes

Matterport's Mask R-CNN (Keras / TensorFlow), patched to run on the current
Google Colab runtimes: Python 3.12+, NumPy 2, TensorFlow ≥ 2.16 (where
`tensorflow.keras` is Keras 3). The network code is unchanged; it runs on
Keras 2 through the `tf-keras` package.

Used for the hands-on session on instance segmentation of the
[Sartorius Cell Instance Segmentation](https://www.kaggle.com/c/sartorius-cell-instance-segmentation)
dataset.

## Use on Colab

```python
import tensorflow as tf
TFV = '.'.join(tf.__version__.split('.')[:2])
!pip install -q "tf-keras~={TFV}.0"          # Keras 2, same version as TensorFlow

!git clone https://github.com/Sandrina3/Cell_instance_seg_2026_EdPurpose.git
import sys
sys.path.insert(0, 'Cell_instance_seg_2026_EdPurpose')                  # mrcnn
sys.path.insert(0, 'Cell_instance_seg_2026_EdPurpose/samples/cell')     # cell.py

import cell
from mrcnn import utils, visualize, model as modellib
```

`cell.py` looks for the dataset in `./cell/` (`train.csv`, `train/`) relative to
the working directory.

## Changes from the original code

- `tensorflow.keras` → `tf_keras` (Keras 2) in `model.py` and `parallel_model.py`.
- `distutils` (removed in Python 3.12) → `packaging`.
- `np.bool` (removed in NumPy 1.24) → `bool`.
- `load_weights`: the `.h5` loaders now come from `tf_keras` and receive an
  object with `.layers`.
- Anchors (`ConstLayer`): Keras 2 layer returning a constant; the
  `tf.Variable` was never initialised and failed at the first training step.
- `utils.resize`: boolean masks are cast to float, as recent scikit-image
  refuses to interpolate booleans.
- `cell.py`: `imgaug` (incompatible with NumPy 2) is optional.
- `cell.py`, bug fix: masks were padded to 576×704 while images stayed
  520×704, so training masks were shifted 28 px down. Masks now keep the
  image size. Models trained with the old `cell.py` predict masks shifted
  28 px down.

`tests/smoke_test.py` builds the model, loads the COCO weights, runs two
training steps on synthetic images, then reloads the weights in inference
mode and runs `detect()`:

```
python tests/smoke_test.py . /tmp/mrcnn_test
```

## Credits

- [matterport/Mask_RCNN](https://github.com/matterport/Mask_RCNN), Waleed Abdulla, MIT License.
- [z-mahmud22/Mask-RCNN_TF2.14.0](https://github.com/z-mahmud22/Mask-RCNN_TF2.14.0): port to TensorFlow 2.14.
- [nghi-huynh/Mask_RCNN](https://github.com/nghi-huynh/Mask_RCNN): `samples/cell/cell.py` for the Sartorius dataset.

COCO weights: `mask_rcnn_coco.h5` from the
[Matterport releases](https://github.com/matterport/Mask_RCNN/releases),
downloaded by `utils.download_trained_weights`.
