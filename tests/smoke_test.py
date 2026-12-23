"""Prova rapida della pipeline Mask R-CNN patchata, su dati sintetici e su CPU:
costruisce il modello di training, carica i pesi COCO, fa 2 step di training
(teste), salva i pesi, poi ricrea il modello di inferenza, li carica e fa detect().

Uso: python tests/smoke_test.py <cartella del repo> <cartella di lavoro>"""
import os, sys, glob
import numpy as np

sys.path.insert(0, sys.argv[1])
sys.path.insert(0, os.path.join(sys.argv[1], "samples", "cell"))
import cell
from mrcnn import utils, model as modellib

ROOT = sys.argv[2]
os.makedirs(ROOT, exist_ok=True)


class FakeCells(utils.Dataset):
    """Immagini 520x704 con qualche ellisse, 3 classi come Sartorius."""
    def load(self, n):
        for c, name in enumerate(["astro", "cort", "shsy5y"], 1):
            self.add_class("cell", c, name)
        for i in range(n):
            self.add_image("cell", image_id=i, path=None)

    def load_image(self, image_id):
        rng = np.random.default_rng(image_id)
        self._last = rng
        img = np.full((520, 704, 3), 40, np.uint8)
        return img + rng.integers(0, 20, img.shape, dtype=np.uint8)

    def load_mask(self, image_id):
        rng = np.random.default_rng(1000 + image_id)
        yy, xx = np.mgrid[:520, :704]
        masks, ids = [], []
        for _ in range(5):
            cy, cx = rng.integers(60, 460), rng.integers(60, 640)
            ry, rx = rng.integers(10, 30), rng.integers(10, 30)
            masks.append(((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1)
            ids.append(int(rng.integers(1, 4)))
        return np.stack(masks, -1), np.array(ids, np.int32)


class TestConfig(cell.CellConfig):
    IMAGES_PER_GPU = 1
    STEPS_PER_EPOCH = 2
    VALIDATION_STEPS = 1


class TestInfer(cell.CellInferenceConfig):
    pass


train, val = FakeCells(), FakeCells()
train.load(4); train.prepare()
val.load(2); val.prepare()

cfg = TestConfig()
logs = os.path.join(ROOT, "logs")
m = modellib.MaskRCNN(mode="training", config=cfg, model_dir=logs)
print("TRAINING MODEL OK")

coco = os.path.join(ROOT, "mask_rcnn_coco.h5")
if not os.path.exists(coco):
    utils.download_trained_weights(coco)
m.load_weights(coco, by_name=True,
               exclude=["mrcnn_class_logits", "mrcnn_bbox_fc", "mrcnn_bbox", "mrcnn_mask"])
print("COCO WEIGHTS OK")

m.train(train, val, learning_rate=cfg.LEARNING_RATE, epochs=1, layers="heads")
print("TRAIN OK")

ckpt = sorted(glob.glob(os.path.join(logs, "*", "*.h5")))[-1]
mi = modellib.MaskRCNN(mode="inference", config=TestInfer(), model_dir=logs)
mi.load_weights(ckpt, by_name=True)
r = mi.detect([train.load_image(0)], verbose=0)[0]
print("DETECT OK", {k: v.shape for k, v in r.items()})
