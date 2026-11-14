# Models

Each model file implements [ModelInterface](../core/interfaces/model_interface.py) to support the setup and inference of a model.

## PaddleOCR

The artificial text filter requires the paddle-ocr environment to be built into the image.

**Weights.** Download the detection and recognition models with `model-download`; they are pinned in
`all_models.json` as `paddle_ocr_det` and `paddle_ocr_rec`:

```shell
cosmos-curator local launch --image-name cosmos-curator --image-tag <tag> -- \
  pixi run --as-is model-download --models paddle_ocr_det,paddle_ocr_rec
```

Each model directory under `models/PaddlePaddle/` must contain `inference.pdiparams` and a graph file
(`inference.json` or `inference.pdmodel`). `PaddleOCRModel.setup()` raises `FileNotFoundError` if either is missing.
The angle classifier is not used (detection only) and does not need to be staged.

**Do not rely on paddleocr's own downloader.** paddleocr 2.x fetches a legacy tarball from Baidu and overwrites
`inference.pdiparams` whenever `inference.pdmodel` is absent, which is always the case for the pinned Hugging Face
revisions (they ship `inference.json`). That replaces the pinned weights with a different model and bypasses the
sha256 pins, so `setup()` disables it. If you stage weights by hand, use the pinned revisions in `all_models.json`
and check `inference.pdiparams` against the recorded sha256.
