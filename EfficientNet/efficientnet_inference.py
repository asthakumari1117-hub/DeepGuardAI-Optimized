"""
DeepGuard AI v2 - EfficientNet-B0 Feature Extractor
======================================================
Purpose : Drop-in replacement for the ResNet18 `CNNExtractor` used in the
          original pipeline. Everything downstream (BiLSTM + Bahdanau
          Attention + Classifier in lstm_training.py) is UNCHANGED — only
          this module changes which CNN backbone turns face crops into
          per-frame feature vectors.

WHY EFFICIENTNET-B0
--------------------
EfficientNet-B0 uses "compound scaling": instead of hand-tuning depth,
width, and input resolution separately (as older CNNs like ResNet do),
it scales all three together using a single coefficient found via neural
architecture search. The building block is the MBConv (Mobile Inverted
Bottleneck Convolution): a depthwise-separable convolution wrapped in an
inverted residual (expand -> depthwise conv -> squeeze-excite -> project),
which gives strong accuracy per FLOP — a good trade-off for a CPU pipeline.

INTERFACE CONTRACT (must match CNNExtractor exactly)
------------------------------------------------------
    extractor = EfficientNetExtractor(device)
    feats = extractor.extract_batch(crops)   # crops: List[np.ndarray] BGR uint8

`crops` are the RAW face crops coming straight out of `detect_faces.py`
(112x112 BGR, NOT the aligned/normalised 224x224 output of
face_alignment.py — this mirrors how train_on_dataset.py calls
`cnn.extract_batch(crops)` directly on detector output). This module is
therefore responsible for its own resize + ImageNet normalisation,
exactly like the ResNet18 extractor was.

Input   : List[np.ndarray] — N BGR uint8 face crops (any size, resized internally).
Output  : np.ndarray shape (N, 1280), float32 — one EfficientNet-B0 feature
          vector per input frame. 1280 is EfficientNet-B0's native pooled
          feature width (vs 512 for ResNet18) — see note in train_efficientnet.py
          about why input_dim differs between the two pipelines.
"""

import logging
import os
import sys

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "Original_Project")
)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
from typing import List

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T

logger = logging.getLogger(__name__)

# EfficientNet-B0 expects 224x224 RGB input, ImageNet-normalised.
# These are the SAME mean/std used everywhere else in this project
# (see face_alignment.py's _MEAN / _STD) because EfficientNet-B0 was
# pretrained on ImageNet with this exact normalisation.
_INPUT_SIZE: int = 224
_MEAN = [0.485, 0.456, 0.406]
_STD = [0.229, 0.224, 0.225]

# Native output width of EfficientNet-B0's global-average-pooled features.
# (ResNet18's equivalent is 512; EfficientNet-B0 is wider at 1280.)
EFFICIENTNET_FEATURE_DIM: int = 1280


class EfficientNetExtractor:
    """
    Purpose : Wrap torchvision's EfficientNet-B0 as a frozen feature extractor.
    Input (constructor):
        device (torch.device) — 'cpu' or 'cuda', where the model runs.
        freeze (bool)         — if True (default), all backbone weights are
                                 frozen (requires_grad=False). We freeze because
                                 (a) we are NOT fine-tuning the CNN, only using
                                 it to produce fixed features for the BiLSTM,
                                 exactly like the existing ResNet18 pipeline,
                                 and (b) freezing keeps inference deterministic
                                 and fast on CPU (no gradient bookkeeping).
    Output  : An object exposing `extract_batch(crops) -> np.ndarray (T, 1280)`.
    Working : Loads ImageNet-pretrained weights, removes the final
              classification head (`classifier` in torchvision's
              EfficientNet), keeps `features` (conv stack) + `avgpool`
              (global average pooling), and runs everything under
              torch.no_grad() in eval() mode.
    """

    def __init__(self, device: torch.device, freeze: bool = True):
        self.device = device

        # Load EfficientNet-B0 with ImageNet-pretrained weights.
        # torchvision's weights enum keeps the exact preprocessing recipe
        # the network was trained with, but we apply our own transform
        # below to stay consistent with the rest of this project's
        # normalisation constants (which match _MEAN/_STD above).
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
        backbone = models.efficientnet_b0(weights=weights)

        # torchvision's EfficientNet is structured as:
        #   backbone.features   -> the MBConv convolutional stack (feature maps)
        #   backbone.avgpool    -> nn.AdaptiveAvgPool2d(1)  (global average pool)
        #   backbone.classifier -> Dropout + Linear(1280 -> 1000)  (ImageNet head)
        # We DROP `classifier` entirely because we only want the pooled
        # 1280-d feature vector, not ImageNet class probabilities.
        self.features = backbone.features
        self.avgpool = backbone.avgpool

        if freeze:
            # Purpose: prevent backprop from updating CNN weights.
            # Research reason: the BiLSTM is trained on FIXED CNN features
            # (feature-based transfer learning), which is faster and needs
            # far less data than end-to-end fine-tuning of a CNN+RNN stack.
            for p in self.features.parameters():
                p.requires_grad = False
            for p in self.avgpool.parameters():
                p.requires_grad = False

        self.features.eval()
        self.avgpool.eval()
        self.features.to(device)
        self.avgpool.to(device)

        # Preprocessing pipeline: BGR->RGB is done manually (cv2 arrays are
        # BGR), then this torchvision transform handles resize + tensor
        # conversion + ImageNet normalisation in one call.
        self._transform = T.Compose([
            T.ToPILImage(),
            T.Resize((_INPUT_SIZE, _INPUT_SIZE)),
            T.ToTensor(),                     # HWC uint8 [0,255] -> CHW float [0,1]
            T.Normalize(mean=_MEAN, std=_STD),
        ])

        logger.info("EfficientNet-B0 extractor ready on %s (frozen=%s)",
                    device, freeze)

    def _preprocess(self, crop_bgr: np.ndarray) -> torch.Tensor:
        """
        Purpose : Convert one raw BGR face crop into a normalised model input.
        Input   : crop_bgr (np.ndarray, BGR uint8, any H x W x 3).
        Output  : torch.Tensor shape (3, 224, 224), float32, ImageNet-normalised.
        Working : cv2 gives BGR; PyTorch/ImageNet models expect RGB, so we
                  flip channels first, then resize + normalise via the
                  torchvision transform built in __init__.
        """
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        return self._transform(rgb)

    @torch.no_grad()
    def extract_batch(self, crops: List[np.ndarray]) -> np.ndarray:
        """
        Purpose : Extract one EfficientNet-B0 feature vector per input frame.
        Input   : crops (List[np.ndarray]) — T BGR uint8 face crops
                  (typically T=16, matching TARGET_FRAMES in extract_frames.py).
        Output  : np.ndarray shape (T, 1280), dtype float32.
        Working : 1. Preprocess every crop into a normalised tensor.
                  2. Stack into a single batch tensor (T, 3, 224, 224).
                  3. Forward through `features` (MBConv stack) to get a
                     (T, 1280, 7, 7) feature map.
                  4. Global-average-pool with `avgpool` -> (T, 1280, 1, 1).
                  5. Flatten to (T, 1280) and move to CPU numpy.
                  All of this runs under @torch.no_grad() since the CNN is
                  frozen and we never need gradients here — this also
                  roughly halves memory use and speeds up CPU inference.
        """
        if not crops:
            return np.zeros((0, EFFICIENTNET_FEATURE_DIM), dtype=np.float32)

        batch = torch.stack([self._preprocess(c) for c in crops], dim=0)
        batch = batch.to(self.device)

        feat_maps = self.features(batch)       # (T, 1280, 7, 7) conv features
        pooled = self.avgpool(feat_maps)        # (T, 1280, 1, 1) global avg pool
        pooled = torch.flatten(pooled, 1)       # (T, 1280)

        return pooled.cpu().numpy().astype(np.float32)

    def extract_single(self, crop_bgr: np.ndarray) -> np.ndarray:
        """
        Purpose : Convenience wrapper for extracting a single frame's features.
        Input   : crop_bgr (np.ndarray BGR uint8).
        Output  : np.ndarray shape (1280,), float32.
        Working : Delegates to extract_batch with a one-element list.
        """
        return self.extract_batch([crop_bgr])[0]
