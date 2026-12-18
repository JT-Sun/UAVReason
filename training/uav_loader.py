"""UAVReason path-based adapter for the upstream BAGEL data pipeline.

The legacy LPAI adapter's task semantics are retained without modifying BAGEL.
"""
import io
import os
import numpy as np
from PIL import Image
from data.data_utils import pil_img2rgb
from data.interleave_datasets.interleave_t2i_dataset import (
    InterleavedBaseIterableDataset, ParquetStandardIterableDataset,
)

CROSS_MODAL = {"rgb2depth", "rgb2seg", "depth2rgb", "seg2rgb", "d_text2rgb", "seg_text2rgb", "dseg_text2rgb", "xmodal"}

def open_uav_image(value):
    if isinstance(value, (bytes, bytearray, memoryview)):
        with Image.open(io.BytesIO(value)) as im:
            return pil_img2rgb(im.copy())
    path = os.fspath(value)
    if path.lower().endswith('.npy'):
        depth = np.load(path, mmap_mode='r', allow_pickle=False).astype(np.float32)
        depth[~np.isfinite(depth)] = 0.0
        depth = np.maximum(depth, 0.0)
        dmax = float(os.environ.get('DEPTH_DMAX', '120'))
        if dmax <= 0:
            valid = depth[depth > 0]
            dmax = float(np.percentile(valid, float(os.environ.get('DEPTH_PCTL', '99.5')))) if valid.size else 1.0
        depth = np.clip(depth, 0.0, dmax) / (dmax + 1e-8)
        if os.environ.get('DEPTH_NEAR_WHITE', '1') == '1':
            depth = 1.0 - depth
        return Image.fromarray((depth * 255.0 + 0.5).astype(np.uint8), mode='L').convert('RGB')
    with Image.open(path) as im:
        return pil_img2rgb(im.copy())

class UAVEditDataset(ParquetStandardIterableDataset, InterleavedBaseIterableDataset):
    def parse_row(self, row):
        sources, targets = list(row['src_images']), list(row['tgt_images'])
        if not sources or len(targets) != 1:
            raise ValueError('UAV edit row must contain sources and one target')
        data = self._init_data()
        instruction = str(row['instr'] or '')
        if instruction:
            data = self._add_text(data, instruction, need_loss=False, enable_cfg=True)
        for source in sources:
            data = self._add_image(data, open_uav_image(source), need_loss=False,
                                   need_vae=str(row['task']).lower() not in CROSS_MODAL,
                                   need_vit=True, enable_cfg=True)
        return self._add_image(data, open_uav_image(targets[0]), need_loss=True,
                               need_vae=False, need_vit=False, enable_cfg=False)
