# -----------------------------------------------------------
# TrailScan core - ONNX inference (sliding window)
# Copyright (C) 2025-2026 HAWK Forest Monitoring Lab (Tanja Kempen, Mathias Gröbe et al.)
# Licensed under the terms of GNU GPL 2 (see LICENSE)
# -----------------------------------------------------------
"""Two sliding-window engines, selected by ModelSpec.inference.blend:

  "pyramid"       - plugin 0.2.0 / model Thuringia: reflect padding, strided grid, pyramid patch weights,
                    optional test-time augmentation (identity, rot90, flip). Verbatim port of
                    TrailscanInferenceProcessingAlgorithm.predict_on_array_cf.
  "linear_margin" - multitask models (2026): tiles aligned to the raster edge, zero-padded border tiles,
                    triangular (linear) blending kernel over `blend_margin` px, no TTA, NoData mask from
                    the input (all bands == nodata_in). Port of 260806_TrailScan_inference_testplots.py.
"""
import time
from sys import stdout
from typing import Callable, Dict, Optional
import numpy as np

from .config import ModelSpec, InferenceConfig

Log = Callable[[str], None]


# --------------------------------------------------------------------- session
def load_session(spec: ModelSpec):
    import onnxruntime as ort
    providers = list(spec.inference.providers)
    avail = ort.get_available_providers()
    providers = [p for p in providers if p in avail] or ["CPUExecutionProvider"]
    sess = ort.InferenceSession(spec.path, providers=providers)
    return sess, sess.get_inputs()[0].name


def _predict_batch(session, input_name: str, batch: np.ndarray) -> np.ndarray:
    return session.run(None, {input_name: batch.astype(np.float32)})[0]


# --------------------------------------------------------------------- engine 1: pyramid + TTA (Thuringia)
def compute_pyramid_patch_weight_loss(width: int, height: int) -> np.ndarray:
    """Center-heavy weight matrix for merging tiles (credit: BloodAxe/pytorch-toolbelt)."""
    xc = width * 0.5; yc = height * 0.5
    xl = 0; xr = width; yb = 0; yt = height
    Dcx = np.square(np.arange(width) - xc + 0.5)
    Dcy = np.square(np.arange(height) - yc + 0.5)
    Dc = np.sqrt(Dcx[np.newaxis].transpose() + Dcy)
    De_l = np.square(np.arange(width) - xl + 0.5) + np.square(0.5)
    De_r = np.square(np.arange(width) - xr + 0.5) + np.square(0.5)
    De_b = np.square(0.5) + np.square(np.arange(height) - yb + 0.5)
    De_t = np.square(0.5) + np.square(np.arange(height) - yt + 0.5)
    De_x = np.sqrt(np.minimum(De_l, De_r))
    De_y = np.sqrt(np.minimum(De_b, De_t))
    De = np.minimum(De_x[np.newaxis].transpose(), De_y)
    alpha = (width * height) / np.sum(np.divide(De, np.add(Dc, De)))
    return alpha * np.divide(De, np.add(Dc, De))


def predict_pyramid(session, input_name: str, arr: np.ndarray, in_shape, out_bands: int, stride=None, drop_border=0,
                    batchsize=1, dtype="float32", augmentation=False, no_data=None, verbose=False) -> Dict:
    """Verbatim port of plugin 0.2.0 predict_on_array_cf (channels first). arr: (C, H, W)."""
    t0 = time.time()
    if augmentation:
        operations = (lambda x: x, lambda x: np.rot90(x, 1, axes=(1, 2)), lambda x: np.flip(x, 1))
        inverse = (lambda x: x, lambda x: np.rot90(x, -1, axes=(1, 2)), lambda x: np.flip(x, 1))
    else:
        operations = (lambda x: x,); inverse = (lambda x: x,)
    if in_shape[1] != in_shape[2]:
        raise ValueError("Input shape must be square.")
    out_shape = (out_bands, in_shape[1] - 2 * drop_border, in_shape[2] - 2 * drop_border)
    in_size = in_shape[1]; out_size = out_shape[1]
    stride = stride or out_size
    pad = (in_size - out_size) // 2
    if pad % 2 != 0:
        raise ValueError("Model input and output shapes must have pad divisible by 2.")
    original_size = arr.shape
    ymin, xmin = 0, 0; ymax, xmax = arr.shape[1], arr.shape[2]
    if no_data is not None:
        nonzero = np.nonzero(arr[0, :, :] != no_data)
        if len(nonzero[0]) == 0:
            return {"prediction": None, "time": time.time() - t0, "nodata_region": (0, 0, 0, 0)}
        ymin = int(np.min(nonzero[0])); ymax = int(np.max(nonzero[0]))
        xmin = int(np.min(nonzero[1])); xmax = int(np.max(nonzero[1]))
        img = arr[:, ymin:ymax, xmin:xmax]
    else:
        img = arr
    weight_mask = compute_pyramid_patch_weight_loss(out_size, out_size)
    final_output = np.zeros((out_bands,) + img.shape[1:], dtype=dtype)
    op_cnt = 0
    for op, inv in zip(operations, inverse):
        img_aug = op(img); img_shape = img_aug.shape
        x_tiles = int(np.ceil(img_shape[2] / stride)); y_tiles = int(np.ceil(img_shape[1] / stride))
        y_range = range(0, (y_tiles + 1) * stride - out_size, stride)
        x_range = range(0, (x_tiles + 1) * stride - out_size, stride)
        y_pad_after = y_range[-1] + in_size - img_shape[1] - pad
        x_pad_after = x_range[-1] + in_size - img_shape[2] - pad
        output = np.zeros((out_bands,) + (img_shape[1] + y_pad_after - pad, img_shape[2] + x_pad_after - pad), dtype=dtype)
        division_mask = np.zeros(output.shape[1:], dtype=dtype) + 1E-7
        img_padded = np.pad(img_aug, ((0, 0), (pad, y_pad_after), (pad, x_pad_after)), mode="reflect")
        patches = len(y_range) * len(x_range)
        def patch_generator():
            for y in y_range:
                for x in x_range:
                    yield img_padded[:, y:y + in_size, x:x + in_size]
        patch_gen = patch_generator()
        y = 0; x = 0; patch_idx = 0; batchsize_ = batchsize
        while patch_idx < patches:
            batchsize_ = min(batchsize_, patches, patches - patch_idx)
            patch_idx += batchsize_
            if verbose:
                stdout.write("\r%.2f%%" % (100 * (patch_idx + op_cnt * patches) / (len(operations) * patches)))
            batch = np.zeros((batchsize_,) + tuple(in_shape), dtype=dtype)
            for j in range(batchsize_):
                batch[j] = next(patch_gen)
            prediction = _predict_batch(session, input_name, batch)
            if drop_border > 0:
                prediction = prediction[:, :, drop_border:-drop_border, drop_border:-drop_border]
            for j in range(batchsize_):
                output[:, y:y + out_size, x:x + out_size] += prediction[j] * weight_mask[None, ...]
                division_mask[y:y + out_size, x:x + out_size] += weight_mask
                x += stride
                if x + out_size > output.shape[2]:
                    x = 0; y += stride
        output = output / division_mask[None, ...]
        output = inv(output[:, :img_shape[1], :img_shape[2]])
        final_output += output
        op_cnt += 1
    final_output = final_output / len(operations)
    if no_data is not None:
        final_output = np.pad(final_output, ((0, 0), (ymin, original_size[1] - ymax), (xmin, original_size[2] - xmax)),
                              mode="constant", constant_values=0)
    return {"prediction": final_output, "time": time.time() - t0, "nodata_region": (ymin, ymax, xmin, xmax)}


# --------------------------------------------------------------------- engine 2: linear margin blending (multitask)
def build_blend_kernel(size: int, margin: int) -> np.ndarray:
    r = np.ones(size, dtype=np.float32)
    for i in range(margin):
        w = (i + 1) / (margin + 1)
        r[i] = w; r[-1 - i] = w
    return np.outer(r, r).astype(np.float32)


def tile_positions(length: int, tile: int, stride: int):
    if length <= tile:
        return [0]
    ps = list(range(0, length - tile + 1, stride))
    if ps[-1] != length - tile:
        ps.append(length - tile)
    return ps


def predict_linear(session, input_name: str, img: np.ndarray, out_bands: int, tile: int, stride: int, margin: int,
                   batchsize: int = 4, progress: Optional[Callable[[int, int], None]] = None) -> np.ndarray:
    """Port of infer_plot() (260806 script) with batching. img: (C, H, W) float32. Returns (out_bands, H, W)."""
    _, H, W = img.shape
    kernel = build_blend_kernel(tile, margin)
    out_sum = np.zeros((out_bands, H, W), dtype=np.float32)
    w_sum = np.zeros((H, W), dtype=np.float32)
    positions = [(y, x) for y in tile_positions(H, tile, stride) for x in tile_positions(W, tile, stride)]
    done = 0
    for i in range(0, len(positions), max(1, batchsize)):
        chunk = positions[i:i + max(1, batchsize)]
        batch = np.zeros((len(chunk), img.shape[0], tile, tile), dtype=np.float32)
        sizes = []
        for j, (y, x) in enumerate(chunk):
            h = min(tile, H - y); w = min(tile, W - x)
            batch[j, :, :h, :w] = img[:, y:y + h, x:x + w]       # zero padding of border tiles (as in the script)
            sizes.append((h, w))
        pred = _predict_batch(session, input_name, batch)
        for j, (y, x) in enumerate(chunk):
            h, w = sizes[j]; k = kernel[:h, :w]
            out_sum[:, y:y + h, x:x + w] += pred[j, :, :h, :w] * k
            w_sum[y:y + h, x:x + w] += k
        done += len(chunk)
        if progress: progress(done, len(positions))
    return out_sum / np.maximum(w_sum, 1e-8)


# --------------------------------------------------------------------- dispatcher
def run_inference(spec: ModelSpec, img: np.ndarray, log: Log = print,
                  progress: Optional[Callable[[int, int], None]] = None) -> Dict:
    """img: normalized raster as (C, H, W). Returns dict(prediction=(out_bands,H,W) float32, names=[...], valid=mask or None)."""
    cfg: InferenceConfig = spec.inference
    img = np.asarray(img, dtype=np.float32)[list(cfg.band_indices)]
    session, input_name = load_session(spec)
    out_bands = len(spec.outputs)
    t0 = time.time()
    valid = None
    if cfg.blend == "pyramid":
        res = predict_pyramid(session, input_name, img, in_shape=(img.shape[0], cfg.tile, cfg.tile), out_bands=out_bands,
                              stride=cfg.stride, batchsize=cfg.batch_size, augmentation=cfg.tta,
                              no_data=(cfg.nodata_in if cfg.nodata_mode == "first_band" else None))
        pred = res["prediction"]
    elif cfg.blend == "linear_margin":
        pred = predict_linear(session, input_name, img, out_bands, cfg.tile, cfg.stride, cfg.blend_margin,
                              batchsize=cfg.batch_size, progress=progress)
    else:
        raise ValueError(f"Unknown blend mode {cfg.blend}")
    if cfg.median_filter and cfg.median_filter > 1:
        from scipy.ndimage import median_filter
        for c in range(pred.shape[0]):
            pred[c] = median_filter(pred[c], size=cfg.median_filter)
    if cfg.nodata_mode == "any_band":
        valid = np.any(img != cfg.nodata_in, axis=0)
        pred[:, ~valid] = cfg.nodata_out
    log(f"Inference {spec.name}: {pred.shape[1]}x{pred.shape[2]} px, {out_bands} band(s), {time.time() - t0:.1f} s "
        f"[{cfg.blend}, tile {cfg.tile}, stride {cfg.stride}, tta={cfg.tta}, batch {cfg.batch_size}]")
    return dict(prediction=pred.astype(np.float32), names=list(spec.outputs), valid=valid)
