"""Python entry points for the Pyodide worker. Names for the engine come from config.js."""
import dataclasses
import importlib

import cv2
import numpy as np

from engraving_core import (Laser, Photo, Region, REGIONS, decode_photo, encode_laser_png,
                            validate_controls)

_mod = importlib.import_module(MODULE)
_Params = getattr(_mod, PARAMS)
_render = getattr(_mod, RENDER)
_fields = {f.name: f for f in dataclasses.fields(_Params)}
_source = None
_prepared = _key = _draft = _result = _settings = None

_masks = {}


def set_source(img):
    global _source, _prepared, _key, _draft, _result, _settings
    _masks.clear()
    _source = img
    _prepared = _key = _draft = _result = _settings = None


def load_bytes(buf):
    """Decode as in load_photo, falling back to the browser for unsupported formats."""
    data = np.frombuffer(buf.to_py(), dtype=np.uint8)
    try:
        img = decode_photo(lambda mode: cv2.imdecode(data, mode), data[:2].tobytes())
        if img is None:
            return False
    except cv2.error:
        return False
    set_source(img)
    return True


def load_rgba(buf, width, height):
    """Fallback for formats only the browser can decode (e.g. HEIC)."""
    rgba = np.frombuffer(buf.to_py(), dtype=np.uint8).reshape(height, width, 4)
    set_source(np.ascontiguousarray(rgba[:, :, [2, 1, 0, 3]]))


def set_mask(name, buf, width, height):
    if width:
        _masks[name] = np.frombuffer(buf.to_py(), np.uint8).reshape(height, width)
    else:
        _masks.pop(name, None)


def half_size(photo):
    h, w = photo.gray.shape
    size = (max(1, w // 2), max(1, h // 2))
    small = Photo(*(cv2.resize(getattr(photo, field.name), size, interpolation=cv2.INTER_AREA)
                   for field in dataclasses.fields(photo)))
    # Proxy maps use normalized coordinates. Keep the same eyes on release.
    for key in ("_plain", "_guided"):
        if hasattr(photo, key):
            setattr(small, key, getattr(photo, key))
    return small


def render(params, selections, draft):
    global _prepared, _key, _draft, _result, _settings
    _result = _settings = None
    p = _Params(**{k: type(_fields[k].default)(v) for k, v in params.to_py().items()
                   if k in _fields})
    validate_controls(p)
    regions = {k: Region(_masks[k], **v) for k, v in selections.to_py().items()}
    guided = p.guided and getattr(p, "carved", True) and getattr(p, "technique", "") != "classic"
    key = (p.work_dim, p.isolate, p.auto_exposure, guided, p.denoise)
    if _prepared is None or (not draft and _key != key):
        _prepared = _key = _draft = None
        _prepared = _mod.prepare_photo(_source, *key)
        _key = key
    if draft:
        # Reuse the last segmentation even while dragging the working size.
        if _draft is None:
            _draft = half_size(_prepared)
        edge = max(_draft.gray.shape)
        factor = edge / p.work_dim
        noise = "wobble" if "wobble" in _fields else "burin_noise"
        p = dataclasses.replace(p, work_dim=edge, print_scale=1,
                                line_period=max(1.0, p.line_period * factor),
                                warp_strength=p.warp_strength * factor
                                * min(1600, p.work_dim) / min(1600, edge),
                                **{noise: getattr(p, noise) * factor})
        return _render(_source, p, prepared=_draft, regions=regions)

    _result = _render(_source, p, prepared=_prepared, regions=regions)
    _settings = p, regions
    return _result


def encode(fmt, laser=0, tone="normal"):
    """Encode the finished print. ``laser`` is the long edge in inches for a toner print."""
    if _result is None:
        raise ValueError("Wait for a finished print.")
    if laser and fmt != "svg":
        p, regions = _settings
        laser = Laser.toned(float(laser), str(tone))
        ink = _render(_source, p, prepared=_prepared, regions=regions, laser=laser)
        return np.frombuffer(encode_laser_png(ink, laser.dpi), np.uint8)
    if fmt == "svg":
        p, regions = _settings
        svg = _render(_source, p, prepared=_prepared, regions=regions, vector=True)
        return np.frombuffer(svg, np.uint8)
    ok, png = cv2.imencode(".png", _result, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise ValueError("Could not encode the print as a PNG.")
    return png
