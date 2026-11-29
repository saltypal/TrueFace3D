"""Geometry-only comparator workers. Upstream imports stay in this process."""

import argparse
import builtins
import contextlib
from hashlib import sha256
import importlib
import inspect
import json
import os
from pathlib import Path
import sys
from time import perf_counter
import traceback

import numpy as np

from .baselines import DECA, EMOCA_CKPT, MICA, SCRFD, SPECS, _model_metadata, requested_device


NOW_INDICES = (36, 39, 42, 45, 33, 48, 54)
_MODELS = {}      # batch mode: models stay loaded across images of one worker process
_SESSIONS = {}


class StageError(RuntimeError):
    def __init__(self, stage, message):
        self.stage = stage
        super().__init__(message)


@contextlib.contextmanager
def stage(name):
    print(f"[{name}] started", flush=True)
    try:
        yield
    except StageError:
        raise
    except Exception as error:
        raise StageError(name, str(error)) from error
    print(f"[{name}] complete", flush=True)


def load_chumpy():
    """Load the FLAME2020 pickle dependency on current Python and NumPy."""
    aliases = {name: getattr(builtins, name) for name in
               ("bool", "int", "float", "complex", "object", "str")}
    aliases["unicode"] = str
    missing = {key: value for key, value in aliases.items() if key not in vars(np)}
    needs_getargspec = not hasattr(inspect, "getargspec")
    if needs_getargspec:
        inspect.getargspec = inspect.getfullargspec
    vars(np).update(missing)
    try:
        return importlib.import_module("chumpy")
    finally:
        for key in missing:
            delattr(np, key)
        if needs_getargspec:
            del inspect.getargspec


def probe_runtime(model_id):
    _, _, _, dependencies, _ = SPECS[model_id]
    errors = {}
    for module in dependencies:
        try:
            load_chumpy() if module == "chumpy" else importlib.import_module(module)
        except Exception as error:
            errors[module] = f"{type(error).__name__}: {error}"
    if requested_device(model_id) == "cuda" and "torch" not in errors:
        import torch
        if not torch.cuda.is_available():
            errors["cuda"] = "PyTorch CUDA is unavailable"
    return {"runtime_ready": not errors, "dependency_errors": errors}


def read_bgr(path):
    import cv2
    from PIL import Image

    with Image.open(path) as image:
        return cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)


def detect_face(bgr, input_size):
    """SCRFD on the photo; if no face is found, retry with a black border (tight face crops make the face
    too large for SCRFD at 640 px, e.g. FaceScape-C 768 px crops) and shift the result back."""
    import cv2
    try:
        return _detect_face(bgr, input_size)
    except ValueError as first:
        for fraction in (0.25, 0.5, 1.0):
            pad = int(round(fraction * max(bgr.shape[:2])))
            padded = cv2.copyMakeBorder(bgr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0))
            try:
                box, keypoints, score = _detect_face(padded, input_size)
            except ValueError:
                continue
            return box - pad, keypoints - pad, score
        raise first


def _detect_face(bgr, input_size):
    """Decode the staged antelopev2 SCRFD boxes and five keypoints on CPU."""
    import cv2
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.log_severity_level = 3  # Exported anchors advertise 640-static output shapes.
    options.intra_op_num_threads = 4
    if "scrfd" not in _SESSIONS:
        _SESSIONS["scrfd"] = ort.InferenceSession(str(SCRFD), sess_options=options,
                                                  providers=["CPUExecutionProvider"])
    session = _SESSIONS["scrfd"]
    height, width = bgr.shape[:2]
    resize = input_size / max(height, width)
    new_width, new_height = max(1, int(width * resize)), max(1, int(height * resize))
    resize = new_height / height  # InsightFace uses the height-derived scale.
    padded = np.zeros((input_size, input_size, 3), dtype=np.uint8)
    padded[:new_height, :new_width] = cv2.resize(bgr, (new_width, new_height))
    blob = cv2.dnn.blobFromImage(padded, 1 / 128, (input_size, input_size),
                                 (127.5,) * 3, swapRB=True)
    outputs = session.run(None, {session.get_inputs()[0].name: blob})
    if len(outputs) != 9:
        raise ValueError("Unexpected SCRFD output count")
    boxes, scores, landmarks = [], [], []
    for index, stride in enumerate((8, 16, 32)):
        grid_size = input_size // stride
        grid = np.stack(np.meshgrid(np.arange(grid_size), np.arange(grid_size)), axis=-1)
        anchors = np.repeat(grid.reshape(-1, 2) * stride, 2, axis=0)
        confidences = outputs[index].reshape(-1)
        distances = outputs[index + 3] * stride
        keypoints = outputs[index + 6].reshape(-1, 5, 2) * stride
        if len(confidences) != len(anchors):
            raise ValueError("Unexpected SCRFD anchor count")
        valid = confidences >= 0.5
        boxes.append(np.column_stack((anchors - distances[:, :2],
                                      anchors + distances[:, 2:]))[valid] / resize)
        scores.append(confidences[valid])
        landmarks.append((keypoints + anchors[:, None, :])[valid] / resize)
    boxes = np.concatenate(boxes)
    scores = np.concatenate(scores)
    landmarks = np.concatenate(landmarks)
    if not len(boxes):
        raise ValueError(f"No face detected at SCRFD input size {input_size}")
    xywh = np.column_stack((boxes[:, :2], boxes[:, 2:] - boxes[:, :2] + 1))
    selected = np.asarray(cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), 0.499999, 0.4)).ravel()
    if not len(selected):
        raise ValueError("No SCRFD box survived suppression")
    centers = (boxes[selected, :2] + boxes[selected, 2:]) / 2
    closest = selected[np.argmin(np.sum((centers - (width // 2, height // 2)) ** 2, axis=1))]
    return boxes[closest], landmarks[closest], float(scores[closest])


def write_obj(path, vertices, faces):
    with path.open("w", encoding="ascii") as stream:
        np.savetxt(stream, vertices, fmt="v %.9g %.9g %.9g")
        np.savetxt(stream, faces + 1, fmt="f %d %d %d")


def checked_landmarks(vertices, faces, indices, barycentric):
    """Interpolate landmarks using the indexed FLAME face array."""
    if indices.shape == (1, 68) and barycentric.shape == (1, 68, 3):
        indices, barycentric = indices[0], barycentric[0]
    if (indices.shape != (68,) or barycentric.shape != (68, 3)
        or np.any(indices < 0) or np.any(indices >= len(faces))
        or not np.isfinite(barycentric).all()
        or np.any(barycentric < -1e-6) or np.any(barycentric > 1 + 1e-6)
        or not np.allclose(barycentric.sum(axis=1), 1, atol=1e-5)):
        raise ValueError("Unverified FLAME landmark embedding")
    return np.einsum("lk,lkc->lc", barycentric, vertices[faces[indices]])


def export_neutral(run_dir, vertices, faces, landmarks=None):
    if (vertices.ndim != 2 or vertices.shape[1:] != (3,) or len(vertices) < 3
        or not np.isfinite(vertices).all() or np.any(np.ptp(vertices, axis=0) <= 0)):
        raise ValueError("Invalid neutral vertices")
    if (faces.ndim != 2 or faces.shape[1:] != (3,) or not len(faces)
        or not np.issubdtype(faces.dtype, np.integer) or np.min(faces) < 0
        or np.max(faces) >= len(vertices)):
        raise ValueError("Invalid neutral faces")
    triangles = vertices[faces]
    areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                    triangles[:, 2] - triangles[:, 0]), axis=1)
    if not np.isfinite(areas).all() or np.any(areas <= 0):
        raise ValueError("Degenerate neutral mesh triangles")
    if landmarks is not None:
        if (landmarks.shape != (7, 3) or not np.isfinite(landmarks).all()
            or len(np.unique(landmarks, axis=0)) != 7):
            raise ValueError("Invalid NoW landmarks")
        np.save(run_dir / "neutral_landmarks.npy", landmarks, allow_pickle=False)
    temporary = run_dir / "neutral.obj.tmp"
    write_obj(temporary, vertices, faces)
    temporary.replace(run_dir / "neutral.obj")


def _flame_outputs(flame, vertices, native_landmarks, basis, embedding, native):
    vertices = vertices[0].cpu().numpy()
    faces = flame.faces_tensor.cpu().numpy()
    landmarks = checked_landmarks(vertices, faces, flame.full_lmk_faces_idx.cpu().numpy(),
                                 flame.full_lmk_bary_coords.cpu().numpy())
    if not np.allclose(native_landmarks[0].cpu().numpy(), landmarks, atol=2e-6, rtol=0):
        raise ValueError("FLAME native landmarks disagree with topology interpolation")
    np.save(native / "landmarks68.npy", landmarks, allow_pickle=False)
    return vertices, faces, landmarks, {
        "landmark_indices_ibug68": list(NOW_INDICES),
        "landmark_embedding_sha256": sha256(embedding.read_bytes()).hexdigest(),
        "flame_basis_sha256": sha256(basis.read_bytes()).hexdigest(),
        "mesh_faces_sha256": sha256(faces.astype("<i8").tobytes()).hexdigest(),
    }


@contextlib.contextmanager
def timed_forward(device, metadata):
    import torch

    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    with stage("inference"), torch.inference_mode():
        yield
        if cuda:
            torch.cuda.synchronize(device)
    metadata["inference_seconds"] = perf_counter() - started
    if cuda:
        metadata.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                        peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                        memory_scope="torch_inference_with_resident_weights")


def fit_deca(image_path, run_dir, metadata, variant="deca"):
    """DECA, or EMOCA v2 (variant="emoca"): EMOCA's E_flame plus its expression encoder replaces exp."""
    import cv2
    import torch
    from skimage.transform import estimate_transform, warp
    from types import SimpleNamespace

    native = run_dir / "native"
    device = torch.device(requested_device(variant))
    with stage("preprocess"):
        bgr = read_bgr(image_path)
        box, keypoints, confidence = detect_face(bgr, 640)
        left, top, right, bottom = box
        old_size = ((right - left) + (bottom - top)) / 2
        center_x = (left + right) / 2
        center_y = (top + bottom) / 2 + old_size * 0.12  # DECA TestData bbox mode.
        half = int(old_size * 1.25) / 2
        src = np.array([[center_x - half, center_y - half],
                        [center_x - half, center_y + half],
                        [center_x + half, center_y - half]])
        tform = estimate_transform("similarity", src, [[0, 0], [0, 223], [223, 0]])
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        crop = warp(rgb, tform.inverse, output_shape=(224, 224))
        cv2.imwrite(str(native / "crop.png"), (crop[:, :, ::-1] * 255).round().astype(np.uint8))
        tensor = torch.from_numpy(crop.transpose(2, 0, 1)).float()[None]
        metadata.update(detector="antelopev2 SCRFD 640 CPU; DECA bbox crop fallback",
                        detector_confidence=confidence, input_size=[224, 224],
                        native_detector_parity=False)
    basis = DECA / "data/generic_model.pkl"
    embedding = DECA / "data/landmark_embedding.npy"
    with stage("checkpoint_load"):
        _key = (variant, str(device))
        if _key not in _MODELS:
            sys.path.insert(0, str(DECA))
            from decalib.models.encoders import ResnetEncoder
            from decalib.models.FLAME import FLAME

            load_chumpy()
            config = SimpleNamespace(n_shape=100, n_exp=50, flame_model_path=basis,
                                     flame_lmk_embedding_path=embedding)
            widths = {"shape": 100, "tex": 50, "exp": 50, "pose": 6, "cam": 3, "light": 27}
            encoder = ResnetEncoder(sum(widths.values())).eval()
            expression_encoder = None
            if variant == "emoca":
                from ..models.safe_ckpt import load_state_dict
                state = load_state_dict(EMOCA_CKPT)
                part = lambda prefix: {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}  # noqa: E731
                encoder.load_state_dict(part("deca.E_flame."), strict=True)
                expression_encoder = ResnetEncoder(50).eval()
                expression_encoder.load_state_dict(part("deca.E_expression."), strict=True)
                expression_encoder.to(device)
                del state
            else:
                checkpoint = torch.load(DECA / "data/deca_model.tar", map_location="cpu", weights_only=True)
                encoder.load_state_dict(checkpoint["E_flame"], strict=True)
                del checkpoint
            encoder.to(device)
            flame = FLAME(config).eval().to(device)
            _MODELS[_key] = (encoder, expression_encoder, flame, widths,)
        encoder, expression_encoder, flame, widths, = _MODELS[_key]
        if variant == "emoca":
            metadata.update(emoca_checkpoint=str(EMOCA_CKPT.name), emoca_expression_encoder=True)
    with timed_forward(device, metadata):
        output = dict(zip(widths, encoder(tensor.to(device)).split(tuple(widths.values()), dim=1)))
        if expression_encoder is not None:
            output["exp"] = expression_encoder(tensor.to(device))
        shaped = output["shape"]
        expression, pose = output["exp"], output["pose"]
        posed, _, _ = flame(shaped, expression, pose)
        neutral, _, landmarks = flame(shaped, torch.zeros_like(expression), torch.zeros_like(pose))
    with stage("export"):
        vertices, faces, points, provenance = _flame_outputs(
            flame, neutral, landmarks, basis, embedding, native)
        np.savez_compressed(native / "native_fit.npz",
                            **{key: value[0].cpu().numpy() for key, value in output.items()},
                            image_to_crop=tform.params, detected_box=box,
                            detected_landmarks=keypoints, camera_model="scaled_orthographic")
        write_obj(native / "posed.obj", posed[0].cpu().numpy(), faces)
        # The original NoW exporter writes native FLAME coordinates in metres.
        export_neutral(run_dir, vertices, faces, points[list(NOW_INDICES)])
        metadata.update(provenance, mesh_unit_to_mm=1000.0, mesh_units="m",
                        mesh_vertices=len(vertices), mesh_faces=len(faces),
                        camera="scaled orthographic in aligned crop coordinates")


def fit_mica(image_path, run_dir, metadata):
    import cv2
    import torch
    from skimage.transform import SimilarityTransform
    from types import SimpleNamespace

    native = run_dir / "native"
    device = torch.device(requested_device("mica"))
    with stage("preprocess"):
        bgr = read_bgr(image_path)
        box, keypoints, confidence = detect_face(bgr, 224)
        template = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                             [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)
        transform = SimilarityTransform()
        if not transform.estimate(keypoints, template):
            raise ValueError("Could not align ArcFace's five keypoints")
        crop = cv2.warpAffine(bgr, transform.params[:2], (112, 112))
        cv2.imwrite(str(native / "crop.png"), crop)
        blob = cv2.dnn.blobFromImage(crop, 1 / 127.5, (112, 112), (127.5,) * 3, swapRB=True)
        metadata.update(detector="antelopev2 SCRFD 224 ONNX Runtime CPU",
                        detector_confidence=confidence, input_size=[112, 112])
    basis = MICA / "data/FLAME2020/generic_model.pkl"
    embedding = MICA / "data/FLAME2020/landmark_embedding.npy"
    with stage("checkpoint_load"):
        _key = ("mica", str(device))
        if _key not in _MODELS:
            sys.path.insert(0, str(MICA))
            from models.arcface import Arcface
            from models.generator import Generator

            load_chumpy()
            config = SimpleNamespace(n_shape=300, flame_model_path=basis,
                                     flame_lmk_embedding_path=embedding)
            arcface = Arcface().eval()
            generator = Generator(512, 300, 300, 3, config, "cpu").eval()
            # The staged official release contains validation metadata with NumPy arrays.
            checkpoint = torch.load(MICA / "data/pretrained/mica.tar", map_location="cpu",
                                    weights_only=False)
            arcface.load_state_dict(checkpoint["arcface"], strict=True)
            flame = generator.generator
            weights = checkpoint["flameModel"]
            for buffer in ("faces_tensor", "full_lmk_faces_idx", "full_lmk_bary_coords"):
                torch.testing.assert_close(getattr(flame, buffer), weights[f"generator.{buffer}"],
                                           rtol=0, atol=0)
            generator.load_state_dict(weights, strict=True)
            del checkpoint, weights
            arcface.to(device)
            generator.to(device)
            _MODELS[_key] = (arcface, generator, flame,)
        arcface, generator, flame, = _MODELS[_key]
    with timed_forward(device, metadata):
        identity = torch.nn.functional.normalize(arcface(torch.from_numpy(blob).to(device)))
        neutral, shape = generator(identity)
        landmarks = flame.compute_landmarks(neutral)
    with stage("export"):
        vertices, faces, points, provenance = _flame_outputs(
            flame, neutral, landmarks, basis, embedding, native)
        np.save(native / "identity.npy", shape[0].cpu().numpy(), allow_pickle=False)
        np.savez_compressed(native / "native_fit.npz", arcface=identity[0].cpu().numpy(),
                            arcface_input=blob[0], image_to_crop=transform.params,
                            detected_box=box, detected_landmarks=keypoints)
        np.save(native / "kpt68.npy", points * 1000, allow_pickle=False)
        np.save(native / "kpt7.npy", points[list(NOW_INDICES)] * 1000, allow_pickle=False)
        export_neutral(run_dir, vertices * 1000, faces, points[list(NOW_INDICES)] * 1000)
        metadata.update(provenance, mesh_unit_to_mm=1.0, mesh_units="mm",
                        mesh_vertices=len(vertices), mesh_faces=len(faces), camera=None)


def _smirk_modules():
    """Import SMIRK's src/ as the package "smirk_src" (its own name, src, would shadow this project's)."""
    import types
    from .baselines import SMIRK
    if "smirk_src" not in sys.modules:
        package = types.ModuleType("smirk_src")
        package.__path__ = [str(SMIRK / "src")]
        sys.modules["smirk_src"] = package
    encoder = importlib.import_module("smirk_src.smirk_encoder")
    before = set(vars(np))
    # SMIRK's FLAME.py assigns NumPy 1 aliases at import (np.float = np.float_, np.complex = np.complex_, ...).
    vars(np).update({k: v for k, v in {"float_": np.float64, "complex_": np.complex128, "unicode_": np.str_}.items()
                     if k not in vars(np)})
    try:
        flame = importlib.import_module("smirk_src.FLAME.FLAME")
    finally:
        for name in set(vars(np)) - before:
            del vars(np)[name]
    return encoder, flame


@contextlib.contextmanager
def _cwd(path):
    import os
    previous = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def fit_smirk(image_path, run_dir, metadata):
    """SMIRK (Retsinas et al. 2024) as in its demo.py: MediaPipe landmarks -> 1.4x crop -> 224 RGB -> encoder
    -> FLAME (300 shape, 50 expression, jaw, eyelids). Neutral mesh = shape only."""
    import cv2
    import torch
    from skimage.transform import estimate_transform, warp
    from .baselines import SMIRK

    native = run_dir / "native"
    device = torch.device(requested_device("smirk"))
    basis = SMIRK / "assets/FLAME2020/generic_model.pkl"
    embedding = SMIRK / "assets/landmark_embedding.npy"
    with stage("checkpoint_load"):
        key = ("smirk", str(device))
        if key not in _MODELS:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
            encoder_module, flame_module = _smirk_modules()
            original = encoder_module.create_backbone
            # The checkpoint holds every backbone weight; never fetch ImageNet weights from the internet.
            encoder_module.create_backbone = lambda name, pretrained=True: original(name, pretrained=False)
            try:
                encoder = encoder_module.SmirkEncoder().eval()
            finally:
                encoder_module.create_backbone = original
            checkpoint = torch.load(SMIRK / "pretrained_models/SMIRK_em1.pt", map_location="cpu", weights_only=True)
            encoder.load_state_dict({k[len("smirk_encoder."):]: v for k, v in checkpoint.items()
                                     if k.startswith("smirk_encoder.")}, strict=True)
            del checkpoint
            load_chumpy()
            with _cwd(SMIRK):          # SMIRK's FLAME loads eyelid / MediaPipe embeddings from relative paths
                flame = flame_module.FLAME(flame_model_path=str(basis), flame_lmk_embedding_path=str(embedding)).eval()
            options = vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(SMIRK / "assets/face_landmarker.task")),
                output_face_blendshapes=True, output_facial_transformation_matrixes=True, num_faces=1,
                min_face_detection_confidence=0.1, min_face_presence_confidence=0.1)
            detector = vision.FaceLandmarker.create_from_options(options)
            _MODELS[key] = (encoder.to(device), flame.to(device), detector, mp)
        encoder, flame, detector, mp = _MODELS[key]
    with stage("preprocess"):
        bgr = read_bgr(image_path)
        result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                          data=np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))))
        if not result.face_landmarks:
            raise ValueError("MediaPipe found no face")
        h, w = bgr.shape[:2]
        kpt = np.array([[p.x * w, p.y * h] for p in result.face_landmarks[0]])
        left, right, top, bottom = kpt[:, 0].min(), kpt[:, 0].max(), kpt[:, 1].min(), kpt[:, 1].max()
        size = int((right - left + bottom - top) / 2 * 1.4)
        cx, cy = right - (right - left) / 2.0, bottom - (bottom - top) / 2.0
        src = np.array([[cx - size / 2, cy - size / 2], [cx - size / 2, cy + size / 2], [cx + size / 2, cy - size / 2]])
        tform = estimate_transform("similarity", src, np.array([[0, 0], [0, 223], [223, 0]]))
        crop = warp(bgr, tform.inverse, output_shape=(224, 224), preserve_range=True).astype(np.uint8)
        cv2.imwrite(str(native / "crop.png"), crop)
        tensor = torch.tensor(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)[None].float() / 255.0
        metadata.update(detector="MediaPipe FaceLandmarker (SMIRK demo settings)", input_size=[224, 224],
                        native_detector_parity=True)
    with timed_forward(device, metadata):
        output = encoder(tensor.to(device))
        posed = flame.forward(output)
        neutral = flame.forward({"shape_params": output["shape_params"],
                                 "expression_params": torch.zeros_like(output["expression_params"]),
                                 "jaw_params": torch.zeros_like(output["jaw_params"]),
                                 "pose_params": torch.zeros_like(output["pose_params"])})
    with stage("export"):
        vertices, faces, points, provenance = _flame_outputs(
            flame, neutral["vertices"], neutral["landmarks_fan_3d"], basis, embedding, native)
        np.savez_compressed(native / "native_fit.npz", **{k: v[0].cpu().numpy() for k, v in output.items()},
                            image_to_crop=tform.params, mediapipe_landmarks=kpt, camera_model="scaled_orthographic")
        write_obj(native / "posed.obj", posed["vertices"][0].cpu().numpy(), faces)
        export_neutral(run_dir, vertices, faces, points[list(NOW_INDICES)])
        metadata.update(provenance, mesh_unit_to_mm=1000.0, mesh_units="m",
                        mesh_vertices=len(vertices), mesh_faces=len(faces),
                        camera="scaled orthographic in aligned crop coordinates")


def _hrn_reconstructor():
    """Build HRN's Reconstructor (models/hrn.py) inside its checkout; CUDA only (nvdiffrast + its detectors)."""
    import codecs
    import torch
    from .baselines import HRN
    sys.path.insert(0, str(HRN))
    # HRN's checkpoints load with torch's default weights_only=True. large_base_net.pth also stores numpy
    # scalars (inspected statically: OrderedDict, tensors, numpy scalar/dtype, codecs.encode only).
    try:
        from numpy._core.multiarray import scalar
    except ImportError:                                        # NumPy 1
        from numpy.core.multiarray import scalar
    torch.serialization.add_safe_globals([(scalar, "numpy.core.multiarray.scalar"), np.dtype, codecs.encode,
                                          *(type(np.dtype(t)) for t in ("float64", "float32", "int64"))])
    # HRN (written for NumPy 1.18) uses np.float / np.int at run time and np.VisibleDeprecationWarning at import.
    # This worker process only runs HRN, so the NumPy 1 names are restored for its lifetime.
    for name, value in (("float", float), ("int", int),
                        ("VisibleDeprecationWarning", getattr(getattr(np, "exceptions", np), "VisibleDeprecationWarning", None))):
        if name not in vars(np) and value is not None:
            vars(np)[name] = value
    import face_alignment
    if not hasattr(face_alignment.LandmarksType, "_3D"):      # face_alignment >= 1.4 renamed _3D -> THREE_D
        type.__setattr__(face_alignment.LandmarksType, "_3D", face_alignment.LandmarksType.THREE_D)
    with _cwd(HRN):
        # util/preprocess.POS returns t as (2, 1) and s as a 0-d array; NumPy 2 rejects float() on a (1,) array
        # and np.array([w0, h0, s, t[0], t[1]]) with mixed shapes. Return a flat t and a NumPy scalar s.
        import util.preprocess as hrn_pre
        if not getattr(hrn_pre.POS, "numpy2_safe", False):
            pos = hrn_pre.POS

            def pos_numpy2(xp, x):
                t, s = pos(xp, x)
                return np.asarray(t, np.float64).reshape(2), np.float64(np.asarray(s).reshape(-1)[0])
            pos_numpy2.numpy2_safe = True
            hrn_pre.POS = pos_numpy2
        from models.hrn import Reconstructor
        return Reconstructor(["--checkpoints_dir", "assets/pretrained_models", "--name", "hrn_v1.1", "--epoch", "10"])


def fit_hrn(image_path, run_dir, metadata):
    """HRN (Lei et al. 2023) single-view, as Reconstructor.predict: its own detector and 68-point landmarks,
    BFM coefficients, then the mid-frequency deformation map. Posed mesh = HRN's mid mesh exported the way its
    save_results does (z -> camera_distance - z); neutral mesh = BFM identity with zero expression. The
    high-frequency displacement only changes the dense render mesh, which is stored as well but not scored."""
    import torch
    from .baselines import HRN

    native = run_dir / "native"
    device = torch.device("cuda")
    with stage("checkpoint_load"):
        if "hrn" not in _MODELS:
            _MODELS["hrn"] = _hrn_reconstructor()
        rec = _MODELS["hrn"]
    with stage("preprocess"):
        bgr = read_bgr(image_path)
        metadata.update(detector="HRN native (RetinaFace + large_base_net 5 points, face_alignment 3D-FAN 68)",
                        native_detector_parity=True)
    with timed_forward(device, metadata), _cwd(HRN):
        output = rec.predict_base(bgr)
        if not output:
            raise StageError("preprocess", "HRN found no face")
        output["input_img_for_tex"] = rec.get_img_for_texture(output["input_img"])
        rec.model.set_input_hrn({k: output[k] for k in (
            "input_img", "input_img_for_tex", "input_img_hd", "face_mask", "gt_lm", "coeffs", "position_map",
            "texture_map", "tex_valid_mask", "de_retouched_albedo_map")})
        rec.model.get_edge_points_horizontal()
        rec.model.forward_hrn(visualize=False)
        face_model = rec.model.facemodel_front
        coeffs = face_model.split_coeff(output["coeffs"])
        neutral = face_model.compute_shape(coeffs["id"], torch.zeros_like(coeffs["exp"]))
    with stage("export"):
        faces = torch.as_tensor(face_model.face_buf).cpu().numpy().astype(np.int64)
        keypoints = torch.as_tensor(face_model.keypoints).cpu().numpy().astype(np.int64)
        posed = rec.model.pred_vertex[0].detach().cpu().numpy().astype(np.float64).copy()
        posed[:, 2] = float(face_model.camera_distance) - posed[:, 2]      # camera -> world, as save_results
        neutral = neutral[0].detach().cpu().numpy().astype(np.float64)
        if keypoints.shape != (68,):
            raise ValueError(f"Unexpected BFM keypoints {keypoints.shape}")
        write_obj(native / "posed.obj", posed, faces)
        np.save(native / "posed_landmarks7.npy", posed[keypoints[list(NOW_INDICES)]], allow_pickle=False)
        np.save(native / "landmarks68.npy", neutral[keypoints], allow_pickle=False)
        lean = os.environ.get("TRUEFACE3D_HRN_LEAN") == "1"   # training split: mesh only
        if lean:
            np.savez_compressed(native / "native_fit.npz", coeffs=output["coeffs"][0].detach().cpu().numpy(),
                                gt_lm=output["gt_lm"][0].detach().cpu().numpy())
        else:
            np.savez_compressed(native / "native_fit.npz", coeffs=output["coeffs"][0].detach().cpu().numpy(),
                              gt_lm=output["gt_lm"][0].detach().cpu().numpy(),
                              deformation_map=rec.model.deformation_map[0].detach().cpu().numpy().astype(np.float16),
                              displacement_map=rec.model.displacement_map[0].detach().cpu().numpy().astype(np.float16))
        export_neutral(run_dir, neutral, faces, neutral[keypoints[list(NOW_INDICES)]])
        # Appearance (Stage 2): HRN's photo-projected UV texture and its de-retouched albedo, BFM UV layout
        # (assets/3dmm_assets/template_mesh/bfm_uvs2.npy). Saved as 8-bit RGB PNGs.
        from PIL import Image
        texture = output["texture_map"][0].detach().float().cpu().numpy()                     # (H, W, 3) RGB 0..1
        albedo = output["de_retouched_albedo_map"][0].detach().float().permute(1, 2, 0).cpu().numpy()
        valid = output["tex_valid_mask"][0].detach().float().cpu().numpy().reshape(texture.shape[:2])
        for name, image in () if lean else (("hrn_texture_uv.png", texture), ("hrn_albedo_uv.png", albedo), ("hrn_texture_valid.png", valid)):
            Image.fromarray((np.clip(image, 0, 1) * 255).round().astype(np.uint8)).save(native / name)
        bfm = HRN / "assets/3dmm_assets/BFM/BFM_model_front.mat"
        metadata.update(landmark_indices_ibug68=list(NOW_INDICES), topology="BFM front (HRN facemodel_front)",
                        bfm_front_size=bfm.stat().st_size,
                        mesh_faces_sha256=sha256(faces.astype("<i8").tobytes()).hexdigest(),
                        mesh_units="BFM units (scale solved by the similarity alignment)", mesh_unit_to_mm=None,
                        mesh_vertices=len(neutral), mesh_faces=len(faces), camera="HRN perspective (focal 1015)")


def fit_one(model_id, image, run_dir, *, batch=False):
    """Fit one image into run_dir and write baseline_result.json (models stay cached in batch mode)."""
    started = perf_counter()
    first = not _MODELS
    result = {"fit_status": "failed", "error_stage": None, "message": None, "seconds": None}
    try:
        with stage("preflight"):
            source = _model_metadata(model_id)
            if source["revision"] != source["expected_revision"]:
                raise ValueError(f"Unexpected source revision {source['revision']}")
            if source["missing_assets"]:
                raise ValueError(f"Missing assets: {source['missing_assets']}")
            if not image.is_file():
                raise ValueError(f"Missing input image: {image}")
            runtime = probe_runtime(model_id)
            result.update(runtime)
            if model_id != "pixel3dmm" and not runtime["runtime_ready"]:
                raise ValueError(json.dumps(runtime["dependency_errors"]))
            (run_dir / "native").mkdir(parents=True)
            import torch
            torch.set_num_threads(4)
        if model_id == "pixel3dmm":
            from .baseline_pixel3dmm import fit_pixel3dmm
            fit_pixel3dmm(image, run_dir, result)
        else:
            function = {"deca": fit_deca, "mica": fit_mica, "smirk": fit_smirk, "hrn": fit_hrn,
                        "emoca": lambda *a: fit_deca(*a, variant="emoca")}[model_id]
            result.update(fit_device=requested_device(model_id), detector_device="cpu")
            function(image, run_dir, result)
        result.update(fit_status="success", seconds=perf_counter() - started)
    except Exception as error:
        traceback.print_exc()
        result.update(error_stage=getattr(error, "stage", "worker"), message=str(error),
                      failure_elapsed_seconds=perf_counter() - started)
    if batch:
        result["timing_scope"] = ("batch_first_image_including_model_load" if first
                                  else "batch_cached_models_preprocess_inference_export")
    path = run_dir / "baseline_result.json"
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(result, allow_nan=False, indent=2), encoding="utf-8")
    temp.replace(path)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_id", choices=SPECS)
    parser.add_argument("image", nargs="?", type=Path)
    parser.add_argument("run_dir", nargs="?", type=Path)
    parser.add_argument("--qualify", action="store_true")
    parser.add_argument("--batch", type=Path, help="JSON list of [image, run_dir]; models load once")
    args = parser.parse_args()
    if args.qualify:
        with contextlib.redirect_stdout(sys.stderr):
            result = probe_runtime(args.model_id)
        print(json.dumps(result))
        return
    if args.batch:
        items = json.loads(args.batch.read_text(encoding="utf-8"))
        for index, (image, run_dir) in enumerate(items, 1):
            result = fit_one(args.model_id, Path(image), Path(run_dir), batch=True)
            print(f"[batch] {index}/{len(items)} {result['fit_status']} {Path(run_dir).name}", flush=True)
        return
    if args.image is None or args.run_dir is None:
        parser.error("Specify an image and run directory")
    fit_one(args.model_id, args.image, args.run_dir)


if __name__ == "__main__":
    main()
