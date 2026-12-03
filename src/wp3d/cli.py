"""Local CPU authoring for the portable scene format."""

import argparse
import hashlib
import json
import shutil
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageOps


def verify_models(directory):
    resolved = {}
    problems = []
    for line in files("wp3d").joinpath("model-pack.tsv").read_text(encoding="utf-8").splitlines():
        role, name, size, expected_hash = line.split("\t")
        path = directory / name
        if not path.is_file() or path.stat().st_size != int(size):
            problems.append(name)
            continue
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected_hash:
            problems.append(name)
            continue
        resolved[role] = path
    if problems:
        raise ValueError("Missing or mismatched model files: " + ", ".join(problems))
    return resolved


class Runtime:
    def __init__(self, work, models):
        self.work = work
        self.models = models
        self.role = None
        self.session = None

    def infer(self, role, inputs, requested):
        import onnxruntime as ort

        if role != self.role:
            self.session = None
            options = ort.SessionOptions()
            options.intra_op_num_threads = 4
            options.inter_op_num_threads = 1
            options.enable_cpu_mem_arena = False
            self.session = ort.InferenceSession(str(self.models[role]), options, providers=["CPUExecutionProvider"])
            self.role = role

        tensors = {}
        for name, shape in json.loads(inputs).items():
            if name == "num_tokens":
                tensors[name] = np.full(shape, 1800, dtype=np.int64)
            else:
                tensors[name] = np.fromfile(self.work / f"input-{name}", dtype="<f4").reshape(shape)
        names = requested.split(",")
        result = {}
        for name, value in zip(names, self.session.run(names, tensors)):
            np.asarray(value, dtype="<f4").tofile(self.work / f"output-{name}")
            result[name] = list(value.shape)
        return json.dumps(result)

    def facePoints(self):
        import mediapipe as mp

        self.session = None
        self.role = None
        with Image.open(self.work / "input.png") as source:
            image = source.convert("RGB")
        image.thumbnail((1024, 1024))
        width, height = image.size
        side = min(image.size)
        origins = [(round((width - side) * f), round((height - side) * f)) for f in (0, .5, 1)]
        boxes = [(0, 0, width, height)] + [(x, y, x + side, y + side) for x, y in origins]
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(self.models["face"])), num_faces=4,
        )
        faces = []
        with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
            for left, top, right, bottom in dict.fromkeys(boxes):
                pixels = np.array(image.crop((left, top, right, bottom)))
                result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=pixels))
                for landmarks in result.face_landmarks:
                    faces.append([[(left + p.x * (right - left)) / width,
                                   (top + p.y * (bottom - top)) / height] for p in landmarks[:468]])
        return json.dumps(faces)


def generate(image_path, destination, weights):
    from . import author

    if destination.exists():
        raise ValueError("Output directory already exists")
    models = verify_models(weights)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="wp3d-", dir=destination.parent) as temporary:
        scene = Path(temporary) / "scene"
        work = scene / "work"
        work.mkdir(parents=True)
        with Image.open(image_path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
        if min(image.size) < 32 or max(image.size) / min(image.size) > 8:
            raise ValueError("Use an image with at least 32 pixels per edge and an aspect ratio within 8:1")
        image.save(work / "input.png")
        report = json.loads(author.generate(work, Runtime(work, models)))
        cols, rows = author.LB.RULES["grid"]
        manifest = {
            "version": 1, "width": report["width"], "height": report["height"],
            "cols": cols, "rows": rows, "count": report["count"], "split": report["split"],
            "fx": 1.46, "pivot": report["pivot"], "gain": report["gain"], "zoom": report["zoom"],
            "author": report,
        }
        (scene / "scene.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        for path in work.iterdir():
            path.unlink()
        work.rmdir()
        scene.rename(destination)
    return report["route"]


def from_plates(background_path, foreground_path, disparity_path, destination):
    from .motion import select_geometry
    from .subject_layers import prepare, build

    with Image.open(background_path) as image:
        background = image.convert("RGB")
    with Image.open(foreground_path) as image:
        foreground = image.convert("RGBA")
    with Image.open(disparity_path) as image:
        if image.mode != "L":
            raise ValueError("Disparity must be an 8-bit grayscale image (white is near)")
        disparity = np.asarray(image, dtype=np.float32) / 255
    width, height = background.size
    if foreground.size != background.size or disparity.shape != (height, width):
        raise ValueError("All plates and the disparity must have identical dimensions")
    if min(width, height) < 32 or width * height * 4 > 12_000_000:
        raise ValueError("Use at least 32 pixels per edge and at most 3 megapixels")
    if destination.exists():
        raise ValueError("Output directory already exists")
    cols, rows = 129, 229
    fx, gain, pivot = 1.46, .8, [.5, .5, .75]
    rgba = np.asarray(foreground, dtype=np.float32) / 255
    plan = prepare(rgba[..., 3], disparity)
    if plan is None:
        raise ValueError("Disparity varies too little within the opaque foreground")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="wp3d-", dir=destination.parent) as temporary:
        scene = Path(temporary) / "scene"
        scene.mkdir()
        background.save(scene / "layer0.png")
        foreground.save(scene / "layer1.png")
        baseline = {"layers": [
            {"texture": "layer0.png", "q": np.full((rows, cols), .15, dtype=np.float32)},
            {"texture": "layer1.png", "q": np.full((rows, cols), .75, dtype=np.float32)},
        ]}
        config = {"w": width, "h": height, "fx": fx, "fy": fx * width / height,
                  "pivot": pivot, "variants": [baseline]}
        geometry = select_geometry(config, scene, "regional_depth", gain)
        if geometry is None:
            raise ValueError("Baseline geometry falls outside the allowed camera travel")
        refined = build(plan, np.asarray(background, dtype=np.float32) / 255, baseline,
                        geometry, config, scene, gain)
        if refined is None:
            raise ValueError("Continuous geometry failed the full-travel check. Use smoother disparity")
        _, (fields, zoom, _), record = refined
        record["depthSource"] = "Provided disparity image"
        np.stack(fields).astype("<f4").tofile(scene / "orbit.f32")
        manifest = dict(version=1, width=width, height=height, cols=cols, rows=rows, count=2, split=1,
                        fx=fx, pivot=pivot, gain=gain, zoom=zoom, author=record)
        (scene / "scene.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        shutil.copyfile(scene / "layer1.png", scene / "clock.png")
        Image.alpha_composite(background.convert("RGBA"), foreground).convert("RGB").save(scene / "source.png")
        scene.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("verify-models", help="Verify the seven compatible artifacts against their SHA-256 IDs")
    verify.add_argument("weights", type=Path)
    author = commands.add_parser("generate", help="Convert an image into a portable depth scene locally")
    author.add_argument("image", type=Path)
    author.add_argument("output", type=Path)
    author.add_argument("--weights", type=Path, required=True)
    plates = commands.add_parser("from-plates", help="Build a continuous surface from existing masks and disparity")
    for argument in ("background", "foreground", "disparity", "output"):
        plates.add_argument(argument, type=Path)
    args = parser.parse_args()
    try:
        if args.command == "verify-models":
            print(f"Verified {len(verify_models(args.weights))} model files")
        elif args.command == "from-plates":
            from_plates(args.background, args.foreground, args.disparity, args.output)
            print(f"Generated continuous depth scene at {args.output}")
        else:
            print(f"Generated {generate(args.image, args.output, args.weights)} scene at {args.output}")
    except (OSError, ValueError, ImportError) as error:
        parser.exit(1, f"wp3d: {error}\n")


if __name__ == "__main__":
    main()
