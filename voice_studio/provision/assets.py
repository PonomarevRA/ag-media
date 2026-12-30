"""Verified model artifacts from fixed upstream locations."""

from dataclasses import dataclass
from hashlib import file_digest
from http.client import HTTPException
import os
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory, NamedTemporaryFile
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

from voice_paths import model_path
from voice_studio.provision.model_release import ARCHIVE_NAME, ModelRelease, copy_bounded
from voice_studio.core.model_artifacts import (
    DEPTH_BYTES, DEPTH_PARTS, DEPTH_SHA256, EXPRESSION_SHA256 as MODEL_SHA256,
    GIGAAM_ADVANCE, GIGAAM_ENCODER, GIGAAM_VOCAB,
)


SHERPA = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
ZOO = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models"
ZIPFORMER = "sherpa-onnx-zipformer-small-audio-tagging-2024-04-15"
PYANNOTE = "sherpa-onnx-pyannote-segmentation-3-0"
EXPRESSION = "facial_expression_recognition_mobilefacenet_2022july.onnx"
ARCHIVE_HASHES = {
    f"{SHERPA}/speaker-segmentation-models/{PYANNOTE}.tar.bz2":
        "24615ee884c897d9d2ba09bb4d30da6bb1b15e685065962db5b02e76e4996488",
    f"{SHERPA}/audio-tagging-models/{ZIPFORMER}.tar.bz2":
        "07e2fafcdcbc461f2816188d9b0bbafced12584030cf67d5652e549ef256a2c6",
}



@dataclass(frozen=True)
class Asset:
    """An exact file to publish under the normal external model directory."""

    name: str
    url: str
    size: int
    sha: str
    member: str | None = None
    compatible: tuple = ()

    def fingerprints(self):
        """Include recognized earlier local formats when checking an existing file."""
        return ((self.size, self.sha), *self.compatible)

    @property
    def resumable(self):
        """Only direct Hub files have both a pinned transfer size and a trusted digest."""
        return self.member is None and self.url.startswith("https://huggingface.co/")

    @property
    def path(self):
        """Use the same external/legacy resolution as inference."""
        return model_path(*self.name.split("/"))

    def present(self):
        """Provide a cheap presence check without rereading weights during polling."""
        try:
            path = self.path
            if not path.is_file():
                return False
            size = path.stat().st_size
            return any(size == expected for expected, _ in self.fingerprints())
        except OSError:
            return False


SPEAKERS = (
    Asset("diarization/segmentation.onnx", f"{SHERPA}/speaker-segmentation-models/{PYANNOTE}.tar.bz2",
          5992913, "220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079", f"{PYANNOTE}/model.onnx"),
    Asset("diarization/embedding.onnx", f"{SHERPA}/speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx",
          39593762, "f1ee61be04000b50392a63442e5dd9feaea7e81dddd494d3647cf1c3d88a1498",
          compatible=((39593761, "1a331345f04805badbb495c775a6ddffcdd1a732567d5ec8b3d5749e3c7a5e4b"),)),
)
SOUNDS = (
    Asset("audio-tagging/zipformer-small-int8/model.int8.onnx", f"{SHERPA}/audio-tagging-models/{ZIPFORMER}.tar.bz2",
          27038066, "69304b8a1b96bbe6b7d16c24079f0732c65faf3568a14cb82a8238c709afe76c", f"{ZIPFORMER}/model.int8.onnx"),
    Asset("audio-tagging/zipformer-small-int8/class_labels_indices.csv", f"{SHERPA}/audio-tagging-models/{ZIPFORMER}.tar.bz2",
          14675, "cdd1049833c4b86127c2773ac0d14a2754b6a6d0d1798002ed5c66e699708429", f"{ZIPFORMER}/class_labels_indices.csv"),
)
LIGHT_ASD = (
    Asset("vision/light-asd/pretrain_AVA_CVPR.model",
          "https://raw.githubusercontent.com/Junhua-Liao/Light-ASD/ed38c232de5efe0261dbd68627c0ade7cdfe14eb/weight/pretrain_AVA_CVPR.model",
          4175289, "d44bc3ea7baa8e0946fa3921311714a630ed8b90a1928fab0dbe30d918909317"),
)
DUB_BACKGROUND = (
    Asset("separation/hdemucs_high_trained.pt",
          "https://download.pytorch.org/torchaudio/models/hdemucs_high_trained.pt",
          334697255, "a004b2790d73ffeaa535db458a1a79b539dfdbafbccc31f275d07e632ebd7816"),
)
GIGAAM_SOURCE = "https://huggingface.co/TypeWhisper/gigaam-v4-onnx/resolve/9ae7c36c908bf7386913b447f6d9d6d2e856d3f8"
GIGAAM = (
    Asset(f"gigaam-v4/{GIGAAM_ENCODER}", f"{GIGAAM_SOURCE}/{GIGAAM_ENCODER}",
          241509989, "539acb92a0c5e996d16e30d14317171060a56ddc0005ff1feb1abbe2b32c6ae9"),
    Asset(f"gigaam-v4/{GIGAAM_ADVANCE}", f"{GIGAAM_SOURCE}/{GIGAAM_ADVANCE}",
          12754722, "2bda88eafc6272315b7d4fb452e60967777c8b2f7f641662b4a9c10c8ede1223"),
    Asset(f"gigaam-v4/{GIGAAM_VOCAB}", f"{GIGAAM_SOURCE}/{GIGAAM_VOCAB}",
          9982, "4af4f59269ff664ea6a55838b12fa0cb5e07bd5e019202b4d38b3fbc9275e923"),
)
PP_OCRV5_SOURCE = "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5"
PP_OCRV5 = (
    Asset("vision/pp-ocrv5/ch_PP-OCRv5_det_mobile.onnx",
          f"{PP_OCRV5_SOURCE}/det/ch_PP-OCRv5_det_mobile.onnx",
          4819576, "4d97c44a20d30a81aad087d6a396b08f786c4635742afc391f6621f5c6ae78ae"),
    Asset("vision/pp-ocrv5/eslav_PP-OCRv5_rec_mobile.onnx",
          f"{PP_OCRV5_SOURCE}/rec/eslav_PP-OCRv5_rec_mobile.onnx",
          7911802, "08705d6721849b1347d26187f15a5e362c431963a2a62bfff4feac578c489aab"),
)
PICODET = (
    Asset("vision/picodet_m_416.onnx",
          "https://paddledet.bj.bcebos.com/deploy/third_engine/picodet_m_416_coco_lcnet.onnx",
          13879463, "73175223e66d458a341be0443cb469d8ae1d83a86c1a0fe4d29b85e0770830d6"),
)
VISION = (
    Asset("vision/yunet.onnx", f"{ZOO}/face_detection_yunet/face_detection_yunet_2023mar.onnx",
          232589, "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
    Asset("vision/sface-int8.onnx", f"{ZOO}/face_recognition_sface/face_recognition_sface_2021dec_int8.onnx",
          9896933, "2b0e941e6f16cc048c20aee0c8e31f569118f65d702914540f7bfdc14048d78a"),
    Asset("vision/nanodet.onnx", f"{ZOO}/object_detection_nanodet/object_detection_nanodet_2022nov.onnx",
          3800954, "4b82da9944b88577175ee23a459dce2e26e6e4be573def65b1055dc2d9720186"),
    Asset(f"vision/{EXPRESSION}", f"https://huggingface.co/opencv/facial_expression_recognition/resolve/b473270576eabddaacffd08adb4bed27b3fc54e6/{EXPRESSION}",
          4791892, MODEL_SHA256),
)
DEPTH_ANYTHING_SOURCE = (
    "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/"
    "34f40a4c93991327074907b51792dbc27e7d6f1c/onnx/model_q4f16.onnx"
)
DEPTH_ANYTHING = (Asset("/".join(DEPTH_PARTS), DEPTH_ANYTHING_SOURCE, DEPTH_BYTES, DEPTH_SHA256),)
MEDIAPIPE = (
    Asset("mediapipe/face_landmarker.task",
          "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
          3758596, "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"),
    Asset("mediapipe/selfie_multiclass_256x256.tflite",
          "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite",
          16371837, "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0"),
)


def fetch_file(url, output, limit, progress):
    """Retry interrupted downloads in the same private file before integrity checks."""
    for attempt in range(3):
        try:
            with urlopen(url, timeout=45) as response:
                return copy_bounded(response, output, limit, progress)
        except (ConnectionError, TimeoutError, HTTPException, URLError) as error:
            permanent = isinstance(error, HTTPError) and 400 <= error.code < 500 and error.code != 429
            if permanent or attempt == 2:
                raise
            output.seek(0)
            output.truncate()
    raise RuntimeError("Unreachable download retry state")


def check_existing(path, asset):
    """Protect custom and concurrent files from silent replacement."""
    if asset.present():
        with path.open("rb") as stream:
            identity = path.stat().st_size, file_digest(stream, "sha256").hexdigest()
            if identity in asset.fingerprints():
                return
    raise ValueError(f"Existing file differs from the supported model: {asset.name}")


def install_assets(assets, progress, *, before_publish=None):
    """Verify every model and share upstream archives within the installation."""
    mirror = ModelRelease()
    with TemporaryDirectory(prefix="studio-models-") as directory:
        archives = {}
        for asset in assets:
            path = asset.path
            if path.exists() or path.is_symlink():
                check_existing(path, asset)
                continue
            if asset.resumable:
                publish_hub_asset(asset, path, progress, before_publish)
            else:
                publish_asset(asset, path, mirror, Path(directory), archives, progress)


def publish_hub_asset(asset, path, progress, before_publish):
    """Resume a checksum-specific prefix under the install lock and publish without overwrite."""
    from voice_studio.mods.errors import ModError
    from voice_studio.mods.model_source import fetch_pinned

    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}-{asset.sha}.part")
    try:
        fetch_pinned(asset.url, partial, asset.size, asset.sha,
                     lambda current, total: progress(asset.name, current, total))
    except ModError as error:
        raise ValueError(str(error)) from error
    if before_publish:
        before_publish()
    try:
        os.link(partial, path)
    except FileExistsError:
        check_existing(path, asset)
    partial.unlink()


def copy_upstream(asset, output, directory, archives, progress):
    """Use the pinned original file or extract it from a verified upstream archive."""
    def report(received):
        progress(asset.name, received, asset.size)

    if asset.member is None:
        return fetch_file(asset.url, output, asset.size, report)
    archive = archives.get(asset.url)
    if archive is None:
        archive = directory / str(len(archives))
        with archive.open("wb") as bundle:
            _, digest = fetch_file(asset.url, bundle, 128 * 1024 * 1024,
                                   lambda count: progress(asset.name, count, None))
        if digest != ARCHIVE_HASHES.get(asset.url):
            raise ValueError(f"Archive SHA-256 does not match: {asset.name}")
        archives[asset.url] = archive
    with tarfile.open(archive, "r:bz2") as bundle:
        member = bundle.getmember(asset.member)
        if not member.isfile() or member.size != asset.size:
            raise ValueError(f"Unexpected archive contents: {asset.name}")
        with bundle.extractfile(member) as source:
            return copy_bounded(source, output, asset.size, report)


def publish_asset(asset, path, mirror, directory, archives, progress):
    """Atomically expose a single verified payload without overwriting a local file."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    staging = NamedTemporaryFile(dir=path.parent, prefix=".studio-model-", delete=False)
    temporary = Path(staging.name)
    try:
        with staging:
            copied = mirror.copy(asset.name, staging, asset.size, asset.sha,
                                 lambda count, total: progress(ARCHIVE_NAME, count, total))
            if not copied:
                identity = copy_upstream(asset, staging, directory, archives, progress)
                if identity != (asset.size, asset.sha):
                    raise ValueError(f"SHA-256 or size does not match: {asset.name}")
        try:
            os.link(temporary, path)
        except FileExistsError:
            check_existing(path, asset)
    finally:
        temporary.unlink(missing_ok=True)
