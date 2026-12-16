"""Metrics for RGB images in [0,1] and registered, metre-scale surfaces."""

import numpy as np


def as_rgb(image):
    image = np.asarray(image)
    if image.ndim != 3:
        raise ValueError(f"Expected a 3-dimensional RGB image, got {image.shape}")
    if image.shape[-1] != 3 and image.shape[0] == 3:
        image = image.transpose(1, 2, 0)
    if image.shape[-1] != 3:
        raise ValueError(f"Expected RGB channels, got {image.shape}")
    if image.dtype == np.uint8:
        image = image.astype(np.float32) / 255
    else:
        image = image.astype(np.float32)
    if not np.isfinite(image).all() or not (0 <= image.min() <= image.max() <= 1):
        raise ValueError("RGB must be uint8 or finite floats in [0,1]")
    return np.ascontiguousarray(image)


def read_rgb(path):
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as frame:
            return as_rgb(frame["rgb"])
    from PIL import Image

    with Image.open(path) as frame:
        return as_rgb(frame.convert("RGB"))


class ImageMetrics:
    def __init__(self, perceptual, device="cpu"):
        self.perceptual = perceptual
        self.device = device
        if perceptual:
            from torchmetrics.image import StructuralSimilarityIndexMeasure
            from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

            self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0)
            self.lpips = (
                LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to(device).eval()
            )

    def score(self, prediction, target):
        prediction, target = as_rgb(prediction), as_rgb(target)
        if prediction.shape != target.shape:
            raise ValueError(f"Shape mismatch {prediction.shape} versus {target.shape}")
        mse = float(np.mean(np.square(prediction - target)))
        scores = {"psnr_db": float(-10 * np.log10(mse + 1e-8))}
        if self.perceptual:
            import torch

            x = torch.from_numpy(prediction).permute(2, 0, 1)[None]
            y = torch.from_numpy(target).permute(2, 0, 1)[None]
            with torch.no_grad():
                scores["ssim"] = self.ssim(x, y).item()
                scores["lpips_alex"] = self.lpips(x.to(self.device), y.to(self.device)).item()
            self.ssim.reset()
            self.lpips.reset()
        return scores


def valid_points(points):
    pts = np.asarray(points)
    if pts.ndim != 2 or pts.shape[1] != 3 or not np.isfinite(pts).all():
        raise ValueError("A surface point array must have shape (N,3) and contain finite coordinates")
    return pts


def surface_metrics(points, reference):
    from scipy.spatial import cKDTree

    points, reference = valid_points(points), valid_points(reference)
    if not len(reference):
        raise ValueError("The reference surface is empty")
    if not len(points):
        return {"cov5_pct": 0.0, "cov10_pct": 0.0, "chamfer_mean_cm": None}
    completeness = cKDTree(points).query(reference)[0]
    accuracy = cKDTree(reference).query(points)[0]
    return {
        "cov5_pct": float(np.mean(completeness < 0.05) * 100),
        "cov10_pct": float(np.mean(completeness < 0.10) * 100),
        "chamfer_mean_cm": float((accuracy.mean() + completeness.mean()) * 50),
    }


def sample_surface(path, count, seed):
    import trimesh

    mesh = trimesh.load(str(path), process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError(f"{path} must be a single triangle mesh")
    if count <= 0:
        raise ValueError("Sample count must be positive")
    areas = np.asarray(mesh.area_faces)
    valid = np.isfinite(areas) & (areas > 0)
    if not valid.any():
        return np.empty((0, 3), dtype=np.float32)
    triangles, areas = mesh.triangles[valid], areas[valid]
    rng = np.random.default_rng(seed)
    selected = triangles[rng.choice(len(areas), size=count, p=areas / areas.sum())]
    u, v = rng.random((count, 2)).T
    root = np.sqrt(u)[:, None]
    return (
        (1 - root) * selected[:, 0]
        + root * (1 - v[:, None]) * selected[:, 1]
        + root * v[:, None] * selected[:, 2]
    ).astype(np.float32)
