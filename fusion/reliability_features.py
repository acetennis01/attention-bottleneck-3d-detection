"""Input-only descriptors and stable supervision for reliability research V2."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def spatial_statistics(features):
    """Mean/std before fusion normalization, without encoder supervision."""
    if features.ndim != 4 or not torch.isfinite(features).all():
        raise ValueError('Expected finite BCHW sensor features')
    flat = features.detach().float().flatten(2)
    return torch.cat((flat.mean(-1), flat.var(-1, unbiased=False).add(1e-6).sqrt()), -1)


def lidar_density_statistics(points, voxels):
    """Five observed density descriptors; never reads a corruption target.

    Uses the actual point count, nonempty voxel count, voxel occupancy mean/std,
    and nonempty-voxel/point ratio. Empty descriptors are finite, but that does
    not make the downstream PointPillars detector support absent LiDAR.
    """
    counts, coordinates = voxels['num_points'], voxels['coors']
    if coordinates.ndim != 2 or coordinates.shape[1] != 4 or len(counts) != len(coordinates):
        raise ValueError('Expected matching hard-voxel counts and (batch,z,y,x) coordinates')
    if not points or not torch.isfinite(counts).all():
        raise ValueError('Expected point batches and finite voxel counts')
    if len(coordinates) and ((coordinates[:, 0] < 0).any() or
                            (coordinates[:, 0] >= len(points)).any()):
        raise ValueError('Voxel batch index outside the point batch')
    rows = []
    for index, cloud in enumerate(points):
        cloud = cloud.tensor if hasattr(cloud, 'tensor') else cloud
        if cloud.ndim != 2 or cloud.shape[1] < 3 or not torch.isfinite(cloud).all():
            raise ValueError('Expected finite point coordinates')
        occupancy = counts[coordinates[:, 0] == index].detach().float()
        n_points = occupancy.new_tensor(float(len(cloud)))
        n_voxels = occupancy.new_tensor(float(len(occupancy)))
        mean = occupancy.mean() if len(occupancy) else n_voxels
        std = occupancy.std(unbiased=False) if len(occupancy) else n_voxels
        rows.append(torch.stack((n_points.log1p(), n_voxels.log1p(), mean, std,
                                 n_voxels / n_points.clamp_min(1))))
    return torch.stack(rows)


class RunningFeatureStandardizer(nn.Module):
    """Checkpointed training-only population statistics, including batch one."""

    def __init__(self, width, minimum_std=1e-4, clip=20.):
        super().__init__()
        self.width, self.minimum_std, self.clip = width, minimum_std, clip
        self.register_buffer('count', torch.zeros((), dtype=torch.long))
        self.register_buffer('mean', torch.zeros(width))
        self.register_buffer('variance', torch.ones(width))

    def forward(self, features):
        if features.ndim != 2 or features.shape[1] != self.width or len(features) == 0:
            raise ValueError('Invalid quality descriptor dimensions')
        x = features.detach().float()
        if not torch.isfinite(x).all():
            raise ValueError('Quality descriptors must be finite')
        if self.training:
            with torch.no_grad():
                n = len(x)
                old_count = self.count.to(x)
                total = old_count + n
                batch_mean = x.mean(0)
                delta = batch_mean - self.mean
                m2 = self.variance * old_count + x.var(0, unbiased=False) * n
                m2 = m2 + delta.square() * old_count * n / total
                self.mean.add_(delta * n / total)
                self.variance.copy_((m2 / total).clamp_min(0))
                self.count.add_(n)
        z = (x - self.mean) / self.variance.sqrt().clamp_min(self.minimum_std)
        return z.clamp(-self.clip, self.clip)


class StandardizedQualityHead(nn.Module):
    """A neutral 0.5 initial score; return logits for stable soft-target BCE."""

    def __init__(self, width, hidden=64):
        super().__init__()
        self.standardizer = RunningFeatureStandardizer(width)
        self.layers = nn.Sequential(nn.Linear(width, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, features):
        return self.layers(self.standardizer(features))


def balanced_quality_bce(logits, targets, clean_target_probability=.625):
    """Balance pristine and degraded targets using the declared train mixture.

    For 25% clean frames plus four equally likely single-sensor corruptions,
    each sensor has target 1 with probability .625. Fixed inverse-frequency
    weights give pristine and degraded examples equal expected contribution.
    Synthetic severity targets are not detection correctness probabilities.
    """
    if not math.isfinite(clean_target_probability) or not 0 < clean_target_probability < 1:
        raise ValueError('clean_target_probability must be strictly between zero and one')
    if logits.ndim != 2 or logits.shape[-1] != 2 or targets.shape != logits.shape:
        raise ValueError('Expected camera/LiDAR logits and targets of shape (B, 2)')
    if not torch.isfinite(logits).all() or not torch.isfinite(targets).all():
        raise ValueError('Quality logits and targets must be finite')
    if ((targets < 0) | (targets > 1)).any():
        raise ValueError('Quality targets must lie in [0, 1]')
    loss = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
    weights = torch.where(targets == 1, .5 / clean_target_probability,
                          .5 / (1 - clean_target_probability))
    return (weights * loss).mean()
