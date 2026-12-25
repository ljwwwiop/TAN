"""Visual consistency of unordered, distinct image pairs within DBSCAN clusters."""

import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def select_visual_pairs(bank, labels):
    # Only the consistency score uses unit vectors. Keep the DBSCAN input intact.
    features = F.normalize(bank.float(), dim=1).cpu().numpy()
    n = len(labels)
    valid = np.flatnonzero(labels >= 0)
    groups = valid[np.argsort(labels[valid], kind="stable")]
    boundaries = np.flatnonzero(np.diff(labels[groups])) + 1
    codes = []
    for group in np.split(groups, boundaries):
        if len(group) > 1:
            a, b = np.triu_indices(len(group), k=1)
            codes.append(group[a] * n + group[b])
    if not codes:
        return torch.empty(0, dtype=torch.long, device=bank.device), 0

    # Stable ranking across all candidates, with ties in cluster/image order.
    keys = np.concatenate(codes)
    scores = np.empty(len(keys), dtype=np.float32)
    for start in range(0, len(keys), 8192):
        part = keys[start : start + 8192]
        scores[start : start + len(part)] = np.einsum(
            "ij,ij->i", features[part // n], features[part % n]
        )
    order = np.argsort(-scores, kind="stable")
    selected = np.sort(keys[order[: len(keys) // 2]])
    return torch.as_tensor(selected, device=bank.device), len(keys)


def ignored_pairs(ids, labels, selected, count):
    """Low-confidence same-cluster pairs, excluding all views of the same image."""
    a, b = ids[:, None], ids[None, :]
    candidate = (a != b) & (labels[:, None] == labels[None, :]) & (labels[:, None] >= 0)
    if not selected.numel():
        return candidate
    keys = torch.minimum(a, b) * count + torch.maximum(a, b)
    index = torch.searchsorted(selected, keys).clamp_max_(selected.numel() - 1)
    return candidate & (selected[index] != keys)
