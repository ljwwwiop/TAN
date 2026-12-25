"""Select distinct caption words and pool visual evidence for each target."""
import torch
import torch.nn.functional as F
from torch import nn

from .attribute_words import ATTRIBUTE_WORDS, LEGACY_ATTRIBUTE_WORDS


STOP_WORDS = frozenset("""
    a an the and or but of to in on at for from by with as into
    is are was were be been being am has have had do does did
    he she it they him her his hers its their them this that these those
    who which there s
""".split())


class LegacyTargets(nn.Module):
    """Rank caption tokens with the legacy entropy score, ignoring non-word slots."""

    def __init__(self, tokenizer, dyn_filter="none"):
        super().__init__()
        # Decode BPE bytes first: raw vocabulary entries contain </w> and byte escapes.
        allowed = torch.zeros(len(tokenizer.encoder), dtype=torch.bool)
        special = {tokenizer.encoder[t] for t in ("<|mask|>", "<|startoftext|>", "<|endoftext|>")}
        for idx in tokenizer.decoder:
            if idx not in special and any(c.isalnum() for c in tokenizer.decode([idx])):
                allowed[idx] = True
        boundary = None
        if dyn_filter == "stop_words":
            for word in STOP_WORDS:
                ids = tokenizer.encode(word)
                if len(ids) == 1:
                    allowed[ids[0]] = False
        elif dyn_filter == "attribute":
            selector = AttributeTargets(tokenizer)
            allowed = selector.valid
            boundary = selector.boundary
            # A masked word can immediately precede a visible attribute.
            boundary[tokenizer.encoder["<|mask|>"]] = True
        elif dyn_filter != "none":
            raise ValueError(f"Unknown legacy DYN filter: {dyn_filter}")
        self.register_buffer("allowed", allowed, persistent=False)
        self.register_buffer("boundary", boundary, persistent=False)

    def candidate_mask(self, tokens):
        positions = torch.arange(tokens.size(1), device=tokens.device)
        valid = self.allowed[tokens] & (positions[None, :] < tokens.argmax(1, keepdim=True))
        if self.boundary is not None:
            valid &= self.boundary[tokens.roll(1, dims=1)]
        return valid

    @torch.no_grad()
    def forward(self, tokens, text, visual, k):
        targets, _ = self.select_with_positions(tokens, text, visual, k)
        return targets

    @torch.no_grad()
    def select_with_positions(self, tokens, text, visual, k):
        scores = F.cosine_similarity(visual[:, None].float(), text.float(), dim=-1)
        valid = self.candidate_mask(tokens)
        # A finite floor keeps softmax defined for captions with no eligible tokens.
        prob = scores.masked_fill(~valid, torch.finfo(scores.dtype).min).softmax(-1)
        weights = (-(prob * (prob + 1e-10).log()).square()).exp()
        weights.masked_fill_(~valid, torch.inf)
        targets = tokens.new_full((tokens.size(0), min(k, tokens.size(1))), -100)
        positions = torch.empty_like(targets, dtype=torch.long)
        for slot in range(targets.size(1)):
            value, index = weights.min(dim=1, keepdim=True)
            token = tokens.gather(1, index)
            targets[:, slot] = token.masked_fill(~value.isfinite(), -100).squeeze(1)
            positions[:, slot] = index.squeeze(1)
            # Exclude every occurrence of this token within its own caption.
            weights.masked_fill_(tokens == token, torch.inf)
        return targets, positions


class AttributeTargets(nn.Module):
    def __init__(self, tokenizer, compact=False):
        super().__init__()
        # Match exact BPE word boundaries. A suffix of a multi-token word
        # must not become a label, even when the suffix is in the vocabulary.
        valid = torch.zeros(len(tokenizer.decoder), dtype=torch.bool)
        for word in (LEGACY_ATTRIBUTE_WORDS if compact else ATTRIBUTE_WORDS):
            ids = tokenizer.encode(word)
            if len(ids) == 1:
                valid[ids[0]] = True
        words = [tokenizer.decoder[i] for i in range(len(tokenizer.decoder))]
        boundary = [w.endswith('</w>') or w == '<|startoftext|>' for w in words]
        self.register_buffer('valid', valid, persistent=False)
        self.register_buffer('boundary', torch.tensor(boundary), persistent=False)

        # Sort by CLIP token ID, independent of Python set iteration order.
        token_ids = valid.nonzero(as_tuple=True)[0]
        if compact and token_ids.numel() != 176:
            raise ValueError(f"Expected 176 attribute tokens, found {token_ids.numel()}")
        self.register_buffer('token_ids', token_ids if compact else None)
        lookup = torch.full_like(valid, -100, dtype=torch.long)
        lookup[token_ids] = torch.arange(len(token_ids)) if compact else token_ids
        self.register_buffer('class_lookup', lookup, persistent=False)

    def class_ids(self, targets):
        # Preserve padding and keep class zero trainable.
        return self.class_lookup[targets.clamp_min(0)].masked_fill(targets < 0, -100)

    @torch.no_grad()
    def forward(self, tokens, text, visual, k, *, with_attention=True):
        # A token should match this image more strongly than a typical batch image.
        words = F.normalize(text.float(), dim=-1)
        cls = F.normalize(visual[:, 0].float(), dim=-1)
        contrast = cls - cls.mean(dim=0, keepdim=True) if len(cls) > 1 else cls
        scores = torch.bmm(words, contrast.unsqueeze(2)).squeeze(2)
        valid = self.valid[tokens] & self.boundary[tokens.roll(1, dims=1)]
        valid[:, 0] = False
        scores.masked_fill_(~valid, -torch.inf)
        indices, targets = [], []
        for _ in range(k):
            value, index = scores.max(1, keepdim=True)
            token = tokens.gather(1, index)
            indices.append(index)
            targets.append(token.masked_fill(~value.isfinite(), -100))
            scores.masked_fill_(tokens == token, -torch.inf)
        if not with_attention:
            return torch.cat(targets, dim=1), None
        indices = torch.cat(indices, dim=1)
        queries = words.gather(1, indices.unsqueeze(-1).expand(-1, -1, words.size(-1)))
        patches = F.normalize(visual[:, 1:].float(), dim=-1)
        attention = (torch.bmm(queries, patches.transpose(1, 2)) / 0.07).softmax(-1)
        return torch.cat(targets, dim=1), attention


def attribute_loss(head, image_feats, targets, attention, local_weight, global_weight=1.0):
    # The vocabulary head receives only visual features. Gradients reach the
    # CLS and patch features while word selection and attention stay detached.
    cls = image_feats[:, :1].float()
    local = torch.bmm(attention, image_feats[:, 1:].float())
    local = F.normalize(local, dim=-1) * cls.detach().norm(dim=-1, keepdim=True)
    features = global_weight * cls + local_weight * local
    logits = head(features.to(image_feats.dtype)).float()
    ce = F.cross_entropy(logits.flatten(0, 1), targets.flatten(),
                         ignore_index=-100, reduction='sum')
    return ce / targets.ne(-100).sum().clamp_min(1)


def global_bce(head, cls, ids):
    """Multi-label BCE on CLS, balancing sparse positives against the full vocabulary."""
    logits = head(cls).float()
    labels = torch.zeros_like(logits)
    labels.scatter_add_(1, ids.clamp_min(0), ids.ne(-100).float())
    labels.clamp_(max=1)
    # At most three positives among 49,408 classes. Average each group separately.
    count = labels.sum(1)
    negatives = logits.size(1) - count
    bce = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    positive = (bce * labels).sum(1) / count.clamp_min(1)
    negative = (bce * (1 - labels)).sum(1) / negatives.clamp_min(1)
    valid = count > 0
    return (0.5 * (positive + negative) * valid).sum() / valid.sum().clamp_min(1)
