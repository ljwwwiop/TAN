"""Use standalone category prompts to locate patches, never the target modifier."""

import torch
from torch import nn
import torch.nn.functional as F

from .attribute_words import COLORS, EXTRA_GROUPS

# Canonical prompt -> unambiguous noun anchors. Keep modifiers out of prompts.
CATEGORIES = {
    "shirt": "shirt shirts top tops blouse polo tee tshirt tank jersey tunic undershirt",
    "jacket": "jacket jackets coat blazer cardigan vest hoodie sweatshirt sweater jumper pullover overcoat raincoat parka",
    "pants": "pants pant trousers trouser jeans slacks leggings tights joggers sweatpants capris",
    "shorts": "shorts",
    "skirt": "skirt miniskirt",
    "dress": "dress dresses gown",
    "shoes": "shoe shoes sneaker sneakers trainers sandals boots heels flats loafers slippers boot sandal",
    "socks": "socks stockings",
    "hair": "hair ponytail bangs braid braids bun",
    "backpack": "backpack backpacks knapsack rucksack",
    "bag": "bag bags handbag handbags purse tote suitcase satchel briefcase luggage",
    "hat": "hat cap beanie helmet",
    "scarf": "scarf",
    "glasses": "glasses sunglasses eyeglasses",
    "sleeves": "sleeve sleeves",
}
MODIFIERS = """
long short curly straight wavy blonde blond braided cropped sleeveless hooded
striped stripes plaid checkered checked floral patterned printed graphic
camouflage dotted lace leather fur skinny fitted loose tight nike adidas
"""
BRIDGES = "t v - and knee ankle length sleeve sleeves sleeved colored coloured denim jean tennis running sports shoulder high low"


class CategoryLocal(nn.Module):
    def __init__(self, tokenizer, context_length):
        super().__init__()
        vocab = len(tokenizer.decoder)
        anchors = torch.full((vocab,), -1, dtype=torch.long)
        prompts = torch.zeros(len(CATEGORIES), context_length, dtype=torch.long)

        def fill(table, words, value):
            for word in words.split():
                ids = tokenizer.encode(word)
                if len(ids) == 1:
                    table[ids[0]] = value

        for index, (noun, aliases) in enumerate(CATEGORIES.items()):
            fill(anchors, aliases, index)
            seq = [
                tokenizer.encoder["<|startoftext|>"],
                *tokenizer.encode(noun),
                tokenizer.encoder["<|endoftext|>"],
            ]
            prompts[index, : len(seq)] = torch.tensor(seq)
        priority = torch.zeros(vocab, dtype=torch.long)
        fill(
            priority,
            MODIFIERS
            + " "
            + " ".join(EXTRA_GROUPS[g] for g in ("pattern", "material", "cut")),
            1,
        )
        fill(priority, COLORS + " " + EXTRA_GROUPS["color"], 2)
        bridge = torch.zeros(vocab, dtype=torch.bool)
        fill(bridge, BRIDGES, True)
        copula = torch.zeros(vocab, dtype=torch.bool)
        fill(copula, "is are", True)
        self.register_buffer("copula", copula, persistent=False)
        for key, value in (
            ("anchors", anchors),
            ("prompts", prompts),
            ("priority", priority),
            ("bridge", bridge),
        ):
            self.register_buffer(key, value, persistent=False)

    @torch.no_grad()
    def pairs(self, tokens, selector, k):
        # Match a short modifier phrase immediately before a category. Stop at
        # unrelated words, punctuation or incomplete BPE tokens. Prefer colors.
        start = selector.boundary[tokens.roll(1, 1)]
        start[:, 0] = False
        categories = self.anchors[tokens].masked_fill(~start, -1)
        rank = self.priority[tokens] * selector.valid[tokens] * start
        passable = ((rank > 0) | self.bridge[tokens]) & start
        best = torch.zeros_like(tokens)
        targets = torch.full_like(tokens, -100)
        active = categories >= 0
        for offset in range(1, 7):
            prev = rank.roll(offset, 1)
            choose = active & (prev > best)
            targets = torch.where(choose, tokens.roll(offset, 1), targets)
            best = torch.where(choose, prev, best)
            active = active & passable.roll(offset, 1)
        # Also accept simple predicates such as "the shirt is red".
        predicate = (
            (categories >= 0)
            & (best == 0)
            & self.copula[tokens.roll(-1, 1)]
            & (rank.roll(-2, 1) > 0)
        )
        targets = torch.where(predicate, tokens.roll(-2, 1), targets)
        best = torch.where(predicate, rank.roll(-2, 1), best)
        chosen, labels = [], []
        for _ in range(k):
            value, idx = best.max(1, keepdim=True)
            category = categories.gather(1, idx)
            chosen.append(category.clamp_min(0))
            labels.append(targets.gather(1, idx).masked_fill(value == 0, -100))
            best.masked_fill_(categories == category, 0)
        return torch.cat(chosen, 1), torch.cat(labels, 1)

    @torch.no_grad()
    def attention(self, encode_text, categories, patches):
        queries = F.normalize(encode_text(self.prompts).float(), dim=-1)[categories]
        features = F.normalize(patches.float(), dim=-1)
        return (torch.bmm(queries, features.transpose(1, 2)) / 0.07).softmax(-1)


def global_ce(head, cls, ids):
    # One distribution per image, averaged over all valid target slots.
    logp = head(cls).float().log_softmax(-1)
    valid = ids != -100
    scores = logp.gather(1, ids.clamp_min(0))
    return -scores.masked_fill(~valid, 0).sum() / valid.sum().clamp_min(1)


def local_ce(head, patches, attention, ids):
    pooled = torch.bmm(attention, patches.float())
    logits = head(pooled.to(patches.dtype)).float()
    ce = F.cross_entropy(
        logits.flatten(0, 1), ids.flatten(), ignore_index=-100, reduction="sum"
    )
    return ce / ids.ne(-100).sum().clamp_min(1)
