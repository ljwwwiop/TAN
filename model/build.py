from model import objectives
from .clip_model import Transformer, QuickGELU, LayerNorm, build_CLIP_from_openai_pretrained, convert_weights

from utils.simple_tokenizer import SimpleTokenizer
from .dynamic import AttributeTargets, LegacyTargets, attribute_loss, global_bce
from .category_local import CategoryLocal, global_ce, local_ce

import numpy as np
import torch
import torch.nn as nn
from collections import OrderedDict
import pdb


class UAD(nn.Module):
    def __init__(self, args, num_classes=11003, backbone=None):
        super().__init__()
        self.args = args
        self._set_task()
        self.e_l = args.e_l
        self.margin = args.margin

        self.base_model, base_cfg = build_CLIP_from_openai_pretrained(args.pretrain_choice, args.img_size, args.stride_size, state_dict=backbone)
        self.embed_dim = base_cfg['embed_dim']  
        self.dyn_mode = getattr(args, 'dyn_mode', 'legacy')
        self.dyn_objective = getattr(args, "dyn_objective", "fusion")
        self.dyn_weight = getattr(args, 'dyn_weight', 1.0 / 3)
        self.use_dyn = self.dyn_weight > 0 and (
            'dyn' in self.current_task or (self.dyn_mode == 'legacy' and 'cdm' in self.current_task))
        # Configs written before dyn_vocab_size used the full CLIP prediction head.
        output_dim = args.vocab_size
        if self.use_dyn and self.dyn_mode == 'legacy':
            self.legacy_targets = LegacyTargets(SimpleTokenizer(), getattr(args, "dyn_filter", "none"))
        if self.dyn_mode == 'attribute':
            output_dim = getattr(args, 'dyn_vocab_size', args.vocab_size)
            tokenizer = SimpleTokenizer()
            self.attribute_targets = AttributeTargets(tokenizer, compact=output_dim == 176)
            if self.dyn_objective == "category_ce":
                self.category_local = CategoryLocal(tokenizer, self.base_model.context_length)

        self.logit_scale = torch.ones([]) * (1 / args.temperature) 
        self.topk = 3

        proj_std = 0.015625000000
        fc_std = 0.03125
        self.mlm_head = nn.Sequential(
            OrderedDict([('dense', nn.Linear(self.embed_dim, self.embed_dim)),
                        ('gelu', QuickGELU()),
                        ('ln', LayerNorm(self.embed_dim)),
                        ('fc', nn.Linear(self.embed_dim, output_dim))]))
        nn.init.normal_(self.mlm_head.dense.weight, std=fc_std)
        nn.init.normal_(self.mlm_head.fc.weight, std=proj_std)

    def _set_task(self):
        loss_names = self.args.loss_names
        self.current_task = [l.strip() for l in loss_names.split('+')] 
        print(f'Training Model with {self.current_task} tasks')
    
    def encode_image(self, image):
        x = self.base_model.encode_image(image)
        return x[:, 0, :].float()

    def encode_text(self, text):
        x = self.base_model.encode_text(text)
        return x[torch.arange(x.shape[0]), text.argmax(dim=-1)].float()

    def _category_ce(self, tokens, text, visual, ret):
        selector = self.attribute_targets
        dyn = visual.new_zeros((), dtype=torch.float32)
        if self.args.dyn_global_weight:
            targets, _ = selector(tokens, text, visual, self.topk, with_attention=False)
            ce = global_ce(self.mlm_head, visual[:, 0], selector.class_ids(targets))
            dyn = dyn + self.args.dyn_global_weight * ce
            ret["dyn_global_ce"] = ce.detach()
            ret["dyn_words"] = targets.ne(-100).float().sum(1).mean()
            ret["dyn_targets"] = targets
        if self.args.dyn_local_weight:
            category, targets = self.category_local.pairs(tokens, selector, self.topk)
            patches = visual[:, 1:]
            attention = self.category_local.attention(self.encode_text, category, patches)
            ce = local_ce(self.mlm_head, patches, attention, selector.class_ids(targets))
            dyn = dyn + self.args.dyn_local_weight * ce
            ret["dyn_local_ce"] = ce.detach()
            ret["dyn_local_coverage"] = targets.ne(-100).any(1).float().mean()
        return dyn

    def forward(self, batch, flag, image_pseudo_labels=None, epoch=None):
        if not flag:
            return self.encode_image(batch['images'])
        retrieval_ids = batch.get('mlm_ids', batch['caption_ids'])
        image_feats, retrieval_text = self.base_model(batch['images'], retrieval_ids)
        i_feats = image_feats[:, 0].float()
        rows = torch.arange(len(retrieval_ids), device=retrieval_ids.device)
        t_feats = retrieval_text[rows, retrieval_ids.argmax(dim=-1)].float()
        ret = {'temperature': 1 / self.logit_scale}

        if 'cdm' in self.current_task:
            ret['cdm_loss'] = objectives.compute_cdm(
                i_feats, t_feats, image_pseudo_labels, self.logit_scale,
                ignore_mask=batch.get("cdm_ignore"))
        if self.use_dyn:
            tokens, text_feats = retrieval_ids, retrieval_text
            if getattr(self.args, "dyn_clean_caption", False) and "mlm_ids" in batch:
                tokens = batch["caption_ids"]
                # Only selection and patch attention use the clean text features.
                with torch.no_grad():
                    text_feats = self.base_model.encode_text(tokens)
            if hasattr(self, "category_local"):
                dyn = self._category_ce(tokens, text_feats, image_feats, ret)
            elif self.dyn_mode == 'attribute':
                visual = image_feats.detach()
                targets, attention = self.attribute_targets(tokens, text_feats, visual, self.topk)
                class_ids = self.attribute_targets.class_ids(targets)
                if self.dyn_objective in ("global_bce_local_ce", "global_ce_local_ce"):
                    dyn = image_feats.new_zeros((), dtype=torch.float32)
                    if self.args.dyn_global_weight:
                        use_bce = self.dyn_objective == "global_bce_local_ce"
                        criterion = global_bce if use_bce else global_ce
                        global_term = criterion(self.mlm_head, image_feats[:, 0], class_ids)
                        ret["dyn_global_bce" if use_bce else "dyn_global_ce"] = global_term.detach()
                        dyn = dyn + self.args.dyn_global_weight * global_term
                    if self.args.dyn_local_weight:
                        ce = local_ce(self.mlm_head, image_feats[:, 1:], attention, class_ids)
                        ret["dyn_local_ce"] = ce.detach()
                        dyn = dyn + self.args.dyn_local_weight * ce
                else:
                    dyn = attribute_loss(self.mlm_head, image_feats, class_ids, attention,
                                         local_weight=self.args.dyn_local_weight,
                                         global_weight=getattr(self.args, 'dyn_global_weight', 1.0))
                ret['dyn_words'] = targets.ne(-100).float().sum(1).mean()
                ret['dyn_targets'] = targets
            else:
                targets = self.legacy_targets(tokens, text_feats, i_feats, self.topk)
                dyn = global_ce(self.mlm_head, image_feats[:, 0], targets)
                ret["dyn_targets"] = targets
                ret["dyn_words"] = targets.ne(-100).float().sum(1).mean()
            if self.dyn_objective != "global_bce_local_ce":
                ret['dyn_ce'] = dyn.detach()
            ret['dyn_loss'] = dyn * self.dyn_weight
        if epoch > self.e_l and 'chm' in self.current_task:
            ret['chm_loss'] = objectives.compute_chm(
                i_feats, t_feats, image_pseudo_labels, self.margin)
        if 'itc' in self.current_task:
            ret['itc_loss'] = objectives.compute_itc(i_feats, t_feats, self.logit_scale)
        return ret


def build_model(args, num_classes=11003, backbone=None):
    model = UAD(args, num_classes, backbone)
    convert_weights(model)
    return model
