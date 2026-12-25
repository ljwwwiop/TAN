import torch
import torch.nn as nn
import torch.nn.functional as F

def same_cluster(labels):
    # DBSCAN noise points share the sentinel -1, not a common identity.
    mask = (labels[:, None] == labels[None, :]) & (labels[:, None] != -1)
    return mask.fill_diagonal_(True)


def compute_chm(image_features, text_features, image_pseudo_labels, margin):
    image_norm = image_features / image_features.norm(dim=1, keepdim=True)
    text_norm = text_features / text_features.norm(dim=1, keepdim=True)

    # CHM excludes the whole cluster from negative mining, including ignored pairs.
    image_true_label = same_cluster(image_pseudo_labels)

    similarity_scores1 = torch.matmul(text_norm, image_norm.t())    
    similarity_scores2 = torch.matmul(image_norm, text_norm.t())  

    positive_pair_score1 = torch.diag(similarity_scores1)
    positive_pair_score2 = torch.diag(similarity_scores2)

    negative_value = torch.tensor(-1.0).to(similarity_scores1.device)
    negative_similarity_scores1 = torch.where(image_true_label == 0, similarity_scores1, negative_value)
    negative_similarity_scores2 = torch.where(image_true_label == 0, similarity_scores2, negative_value)

    negative_pair_score1,_ = negative_similarity_scores1.topk(1, dim=1, largest=True, sorted=True)   
    negative_pair_score1 = negative_pair_score1.flatten()   

    negative_pair_score2,_ = negative_similarity_scores2.topk(1, dim=1, largest=True, sorted=True)  
    negative_pair_score2 = negative_pair_score2.flatten()   

    loss1 = torch.sum(torch.clamp(negative_pair_score1 - positive_pair_score1 + margin, min=0))
    loss2 = torch.sum(torch.clamp(negative_pair_score2 - positive_pair_score2 + margin, min=0))

    loss =  (loss1 + loss2) / 2

    return loss

def compute_cdm(image_features, text_features, image_pseudo_labels, logit_scale, epsilon=1e-8, ignore_mask=None):
    image_norm = image_features / image_features.norm(dim=1, keepdim=True)
    text_norm = text_features / text_features.norm(dim=1, keepdim=True)

    t2i_dot_product = text_norm @ image_norm.t()
    i2t_dot_product = t2i_dot_product.t()

    text_proj_image = logit_scale * t2i_dot_product
    image_proj_text = logit_scale * i2t_dot_product

    image_labels = same_cluster(image_pseudo_labels)
    if ignore_mask is not None:
        # Remove both directions from the target and softmax denominator.
        # A finite floor avoids 0 * -inf in the reverse KL below.
        floor = torch.finfo(text_proj_image.dtype).min
        text_proj_image = text_proj_image.masked_fill(ignore_mask, floor)
        image_proj_text = image_proj_text.masked_fill(ignore_mask, floor)
        image_labels = image_labels & ~ignore_mask
    image_labels = image_labels.float()
    image_labels_distribute = image_labels / image_labels.sum(dim=1, keepdim=True)

    i2t_pred = F.softmax(image_proj_text, dim=1)
    i2t_loss = i2t_pred * ( F.log_softmax(image_proj_text, dim=1) - torch.log(image_labels_distribute + epsilon) )  
    
    t2i_pred = F.softmax(text_proj_image, dim=1)
    t2i_loss = t2i_pred * (F.log_softmax(text_proj_image, dim=1) - torch.log(image_labels_distribute + epsilon))

    loss = torch.mean(torch.sum(i2t_loss, dim=1)) + torch.mean(torch.sum(t2i_loss, dim=1))

    return loss


def compute_itc(image_features, text_features, logit_scale):
    """
    image-text contrastive (ITC) loss, InfoNCE
    """
    batch_size = image_features.shape[0]
    labels = torch.arange(start=0, end=batch_size, dtype=torch.int64)
    labels = labels.to(image_features.device)

    image_norm = image_features / image_features.norm(dim=-1, keepdim=True)
    text_norm = text_features / text_features.norm(dim=-1, keepdim=True)

    logits_per_image = logit_scale * image_norm @ text_norm.t()
    logits_per_text = logits_per_image.t()

    loss_i = F.cross_entropy(logits_per_image, labels)
    loss_t = F.cross_entropy(logits_per_text, labels)
    loss = (loss_i +  loss_t)/2

    return loss


def compute_itc_relax(image_features, text_features, logit_scale):
    """
    image-text contrastive (ITC) loss, InfoNCE
    """
    batch_size = image_features.shape[0]
    labels = torch.arange(start=0, end=batch_size, dtype=torch.int64)
    labels = labels.to(image_features.device)

    image_norm = image_features / image_features.norm(dim=-1, keepdim=True)
    text_norm = text_features / text_features.norm(dim=-1, keepdim=True)

    c = image_norm @ text_norm.t()
    
    # 正样本损失：对角线元素应接近 1
    pos_sim = torch.diag(c)
    l_pos = (pos_sim - 1).pow(2).sum()
    
    # 负样本损失：off-diagonal 部分，仅保留大于 0 的值进行惩罚
    mask = torch.eye(batch_size, device=c.device).bool()
    neg_sim = c[~mask]
    l_neg = torch.clamp(neg_sim, min=0).pow(2).sum()
    lam = 0.6
    
    loss = l_pos + lam * l_neg
    return loss


def compute_mlm(scores, labels):
    ce = nn.CrossEntropyLoss(ignore_index=0)
    return ce(scores, labels)
