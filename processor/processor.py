import logging
import time
import torch
from tqdm import tqdm
from utils.meter import AverageMeter
from utils.cluster_pairs import select_visual_pairs, ignored_pairs
from utils.comm import get_rank, synchronize
from torch.utils.tensorboard import SummaryWriter
from prettytable import PrettyTable
from model import objectives                                        
import os.path as osp
from torch import nn
import torch.nn.functional as F
from utils.faiss_rerank import compute_jaccard_distance
import numpy as np
from sklearn.cluster import DBSCAN
from datasets.build import build_cluster_loader

@torch.no_grad()
def cluster_begin_epoch(loader, model, args):
    model.eval()
    encoder = model.module if args.distributed else model
    count = len(loader.dataset)
    if count < 4:
        raise ValueError("DBSCAN needs at least four distinct training images")
    bank = torch.empty((count, args.embed_dim), device="cuda")
    for ids, images in tqdm(loader, desc="Clustering images"):
        bank[ids] = encoder.encode_image(images.cuda())
    distances = compute_jaccard_distance(bank, k1=min(30, count), k2=min(6, count),
                                         search_option=0)
    labels = DBSCAN(eps=0.6, min_samples=4, metric='precomputed',
                  n_jobs=-1).fit_predict(distances)
    del distances
    if args.visual_pair_filter:
        selected, total = select_visual_pairs(bank, labels)
        logging.getLogger("TAN-PR.train").info(
            "Visual consistency: kept %d/%d within-cluster image pairs", selected.numel(), total)
        return labels, selected
    return labels, None


def do_train(start_epoch, args, model, train_loader, evaluator, optimizer, scheduler, checkpointer):
    log_period = args.log_period
    eval_period = args.eval_period
    device = "cuda"
    num_epoch = args.num_epoch
    arguments = {}
    arguments["num_epoch"] = num_epoch
    arguments["iteration"] = 0

    logger = logging.getLogger("TAN-PR.train")
    logger.info('start training')

    meters = {
        "loss": AverageMeter(),
        "cdm_loss": AverageMeter(),
        "chm_loss": AverageMeter(),
        "itc_loss": AverageMeter(),
        "dyn_loss": AverageMeter(),
        "dyn_ce": AverageMeter(),
        "dyn_global_ce": AverageMeter(),
        "dyn_global_bce": AverageMeter(),
        "dyn_local_ce": AverageMeter(),
        "dyn_local_coverage": AverageMeter(),
        "dyn_words": AverageMeter(),
        "id_loss": AverageMeter(),
        "img_acc": AverageMeter(),
        "txt_acc": AverageMeter(),
        "mlm_acc": AverageMeter()
    }

    tb_writer = SummaryWriter(log_dir=args.output_dir)

    cluster_loader = build_cluster_loader(train_loader, args)
    for epoch in range(start_epoch, num_epoch + 1):
        image_pseudo_labels, selected = cluster_begin_epoch(cluster_loader, model, args)

        image_num_cluster = len(set(image_pseudo_labels)) - (1 if -1 in image_pseudo_labels else 0)
        logger.info("==> Statistics for epoch [{}]: {} image clusters".format(epoch, image_num_cluster))

        labels = torch.as_tensor(image_pseudo_labels, device=device)
        start_time = time.time()
        for meter in meters.values():
            meter.reset()

        pair_counts = torch.zeros(2, dtype=torch.long, device=device)
        model.train()
        for n_iter, batch in enumerate(train_loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            ids = batch["image_ids"]
            batch_labels = labels[ids]
            if selected is not None:
                ignored = ignored_pairs(ids, batch_labels, selected, len(labels))
                batch["cdm_ignore"] = ignored
                candidates = objectives.same_cluster(batch_labels) & (ids[:, None] != ids[None, :])
                pair_counts[0] += (candidates & ~ignored).any(dim=1).sum()
                pair_counts[1] += len(ids)
            ret = model(batch, True, batch_labels, epoch=epoch)

            total_loss = sum([v for k, v in ret.items() if "loss" in k])
            batch_size = batch['images'].shape[0]
            
            meters['loss'].update(total_loss.item(), batch_size)
            meters['cdm_loss'].update(ret.get('cdm_loss', 0), batch_size)
            meters['chm_loss'].update(ret.get('chm_loss', 0), batch_size)
            meters['itc_loss'].update(ret.get('itc_loss', 0), batch_size)
            meters['id_loss'].update(ret.get('id_loss', 0), batch_size)
            for key in ('dyn_loss', 'dyn_ce', 'dyn_words', 'dyn_global_ce', 'dyn_global_bce',
                        'dyn_local_ce', 'dyn_local_coverage'):
                if key in ret:
                    meters[key].update(ret[key].detach(), batch_size)

            meters['img_acc'].update(ret.get('img_acc', 0), batch_size)
            meters['txt_acc'].update(ret.get('txt_acc', 0), batch_size)
            meters['mlm_acc'].update(ret.get('mlm_acc', 0), 1)

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            synchronize()

            if (n_iter + 1) % log_period == 0:
                info_str = f"Epoch[{epoch}] Iteration[{n_iter + 1}/{len(train_loader)}]"
                for k, v in meters.items():
                    if (not k.startswith("dyn_") or k == "dyn_loss") and v.avg > 0:
                        info_str += f", {k}: {v.avg:.4f}"
                info_str += f", Base Lr: {scheduler.get_lr()[0]:.2e}"
                logger.info(info_str)

        
        if selected is not None:
            rows, total_rows = pair_counts.tolist()
            logger.info("Epoch %d: %d/%d rows with a retained cross-image CDM positive (%.3f%%)",
                        epoch, rows, total_rows, 100 * rows / total_rows)
        tb_writer.add_scalar('lr', scheduler.get_lr()[0], epoch)
        tb_writer.add_scalar('temperature', ret['temperature'], epoch)
        for k, v in meters.items():
            if v.count and (k.startswith("dyn_") or v.avg > 0):
                tb_writer.add_scalar(k, v.avg, epoch)


        scheduler.step()
        if get_rank() == 0:
            end_time = time.time()
            time_per_batch = (end_time - start_time) / (n_iter + 1)
            logger.info(
                "Epoch {} done. Time per batch: {:.3f}[s] Speed: {:.1f}[samples/s]"
                .format(epoch, time_per_batch,
                        train_loader.batch_size / time_per_batch))
        arguments["epoch"] = epoch
        checkpointer.save("last", **arguments)
        if evaluator is not None and epoch % eval_period == 0 and get_rank() == 0:
            missing = evaluator.missing_images()
            if missing:
                logger.warning("Epoch %d: skipping %s, %d images missing (e.g. %s). "
                               "Will retry next evaluation.", epoch, args.val_dataset,
                               len(missing), missing[0])
            else:
                logger.info("Evaluating %s at epoch %d", args.val_dataset, epoch)
                encoder = model.module if args.distributed else model
                top1 = evaluator.eval(encoder.eval(), epoch=epoch)
                tb_writer.add_scalar(f"{args.val_dataset}/Rank-1", top1, epoch)
                torch.cuda.empty_cache()
                if evaluator.best_epoch == epoch:
                    checkpointer.save("best", **arguments)
        synchronize()
    tb_writer.close()
    if evaluator is not None and evaluator.best_epoch is not None:
        logger.info("best R1: %.3f at epoch %d", evaluator.best_metrics[0], evaluator.best_epoch)
