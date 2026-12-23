import os
import os.path as op
import torch
import numpy as np
import random
import time

from datasets import build_dataloader
from processor.processor import do_train
from utils.checkpoint import Checkpointer, adapt_dyn_head
from utils.iotools import save_train_configs
from utils.logger import setup_logger
from utils.snapshot import save_code_snapshot
from solver import build_optimizer, build_lr_scheduler
from model import build_model
from utils.metrics import Evaluator
from utils.options import get_args
from utils.paths import FINETUNE_FILE
from utils.comm import get_rank, synchronize


def set_seed(seed=0):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


if __name__ == '__main__':
    args = get_args()
    set_seed(1+get_rank())

    num_gpus = int(os.environ["WORLD_SIZE"]) if "WORLD_SIZE" in os.environ else 1
    print("[num_gpus] ===>> ",num_gpus)
    args.distributed = num_gpus > 1

    if args.distributed:
        torch.cuda.set_device(args.local_rank)
        torch.distributed.init_process_group(backend="nccl", init_method="env://")
        synchronize()
    
    device = "cuda"
    cur_time = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    args.output_dir = op.join(args.output_dir, args.dataset_name, f'{cur_time}_{args.name}')
    logger = setup_logger('TAN-PR', save_dir=args.output_dir, if_train=args.training, distributed_rank=get_rank())
    logger.info("Using {} GPUs".format(num_gpus))
    logger.info(str(args).replace(',', '\n'))
    if get_rank() == 0:
        save_train_configs(args.output_dir, args)
        logger.info("Code snapshot saved to %s", save_code_snapshot(args.output_dir))

    train_loader, val_img_loader, val_txt_loader, num_classes = build_dataloader(args)
    weights = {}
    if args.finetune:
        logger.info("Loading %s", args.finetune)
        state = torch.load(args.finetune, map_location='cpu', weights_only=True)['model']
        weights = {key.removeprefix('module.'): value for key, value in state.items()}
        del state

    # The bundled CUHK checkpoint contains the entire ViT-B/16 backbone.
    backbone = None
    if args.finetune == str(FINETUNE_FILE) and args.pretrain_choice == 'ViT-B/16':
        backbone = {k.removeprefix('base_model.'): weights.pop(k)
                    for k in list(weights) if k.startswith('base_model.')}
    model = build_model(args, num_classes, backbone=backbone)
    logger.info("DYN output classes: %d, CLIP vocabulary: %d",
                model.mlm_head.fc.out_features, model.base_model.vocab_size)
    if weights:
        adapt_dyn_head(model, weights)
        logger.info("Fine-tuning parameter match: %s", model.load_state_dict(weights, strict=False))
    del weights, backbone

    logger.info('Total params: %2.fM' % (sum(p.numel() for p in model.parameters()) / 1000000.0))
    model.to(device)

    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[args.local_rank],
            output_device=args.local_rank,
            # this should be removed if we update BatchNorm stats
            broadcast_buffers=False,
        )
    optimizer = build_optimizer(args, model)
    scheduler = build_lr_scheduler(args, optimizer)

    is_master = get_rank() == 0
    checkpointer = Checkpointer(model, optimizer, scheduler, args.output_dir, is_master)
    evaluator = Evaluator(val_img_loader, val_txt_loader) if val_img_loader is not None else None
    start_epoch = 1
    if args.resume:
        checkpoint = checkpointer.resume(args.resume_ckpt_file)
        start_epoch = checkpoint['epoch'] + 1
        del checkpoint

    do_train(start_epoch, args, model, train_loader, evaluator, optimizer, scheduler, checkpointer)
