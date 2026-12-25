import argparse

from .paths import DATASET_DIR, DATASET_NAME, FINETUNE_FILE, LOG_DIR


def get_args():
    parser = argparse.ArgumentParser(description="TAN-PR Args")
    parser.add_argument("--local_rank", default=0, type=int)
    parser.add_argument("--name", default="TAN-PR", help="experiment name to save")
    parser.add_argument("--output_dir", default=str(LOG_DIR))
    parser.add_argument("--finetune", default=str(FINETUNE_FILE))
    parser.add_argument("--log_period", type=int, default=100)
    parser.add_argument("--eval_period", type=int, default=1)
    parser.add_argument("--val_dataset", default="val", choices=["val", "test"])
    parser.add_argument("--resume", default=False, action='store_true')
    parser.add_argument("--resume_ckpt_file", default="", help='resume from ...')

    parser.add_argument("--pretrain_choice", default='ViT-B/16')
    parser.add_argument("--temperature", type=float, default=0.02, help="initial temperature value, if 0, don't use temperature")
    parser.add_argument("--img_aug", default=False, action='store_true')
    parser.add_argument("--embed_dim", type=int, default=512)
    parser.add_argument("--e_l", type=int, default=20)
    parser.add_argument("--margin", type=float, default=0.3)

    parser.add_argument("--cmt_depth", type=int, default=4, help="cross modal transformer self attn layers")
    parser.add_argument("--masked_token_rate", type=float, default=0.8, help="masked token rate for mlm task")
    parser.add_argument("--masked_token_unchanged_rate", type=float, default=0.1, help="masked token unchanged rate")
    parser.add_argument("--lr_factor", type=float, default=5.0, help="lr factor for random init self implement module")
    parser.add_argument("--MLM", default=False, action='store_true', help="whether to use Mask Language Modeling dataset")

    parser.add_argument("--loss_names", default='itc+cdm+chm', help='Tasks joined by +: itc, cdm, chm, dyn')
    parser.add_argument("--dyn_mode", choices=["legacy", "attribute"], default="legacy")
    parser.add_argument("--dyn_clean_caption", action="store_true",
                        help="Use unmasked text for DYN selection and attention while keeping MLM for retrieval")
    parser.add_argument("--dyn_filter", choices=("none", "stop_words", "attribute"), default="none",
                        help="Filter legacy DYN candidates before entropy ranking")
    parser.add_argument("--dyn_vocab_size", type=int, choices=(176, 49408), default=49408,
                        help="DYN attribute head only. CLIP retains its original vocabulary.")
    parser.add_argument("--dyn_objective", choices=("fusion", "category_ce", "global_bce_local_ce", "global_ce_local_ce"), default="fusion",
                        help="Fuse features, use category CE, or combine global BCE or CE with local CE")
    parser.add_argument("--dyn_weight", type=float, default=None)
    parser.add_argument("--dyn_global_weight", type=float, default=1.0,
                        help="Global feature coefficient for fusion, otherwise global loss weight")
    parser.add_argument("--dyn_local_weight", type=float, default=0.5)
    parser.add_argument("--id_loss_weight", type=float, default=1.0, help="id loss weight")
    
    parser.add_argument("--img_size", type=tuple, default=(384, 128))
    parser.add_argument("--stride_size", type=int, default=16)

    parser.add_argument("--text_length", type=int, default=77)
    parser.add_argument("--vocab_size", type=int, default=49408)

    parser.add_argument("--optimizer", type=str, default="Adam", help="[SGD, Adam, Adamw]")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--bias_lr_factor", type=float, default=2.)
    parser.add_argument("--weight_decay", type=float, default=4e-5)
    parser.add_argument("--weight_decay_bias", type=float, default=0.)
    parser.add_argument("--alpha", type=float, default=0.9)
    parser.add_argument("--beta", type=float, default=0.999)
    
    parser.add_argument("--num_epoch", type=int, default=60)
    parser.add_argument("--milestones", type=int, nargs='+', default=(20, 50))
    parser.add_argument("--gamma", type=float, default=0.1)
    parser.add_argument("--warmup_factor", type=float, default=0.1)
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--warmup_method", type=str, default="linear")
    parser.add_argument("--lrscheduler", type=str, default="cosine")
    parser.add_argument("--target_lr", type=float, default=0)
    parser.add_argument("--power", type=float, default=0.9)

    parser.add_argument("--dataset_name", default=DATASET_NAME, choices=[DATASET_NAME, "ICFG-PEDES"])
    parser.add_argument("--visual_pair_filter", action="store_true",
                        help="Keep the top half of within-cluster image pairs for CDM")
    parser.add_argument("--sampler", default="random", help="choose sampler from [idtentity, random]")
    parser.add_argument("--num_instance", type=int, default=4)
    parser.add_argument("--root_dir", default=str(DATASET_DIR))
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--test_batch_size", type=int, default=512)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.set_defaults(training=True)

    args = parser.parse_args()

    if args.dyn_filter != "none" and args.dyn_mode != "legacy":
        parser.error("--dyn_filter requires --dyn_mode legacy")
    if args.dyn_objective != "fusion" and args.dyn_mode != "attribute":
        parser.error(f"--dyn_objective {args.dyn_objective} requires --dyn_mode attribute")
    if args.dyn_weight is None:
        args.dyn_weight = 1.0 / 3 if args.dyn_mode == "legacy" else 1.0
    if args.dyn_weight < 0 or args.dyn_global_weight < 0 or args.dyn_local_weight < 0:
        parser.error("DYN weights must be nonnegative")
    if (args.dyn_mode == "attribute" and args.dyn_weight > 0
            and "dyn" in args.loss_names.split("+")
            and args.dyn_global_weight == args.dyn_local_weight == 0):
        parser.error("Attribute DYN requires a positive global or local weight")
    if args.log_period < 1:
        parser.error("--log_period must be at least 1")
    if args.eval_period < 1:
        parser.error("--eval_period must be at least 1")
    return args
