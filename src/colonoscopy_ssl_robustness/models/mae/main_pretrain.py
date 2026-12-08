# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# DeiT: https://github.com/facebookresearch/deit
# BEiT: https://github.com/microsoft/unilm/tree/master/beit
# --------------------------------------------------------
import distutils.version
import argparse
import datetime
import json
import numpy as np
import os
import time
import glob
from pathlib import Path
import signal

import torch
import torch.backends.cudnn as cudnn
from colonoscopy_ssl_robustness.utils.tensorboard import SummaryWriter
import torchvision.transforms as transforms
import torchvision.datasets as datasets

from colonoscopy_ssl_robustness import utils

# --- compat shim: make timm==0.3.2 work with newer Torch ---
from colonoscopy_ssl_robustness._compat import ensure_torch_container_abcs

ensure_torch_container_abcs()

import timm

# timm 0.3.2 (MAE pretraining environment, used for SSL-colon) and 0.4.12 (fine-tuning
# environment) build the same MAE: identical parameters, initial weights, weight-decay groups,
# loss and gradients (checked on a fixed forward/backward pass).
assert timm.__version__ in ("0.3.2", "0.4.12"), timm.__version__  # version check
import timm.optim.optim_factory as optim_factory

import util.misc as misc
from util.misc import NativeScalerWithGradNormCount as NativeScaler

import models_mae

from engine_pretrain import train_one_epoch


def get_args_parser():
    parser = argparse.ArgumentParser('MAE pre-training', add_help=False)
    parser.add_argument('--batch_size', default=64, type=int,
                        help='Batch size per GPU (effective batch size is batch_size * accum_iter * # gpus')
    parser.add_argument('--epochs', default=400, type=int)
    parser.add_argument('--accum_iter', '--acum_iter', dest='accum_iter', default=1, type=int,
                        help='Accumulate gradient iterations (for increasing the effective batch size under memory constraints)')

    # Model parameters
    parser.add_argument('--model', default='mae_vit_large_patch16', type=str, metavar='MODEL',
                        help='Name of model to train')

    parser.add_argument('--input_size', default=224, type=int,
                        help='images input size')

    parser.add_argument('--mask_ratio', default=0.75, type=float,
                        help='Masking ratio (percentage of removed patches).')

    parser.add_argument('--norm_pix_loss', action='store_true',
                        help='Use (per-patch) normalized pixels as targets for computing loss')
    parser.set_defaults(norm_pix_loss=False)

    # Optimizer parameters
    parser.add_argument('--weight_decay', type=float, default=0.05,
                        help='weight decay (default: 0.05)')

    parser.add_argument('--lr', type=float, default=None, metavar='LR',
                        help='learning rate (absolute lr)')
    parser.add_argument('--blr', type=float, default=1e-3, metavar='LR',
                        help='base learning rate: absolute_lr = base_lr * total_batch_size / 256')
    parser.add_argument('--min_lr', type=float, default=0., metavar='LR',
                        help='lower lr bound for cyclic schedulers that hit 0')

    parser.add_argument('--warmup_epochs', type=int, default=40, metavar='N',
                        help='epochs to warmup LR')

    # Dataset parameters
    parser.add_argument('--data_path', default='/datasets01/imagenet_full_size/061417/', type=str,
                        help='dataset path')
    parser.add_argument(
        '--no_train_dir',
        action='store_true',
        help='Do not append /train to data_path (e.g. Hyperkvasir-unlabelled)',
    )

    parser.add_argument(
        '--output_dir',
        default=str(Path('checkpoints') / 'mae' / 'pretrain'),
        help='path where to save, empty for no saving'
    )
    parser.add_argument(
        '--log_dir',
        default=str(Path('outputs') / 'mae' / 'pretrain'),
        help='path where to tensorboard log'
    )
    parser.add_argument('--device', default='cuda',
                        help='device to use for training / testing')
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--resume', default='',
                        help='resume from checkpoint')

    parser.add_argument('--save-freq-epochs', type=int, default=20,
                        help='save a checkpoint every N epochs (0 = disable)')
    parser.add_argument('--save-freq-mins', type=int, default=0,
                        help='also save every N minutes (0 = disable)')
    parser.add_argument('--keep-last', type=int, default=5,
                        help='keep last K checkpoints; delete older non-milestone ones')
    parser.add_argument('--keep-every-n-epochs', type=int, default=50,
                        help='always keep checkpoints at multiples of N epochs')

    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='start epoch')
    parser.add_argument('--num_workers', default=10, type=int)
    parser.add_argument('--pin_mem', action='store_true',
                        help='Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.')
    parser.add_argument('--no_pin_mem', action='store_false', dest='pin_mem')
    parser.set_defaults(pin_mem=True)

    # distributed training parameters
    parser.add_argument('--world_size', default=1, type=int,
                        help='number of distributed processes')
    parser.add_argument('--local_rank', default=-1, type=int)
    parser.add_argument('--dist_on_itp', action='store_true')
    parser.add_argument('--dist_url', default='env://',
                        help='url used to set up distributed training')
    parser.add_argument('--precision', choices=['amp', 'fp32'], default='amp')

    return parser


def main(args):
    misc.init_distributed_mode(args)

    print('job dir: {}'.format(os.path.dirname(os.path.realpath(__file__))))
    print("{}".format(args).replace(', ', ',\n'))

    device = torch.device(args.device)

    # fix the seed for reproducibility
    seed = args.seed + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    cudnn.benchmark = False
    cudnn.deterministic = True
    # warn_only=True logs when ops fall back to non-deterministic versions
    utils.enable_deterministic_algorithms()
    # TF32 set explicitly (as in fine-tuning, config/base.yaml): on for matmul and cuDNN, the torch 1.9
    # default; torch >= 1.12 leaves matmul TF32 off unless set.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print("TF32: matmul={}, cudnn={}".format(torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32))

    # simple augmentation
    transform_train = transforms.Compose([
            transforms.RandomResizedCrop(args.input_size, scale=(0.2, 1.0), interpolation=3),  # 3 is bicubic
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
    data_dir = args.data_path if args.no_train_dir else os.path.join(args.data_path, 'train')
    dataset_train = datasets.ImageFolder(data_dir, transform=transform_train)
    print(dataset_train)

    if True:  # args.distributed:
        num_tasks = misc.get_world_size()
        global_rank = misc.get_rank()
        sampler_train = torch.utils.data.DistributedSampler(
            dataset_train,
            num_replicas=num_tasks,
            rank=global_rank,
            shuffle=True,
            seed=args.seed,
        )
        print("Sampler_train = %s" % str(sampler_train))
    else:
        sampler_train = torch.utils.data.RandomSampler(dataset_train)

    if global_rank == 0 and args.log_dir is not None:
        os.makedirs(args.log_dir, exist_ok=True)
        log_writer = SummaryWriter(log_dir=args.log_dir)
    else:
        log_writer = None

    data_loader_train = torch.utils.data.DataLoader(
        dataset_train, sampler=sampler_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=True,
    )
    
    # define the model
    model = models_mae.__dict__[args.model](norm_pix_loss=args.norm_pix_loss)

    model.to(device)

    model_without_ddp = model
    print("Model = %s" % str(model_without_ddp))

    eff_batch_size = args.batch_size * args.accum_iter * misc.get_world_size()
    
    if args.lr is None:  # only base_lr is specified
        args.lr = args.blr * eff_batch_size / 256

    print("base lr: %.2e" % (args.lr * 256 / eff_batch_size))
    print("actual lr: %.2e" % args.lr)

    print("accumulate grad iterations: %d" % args.accum_iter)
    print("effective batch size: %d" % eff_batch_size)

    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu], find_unused_parameters=True)
        model_without_ddp = model.module
    
    # following timm: set wd as 0 for bias and norm layers
    param_groups = optim_factory.add_weight_decay(model_without_ddp, args.weight_decay)
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95))
    print(optimizer)
    loss_scaler = NativeScaler(enabled=(args.precision == 'amp'))

    misc.load_model(args=args, model_without_ddp=model_without_ddp, optimizer=optimizer, loss_scaler=loss_scaler)

    print(f"Start training for {args.epochs} epochs")

    last_time_save = [time.time()]
    time_save_sec = args.save_freq_mins * 60
    ckpt_dir = os.path.join(args.output_dir, "ckpts")
    os.makedirs(ckpt_dir, exist_ok=True)

    def _is_milestone(ep):
        n = args.keep_every_n_epochs
        return n > 0 and ((ep + 1) % n == 0 or (ep + 1) == args.epochs)

    def _cleanup_checkpoints():
        # keep last K, keep milestones; delete older plain checkpoints. Paths are ordered by epoch
        # number (a plain string sort puts checkpoint-99 after checkpoint-399, so the newest
        # checkpoint could be removed instead of an older one). Retention only; training is unaffected.
        def _epoch_of(p):
            try:
                return int(os.path.basename(p).split('-')[1].split('.')[0])
            except Exception:
                return -1
        paths = sorted(glob.glob(os.path.join(ckpt_dir, "checkpoint-*.pth")), key=_epoch_of)
        if not paths:
            return
        survivors = set(paths[-args.keep_last:]) if args.keep_last > 0 else set()
        for p in paths:
            try:
                ep = int(os.path.basename(p).split('-')[1].split('.')[0])
            except Exception:
                ep = -1
            if p in survivors or _is_milestone(ep):
                continue
            if p not in survivors:
                try:
                    os.remove(p)
                except OSError:
                    pass

    def _save_checkpoint(ep):
        orig_output_dir = args.output_dir
        args.output_dir = ckpt_dir
        misc.save_model(
            args=args,
            model=model,
            model_without_ddp=model_without_ddp,
            optimizer=optimizer,
            loss_scaler=loss_scaler,
            epoch=ep,
        )
        args.output_dir = orig_output_dir
        _cleanup_checkpoints()

    epoch = args.start_epoch

    def _term_handler(signum, frame):
        """Save a checkpoint under <output_dir>/ckpts on termination.

        Matches the location used for periodic checkpointing.
        """
        try:
            _save_checkpoint(epoch)
        finally:
            os._exit(0)

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, _term_handler)

    start_time = time.time()
    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            data_loader_train.sampler.set_epoch(args.seed + epoch)
        train_stats = train_one_epoch(
            model, data_loader_train,
            optimizer, device, epoch, loss_scaler,
            log_writer=log_writer,
            args=args,
            save_ckpt_fn=_save_checkpoint,
            last_time_save=last_time_save,
            time_save_sec=time_save_sec,
        )
        do_epoch_save = (args.save_freq_epochs > 0 and ((epoch + 1) % args.save_freq_epochs == 0)) \
                        or ((epoch + 1) == args.epochs)

        if args.output_dir and do_epoch_save:
            _save_checkpoint(epoch)
            last_time_save[0] = time.time()

        log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                        'epoch': epoch,}

        if args.output_dir and misc.is_main_process():
            if log_writer is not None:
                log_writer.flush()
            with open(os.path.join(args.output_dir, "log.txt"), mode="a", encoding="utf-8") as f:
                f.write(json.dumps(log_stats) + "\n")

    # Extra safeguard: ensure a final checkpoint is saved under <output_dir>/ckpts
    if args.output_dir:
        orig_output_dir = args.output_dir
        args.output_dir = ckpt_dir
        misc.save_model(
            args=args, model=model, model_without_ddp=model_without_ddp, optimizer=optimizer,
            loss_scaler=loss_scaler, epoch=epoch)
        args.output_dir = orig_output_dir
        _cleanup_checkpoints()

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))


if __name__ == '__main__':
    args = get_args_parser()
    args = args.parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
