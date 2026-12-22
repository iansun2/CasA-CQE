import os
import argparse
import datetime
import glob
import re
from pathlib import Path

import numpy as np
import torch
from tensorboardX import SummaryWriter

from eval_utils import eval_utils
from pcdet.config import cfg, cfg_from_list, cfg_from_yaml_file, log_config_to_file
from pcdet.datasets import build_dataloader
from pcdet.models import build_network
from pcdet.utils import common_utils


def parse_config():
    parser = argparse.ArgumentParser(description='Evaluate last 15 checkpoints and find best')
    parser.add_argument('--cfg_file', type=str, default=None, help='specify the config for evaluation')

    parser.add_argument('--batch_size', type=int, default=None, required=False, help='batch size for evaluation')
    parser.add_argument('--workers', type=int, default=0, help='number of workers for dataloader')
    parser.add_argument('--extra_tag', type=str, default='default', help='extra tag for this experiment')
    parser.add_argument('--ckpt_dir', type=str, default=None, help='specify a ckpt directory to be evaluated')
    parser.add_argument('--launcher', choices=['none', 'pytorch', 'slurm'], default='none')
    parser.add_argument('--tcp_port', type=int, default=18888, help='tcp port for distributed training')
    parser.add_argument('--local-rank', type=int, default=0, help='local rank for distributed training')
    parser.add_argument('--set', dest='set_cfgs', default=None, nargs=argparse.REMAINDER,
                        help='set extra config keys if needed')

    parser.add_argument('--save_to_file', action='store_true', default=True, help='save results to file')
    parser.add_argument('--last_n_epochs', type=int, default=10, help='number of last epochs to evaluate')

    args = parser.parse_args()

    # Support LOCAL_RANK from environment (for distributed launch)
    if 'LOCAL_RANK' in os.environ:
        args.local_rank = int(os.environ['LOCAL_RANK'])

    cfg_from_yaml_file(args.cfg_file, cfg)
    cfg.TAG = Path(args.cfg_file).stem
    cfg.EXP_GROUP_PATH = '/'.join(args.cfg_file.split('/')[1:-1])  # remove 'cfgs' and 'xxxx.yaml'

    np.random.seed(1024)

    if args.set_cfgs is not None:
        cfg_from_list(args.set_cfgs, cfg)

    return args, cfg


def get_last_n_ckpts(ckpt_dir, last_n):
    """Return the last `last_n` checkpoints sorted by epoch number (ascending)."""
    ckpt_list = glob.glob(os.path.join(ckpt_dir, '*checkpoint_epoch_*.pth'))

    valid_ckpts = []
    for ckpt in ckpt_list:
        num_list = re.findall(r'checkpoint_epoch_(.*).pth', ckpt)
        if not num_list:
            continue
        epoch_id = num_list[-1]
        if 'optim' in epoch_id:
            continue
        try:
            valid_ckpts.append((float(epoch_id), epoch_id, ckpt))
        except ValueError:
            continue

    # Sort by epoch number, take the last `last_n`
    valid_ckpts.sort(key=lambda x: x[0])
    return valid_ckpts[-last_n:]


def eval_last_n_ckpts(model, test_loader, args, eval_output_dir, logger, ckpt_dir, dist_test=False):
    ckpts_to_eval = get_last_n_ckpts(ckpt_dir, args.last_n_epochs)

    if not ckpts_to_eval:
        logger.info('No valid checkpoints found in %s' % ckpt_dir)
        return

    logger.info('Found %d checkpoints to evaluate (last %d epochs):' % (len(ckpts_to_eval), args.last_n_epochs))
    for epoch_float, epoch_id, ckpt_path in ckpts_to_eval:
        logger.info('  Epoch %s: %s' % (epoch_id, ckpt_path))

    # TensorBoard log
    tb_log = None
    if cfg.LOCAL_RANK == 0:
        tb_log = SummaryWriter(
            log_dir=str(eval_output_dir / ('tensorboard_%s' % cfg.DATA_CONFIG.DATA_SPLIT['test']))
        )

    for epoch_float, epoch_id, cur_ckpt in ckpts_to_eval:
        logger.info('======== Evaluating epoch %s ========' % epoch_id)

        model.load_params_from_file(filename=cur_ckpt, logger=logger, to_cpu=dist_test)
        model.cuda()

        cur_result_dir = eval_output_dir / ('epoch_%s' % epoch_id) / cfg.DATA_CONFIG.DATA_SPLIT['test']
        cur_result_dir.mkdir(parents=True, exist_ok=True)

        with torch.no_grad():
            tb_dict = eval_utils.eval_one_epoch(
                cfg, model, test_loader, epoch_id, logger, dist_test=dist_test,
                result_dir=cur_result_dir, save_to_file=args.save_to_file
            )

        if cfg.LOCAL_RANK == 0 and tb_log is not None:
            for key, val in tb_dict.items():
                tb_log.add_scalar(key, val, epoch_float)

        logger.info('Epoch %s evaluation done.' % epoch_id)

    if tb_log is not None:
        tb_log.close()


def main():
    args, cfg = parse_config()

    if args.launcher == 'none':
        dist_test = False
        total_gpus = 1
    else:
        total_gpus, cfg.LOCAL_RANK = getattr(common_utils, 'init_dist_%s' % args.launcher)(
            args.tcp_port, args.local_rank, backend='nccl'
        )
        dist_test = True

    if args.batch_size is None:
        args.batch_size = cfg.OPTIMIZATION.BATCH_SIZE_PER_GPU
    else:
        assert args.batch_size % total_gpus == 0, 'Batch size should match the number of gpus'
        args.batch_size = args.batch_size // total_gpus

    output_dir = cfg.ROOT_DIR / 'output' / cfg.EXP_GROUP_PATH / cfg.TAG / args.extra_tag
    output_dir.mkdir(parents=True, exist_ok=True)

    eval_output_dir = output_dir / 'eval' / ('eval_last_%d' % args.last_n_epochs)
    eval_output_dir.mkdir(parents=True, exist_ok=True)

    log_file = eval_output_dir / ('log_eval_%s.txt' % datetime.datetime.now().strftime('%Y%m%d-%H%M%S'))
    logger = common_utils.create_logger(log_file, rank=cfg.LOCAL_RANK)

    # Log basic info
    logger.info('**********************Start logging**********************')
    gpu_list = os.environ.get('CUDA_VISIBLE_DEVICES', 'ALL')
    logger.info('CUDA_VISIBLE_DEVICES=%s' % gpu_list)
    if dist_test:
        logger.info('total_batch_size: %d' % (total_gpus * args.batch_size))
    for key, val in vars(args).items():
        logger.info('{:16} {}'.format(key, val))
    log_config_to_file(cfg, logger=logger)

    # Determine checkpoint directory
    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir is not None else output_dir / 'ckpt'

    # Build dataloader and model
    test_set, test_loader, sampler = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        batch_size=args.batch_size,
        dist=dist_test, workers=args.workers, logger=logger, training=False
    )

    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=test_set)

    # Run evaluation on last N checkpoints
    logger.info('**********************Start evaluation (last %d epochs) %s/%s(%s)**********************'
                % (args.last_n_epochs, cfg.EXP_GROUP_PATH, cfg.TAG, args.extra_tag))

    with torch.no_grad():
        eval_last_n_ckpts(model, test_loader, args, eval_output_dir, logger, ckpt_dir, dist_test=dist_test)

    logger.info('**********************End evaluation %s/%s(%s)**********************'
                % (cfg.EXP_GROUP_PATH, cfg.TAG, args.extra_tag))

    # Run find_best.py on the evaluation log
    if cfg.LOCAL_RANK == 0:
        script_path = Path(__file__).resolve().parent / 'find_best.py'
        cmd = f'python3 {script_path} --log_path {log_file}'
        logger.info('Find best: %s' % cmd)
        os.system(cmd)


if __name__ == '__main__':
    main()