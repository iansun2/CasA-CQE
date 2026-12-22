import glob
import os
import time

import torch
import tqdm
from torch.nn.utils import clip_grad_norm_
import numpy as np
from pcdet.models import load_data_to_gpu
import copy
import pcdet.datasets.augmentor.augmentor_utils as uti


def train_one_epoch(
    model, optimizer, train_loader, model_func, lr_scheduler, accumulated_iter, optim_cfg,
    rank, tbar, total_it_each_epoch, dataloader_iter, tb_log=None, leave_pbar=False, ema=None
):
    if total_it_each_epoch == len(train_loader):
        dataloader_iter = iter(train_loader)

    if rank == 0:
        pbar = tqdm.tqdm(
            total=total_it_each_epoch,
            leave=leave_pbar,
            desc='train',
            dynamic_ncols=True
        )

    accus = 1  # gradient accumulation steps (still 1 here)

    for cur_it in range(total_it_each_epoch):
        # fetch next batch (and restart iterator if needed)
        try:
            batch = next(dataloader_iter)
        except StopIteration:
            dataloader_iter = iter(train_loader)
            batch = next(dataloader_iter)
            print('new iters')

        # step LR scheduler
        lr_scheduler.step(accumulated_iter)

        # get current LR
        try:
            cur_lr = float(optimizer.lr)
        except:
            cur_lr = optimizer.param_groups[0]['lr']

        # log LR to tensorboard
        if tb_log is not None:
            tb_log.add_scalar('meta_data/learning_rate', cur_lr, accumulated_iter)

        model.train()
        optimizer.zero_grad()  # clear grads at start of each iteration

        # forward / backward / step, with skip-on-error
        try:
            loss, tb_dict, disp_dict = model_func(model, batch)
            loss = loss / accus
            loss.backward()
            # clip gradients and step
            clip_grad_norm_(model.parameters(), optim_cfg.GRAD_NORM_CLIP)
            optimizer.step()
            if ema is not None:
                ema.update(model)
        except AssertionError as e:
            # skip this batch entirely
            print(f"Skipping bad batch at iter {accumulated_iter}: {e}")
            # no optimizer.step(), grads already zeroed for next iter
            continue

        # only count iterations where step actually happened
        accumulated_iter += 1

        # update disp_dict with loss & lr
        disp_dict.update({'loss': loss.item() * accus, 'lr': cur_lr})

        # logging
        if rank == 0:
            pbar.update()
            pbar.set_postfix(dict(total_it=accumulated_iter))
            tbar.set_postfix(disp_dict)
            tbar.refresh()

            if tb_log is not None:
                tb_log.add_scalar('train/loss', loss, accumulated_iter)
                tb_log.add_scalar('meta_data/learning_rate', cur_lr, accumulated_iter)
                for key, val in tb_dict.items():
                    tb_log.add_scalar('train/' + key, val, accumulated_iter)

    if rank == 0:
        pbar.close()
    return accumulated_iter


def train_model(
    model, optimizer, train_loader, model_func, lr_scheduler, optim_cfg,
    start_epoch, total_epochs, start_iter, rank, tb_log, ckpt_save_dir,logger,
    train_sampler=None, lr_warmup_scheduler=None, ckpt_save_interval=1,
    max_ckpt_save_num=50, merge_all_iters_to_one_epoch=False, ema=None, ema_save_dir=None
):
    """
    ema: optional train_utils.ema.ModelEMA (rank 0 only); its weights are saved to ema_save_dir after every epoch.
    The dataset's set_epoch(cur_epoch, total_epochs) (epoch-dependent augmentation, e.g. gt_sampling
    DISABLE_LAST_EPOCHS) is called before each epoch's DataLoader iterator - and its workers - are created.
    """
    accumulated_iter = start_iter
    with tqdm.trange(
        start_epoch, total_epochs,
        desc='epochs',
        dynamic_ncols=True,
        leave=(rank == 0)
    ) as tbar:
        total_it_each_epoch = len(train_loader)
        if merge_all_iters_to_one_epoch:
            assert hasattr(train_loader.dataset, 'merge_all_iters_to_one_epoch')
            train_loader.dataset.merge_all_iters_to_one_epoch(
                merge=True, epochs=total_epochs
            )
            total_it_each_epoch = len(train_loader) // max(total_epochs, 1)

        dataloader_iter = iter(train_loader)
        for cur_epoch in tbar:
            # --- 新增：重置 GPU 峰值記憶體統計 & 記錄 epoch 開始時間 ---
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            epoch_start_time = time.time()
            if train_sampler is not None:
                train_sampler.set_epoch(cur_epoch)
            if hasattr(train_loader.dataset, 'set_epoch'):
                disabled = train_loader.dataset.set_epoch(cur_epoch, total_epochs)
                if disabled:
                    if merge_all_iters_to_one_epoch:
                        logger.warning('set_epoch: merge_all_iters_to_one_epoch keeps one iterator, %s stays on' % sorted(disabled))
                    elif rank == 0:
                        logger.info('[Epoch %d] augmentors disabled for this epoch: %s' % (cur_epoch, sorted(disabled)))

            # pick LR scheduler for this epoch
            if lr_warmup_scheduler is not None and cur_epoch < optim_cfg.WARMUP_EPOCH:
                cur_scheduler = lr_warmup_scheduler
            else:
                cur_scheduler = lr_scheduler

            # train one epoch
            accumulated_iter = train_one_epoch(
                model, optimizer, train_loader, model_func,
                lr_scheduler=cur_scheduler,
                accumulated_iter=accumulated_iter,
                optim_cfg=optim_cfg,
                rank=rank, tbar=tbar, tb_log=tb_log,
                leave_pbar=(cur_epoch + 1 == total_epochs),
                total_it_each_epoch=total_it_each_epoch,
                dataloader_iter=dataloader_iter,
                ema=ema
            )

            # save checkpoint
            trained_epoch = cur_epoch + 1
            if trained_epoch % ckpt_save_interval == 0 and rank == 0:
                ckpt_list = glob.glob(str(ckpt_save_dir / 'checkpoint_epoch_*.pth'))
                ckpt_list.sort(key=os.path.getmtime)

                if len(ckpt_list) >= max_ckpt_save_num:
                    num_to_remove = len(ckpt_list) - max_ckpt_save_num + 1
                    for old_ckpt in ckpt_list[:num_to_remove]:
                        os.remove(old_ckpt)

                ckpt_name = ckpt_save_dir / f'checkpoint_epoch_{trained_epoch}'
                save_checkpoint(
                    checkpoint_state(model, optimizer, trained_epoch, accumulated_iter),
                    filename=ckpt_name
                )
                if ema is not None and ema_save_dir is not None:
                    ema_list = glob.glob(str(ema_save_dir / 'checkpoint_epoch_*.pth'))
                    ema_list.sort(key=os.path.getmtime)
                    if len(ema_list) >= max_ckpt_save_num:
                        for old_ckpt in ema_list[:len(ema_list) - max_ckpt_save_num + 1]:
                            os.remove(old_ckpt)
                    save_checkpoint(
                        {'epoch': trained_epoch, 'it': accumulated_iter, 'model_state': ema.state_dict_cpu(),
                         'optimizer_state': None, 'ema_updates': ema.updates, 'ema_decay': ema.decay,
                         'version': checkpoint_state()['version']},
                        filename=ema_save_dir / f'checkpoint_epoch_{trained_epoch}'
                    )
            # --- 新增：計算並列印本 epoch 訓練耗時與 GPU 記憶體峰值 ---
            if rank == 0:
                epoch_duration = time.time() - epoch_start_time
                # 峰值記憶體 (bytes -> GB)
                peak_mem_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
                # throughput (samples/sec)
                num_samples = len(train_loader.dataset)
                throughput = num_samples / epoch_duration
                logger.info(
                    f"[Epoch {cur_epoch}] Duration: {epoch_duration:.2f}s | "
                    f"Peak GPU Mem: {peak_mem_gb:.2f} GB | "
                    f"Throughput: {throughput:.1f} samples/s"
                )

def model_state_to_cpu(model_state):
    model_state_cpu = type(model_state)()
    for key, val in model_state.items():
        model_state_cpu[key] = val.cpu()
    return model_state_cpu


def checkpoint_state(model=None, optimizer=None, epoch=None, it=None):
    optim_state = optimizer.state_dict() if optimizer is not None else None
    if model is not None:
        if isinstance(model, torch.nn.parallel.DistributedDataParallel):
            model_state = model_state_to_cpu(model.module.state_dict())
        else:
            model_state = model.state_dict()
    else:
        model_state = None

    try:
        import pcdet
        version = 'pcdet+' + pcdet.__version__
    except:
        version = 'none'

    return {
        'epoch': epoch,
        'it': it,
        'model_state': model_state,
        'optimizer_state': optim_state,
        'version': version
    }


def save_checkpoint(state, filename='checkpoint'):
    if False and 'optimizer_state' in state:
        optimizer_state = state.pop('optimizer_state', None)
        optimizer_filename = f'{filename}_optim.pth'
        torch.save(
            {'optimizer_state': optimizer_state},
            optimizer_filename,
            _use_new_zipfile_serialization=False
        )

    filename = f'{filename}.pth'
    torch.save(state, filename, _use_new_zipfile_serialization=False)
