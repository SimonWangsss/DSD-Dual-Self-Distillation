import sofa
print('Start', flush=True)
import os
os.environ["WANDB_MODE"] = "offline"

import lightning.pytorch as pl
from .seed import set_global_seed   # 你已有的工具
from .utils import logging_setup, parse_yaml, initialize_config, ignore_warnings
ignore_warnings()
from typing import List, NoReturn
from lightning.pytorch.loggers import WandbLogger
from pytorch_lightning.utilities.rank_zero import rank_zero_only

# 读取配置后尽早设置全局种子与确定性（示例）
def _init_seed_from_configs(configs):
    seed = int(configs.get('manual_seed', 0))
    set_global_seed(seed)
    # 核心修改：去掉 workers=True。
    # 这将允许 DataLoader 在每个 epoch 内部有不同的 shuffle 顺序，
    # 但只要主种子 seed 相同，不同 run 之间的 shuffle 顺序依然是可复现的。
    pl.seed_everything(seed, workers=False) 
    return seed

import traceback
import argparse
import os
import torch
import pathlib
from typing import List, NoReturn
import lightning.pytorch as pl
from lightning.pytorch.loggers import WandbLogger
import json
from pytorch_lightning.utilities.rank_zero import rank_zero_only
from .seed import set_global_seed
print('Finish importing', flush=True)

import logging
logger = logging.getLogger(__name__)

def train(args) -> NoReturn:
    # arguments & parameters
    workspace = args.workspace
    config_yaml = args.config_yaml
    config_filename = pathlib.Path(config_yaml).stem

    try: tfversion = int(args.version)
    except: tfversion = args.version

    try: tqdm_rate = int(args.tqdm)
    except: tqdm_rate = 0

    log_level = args.log_level.upper() if args.log_level.upper() in ['CRITICAL', 'ERROR', 'WARNING', 'INFO', 'DEBUG', 'NOTSET'] else 'INFO'

    tfname = args.tfname

    if args.test:
        workspace='workspace/test'
        tqdm_rate = 1

    # Read config file.
    configs = parse_yaml(config_yaml)

    seed = _init_seed_from_configs(configs)

    # deterministic
    if configs.get('deterministic', False):
        torch.use_deterministic_algorithms(True, warn_only=False)
        configs['train']['trainer']['args']['deterministic'] = True

    # 把 seed 也传给 DataModule，便于自定义 DataLoader 使用
    configs['datamodule'].setdefault('args', {})['seed'] = seed

    # create directories in workspace
    working_directories = tuple(os.path.join(workspace, config_filename, fol) for fol in ('checkpoints', 'logs', 'tf_logs'))
    for directory in working_directories:
        os.makedirs(directory, exist_ok=True)
    checkpoints_dir, logs_dir, tf_logs_dir = working_directories

    # setup logging
    if rank_zero_only.rank == 0:
        logging_setup(directory=logs_dir, console_log_level=log_level)
        logger.info(args)
        logger.info(json.dumps(configs, indent = 4))

    # data module
    if args.batchsize > 0:
        logger.info(f'Use batchsize of {args.batchsize}')
        configs['datamodule']['args']['train_dataloader']['batch_size'] = args.batchsize
        configs['datamodule']['args']['train_dataloader']['num_workers'] = args.batchsize
        if 'val_dataloader' in configs['datamodule']['args']:
            configs['datamodule']['args']['val_dataloader']['batch_size'] = args.batchsize
        configs['datamodule']['args']['val_dataloader']['num_workers'] = args.batchsize
    
    logger.info('Initialize data module')
    data_module = initialize_config(configs['datamodule'])

    # model
    logger.info('Initialize lightning module')
    pl_model = initialize_config(configs['lightning_module'])

    # callbacks
    logger.info('Initialize callbacks')
    callbacks_configs = configs['train']['callbacks']
    callbacks_configs = _resolve_ckpt_paths(callbacks_configs, args.workspace)
    callbacks = [initialize_config(cb) for cb in callbacks_configs]
    configs['train']['trainer']['args']['callbacks'] = callbacks

    # tensorboard logger
    tb_logger = pl.loggers.TensorBoardLogger(save_dir=tf_logs_dir, name=tfname, version=tfversion)
    # wandb logger
    wandb_logger = WandbLogger(
        project=args.wandb_project,
        name=args.wandb_name,
        entity=args.wandb_entity if args.wandb_entity else None,
        save_dir=logs_dir
    )
    # trainer
    # 将 ModelCheckpoint 的 dirpath 解析为: <workspace>/...（允许在 yaml 中写相对路径）
    if 'callbacks' in configs['train']:
        for cb in configs['train']['callbacks']:
            if cb.get('main') == 'ModelCheckpoint':
                dp = cb['args'].get('dirpath', '')
                # 若为空或相对路径，则拼到 workspace 下
                if (not dp) or (not os.path.isabs(dp)):
                    # 空则按 name 归类；非空相对路径直接拼接
                    if not dp:
                        name = cb.get('name', '')
                        sub = 'misc'
                        if 'sdri' in name: sub = 'sdri'
                        elif 'loss' in name: sub = 'loss'
                        elif 'tag' in name: sub = 'tag'
                        elif 'periodic' in name or 'every' in name: sub = 'periodic'
                        dp = os.path.join('checkpoints', sub)
                    dp = os.path.join(args.workspace, dp)
                cb['args']['dirpath'] = dp
                os.makedirs(cb['args']['dirpath'], exist_ok=True)
    configs['train']['trainer']['args']['callbacks'] = callbacks
    configs['train']['trainer']['args']['logger'] = [tb_logger, wandb_logger]
    trainer = initialize_config(configs['train']['trainer'])

    # checkpoints path
    if args.resume_last:
        resume_checkpoint_path = os.path.join(checkpoints_dir, 'last.ckpt')
        logger.info(f'Resume last checkpoint: {resume_checkpoint_path}')
    elif args.resume_checkpoint_path:
        resume_checkpoint_path = args.resume_checkpoint_path
        logger.info(f'Resume training: {args.resume_checkpoint_path}')
    else:
        resume_checkpoint_path = None

    if configs['deterministic']: torch.use_deterministic_algorithms(True, warn_only=True)
    
    
    if resume_checkpoint_path:#5.8添加函数
        logger.info(f'Loading model weights (strict=False) from {resume_checkpoint_path}')
     # 取出初始化 pl_model 时用的同样一组 args
        lm_cfg = configs['lightning_module']
        pl_model = type(pl_model).load_from_checkpoint(
            resume_checkpoint_path,
            strict=False,
            **lm_cfg['args']
    )
    #5.8添加函数
    trainer.fit(
        model=pl_model,
        train_dataloaders=None,
        val_dataloaders=None,
        datamodule=data_module
    )
    
    # Fit, evaluate, and save checkpoints.
    # trainer.fit(
    #     model=pl_model, 
    #     train_dataloaders=None,
    #     val_dataloaders=None,
    #     datamodule=data_module,
    #     ckpt_path=resume_checkpoint_path,
    # )


def _resolve_ckpt_paths(callbacks_cfg, workspace: str):
    for cb in callbacks_cfg:
        main = cb.get('main', '') or cb.get('module', '')
        name = cb.get('name', 'callback')
        if 'ModelCheckpoint' in main:
            dp = cb.get('args', {}).get('dirpath', '')
            # 相对路径或空路径 → 拼到 -w
            if not dp or not os.path.isabs(dp):
                dp = os.path.join(workspace, dp or 'checkpoints')
            os.makedirs(dp, exist_ok=True)
            cb.setdefault('args', {})['dirpath'] = dp
            print(f'[train] ModelCheckpoint[{name}] dirpath -> {dp}')
    return callbacks_cfg


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--workspace", "-w",
        type=str,
        required=False,
        default='workspace/test',
        help="Directory of workspace."
    )

    parser.add_argument(
        "--version", "-v",
        type=str,
        required=False,
        default='',
        help="Version of TensorBoardLogger"
    )

    parser.add_argument(
        "--tfname",
        type=str,
        required=False,
        default='',
        help="filename of TensorBoardLogger"
    )

    parser.add_argument(
        "--tqdm",
        type=str,
        required=False,
        default='0',
        help="refresh rate of tqdm"
    )

    parser.add_argument(
        "--config_yaml", "-c",
        type=str,
        required=True,
        help="Path of config file for training.",
    )

    parser.add_argument(
        "--resume_checkpoint_path", "-r",
        type=str,
        required=False,
        default='',
        help="Path of pretrained checkpoint for finetuning.",
    )

    parser.add_argument(
        "--resume_last",
        action='store_true',
        required=False,
        help="Resume the last.ckpt",
    )

    parser.add_argument(
        "--test",
        action='store_true',
        required=False,
        help="workspace/test, tqdm = 1 "
    )

    parser.add_argument(
        "--log_level", "-l",
        type=str,
        required=False,
        default='INFO',
        help="refresh rate of tqdm"
    )

    parser.add_argument(
        "--batchsize",
        type=int,
        required=False,
        default=-1,
        help="batchsize of train and validation",
    )

    parser.add_argument(
        "--wandb_project",
        type=str,
        required=False,
        default="dcase2025",
        help="wandb 项目名"
    )
    parser.add_argument(
        "--wandb_name",
        type=str,
        required=False,
        default="baseline",
        help="wandb run 名称"
    )
    parser.add_argument(
        "--wandb_entity",
        type=str,
        required=False,
        default="",
        help="wandb entity（团队/用户名）"
    )

    try:
        args = parser.parse_args()
        train(args)
    except:
        traceback.print_exc()
    print('The program is terminated normally')
