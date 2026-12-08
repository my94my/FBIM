import argparse
import os

import numpy as np
import torch

from Data.build_dataloader import build_dataloader, build_dataloader_cond
from Models.interpretable_diffusion.model_utils import unnormalize_to_zero_to_one
from Utils.io_utils import load_yaml_config, seed_everything, merge_opts_to_config, instantiate_from_config
from engine.logger import Logger
from engine.solver import Trainer


def parse_args():
    parser = argparse.ArgumentParser(description='PyTorch Training Script')
    parser.add_argument('--name', type=str, default=None)

    parser.add_argument('--config_file', type=str, default='./Config/config_2a.yaml',
                        help='path of config file')
    parser.add_argument('--subject', type=int, default=2,
                        help='subject')
    parser.add_argument('--output', type=str, default='OUTPUT',
                        help='directory to save the results')
    parser.add_argument('--tensorboard', action='store_true',
                        help='use tensorboard for logging')

    # args for random

    parser.add_argument('--cudnn_deterministic', action='store_true', default=False,
                        help='set cudnn.deterministic True')
    parser.add_argument('--seed', type=int, default=114514,
                        help='seed for initializing training.')
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU id to use. If given, only the specific gpu will be'
                             ' used, and ddp will be disabled')

    # args for training
    parser.add_argument('--train', action='store_true', default=False, help='Train or Test.')
    parser.add_argument('--sample', type=int, default=1,
                        choices=[0, 1], help='Condition or Uncondition.')
    parser.add_argument('--mode', type=str, default='infill',
                        help='Infilling or Forecasting.')
    parser.add_argument('--milestone', type=int, default=10)

    parser.add_argument('--missing_ratio', type=float, default=0.25, help='Ratio of Missing Values.')
    parser.add_argument('--pred_len', type=int, default=0, help='Length of Predictions.')

    parser.add_argument('--long_len', type=int, default=1000, help='long len like 64, 128, 256')

    # args for modify config
    parser.add_argument('opts', help='Modify config options using the command-line',
                        default=None, nargs=argparse.REMAINDER)

    args = parser.parse_args()

    return args


def replace_value_in_dict(d, old_value, new_value):
    if isinstance(d, dict):
        return {k: replace_value_in_dict(v, old_value, new_value) for k, v in d.items()}
    elif isinstance(d, list):
        return [replace_value_in_dict(v, old_value, new_value) for v in d]
    else:
        return new_value if d == old_value else d


def main():
    args = parse_args()

    if args.seed is not None:
        seed_everything(args.seed)

    if args.gpu is not None:
        torch.cuda.set_device(args.gpu)

    config = load_yaml_config(args.config_file)
    config = merge_opts_to_config(config, args.opts)

    ### change the configs and args    
    import os
    config = replace_value_in_dict(config, 24,
                                   int(args.long_len))  ## to change the default 24 length of time to 64,128,256

    args.save_dir = config['dataloader']['test_dataset']['params']['data_root']+'_GEN_clean2clean'
    config['solver']['ema']['decay'] = 0.995  ## hucfg912
    config['solver']['results_folder'] = f"{config['solver']['results_folder']}_{args.subject}"
    logger = Logger(args)
    logger.save_config(config)

    model = instantiate_from_config(config['model']).cuda()

    # import ipdb; ipdb.set_trace()
    dataloader_info = build_dataloader(config['dataloader'], args)
    trainer = Trainer(config=config, args=args, model=model, dataloader=dataloader_info, logger=logger)
    # import ipdb; ipdb.set_trace()

    if args.train:
        trainer.train()
    elif args.sample == 1 and args.mode in ['infill', 'predict']:
        trainer.load(args.milestone)
        test_dataloader_info = build_dataloader_cond(config['dataloader'], args)
        dataloader, dataset = test_dataloader_info['dataloader'], test_dataloader_info['dataset']

        coef = config['dataloader']['test_dataset']['coefficient']
        stepsize = config['dataloader']['test_dataset']['step_size']
        sampling_steps = config['dataloader']['test_dataset']['sampling_steps']
        var_num = config['model']['params']['feature_size']
        seq_length = config['model']['params']['seq_length']
        hucfg_Kscale = config['model']['params']['hucfg_Kscale']
        samples, reals, masks = trainer.restore(dataloader, [var_num, seq_length], coef, stepsize, sampling_steps, hucfg_Kscale)
        # if dataset.auto_norm:
        #     samples = unnormalize_to_zero_to_one(samples)
            # samples = dataset.scaler.inverse_transform(samples.reshape(-1, samples.shape[-1])).reshape(samples.shape)
        os.makedirs(args.save_dir, exist_ok=True)
        np.save(os.path.join(args.save_dir, f'{args.subject:02}G00.npy'), samples)
        np.save(os.path.join(args.save_dir, f'{args.subject:02}M00.npy'), masks)
    else:
        trainer.load(args.milestone)
        dataset = dataloader_info['dataset']
        samples = trainer.sample(num=len(dataset), size_every=2001, shape=[dataset.window, dataset.var_num])
        if dataset.auto_norm:
            samples = unnormalize_to_zero_to_one(samples)
        np.save(os.path.join(args.save_dir, f'ddpm_fake_{args.name}_{args.long_len}.npy'), samples)


if __name__ == '__main__':
    main()
