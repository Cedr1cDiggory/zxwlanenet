import argparse
from config import set_cfg_from_file


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset", help="Dataset path",  default=r'../data/training')
    parser.add_argument("--model_save", help="Directory to save model checkpoint", default="../checkpoints")
    parser.add_argument("--backbone", required=False, default="../model/weight/backbone.pth", help="pretrained model path")
    parser.add_argument('--config', dest='config', type=str, default=r'../config/config_dict.py', )

    parser.add_argument("--test_img", type=str, default=r'../data/testing', help="Path of test img")
    parser.add_argument("--test_out", default="../data/output", help="output image folder")
    parser.add_argument("--test_weight", default="../model/weight/epoch_560_acc_0.98.pth", help="Path of test weights")
    parser.add_argument("--band_width", '-b', type=float, default=1.5, help="Value of delta_v")
    parser.add_argument("--visualize", '-v', action="store_true", default=True, help="Visualize the result")

    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    setattr(args, 'config', r'config_dict.py')
    cfg = set_cfg_from_file(args.config)
    print('a:{} and b:{}'.format(cfg.n_cats, cfg.lr))
