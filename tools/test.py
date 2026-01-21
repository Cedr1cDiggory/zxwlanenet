import os
from tqdm import tqdm
import matplotlib.pyplot as plt
import torch
from torchvision import transforms
import numpy as np
import cv2

from model.postprocess import LaneNetPostProcessor
from dataloader.transformers import Rescale
from dataloader.data_loaders import get_test_loader
from config.cli_helper import parse_args
from config import set_cfg_from_file


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test(test_loader, net, cfg, out_path):
    for idx, batch in tqdm(enumerate(iter(test_loader)), leave=False, total=len(test_loader)):
        src_img = batch[1].numpy()
        net_img = batch[0].type(torch.FloatTensor).to(device)
        output = net(net_img)
        binary_pred = output['binary_seg_pred'].detach().cpu().numpy().squeeze()
        embedding = output['instance_seg_pred'].detach().cpu().numpy().transpose(0, 2, 3, 1)
        pt = LaneNetPostProcessor(cfg=cfg)

        for i in range(src_img.shape[0]):
            img = src_img[i]
            binary_seg = binary_pred[i]
            instance_seg = embedding[i]
            post_result = pt.postprocess(binary_seg, instance_seg, img)
            mask_image = post_result['mask_image']
            src_img_post = post_result['source_image']
            save_img = os.path.join(out_path, 'test_{}_{}.png'.format(idx, i))
            plot_result(src_img_post, binary_seg, instance_seg, mask_image, save_img)


def plot_result(src_img, binary_seg, instance_seg, mask_image, save_img):
    plt.figure()
    plt.subplot(2, 2, 1)
    plt.imshow(src_img[:, :, (2, 0, 1)])
    plt.title('src img with lane', size=12)
    plt.subplot(2, 2, 2)
    plt.imshow(binary_seg, cmap='gray')
    plt.title('binary result', size=12)
    plt.subplot(2, 2, 3)
    plt.imshow(instance_seg)
    plt.title('instance result', size=12)
    plt.subplot(2, 2, 4)
    plt.imshow(mask_image)
    plt.title('mask result', size=12)
    plt.tight_layout()
    # plt.show()
    plt.savefig(save_img, dpi=520)  # 默认像素dpi是80


def main():
    args = parse_args()
    img_path = args.test_img
    test_weight = args.test_weight
    out_path = args.test_out
    cfg = set_cfg_from_file(args.config)

    test_loader = get_test_loader(img_path, batch_size=4, transform=transforms.Compose([Rescale((512, 256))]))
    net = torch.load(test_weight)
    net = net.to(device)
    net.eval()
    test(test_loader, net, cfg, out_path)


if __name__ == "__main__":
    main()
