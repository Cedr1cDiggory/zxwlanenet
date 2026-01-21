import argparse
from tqdm import tqdm
import matplotlib.pyplot as plt
import torch
from torchvision import transforms
import numpy as np
import cv2

from model import postprocess
from dataloader.transformers import Rescale
from dataloader.data_loaders import get_test_loader
from config.cli_helper import parse_args
from config import set_cfg_from_file


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    args = parse_args()
    img_path = args.test_img
    test_weight = args.test_weight
    cfg = set_cfg_from_file(args.config)

    test_loader = get_test_loader(img_path, batch_size=1, transform=transforms.Compose([Rescale((512, 256))]))
    t = tqdm(enumerate(iter(test_loader)), leave=False, total=len(test_loader))
    for batch_idx, batch in t:
        image_data = batch[0].type(torch.FloatTensor).to(device)
        image_data = image_data.unsqueeze_(0)

        net = torch.load(test_weight)
        net = net.to(device)
        net.eval()
        output = net(image_data)
        # for name, param in net.named_parameters():
        #     print(name, param.requires_grad)
        #     param.requires_grad = False
        # embedding = output['embedding']
        embedding = output['instance_seg_pred']
        embedding = embedding.detach().cpu().numpy()
        # print(embedding)
        # [embed_dim,H, W] => [H, W, embed_dim]
        embedding = np.transpose(embedding[0], (1, 2, 0))
        binary_seg = output['binary_seg_logits']

        # bin_seg_prob = binary_seg.detach().cpu().numpy()
        # print(bin_seg_prob)
        binary_seg = torch.softmax(binary_seg, dim=1)
        bin_seg_pred = torch.argmax(binary_seg, axis=1)[0]
        bin_seg_pred = bin_seg_pred.detach().cpu().numpy()
        # bin_seg_pred = np.argmax(bin_seg_prob[0], axis=0)
        x = r'../data/training_data_example/image/0000.png'
        # img = cv2.imread(x)
        # img = cv2.resize(img, (512, 256))
        # img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        img = cv2.imread(x, cv2.IMREAD_COLOR)
        image_vis = img
        img = cv2.resize(img, (512, 256), interpolation=cv2.INTER_LINEAR)
        # # bin 9.26 gai

        postprocessor = postprocess.LaneNetPostProcessor(cfg=cfg)
        postprocess_result = postprocessor.postprocess(
            binary_seg_result=bin_seg_pred,
            instance_seg_result=embedding,
            source_image=image_vis,
            with_lane_fit=True,
            data_source='tusimple')
        mask_image = postprocess_result['mask_image']
        plt.figure('mask_image')
        plt.imshow(mask_image[:, :, (2, 0, 1)])
        binary_seg = binary_seg.detach().cpu().numpy()
        plt.figure('src_image')
        # plt.imshow(img[:, :, (2, 1, 0)])
        plt.imshow(image_vis[:, :, (2, 1, 0)])
        plt.figure('instance_image')
        plt.imshow(embedding[:, :, (2, 0, 1)])
        plt.figure('binary_image')
        plt.imshow(binary_seg[0][1], cmap='gray')
        plt.show()


if __name__ == "__main__":
    main()
