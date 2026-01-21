import time
import os
import sys
from tqdm import tqdm
import numpy as np
import cv2
import logging
from visdom import Visdom
import torch
from torchvision import transforms

from dataloader.data_loaders import get_data_loader
from dataloader.transformers import Rescale
from model.lanenet import LaneNet, compute_loss
from config.cli_helper import parse_args
from utils.average_meter import AverageMeter
from config import set_cfg_from_file


logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s %(message)s',
                    datefmt='%d %b %Y, %H:%M',
                    filename=r'..\data\output\model.log',
                    filemode='a')
mean = (0.485, 0.456, 0.406)
std = (0.229, 0.224, 0.225)
# transform = transforms.Compose([transforms.Resize(512, 256)])
# 彬加
# might want this in the transformer part as well
VGG_MEAN = [103.939, 116.779, 123.68]
DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


def compose_img(image_data, out, binary_label, pix_embedding, instance_label, i):
    val_gt = (image_data[i].cpu().numpy().transpose(1, 2, 0) + VGG_MEAN).astype(np.uint8)
    val_pred = out[i].squeeze(0).cpu().numpy().transpose(0, 1) * 255
    val_label = binary_label[i].squeeze(0).cpu().numpy().transpose(0, 1) * 255
    val_out = np.zeros((val_pred.shape[0], val_pred.shape[1], 3), dtype=np.uint8)
    val_out[:, :, 0] = val_pred
    val_out[:, :, 1] = val_label
    val_gt[val_out == 255] = 255
    # epsilon = 1e-5
    # pix_embedding = pix_embedding[i].data.cpu().numpy()
    # pix_vec = pix_embedding / (np.sum(pix_embedding, axis=0, keepdims=True) + epsilon) * 255
    # pix_vec = np.round(pix_vec).astype(np.uint8).transpose(1, 2, 0)
    # ins_label = instance_label[i].data.cpu().numpy().transpose(0, 1)
    # ins_label = np.repeat(np.expand_dims(ins_label, -1), 3, -1)
    # val_img = np.concatenate((val_gt, pix_vec, ins_label), axis=0)
    # val_img = np.concatenate((val_gt, pix_vec), axis=0)
    # return val_img
    return val_gt


def train(train_loader, model, optimizer, epoch):
    batch_time = AverageMeter()
    mean_iou = AverageMeter()
    total_losses = AverageMeter()
    binary_losses = AverageMeter()
    instance_losses = AverageMeter()
    end = time.time()
    step = 0

    t = tqdm(enumerate(iter(train_loader)), leave=False, total=len(train_loader))

    for batch_idx, batch in t:
        step += 1
        image_data = batch[0].type(torch.FloatTensor).to(DEVICE)
        binary_label = batch[1].type(torch.int64).to(DEVICE)
        instance_label = batch[2].type(torch.int64).to(DEVICE)

        # forward pass
        net_output = model(image_data)
        # for name, param in model.named_parameters():
        #     print(name, param.requires_grad)
        #     param.requires_grad = False
        # embedding = net_output['instance_seg_pred']
        # binary_seg = net_output['binary_seg_logits']

        # compute loss
        total_loss, binary_loss, instance_loss, out, train_iou = compute_loss(net_output, binary_label, instance_label)
        # update loss in AverageMeter instance
        total_losses.update(total_loss.item(), image_data.size()[0])
        binary_losses.update(binary_loss.item(), image_data.size()[0])
        instance_losses.update(instance_loss.item(), image_data.size()[0])
        mean_iou.update(train_iou, image_data.size()[0])
        # reset gradients
        optimizer.zero_grad()
        # backpropagate
        total_loss.backward()
        # update weights
        optimizer.step()
        # update batch time
        batch_time.update(time.time() - end)
        end = time.time()

        if step % 500 == 0:
            print(
                "Epoch {ep} Step {st} |({batch}/{size})| ETA: {et:.2f}|Total loss:{tot:.5f}|Binary loss:{bin:.5f}|Instance loss:{ins:.5f}|IoU:{iou:.5f}".format(
                    ep=epoch + 1,
                    st=step,
                    batch=batch_idx + 1,
                    size=len(train_loader),
                    et=batch_time.val,
                    tot=total_losses.avg,
                    bin=binary_losses.avg,
                    ins=instance_losses.avg,
                    iou=train_iou,
                ))
            sys.stdout.flush()
            train_img_list = []
            for i in range(3):
                train_img_list.append(
                    compose_img(image_data, out, binary_label, net_output["instance_seg_pred"], instance_label, i))
            train_img = np.concatenate(train_img_list, axis=1)
            cv2.imwrite(os.path.join("../data/output", "train_" + str(epoch + 1) + "_step_" + str(step) + ".png"), train_img)
    return mean_iou.avg, total_losses.avg, binary_losses.avg, instance_losses.avg


def save_model(save_path, epoch, model, iou):
    save_name = os.path.join(save_path, 'epoch_{}_iou_{:.2}.pth'.format(epoch, iou))
    torch.save(model.state_dict(), save_name)
    print("model is saved: {}".format(save_name))


def val_model(val_loader, model, epoch):
    model.eval()
    step = 0
    batch_time = AverageMeter()
    total_losses = AverageMeter()
    binary_losses = AverageMeter()
    instance_losses = AverageMeter()
    mean_iou = AverageMeter()
    end = time.time()
    val_img_list = []
    # val_img_md5 = open(os.path.join(im_path, "val_" + str(epoch + 1) + ".txt"), "w")
    for batch_idx, input_data in enumerate(val_loader):
        step += 1
        image_data = input_data[0].type(torch.FloatTensor).to(DEVICE)
        binary_label = input_data[1].type(torch.LongTensor).to(DEVICE)
        instance_label = input_data[2].type(torch.FloatTensor).to(DEVICE)

        # output process
        net_output = model(image_data)
        total_loss, binary_loss, instance_loss, out, val_iou = compute_loss(net_output, binary_label, instance_label)
        total_losses.update(total_loss.item(), image_data.size()[0])
        binary_losses.update(binary_loss.item(), image_data.size()[0])
        instance_losses.update(instance_loss.item(), image_data.size()[0])
        mean_iou.update(val_iou, image_data.size()[0])

        # if step % 100 == 0:
        #    val_img_list.append(
        #        compose_img(image_data, out, binary_label, net_output["instance_seg_pred"], instance_label, 0))
        #    val_img_md5.write(input_data["img_name"][0] + "\n")
    #        lane_cluster_and_draw(image_data, net_output["binary_seg_pred"], net_output["instance_seg_pred"], input_data["o_size"], input_data["img_name"], json_path)
    batch_time.update(time.time() - end)
    end = time.time()

    print(
        "Epoch {ep} Validation Report | ETA: {et:.2f}|Total:{tot:.5f}|Binary:{bin:.5f}|Instance:{ins:.5f}|IoU:{iou:.5f}".format(
            ep=epoch + 1,
            et=batch_time.val,
            tot=total_losses.avg,
            bin=binary_losses.avg,
            ins=instance_losses.avg,
            iou=mean_iou.avg,
        ))
    sys.stdout.flush()
    # val_img = np.concatenate(val_img_list, axis=1)
    # cv2.imwrite(os.path.join(im_path, "val_" + str(epoch + 1) + ".png"), val_img)
    # val_img_md5.close()
    return mean_iou.avg


def main():
    args = parse_args()
    save_path = args.model_save
    if not os.path.isdir(save_path):
        os.makedirs(save_path)
    train_dataset_file = os.path.join(args.dataset, 'train_t.txt')
    val_dataset_file = os.path.join(args.dataset, 'val.txt')
    cfg = set_cfg_from_file(args.config)

    trans = transforms.Compose([Rescale((512, 256))])
    train_loader = get_data_loader(train_dataset_file, cfg.bs, transform=trans, shuffle=True)
    val_loader = get_data_loader(val_dataset_file, cfg.bs, transform=trans, shuffle=True)
    checkpoint = "../model/weight/backbone.pth"
    model = LaneNet(backbone=checkpoint)
    model.to(DEVICE)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    print(f"{cfg.epochs} epochs {len(list(train_loader))} training steps\n")

    viz = Visdom()
    viz.line([0.], [0.], win='train_total_loss', opts=dict(title='train_total_loss'))
    viz.line([0.], [0.], win='train_binary_loss', opts=dict(title='train_binary_loss'))
    viz.line([0.], [0.], win='train_instance_loss', opts=dict(title='train_instance_loss'))
    checkpoints = []
    best_iou = 0.0
    for epoch in range(0, cfg.epochs):
        model.train()
        print(f"Epoch {epoch}")
        train_iou, total_losses, binary_losses, instance_losses = train(train_loader, model, optimizer, epoch)
        if cfg.is_val:
            val_iou = val_model(val_loader, model, epoch)
            viz.line([[0., 0.]], [0.], win='iou', opts=dict(title='iou', legend=['train_iou', 'val_iou']))
            viz.line([[train_iou, val_iou]], [epoch], win='iou', update='append')
            print(f"Val IoU : {val_iou}")
        else:
            viz.line([0.], [0.], win='iou', opts=dict(title='iou', legend=['train_iou']))
            viz.line([train_iou], [epoch], win='iou', update='append')
        viz.line([total_losses], [epoch], win='train_total_loss', update='append')
        viz.line([binary_losses], [epoch], win='train_binary_loss', update='append')
        viz.line([instance_losses], [epoch], win='train_instance_loss', update='append')

        logging.info('epoch:{} train_iou:{}, total_losses:{}, binary_losses:{}, instance_losses:{}'
                     .format(epoch + 1, train_iou, total_losses, binary_losses, instance_losses))

        if (epoch + 1) % 10 == 0 and train_iou > best_iou:
            best_iou = train_iou
            checkpoints.append('epoch_{}_iou_{:.2}.pth'.format(epoch + 1, train_iou))
            save_model(save_path, epoch + 1, model, train_iou)
        if len(checkpoints) >= 11:
            os.remove(os.path.join(save_path, f'{checkpoints[0]}'))
            checkpoints.pop(0)

        print(f"Train IoU : {train_iou}")


if __name__ == '__main__':
    main()
