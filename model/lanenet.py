import torch
import torch.nn as nn
import torch.nn.functional as F
from model.loss import DiscriminativeLoss
from model import model_factory


class LaneNet(nn.Module):
    def __init__(self, arch="BiseNet", backbone=None):  # BiseNet
        super(LaneNet, self).__init__()
        embedding_dims_in = 64
        embedding_dims_out = 4
        self.base_net = model_factory[arch](n_classes=2, backbone=backbone)

        # TODO 是否需要在embedding conv后再加relu？ 暂未加入bn
        self.embedding_layer = nn.Sequential(
            nn.Conv2d(in_channels=embedding_dims_in, out_channels=embedding_dims_out, kernel_size=1, bias=False),
            nn.ReLU())

    def forward(self, input_tensor):
        decode_ret = self.base_net(input_tensor)
        binary_logits = decode_ret['binary_logits']
        instance_logits = decode_ret['instance_logits']
        binary_prediction = torch.argmax(F.softmax(binary_logits, dim=1), dim=1, keepdim=True)
        pix_embedding = self.embedding_layer(instance_logits)

        return {
            'binary_seg_logits': binary_logits,
            'binary_seg_pred': binary_prediction,
            'instance_seg_pred': pix_embedding

        }


def compute_loss(net_output, binary_label, instance_label):
    batch_size, H, W = binary_label.shape
    k_binary = 1.0
    k_instance = 1.0
    k_dist = 1.0
    binary_label_plain = torch.reshape(
        binary_label,
        shape=[batch_size * H * W])
    unique_labels, unique_id, counts = torch.unique(binary_label_plain,
                                                    sorted=True, return_inverse=True, return_counts=True)
    inverse_weights = torch.div(
        1.0,
        torch.log(torch.add(torch.div(counts, torch.sum(counts)), 1.02)))
    ce_loss_fn = nn.CrossEntropyLoss(weight=inverse_weights)
    binary_seg_logits = net_output["binary_seg_logits"]
    # binary_label = binary_label.squeeze(1)
    binary_loss = ce_loss_fn(binary_seg_logits, binary_label)
    # binary_loss = ce_loss_fn(binary_seg_logits, torch.squeeze(binary_label))
    pix_embedding = net_output["instance_seg_pred"]
    ds_loss_fn = DiscriminativeLoss(0.5, 1.5, 1.0, 1.0, 0.001)  # (0.5, 3.0, 1.0, 1.0, 0.001)
    var_loss, dist_loss, reg_loss = ds_loss_fn(pix_embedding, instance_label)
    binary_loss = binary_loss * k_binary
    instance_loss = var_loss * k_instance
    # instance_loss = var_loss + dist_loss + reg_loss
    dist_loss = dist_loss * k_dist
    total_loss = binary_loss + instance_loss + dist_loss
    # total_loss = binary_loss + instance_loss
    out = net_output["binary_seg_pred"]
    iou = 0
    batch_size = out.size()[0]
    for i in range(batch_size):
        PR = out[i].squeeze(0).nonzero().size()[0]
        GT = binary_label[i].nonzero().size()[0]
        TP = (out[i].squeeze(0) * binary_label[i]).nonzero().size()[0]
        union = PR + GT - TP
        iou += TP / union
    iou = iou / batch_size
    return total_loss, binary_loss, instance_loss, out, iou
