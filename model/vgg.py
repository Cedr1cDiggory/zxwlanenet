# coding: utf-8
"""
Shared encoders (U-net).
"""
from collections import OrderedDict
import torchvision.models as models
import torch
import torch.nn as nn
import torch.nn.functional as F


DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


class VGGEncoder(nn.Module):
    """
    Simple VGG Encoder
    """

    def __init__(self, num_blocks, in_channels, out_channels):
        super(VGGEncoder, self).__init__()

        self.pretrained_modules = models.vgg16(pretrained=True).features

        self.num_blocks = num_blocks
        # in_channels = [3, 64, 128, 256, 512]
        self._in_channels = in_channels
        # [64, 128, 256, 512, 512]
        self._out_channels = out_channels
        self._conv_reps = [2, 2, 3, 3, 3]
        self.net = nn.Sequential()
        self.pretrained_net = nn.Sequential()

        for i in range(num_blocks):
            self.net.add_module("block" + str(i + 1), self._encode_block(i + 1))
            self.pretrained_net.add_module("block" + str(i + 1), self._encode_pretrained_block(i + 1))

    def _encode_block(self, block_id, kernel_size=3, stride=1):
        out_channels = self._out_channels[block_id - 1]
        padding = (kernel_size - 1) // 2
        seq = nn.Sequential()

        for i in range(self._conv_reps[block_id - 1]):
            if i == 0:
                in_channels = self._in_channels[block_id - 1]
            else:
                in_channels = out_channels
            seq.add_module("conv_{}_{}".format(block_id, i + 1),
                           nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding))
            seq.add_module("bn_{}_{}".format(block_id, i + 1), nn.BatchNorm2d(out_channels))
            seq.add_module("relu_{}_{}".format(block_id, i + 1), nn.ReLU())
        seq.add_module("maxpool" + str(block_id), nn.MaxPool2d(kernel_size=2, stride=2))
        return seq

    def _encode_pretrained_block(self, block_id):
        seq = nn.Sequential()
        for i in range(0, self._conv_reps[block_id - 1], 4):
            seq.add_module("conv_{}_{}".format(block_id, i + 1), self.pretrained_modules[i])
            seq.add_module("relu_{}_{}".format(block_id, i + 2), self.pretrained_modules[i + 1])
            seq.add_module("conv_{}_{}".format(block_id, i + 3), self.pretrained_modules[i + 2])
            seq.add_module("relu_{}_{}".format(block_id, i + 4), self.pretrained_modules[i + 3])
            seq.add_module("maxpool" + str(block_id), self.pretrained_modules[i + 4])
        return seq

    def forward(self, input_tensor):
        ret = OrderedDict()
        # 5 stage of encoding
        X = input_tensor
        for i, block in enumerate(self.net):
            pool = block(X)
            ret["pool" + str(i + 1)] = pool

            X = pool
        return ret


class FCNDecoder(nn.Module):
    def __init__(self, decode_layers, n_classes=2, decode_last_stride=8):
        super(FCNDecoder, self).__init__()
        self.class_nums = n_classes
        self._decode_channels = [512, 256]
        self._out_channel = 128
        self._decode_layers = decode_layers

        self._conv_layers = []
        for _ch in self._decode_channels:
            self._conv_layers.append(nn.Conv2d(_ch, self._out_channel, kernel_size=1, bias=False).to(DEVICE))

        self._conv_final = nn.Conv2d(self._out_channel, self.class_nums, kernel_size=1, bias=False)  # 语义分类最后一层 _class_nums=2
        self._deconv = nn.ConvTranspose2d(self._out_channel, self._out_channel, kernel_size=4, stride=2, padding=1,
                                          bias=False)

        self._deconv_final = nn.ConvTranspose2d(self._out_channel, self._out_channel, kernel_size=16,
                                                stride=decode_last_stride,
                                                padding=4, bias=False)

    def forward(self, encode_data):
        ret = {}
        input_tensor = encode_data[self._decode_layers[0]]
        score = self._conv_layers[0](input_tensor)
        for i, layer in enumerate(self._decode_layers[1:]):
            deconv = self._deconv(score)

            input_tensor = encode_data[layer]
            score = self._conv_layers[i](input_tensor)

            fused = torch.add(deconv, score)
            score = fused

        deconv_final = self._deconv_final(score)
        score_final = self._conv_final(deconv_final)

        ret['binary_logits'] = score_final
        ret['instance_logits'] = deconv_final
        return ret


class VGGFCN(nn.Module):
    def __init__(self, n_classes=2, backbone=None):
        super(VGGFCN, self).__init__()
        num_blocks = 5
        in_channels = [3, 64, 128, 256, 512]
        out_channels = in_channels[1:] + [512]  # [64, 128, 256, 512, 512]
        self._encoder = VGGEncoder(num_blocks, in_channels, out_channels)
        decode_layers = ["pool5", "pool4", "pool3"]
        self._decoder = FCNDecoder(decode_layers, n_classes=n_classes, decode_last_stride=8)

    def forward(self, input_tensor):
        encode_ret = self._encoder(input_tensor)
        decode_ret = self._decoder(encode_ret)

        return decode_ret



