"""
From https://github.com/nyoki-mtl/pytorch-discriminative-loss/blob/master/src/loss.py
This is the implementation of following paper:
https://arxiv.org/pdf/1802.05591.pdf
This implementation is based on following code:
https://github.com/Wizaron/instance-segmentation-pytorch
"""

from torch.nn.modules.loss import _Loss
from torch.autograd import Variable
import torch
from torch.functional import F

DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


class DiscriminativeLoss(_Loss):

    def __init__(self, delta_var=0.5, delta_dist=3.0, norm=2, alpha=1.0, beta=1.0, gamma=0.001,
                 usegpu=False, size_average=True):
        super(DiscriminativeLoss, self).__init__(reduction='mean')
        self.delta_var = delta_var  # 0.5
        self.delta_dist = delta_dist  # 3
        self.norm = norm  # 2
        self.alpha = alpha  # 1
        self.beta = beta  # 1
        self.gamma = gamma  # 0.001
        self.usegpu = usegpu  # False
        assert self.norm in [1, 2]

    def forward(self, input, target):
        # _assert_no_grad(target)
        return self._discriminative_loss(input, target)

    def _discriminative_loss(self, embedding, seg_gt):
        batch_size, embed_dim, H, W = embedding.shape
        batch_size = embedding.shape[0]
        embed_dim = embedding.shape[1]

        var_loss = torch.tensor(0, dtype=embedding.dtype, device=embedding.device)
        dist_loss = torch.tensor(0, dtype=embedding.dtype, device=embedding.device)
        reg_loss = torch.tensor(0, dtype=embedding.dtype, device=embedding.device)

        for b in range(batch_size):
            embedding_b = embedding[b]  # (embed_dim, H, W)
            seg_gt_b = seg_gt[b]
            seg_gt_b = torch.reshape(seg_gt_b, [H * W])
            embedding_b = embedding_b.permute(1, 2, 0)
            reshaped_pred_b = torch.reshape(
                embedding_b, [H * W, embed_dim]
            )
            # reshaped_pred_b = torch.reshape(
            #     embedding_b, [embed_dim, H * W]
            # )
            unique_labels, unique_id, counts = torch.unique(seg_gt_b, sorted=True, return_inverse=True,
                                                            return_counts=True)
            num_instances = unique_labels.numel()
            x = torch.zeros(num_instances, embed_dim)
            # x = torch.zeros(embed_dim, num_instances)
            x = x.to(DEVICE)
            segmented_sum = x.index_add_(0, unique_id, reshaped_pred_b)
            mu = torch.div(segmented_sum, torch.reshape(counts, (-1, 1)))

            mu_expand = torch.index_select(mu, 0, unique_id)

            distance = torch.norm(torch.subtract(mu_expand, reshaped_pred_b), p=1, dim=1)  # L1范数
            # distance = torch.norm(torch.subtract(mu_expand, reshaped_pred_b), p=1, dim=0)
            distance = torch.subtract(distance, self.delta_var)
            distance = torch.clamp(distance, torch.Tensor([0.]).to(DEVICE), distance)
            distance = torch.square(distance)

            x = torch.zeros(num_instances, )
            x = x.to(DEVICE)
            l_var = x.index_add_(0, unique_id, distance)
            l_var = torch.div(l_var, counts)
            l_var = torch.sum(l_var)
            l_var = torch.divide(l_var, num_instances)

            mu_interleaved_rep = torch.tile(mu, [num_instances, 1])
            mu_band_rep = torch.tile(mu, [1, num_instances])
            mu_band_rep = torch.reshape(
                mu_band_rep,
                (num_instances *
                 num_instances,
                 embed_dim))
            # mu_band_rep = torch.reshape(
            #     mu_band_rep,
            #     (embed_dim, num_instances *
            #      num_instances
            #     ))

            mu_diff = torch.sub(mu_band_rep, mu_interleaved_rep)
            # 去除掩模上的零点
            intermediate_tensor = torch.sum(torch.abs(mu_diff), dim=1)
            # intermediate_tensor = torch.sum(torch.abs(mu_diff), dim=0)
            zero_vector = torch.zeros(1, dtype=torch.float32)
            zero_vector = zero_vector.to(DEVICE)
            bool_mask = torch.not_equal(intermediate_tensor, zero_vector)
            bool_mask = torch.unsqueeze(bool_mask, 1)
            bool_mask = bool_mask.repeat(1, 4)
            s = torch.zeros_like(mu_diff)
            mu_diff_bool = s.masked_scatter(bool_mask, mu_diff)

            mu_diff_bool_1 = []
            for col_idx in range(mu_diff_bool.size(0)):
                if not torch.all(mu_diff_bool[col_idx, :] == 0):
                    mu_diff_bool_1.append(col_idx)
            mu_diff_bool = mu_diff_bool[mu_diff_bool_1, :]

            mu_norm = torch.norm(mu_diff_bool, p=1, dim=1)
            mu_norm = torch.sub(2. * self.delta_dist, mu_norm)
            mu_norm = torch.clamp(mu_norm, torch.Tensor([0.]).to(DEVICE), mu_norm)
            mu_norm = torch.square(mu_norm)

            l_dist = torch.mean(mu_norm)
            # 计算原始Discriminative Loss论文中提到的正则项损失
            l_reg = torch.mean(torch.norm(mu, p=1, dim=1))
            # 合并损失按照原始Discriminative Loss论文中提到的参数合并
            param_scale = 1.
            l_var += l_var
            l_dist += l_dist
            l_reg += 0.001 * l_reg
        l_var = torch.div(l_var, batch_size)
        l_dist = torch.div(l_dist, batch_size)
        l_reg = torch.div(l_reg, batch_size)

        # loss = param_scale * (l_var + l_dist + l_reg)

        return l_var, l_dist, l_reg
