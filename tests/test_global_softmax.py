"""按实验公式逐药对计算，检查全局 Softmax 的权重、输出和梯度。"""

import math
import unittest
from copy import deepcopy

import torch
from torch.nn import functional as F

from method.data import collate_pairs, molecule_graph
from method.model import MolBridge
from method.readout import GlobalSoftmaxReadout
from method.train import batch_loss


def encode_molecule(model, graph):
    states = [model.atom_encoder(graph.features.double())]
    for block in model.blocks:
        states.append(block(states[-1], graph.bonds.double()))
    return torch.stack(states, dim=1).flatten(0, 1)


def reference_logits(model, left, right):
    """分别编码两个分子，显式枚举所有有效配对，完全不补位。"""
    a, b = encode_molecule(model, left), encode_molecule(model, right)
    q, k = model.global_readout.query(a), model.global_readout.key(b)
    scores = (q[:, None] * k[None, :]).sum(-1) / math.sqrt(q.size(-1))
    weights = scores.flatten().softmax(0).view_as(scores)
    # 直接对每一对的拼接向量加权，独立核对两侧权重求和与拼接顺序。
    values = torch.cat((a[:, None].expand(-1, len(b), -1), b[None].expand(len(a), -1, -1)), dim=-1)
    return model.classifier((weights[..., None] * values).sum(dim=(0, 1)))


class GlobalSoftmaxTest(unittest.TestCase):
    def test_one_distribution_for_both_sides(self):
        """有效配对的相对权重为 [[1, 1], [3, 1]]，再大的补位分数也不能参与。"""
        readout = GlobalSoftmaxReadout(1)
        with torch.no_grad():
            readout.query.weight.fill_(1)
            readout.key.weight.fill_(1)
        left = torch.tensor([[[0.], [math.log(3)], [100.]]])
        right = torch.tensor([[[1.], [0.], [100.]]])
        valid = torch.tensor([[True, True, False]])
        alpha, beta = readout.weights(left, right, valid, valid)
        torch.testing.assert_close(alpha, torch.tensor([[2/6, 4/6, 0.]]))
        torch.testing.assert_close(beta, torch.tensor([[4/6, 2/6, 0.]]))

        # 固定左侧，仅换掉右侧，两个左侧子结构得到相同的权重。
        updated, _ = readout.weights(left, torch.zeros_like(right), valid, valid)
        torch.testing.assert_close(updated, torch.tensor([[0.5, 0.5, 0.]]))

    def test_batch_logits_loss_and_gradients_match_independent_pairs(self):
        torch.manual_seed(42)
        model = MolBridge(num_classes=3, hidden_dim=8, ffn_dim=16, classifier_dim=7, num_layers=3,
                          use_learned_graph=False, pair_readout="global_softmax").double().eval()
        reference = deepcopy(model)
        rows = [("CCCO", "N", 0), ("N", "CCCO", 2), ("N", "C", 1), ("CC", "NCO", 0)]
        samples = [(molecule_graph(a), molecule_graph(b), y) for a, b, y in rows]
        batch, labels = collate_pairs(samples)
        batch = batch._replace(features=batch.features.double(), bond_weight=batch.bond_weight.double())
        actual = model(batch)
        expected = torch.stack([reference_logits(reference, a, b) for a, b, _ in samples])
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)

        loss = batch_loss(actual, labels)
        target = F.cross_entropy(expected, labels)
        torch.testing.assert_close(loss, target)
        loss.backward()
        target.backward()
        gradients = dict(reference.named_parameters())
        for name, parameter in model.named_parameters():
            with self.subTest(parameter=name):
                torch.testing.assert_close(parameter.grad, gradients[name].grad, rtol=1e-9, atol=1e-12)
        for projection in (model.global_readout.query, model.global_readout.key):
            self.assertGreater(projection.weight.grad.norm().item(), 0)

    def test_encoder_and_classifier_start_like_concat(self):
        args = dict(num_classes=3, hidden_dim=8, ffn_dim=16, classifier_dim=7, use_learned_graph=False)
        torch.manual_seed(42)
        baseline = MolBridge(**args, pair_readout="concat")
        torch.manual_seed(42)
        model = MolBridge(**args, pair_readout="global_softmax")
        weights = model.state_dict()
        for name, value in baseline.state_dict().items():
            torch.testing.assert_close(weights[name], value, rtol=0, atol=0)
        self.assertEqual(weights.keys() - baseline.state_dict().keys(),
                         {"global_readout.query.weight", "global_readout.key.weight"})

    def test_rejects_learned_edges(self):
        with self.assertRaisesRegex(ValueError, "use_learned_graph"):
            MolBridge(num_classes=3, pair_readout="global_softmax", use_learned_graph=True)
