"""INV-004/OPT-003/1 的积图、逐层更新与分块训练对照。"""

import unittest
from copy import deepcopy
from unittest.mock import patch

import torch

from method.cartesian import CartesianMolBridge, cartesian_graph
from method.data import DrugPairBatch, MoleculeGraph, collate_pairs, molecule_graph
from method.train import batch_loss, evaluate, train_epoch


def reference_pair(model, left, right):
    """逐对按公式计算 M = Z + A Z + Z Bᵀ，不复用积图索引和稀疏乘法。"""
    a, b = left.bonds.clone(), right.bonds.clone()
    a.fill_diagonal_(0)
    b.fill_diagonal_(0)
    features = torch.stack([torch.cat((x, y)) for x in left.features for y in right.features])
    nodes = model.pair_encoder(features).reshape(len(a), len(b), -1)
    states = [nodes]
    for block in model.blocks:
        messages = nodes + torch.einsum("ik,kjd->ijd", a, nodes) + torch.einsum("jl,ild->ijd", b, nodes)
        u = block.message_norm(nodes + messages)
        nodes = block.ffn_norm(u + block.ffn(u))
        states.append(nodes)
    pooled = torch.stack(states).sum(dim=(0, 1, 2))
    return pooled, states


class CartesianTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = CartesianMolBridge(3, hidden_dim=8, ffn_dim=16, classifier_dim=8, dropout=0.0)
        a, b, c = molecule_graph("CO"), molecule_graph("CC(N)O"), molecule_graph("N")
        self.samples = [(a, b, 0), (b, a, 1), (c, c, 2), (b, c, 0), (c, a, 2)]

    def test_graph_matches_kronecker_sum(self):
        """变长混批无补位或跨样本边，原子顺序和单个自环逐项一致。"""
        batch, _ = collate_pairs(self.samples)
        features, adjacency, sizes = cartesian_graph(batch)
        self.assertEqual(sizes.tolist(), [8, 8, 1, 4, 2])
        self.assertEqual(features.shape, (23, 150))
        self.assertTrue(adjacency.is_sparse)
        expected, blocks = [], []
        for left, right, _ in self.samples:
            expected.extend(torch.cat((x, y)) for x in left.features for y in right.features)
            n, m = len(left.features), len(right.features)
            blocks.append(torch.kron(left.bonds, torch.eye(m))
                          + torch.kron(torch.eye(n), right.bonds) - torch.eye(n * m))
        torch.testing.assert_close(features, torch.stack(expected), rtol=0, atol=0)
        torch.testing.assert_close(adjacency.to_dense(), torch.block_diag(*blocks), rtol=0, atol=0)

    def test_grid_reachability(self):
        """3×3 链乘积的中心有四个邻居，走两步才能到达角落。"""
        chain = MoleculeGraph(torch.eye(3), torch.tensor([[1., 1., 0.], [1., 1., 1.], [0., 1., 1.]]))
        _, graph, _ = cartesian_graph(DrugPairBatch.from_pairs([(chain, chain)]))
        grid = graph.to_dense()
        self.assertEqual(grid[4].nonzero().flatten().tolist(), [1, 3, 4, 5, 7])
        self.assertEqual((grid @ grid)[4, 8].item(), 2)
        self.assertEqual(grid[0, 2].item(), 0)

    def test_no_bonds_and_order(self):
        """两侧都只有一个原子时仍能编码，交换输入只交换特征的左右两半。"""
        a, b = molecule_graph("C"), molecule_graph("N")
        batch = DrugPairBatch.from_pairs([(a, b), (b, a)])
        x, graph, _ = cartesian_graph(batch)
        torch.testing.assert_close(graph.to_dense(), torch.eye(2))
        torch.testing.assert_close(x[0], torch.cat((a.features[0], b.features[0])))
        torch.testing.assert_close(x[1], torch.cat((b.features[0], a.features[0])))
        scores = self.model.eval()(batch)
        self.assertFalse(torch.allclose(scores[0], scores[1]))

    def test_each_layer_scores_and_gradients_match_reference(self):
        """显式左右乘法对照三轮节点表示、四尺度读出、预测与所有参数梯度。"""
        model = self.model.double().eval()
        reference = deepcopy(model)
        samples = [(MoleculeGraph(a.features.double(), a.bonds.double()),
                    MoleculeGraph(b.features.double(), b.bonds.double()), y) for a, b, y in self.samples]
        batch, labels = collate_pairs(samples)
        states = []
        for layer in [model.pair_encoder, *model.blocks]:
            self.addCleanup(layer.register_forward_hook(lambda _, args, output: states.append(output)).remove)
        actual = model(batch)
        results = [reference_pair(reference, a, b) for a, b, _ in samples]
        self.assertEqual(len(states), 4)
        for t, observed in enumerate(states):
            expected = torch.cat([layers[t].flatten(0, 1) for _, layers in results])
            torch.testing.assert_close(observed, expected, rtol=1e-9, atol=1e-10)
        expected = reference.classifier(torch.stack([pooled for pooled, _ in results]))
        torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-10)
        batch_loss(actual, labels).backward()
        batch_loss(expected, labels).backward()
        for name, param in model.named_parameters():
            with self.subTest(name=name):
                self.assertIsNotNone(param.grad)
                torch.testing.assert_close(param.grad, reference.get_parameter(name).grad, rtol=1e-9, atol=1e-10)

    def test_chunks_preserve_pairs_including_oversized_sample(self):
        """预算小于单个药对时仍保留完整图，两侧长度和所有坐标与独立组批一致。"""
        batch, _ = collate_pairs(self.samples)
        self.assertIs(next(batch.chunks(None)), batch)
        pieces = list(batch.chunks(5))
        groups = [self.samples[:1], self.samples[1:2], self.samples[2:4], self.samples[4:]]
        self.assertEqual(len(pieces), len(groups))
        for chunk, group in zip(pieces, groups):
            torch.testing.assert_close(chunk, collate_pairs(group)[0], rtol=0, atol=0)

    def test_chunked_step_matches_full_batch(self):
        """关闭 dropout 后，对照不等长分块和整批的梯度、裁剪、更新次数、推理与行序。"""
        full = self.model
        chunked = deepcopy(full)
        loader = torch.utils.data.DataLoader(self.samples, batch_size=5, collate_fn=collate_pairs)
        expected_step = torch.optim.AdamW(full.parameters(), lr=0.005)
        actual_step = torch.optim.AdamW(chunked.parameters(), lr=0.005)
        expected_loss = train_epoch(full, loader, expected_step, "cpu", clip_norm=0.1)
        with patch.object(actual_step, "step", wraps=actual_step.step) as step:
            actual_loss = train_epoch(chunked, loader, actual_step, "cpu", clip_norm=0.1, max_pair_nodes=9)
            step.assert_called_once()
        self.assertAlmostEqual(actual_loss, expected_loss, places=6)
        for left, right in zip(chunked.parameters(), full.parameters()):
            torch.testing.assert_close(left.grad, right.grad, rtol=1e-4, atol=1e-6)
            torch.testing.assert_close(left, right, rtol=1e-4, atol=1e-5)
        _, predictions, probs = evaluate(full, loader, "cpu", collect_probabilities=True)
        _, split_predictions, split_probs = evaluate(full, loader, "cpu", collect_probabilities=True,
                                                     max_pair_nodes=9)
        self.assertEqual(split_predictions, predictions)
        torch.testing.assert_close(split_probs, probs, rtol=1e-5, atol=1e-6)
