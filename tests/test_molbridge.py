"""核对单分子多尺度传播、双向注意力和分类读出。"""

import math
import unittest
from itertools import product
from unittest.mock import patch

import torch
import torch.nn.functional as F

from method.data import DrugPairBatch, collate_pairs, molecule_graph
from method.model import MolBridge, assemble_drugs
from method.train import batch_loss


SCALE_MODES = ("all", "same", "grouped")
READOUTS = ("sum", "product", "residual", "residual_norm_z")


class MolBridgeTests(unittest.TestCase):
    def setUp(self):
        self.args = dict(num_classes=3, hidden_dim=8, ffn_dim=16, num_heads=2,
                         num_layers=3, dropout=0.0, classifier_dim=8)
        self.drug_a = molecule_graph("CCO")
        self.drug_b = molecule_graph("CN")

    def make_model(self, mode="all", readout="sum"):
        torch.manual_seed(19)
        return MolBridge(**self.args, cross_attention_scales=mode, cross_attention_readout=readout)

    def test_assembly_keeps_each_side_and_its_bond_weights(self):
        long_drug = molecule_graph("C" * 60)
        weighted = long_drug._replace(bonds=long_drug.bonds * torch.arange(1, 61)[:, None])
        samples = [(weighted, self.drug_b, 0), (self.drug_b, weighted, 1), (self.drug_a, self.drug_b, 2)]
        batch, labels = collate_pairs(samples)
        self.assertEqual(labels.tolist(), [0, 1, 2])
        for side, drug in enumerate(assemble_drugs(batch)):
            self.assertEqual(drug.features.shape, (3, 60, 75))
            torch.testing.assert_close(drug.real_indices, (~drug.padding_mask).flatten().nonzero(as_tuple=True)[0])
            for index, sample in enumerate(samples):
                graph = sample[side]
                missing = 60 - len(graph.features)
                torch.testing.assert_close(drug.features[index], F.pad(graph.features, (0, 0, 0, missing)))
                torch.testing.assert_close(drug.bonds[index], F.pad(graph.bonds, (0, missing, 0, missing)))
                torch.testing.assert_close(drug.padding_mask[index], torch.arange(60) >= len(graph.features))

    def test_encodes_all_four_scales_using_chemical_bonds_only(self):
        model = self.make_model().eval()
        pairs = [(self.drug_a, self.drug_b), (self.drug_a, molecule_graph("CCCCCC"))]
        left, _ = assemble_drugs(DrugPairBatch.from_pairs(pairs))
        with torch.inference_mode():
            scales = model.encode_scales(left)
            self.assertEqual(scales.shape, (2, 4, 3, 8))
            # 左边是同一个药，右边不同，左边每个尺度的编码都相同。
            torch.testing.assert_close(scales[0], scales[1], rtol=0, atol=0)
            atoms = model.atom_encoder(self.drug_a.features.unsqueeze(0))
            torch.testing.assert_close(scales[0, 0], atoms[0])
            for step, block in enumerate(model.blocks, start=1):
                atoms = block(atoms, self.drug_a.bonds.unsqueeze(0))
                torch.testing.assert_close(scales[0, step], atoms[0])

    def test_attention_pool_matches_hand_calculation_for_all_scale_modes(self):
        query = torch.tensor([[[[1., 0.], [99., 99.]], [[1., 0.], [99., 99.]]]])
        source = torch.tensor([[[[1., 0.], [99., 99.]], [[0., 2.], [99., 99.]]]])
        padding = torch.tensor([[False, True]])
        weight = torch.sigmoid(torch.tensor(1 / math.sqrt(2)))
        # 每个尺度只有一个真实原子，分组后每个查询都应读到 [0.5, 1.]。
        expected = {"all": torch.stack((2 * weight, 4 * (1 - weight))).unsqueeze(0),
                    "same": torch.tensor([[1., 2.]]), "grouped": torch.tensor([[1., 2.]])}
        for mode in SCALE_MODES:
            with self.subTest(mode=mode), torch.no_grad():
                model = MolBridge(2, hidden_dim=2, num_layers=1, num_heads=1, cross_attention_scales=mode)
                attention = model.cross_attention
                attention.in_proj_weight.copy_(torch.eye(2).repeat(3, 1))
                attention.in_proj_bias.zero_()
                attention.out_proj.weight.copy_(torch.eye(2))
                attention.out_proj.bias.zero_()
                actual = model.cross_readout(query, source, padding, padding)
                torch.testing.assert_close(actual, expected[mode])

    def test_only_product_readout_distinguishes_swapped_attention_outputs(self):
        query = torch.tensor([[[[1., 2.], [3., 1.]]]])
        padding = torch.tensor([[False, False]])
        outputs = torch.tensor([[[2., 4.], [5., 1.]]])
        cases = {
            "sum": [[7., 5.], [7., 5.]],
            "product": [[17., 9.], [11., 6.]],
            "residual": [[11., 8.], [11., 8.]],
        }
        for readout, expected in cases.items():
            model = MolBridge(2, hidden_dim=2, num_heads=1, cross_attention_readout=readout)
            # 固定查询，只交换两个原子各自读到的向量。
            for z, result in zip((outputs, outputs.flip(1)), expected, strict=True):
                with patch.object(model.cross_attention, "forward", return_value=(z, None)):
                    actual = model.cross_readout(query, query, padding, padding)
                torch.testing.assert_close(actual, torch.tensor([result]))

    def test_product_readout_direct_gradient_and_padding(self):
        model = MolBridge(2, hidden_dim=2, num_heads=1, cross_attention_readout="product")
        attention = model.cross_attention
        # 令 Q、K 为零，使注意力输出与查询无关，单独检查乘法传给查询的梯度。
        with torch.no_grad():
            attention.in_proj_weight.zero_()
            attention.in_proj_weight[4:].copy_(torch.eye(2))
            attention.in_proj_bias.zero_()
            attention.out_proj.weight.copy_(torch.diag(torch.tensor([2., -1.])))
            attention.out_proj.bias.zero_()
        query = torch.tensor([[[[1., 2.], [3., 1.], [99., 99.]]]], requires_grad=True)
        source = torch.tensor([[[[1., 2.], [3., 4.], [99., 99.]]]], requires_grad=True)
        padding = torch.tensor([[False, False, True]])
        result = model.cross_readout(query, source, padding, padding)
        # 每个查询读到 z = [4, -3]，上游梯度为 [1, 2]。
        torch.testing.assert_close(result, torch.tensor([[16., -9.]]))
        result.backward(torch.tensor([[1., 2.]]))
        torch.testing.assert_close(query.grad, torch.tensor([[[[4., -6.], [4., -6.], [0., 0.]]]]))
        torch.testing.assert_close(source.grad, torch.tensor([[[[4., -3.], [4., -3.], [0., 0.]]]]))

    def test_residual_adds_only_real_queries_and_their_direct_gradient(self):
        baseline = self.make_model(readout="sum").double()
        residual = self.make_model(readout="residual").double()
        query = torch.randn(1, 4, 3, 8, dtype=torch.double, requires_grad=True)
        source = torch.randn(1, 4, 2, 8, dtype=torch.double, requires_grad=True)
        args = (query, source, torch.tensor([[False, False, True]]), torch.tensor([[False, False]]))

        # 两版注意力参数相同，读出之差应恰好是四个尺度的真实查询之和。
        extra = residual.cross_readout(*args) - baseline.cross_readout(*args)
        torch.testing.assert_close(extra, query[:, :, :2].sum(dim=(1, 2)))

        # 残差将上游梯度原样传给每个真实查询，不改变对侧梯度。
        upstream = torch.randn_like(extra)
        query_grad, source_grad = torch.autograd.grad(extra, (query, source), upstream)
        expected = torch.zeros_like(query)
        expected[:, :, :2] = upstream[:, None, None, :]
        torch.testing.assert_close(query_grad, expected)
        torch.testing.assert_close(source_grad, torch.zeros_like(source))

    def test_residual_norm_z_keeps_query_and_normalizes_each_attention_output(self):
        model = self.make_model(readout="residual_norm_z").double()
        query = torch.randn(1, 4, 3, 8, dtype=torch.double, requires_grad=True)
        source = torch.randn(1, 4, 2, 8, dtype=torch.double)
        padding = torch.tensor([[False, False, True]])
        source_padding = torch.tensor([[False, True]])
        norm = model.attention_norm
        with torch.no_grad():
            norm.weight.copy_(torch.linspace(0.5, 1.5, 8))
            norm.bias.fill_(0.25)

        # 固定输出投影后的 z，隔离经过残差直连回传给 h 的梯度。
        z = torch.randn(1, 12, 8, dtype=torch.double) * 100
        with patch.object(model.cross_attention, "forward", return_value=(z, None)) as attention:
            actual = model.cross_readout(query, source, padding, source_padding)
        args = attention.call_args.kwargs
        torch.testing.assert_close(args["query"], query.flatten(1, 2))
        for name in ("key", "value"):
            torch.testing.assert_close(args[name], source.flatten(1, 2))
        torch.testing.assert_close(args["key_padding_mask"], source_padding.repeat(1, 4))

        # 用未补位的四个尺度独立计算 h + LN(z)，先相加再池化。
        real_z = z.reshape_as(query)[:, :, :2]
        normalized = F.layer_norm(real_z, (8,), norm.weight, norm.bias)
        torch.testing.assert_close(actual, (query[:, :, :2] + normalized).sum((1, 2)))
        upstream = torch.randn_like(actual)
        actual.backward(upstream)
        expected = torch.zeros_like(query)
        expected[:, :, :2] = upstream[:, None, None, :]
        torch.testing.assert_close(query.grad, expected)

    def test_grouped_readout_matches_16_scale_pairs_and_gradients(self):
        """逐组计算 4×4 次注意力，检查均值、归一化、残差顺序及梯度。"""
        model = self.make_model("grouped", "residual_norm_z").double()
        query = torch.randn(1, 4, 3, 8, dtype=torch.double, requires_grad=True)
        source = torch.randn(1, 4, 5, 8, dtype=torch.double, requires_grad=True)
        actual = model.cross_readout(
            query, source, torch.tensor([[False, False, True]]),
            torch.tensor([[False, False, False, True, True]]),
        )

        # 参照计算直接去掉补位，分别处理本侧每个尺度的查询。
        outputs = []
        for s in range(4):
            h = query[:, s, :2]
            messages = []
            for t in range(4):
                atoms = source[:, t, :3]
                z, _ = model.cross_attention(h, atoms, atoms, need_weights=True)
                messages.append(z)
            outputs.append(h + model.attention_norm(torch.stack(messages).mean(dim=0)))
        expected = torch.stack(outputs, dim=1).sum(dim=(1, 2))
        torch.testing.assert_close(actual, expected)

        upstream = torch.randn_like(actual)
        inputs = (query, source, *model.cross_attention.parameters(), *model.attention_norm.parameters())
        torch.testing.assert_close(
            torch.autograd.grad(actual, inputs, upstream),
            torch.autograd.grad(expected, inputs, upstream),
        )

    def test_mixed_batch_padding_does_not_change_prediction(self):
        alone = DrugPairBatch.from_pairs([(self.drug_a, self.drug_b)])
        mixed = DrugPairBatch.from_pairs([
            (self.drug_a, self.drug_b), (molecule_graph("CCCCCO"), molecule_graph("CCCC")),
        ])
        for mode, readout in product(SCALE_MODES, READOUTS):
            with self.subTest(mode=mode, readout=readout), torch.inference_mode():
                model = self.make_model(mode, readout).eval()
                torch.testing.assert_close(model(alone), model(mixed)[:1], atol=1e-6, rtol=1e-5)

    def test_bidirectional_outputs_are_concatenated_in_drug_order(self):
        model = self.make_model().eval()
        drug_pair = DrugPairBatch.from_pairs([(self.drug_a, self.drug_b)])
        reverse_pair = DrugPairBatch.from_pairs([(self.drug_b, self.drug_a)])
        classifier_inputs = []
        hook = model.classifier.register_forward_pre_hook(
            lambda _, inputs: classifier_inputs.append(inputs[0].clone()),
        )
        self.addCleanup(hook.remove)
        with torch.inference_mode():
            model(drug_pair)
            model(reverse_pair)
        left, right = classifier_inputs[0].chunk(2, dim=-1)
        reverse_left, reverse_right = classifier_inputs[1].chunk(2, dim=-1)
        self.assertFalse(torch.equal(left, right))
        torch.testing.assert_close(left, reverse_right)
        torch.testing.assert_close(right, reverse_left)

    def test_single_pair_gradients_and_identical_initialization(self):
        batch, labels = collate_pairs([(self.drug_a, self.drug_b, 2)])
        baseline = self.make_model().state_dict()
        for mode, readout in product(SCALE_MODES, READOUTS):
            with self.subTest(mode=mode, readout=readout):
                model = self.make_model(mode, readout)
                expected = baseline.copy()
                if readout == "residual_norm_z":
                    expected["attention_norm.weight"] = torch.ones(8)
                    expected["attention_norm.bias"] = torch.zeros(8)
                torch.testing.assert_close(model.state_dict(), expected, rtol=0, atol=0)
                scores = model(batch)
                self.assertEqual(scores.shape, (1, 3))
                batch_loss(scores, labels).backward()
                qkv = model.cross_attention.in_proj_weight.grad.chunk(3, dim=0)
                grads = [*qkv, model.atom_encoder[0].weight.grad, model.classifier[0].weight.grad]
                grads.extend(block.ffn[0].weight.grad for block in model.blocks)
                if readout == "residual_norm_z":
                    grads.extend((model.attention_norm.weight.grad, model.attention_norm.bias.grad))
                for grad in grads:
                    self.assertTrue(torch.isfinite(grad).all())
                    self.assertGreater(grad.abs().sum().item(), 0)

    def test_invalid_scale_matching_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "cross_attention_scales"):
            self.make_model("other")

    def test_invalid_readout_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "cross_attention_readout"):
            self.make_model(readout="other")
