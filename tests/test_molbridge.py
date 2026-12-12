"""核对单分子多尺度传播、双向注意力和分类读出。"""

import math
import unittest

import torch
import torch.nn.functional as F

from method.data import DrugPairBatch, collate_pairs, molecule_graph
from method.model import MolBridge, assemble_drugs
from method.train import batch_loss


class MolBridgeTests(unittest.TestCase):
    def setUp(self):
        self.args = dict(num_classes=3, hidden_dim=8, ffn_dim=16, num_heads=2,
                         num_layers=3, dropout=0.0, classifier_dim=8)
        self.drug_a = molecule_graph("CCO")
        self.drug_b = molecule_graph("CN")

    def make_model(self, mode="all"):
        torch.manual_seed(19)
        return MolBridge(**self.args, cross_attention_scales=mode)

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

    def test_attention_pool_matches_hand_calculation_for_both_scale_modes(self):
        query = torch.tensor([[[[1., 0.], [99., 99.]], [[1., 0.], [99., 99.]]]])
        source = torch.tensor([[[[1., 0.], [99., 99.]], [[0., 2.], [99., 99.]]]])
        padding = torch.tensor([[False, True]])
        weight = torch.sigmoid(torch.tensor(1 / math.sqrt(2)))
        expected = {"all": torch.stack((2 * weight, 4 * (1 - weight))).unsqueeze(0),
                    "same": torch.tensor([[1., 2.]])}
        for mode in ("all", "same"):
            with self.subTest(mode=mode), torch.no_grad():
                model = MolBridge(2, hidden_dim=2, num_layers=1, num_heads=1, cross_attention_scales=mode)
                attention = model.cross_attention
                attention.in_proj_weight.copy_(torch.eye(2).repeat(3, 1))
                attention.in_proj_bias.zero_()
                attention.out_proj.weight.copy_(torch.eye(2))
                attention.out_proj.bias.zero_()
                actual = model.cross_readout(query, source, padding, padding)
                torch.testing.assert_close(actual, expected[mode])

    def test_mixed_batch_padding_does_not_change_prediction(self):
        alone = DrugPairBatch.from_pairs([(self.drug_a, self.drug_b)])
        mixed = DrugPairBatch.from_pairs([
            (self.drug_a, self.drug_b), (molecule_graph("CCCCCO"), molecule_graph("CCCC")),
        ])
        for mode in ("all", "same"):
            with self.subTest(mode=mode), torch.inference_mode():
                model = self.make_model(mode).eval()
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
        all_scales, same_scale = self.make_model("all"), self.make_model("same")
        for name, value in all_scales.state_dict().items():
            torch.testing.assert_close(value, same_scale.state_dict()[name], rtol=0, atol=0)
        for model in (all_scales, same_scale):
            with self.subTest(mode=model.cross_attention_scales):
                scores = model(batch)
                self.assertEqual(scores.shape, (1, 3))
                batch_loss(scores, labels).backward()
                qkv = model.cross_attention.in_proj_weight.grad.chunk(3, dim=0)
                for grad in (*qkv, model.atom_encoder[0].weight.grad,
                             *(block.ffn[0].weight.grad for block in model.blocks), model.classifier[0].weight.grad):
                    self.assertTrue(torch.isfinite(grad).all())
                    self.assertGreater(grad.abs().sum().item(), 0)

    def test_invalid_scale_matching_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "cross_attention_scales"):
            self.make_model("other")
