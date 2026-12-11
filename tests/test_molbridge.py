"""验证两种跨药传播的原子组装、数值和传播路径。"""

import math
import unittest
from unittest.mock import patch

import torch

from method.data import DrugPairBatch, collate_pairs, molecule_graph
from method.model import MolBridge, assemble_drugs
from method.train import batch_loss


class MolBridgeTests(unittest.TestCase):
    def setUp(self):
        self.args = dict(num_classes=3, hidden_dim=8, ffn_dim=16, classifier_dim=8, dropout=0.0)
        self.pair = (molecule_graph("CO"), molecule_graph("N"), 2)

    def model(self, mode):
        torch.manual_seed(19)
        return MolBridge(**self.args, cross_propagation=mode)

    def test_two_drug_batches_keep_full_graphs_and_weights(self):
        short = molecule_graph("N")
        long = molecule_graph("C" * 60)
        weighted = long._replace(bonds=long.bonds * torch.arange(1, 61)[:, None])
        samples = [(weighted, short, 0), (short, weighted, 1), self.pair]
        batch, labels = collate_pairs(samples)
        self.assertEqual(labels.tolist(), [0, 1, 2])
        for side, drug in enumerate(assemble_drugs(batch)):
            self.assertEqual(drug.features.shape, (3, 60, 75))
            torch.testing.assert_close(drug.real_indices, (~drug.padding_mask).flatten().nonzero(as_tuple=True)[0])
            for index, sample in enumerate(samples):
                graph = sample[side]
                padding = 60 - len(graph.features)
                torch.testing.assert_close(drug.features[index], torch.nn.functional.pad(graph.features, (0, 0, 0, padding)))
                torch.testing.assert_close(drug.bonds[index], torch.nn.functional.pad(graph.bonds, (0, padding, 0, padding)))
                torch.testing.assert_close(drug.padding_mask[index], torch.arange(60) >= len(graph.features))

    def test_padding_and_drug_order_leave_scores_equal(self):
        other = (molecule_graph("CCCO"), molecule_graph("CN"), 0)
        alone, _ = collate_pairs([self.pair])
        mixed, _ = collate_pairs([self.pair, other])
        swapped = DrugPairBatch.from_pairs([(self.pair[1], self.pair[0])])
        for mode in ("independent", "joint"):
            with self.subTest(mode=mode), torch.inference_mode():
                model = self.model(mode).eval()
                expected = model(alone)
                torch.testing.assert_close(expected, model(mixed)[:1])
                torch.testing.assert_close(expected, model(swapped))

    def test_cross_attention_matches_a_hand_calculation(self):
        model = MolBridge(2, hidden_dim=2, num_layers=1)
        with torch.no_grad():
            for projection in (model.query, model.key):
                projection.weight.copy_(torch.eye(2))
                projection.bias.zero_()
        receivers = torch.tensor([[[1., 0.], [0., 1.]], [[1., 0.], [0., 1.]]])
        senders = torch.tensor([[[1., 0.], [0., 2.], [1024., 1024.]],
                                [[1., 0.], [0., 2.], [1024., 1024.]]])
        padding = torch.tensor([[False, False, True], [True, True, True]])
        actual = model.cross_messages(receivers, senders, padding)
        w1 = math.exp(1 / math.sqrt(2))
        w2 = math.exp(2 / math.sqrt(2))
        expected = torch.tensor([[[w1 / (w1 + 1), 2 / (w1 + 1)], [1 / (1 + w2), 2 * w2 / (1 + w2)]],
                                 [[0., 0.], [0., 0.]]])
        torch.testing.assert_close(actual, expected)

    def test_matched_initialization_and_sender_states_by_round(self):
        independent = self.model("independent").eval()
        joint = self.model("joint").eval()
        self.assertEqual(independent.state_dict().keys(), joint.state_dict().keys())
        for name, value in independent.state_dict().items():
            torch.testing.assert_close(value, joint.state_dict()[name], rtol=0, atol=0)

        batch, _ = collate_pairs([self.pair, (molecule_graph("CCC"), molecule_graph("CN"), 0)])
        left, right = assemble_drugs(batch)
        with torch.inference_mode():
            left_input = joint.atom_encoder(left.features)
            right_input = joint.atom_encoder(right.features)
            left_bond_only = joint.blocks[0](left_input, left.bonds @ left_input, left.real_indices)
            right_bond_only = joint.blocks[0](right_input, right.bonds @ right_input, right.real_indices)
            left_joined = joint.blocks[0](
                left_input, left.bonds @ left_input + joint.cross_messages(left_input, right_input, right.padding_mask),
                left.real_indices,
            )
            right_joined = joint.blocks[0](
                right_input, right.bonds @ right_input + joint.cross_messages(right_input, left_input, left.padding_mask),
                right.real_indices,
            )
            with patch.object(independent, "cross_messages", wraps=independent.cross_messages) as one_way:
                independent(batch)
            with patch.object(joint, "cross_messages", wraps=joint.cross_messages) as two_way:
                joint(batch)
        self.assertEqual(one_way.call_count, 6)
        self.assertEqual(two_way.call_count, 6)

        # 独立版先跑完整的左分支，再跑右分支。联合版每轮读取两边的轮初状态。
        for independent_index, joint_index in ((0, 0), (3, 1)):
            for a, b in zip(one_way.call_args_list[independent_index].args,
                            two_way.call_args_list[joint_index].args, strict=True):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
        torch.testing.assert_close(one_way.call_args_list[1].args[1], right_bond_only)
        torch.testing.assert_close(one_way.call_args_list[4].args[1], left_bond_only)
        torch.testing.assert_close(two_way.call_args_list[1].args[1], left_input)
        torch.testing.assert_close(two_way.call_args_list[2].args[0], left_joined)
        torch.testing.assert_close(two_way.call_args_list[2].args[1], right_joined)
        torch.testing.assert_close(two_way.call_args_list[3].args[1], left_joined)

        # 把模型缩到一轮后，两种模式的实际预测完全一致。
        independent.blocks = independent.blocks[:1]
        joint.blocks = joint.blocks[:1]
        with torch.inference_mode():
            torch.testing.assert_close(independent(batch), joint(batch), rtol=0, atol=0)

    def test_two_hop_return_requires_joint_states(self):
        batch = DrugPairBatch.from_pairs([(molecule_graph("C.C"), molecule_graph("N"))])
        left, right = assemble_drugs(batch)
        model = self.model("independent").eval()
        model.blocks = model.blocks[:2]
        with torch.inference_mode():
            torch.manual_seed(42)
            left_atoms = torch.randn(1, 2, 8)
            right_atoms = torch.randn(1, 1, 8)
            changed = left_atoms.clone()
            changed[0, 0, 0] += 5
            pure_right = model._bond_states(right, right_atoms)
            independent = model._directed_readout(left, left_atoms, right, pure_right)
            independent_changed = model._directed_readout(left, changed, right, pure_right)
            joint, _ = model._joint_readout(left, left_atoms, right, right_atoms)
            joint_changed, _ = model._joint_readout(left, changed, right, right_atoms)
        torch.testing.assert_close(independent[:, 1], independent_changed[:, 1], rtol=0, atol=0)
        self.assertGreater((joint[:, 1] - joint_changed[:, 1]).abs().max().item(), 1e-4)

    def test_both_modes_support_gradients_and_single_pair_training(self):
        batch, labels = collate_pairs([self.pair])
        for mode in ("independent", "joint"):
            with self.subTest(mode=mode):
                model = self.model(mode)
                scores = model(batch)
                self.assertEqual(scores.shape, (1, 3))
                batch_loss(scores, labels).backward()
                for weight in (model.atom_encoder[0].weight, model.query.weight, model.key.weight,
                               *(block.ffn[0].weight for block in model.blocks), model.classifier[-1].weight):
                    self.assertIsNotNone(weight.grad)
                    self.assertTrue(torch.isfinite(weight.grad).all())
                    self.assertGreater(weight.grad.abs().sum().item(), 0)

    def test_invalid_propagation_mode_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "cross_propagation"):
            MolBridge(**self.args, cross_propagation="other")
