import unittest
import torch
from attention import pool, rotary


class AttentionTests(unittest.TestCase):
    def test_pool_ignores_separators_and_preserves_duplicate_positions(self):
        mass, avg = pool(torch.tensor([.2,.1,.2,.4,.1]), [(1,3),(3,4)])
        torch.testing.assert_close(mass, torch.tensor([.3,.4]))
        torch.testing.assert_close(avg, torch.tensor([.15,.4]))

    def test_rotation_preserves_length_and_first_position(self):
        x = torch.arange(24.).reshape(2,3,4)
        y = rotary(x, torch.tensor([[0.,0.],[1.,2.],[3.,4.]]))
        torch.testing.assert_close(y.norm(dim=-1), x.norm(dim=-1))
        torch.testing.assert_close(y[:,0], x[:,0])
