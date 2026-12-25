import unittest
import torch
from demo import TinyGPT, train, words, word2idx

class ModelTests(unittest.TestCase):
    def test_causality(self):
        torch.manual_seed(1)
        model = TinyGPT().eval()
        samples = torch.tensor([[0,1,2],[0,1,3]])
        logits,_ = model(samples)
        torch.testing.assert_close(logits[0,:2], logits[1,:2])

    def test_reproducibility(self):
        self.assertEqual(words, sorted(word2idx))
        self.assertEqual(train(4,123,"hello"),train(4,123,"hello"))

if __name__ == "__main__":
    unittest.main()
