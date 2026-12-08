import unittest
import torch
from training import BigramLangModel

class ModelTests(unittest.TestCase):
    def test_generation_beyond_context_window(self):
        torch.manual_seed(42)
        model=BigramLangModel(5,8,4)
        result=model.generate(torch.zeros((1,1),dtype=torch.long),50)
        self.assertEqual(tuple(result.shape),(1,51))
        self.assertTrue(torch.all((result>=0)&(result<5)))
    def test_loss_and_backward(self):
        model=BigramLangModel(5,8,4)
        x=torch.tensor([[0,1,2,3]])
        logits,loss=model(x,x)
        loss.backward()
        self.assertEqual(tuple(logits.shape),(1,4,5))
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(model.token_embedding_table.weight.grad)

if __name__=='__main__': unittest.main()
