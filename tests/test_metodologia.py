"""Testes unitários independentes da base real: python -m unittest discover -s tests."""
import unittest
import numpy as np
import pandas as pd
from src.metodologia import FEATURES, limpar, dividir, limiar_capacidade, avaliar, wilson

class TesteMetodologia(unittest.TestCase):
    def test_limiar_com_empates(self):
        p=np.array([.9,.8,.8,.2])
        limiar=limiar_capacidade(p,.5)
        self.assertEqual(int((p>=limiar).sum()),1)
    def test_limiar_sem_empates(self):
        p=np.array([.9,.8,.5,.1])
        self.assertEqual(int((p>=limiar_capacidade(p,.5)).sum()),2)
    def test_matriz_confusao(self):
        m=avaliar([0,0,1,1],[.1,.9,.8,.2],.5)
        self.assertEqual((m["tn"],m["fp"],m["fn"],m["tp"]),(1,1,1,1))
    def test_limpeza_e_split(self):
        df=pd.DataFrame({c:[0,0,0,0,0] for c in FEATURES})
        df["Time"]=[0,0,86400,129600,172792]; df["Class"]=[0,0,1,0,1]
        d=limpar(df)
        self.assertEqual(len(d),4)
        a,b,c=dividir(d)
        self.assertEqual((len(a),len(b),len(c)),(1,1,2))
        self.assertLess(a.Time.max(),b.Time.min())
        self.assertLess(b.Time.max(),c.Time.min())
    def test_wilson(self):
        lo,hi=wilson(5,10)
        self.assertLess(lo,.5);self.assertGreater(hi,.5)

if __name__=="__main__":
    unittest.main()
