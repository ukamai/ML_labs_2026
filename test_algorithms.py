import unittest
import numpy as np
from algorithms import KNN, Logistic, Linear, Tree, Forest, Boosting

class TestAlgorithms(unittest.TestCase):
    def setUp(self):
        self.X = np.arange(20,dtype=float).reshape(-1,1)
        self.y = (self.X[:,0]>=10).astype(int)
        self.z = 2*self.X[:,0]+3

    def test_knn(self):
        for task,y in [('classification',self.y),('regression',self.z)]:
            np.testing.assert_array_equal(KNN(task,n_neighbors=1).fit(self.X,y).predict(self.X),y)

    def test_linear(self):
        np.testing.assert_allclose(Linear().fit(self.X,self.z).predict(self.X),self.z,atol=1e-10)

    def test_logistic(self):
        x=(self.X-9.5)/5
        np.testing.assert_array_equal(Logistic(C=100).fit(x,self.y).predict(x),self.y)

    def test_tree(self):
        for task,y in [('classification',self.y),('regression',self.z)]:
            np.testing.assert_allclose(Tree(task).fit(self.X,y).predict(self.X),y)

    def test_forest(self):
        model=Forest('classification',n_estimators=20,max_features=1.).fit(self.X,self.y)
        self.assertGreaterEqual(np.mean(model.predict(self.X)==self.y),.95)
        model=Forest('regression',n_estimators=20,max_features=1.).fit(self.X,self.z)
        self.assertLess(np.mean((model.predict(self.X)-self.z)**2),10)

    def test_boosting(self):
        model=Boosting('classification',n_estimators=20).fit(self.X,self.y)
        np.testing.assert_array_equal(model.predict(self.X),self.y)
        model=Boosting('regression',n_estimators=40).fit(self.X,self.z)
        self.assertLess(np.mean((model.predict(self.X)-self.z)**2),10)

if __name__=='__main__':
    unittest.main()
