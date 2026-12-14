import numpy as np


class KNN:
    def __init__(self, task, n_neighbors=5, weights='uniform', p=2):
        self.task, self.k, self.weights, self.p = task, n_neighbors, weights, p

    def fit(self, X, y):
        self.X, self.y = np.asarray(X, float), np.asarray(y)
        self.classes = np.unique(y)
        return self

    def predict(self, X):
        out = []
        for x in np.asarray(X, float):
            d = np.sum(np.abs(self.X - x) ** self.p, axis=1) ** (1 / self.p)
            ids = np.argsort(d, kind='stable')[:self.k]
            dist = d[ids]
            if self.weights == 'distance':
                w = (dist == 0).astype(float) if np.any(dist == 0) else 1 / dist
            else:
                w = np.ones(len(ids))
            if self.task == 'classification':
                out.append(self.classes[np.argmax([w[self.y[ids] == c].sum() for c in self.classes])])
            else:
                out.append(np.dot(w, self.y[ids]) / w.sum())
        return np.asarray(out)


class Logistic:
    def __init__(self, C=1.0, max_iter=3000):
        self.C, self.max_iter = C, max_iter

    def fit(self, X, y):
        X = np.asarray(X, float)
        A = np.column_stack((X, np.ones(len(X))))
        self.classes, codes = np.unique(y, return_inverse=True)
        Y = np.eye(len(self.classes))[codes]
        W = np.zeros((A.shape[1], Y.shape[1]))
        Z = W.copy()
        t = 1.0
        reg = 1 / (self.C * len(A))
        step = 1 / (0.5 * np.linalg.norm(A, 2)**2 / len(A) + reg)
        for _ in range(self.max_iter):
            scores = A @ Z
            P = np.exp(scores - scores.max(axis=1, keepdims=True))
            P /= P.sum(axis=1, keepdims=True)
            grad = A.T @ (P - Y) / len(A)
            grad[:-1] += reg * Z[:-1]
            new = Z - step * grad
            if np.linalg.norm(new - W) < 1e-8:
                W = new
                break
            next_t = (1 + np.sqrt(1 + 4*t*t)) / 2
            Z = new + (t - 1) / next_t * (new - W)
            W, t = new, next_t
        self.W = W
        return self

    def predict(self, X):
        A = np.column_stack((X, np.ones(len(X))))
        return self.classes[np.argmax(A @ self.W, axis=1)]


class Linear:
    def __init__(self):
        pass

    def fit(self, X, y):
        A = np.column_stack((X, np.ones(len(X))))
        self.W = np.linalg.lstsq(A, y, rcond=None)[0]
        return self

    def predict(self, X):
        return np.column_stack((X, np.ones(len(X)))) @ self.W


class Tree:
    def __init__(self, task, max_depth=None, min_samples_leaf=1, max_features=None, random_state=42):
        self.task, self.max_depth, self.min_leaf = task, max_depth, min_samples_leaf
        self.max_features, self.seed = max_features, random_state

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y)
        self.rng = np.random.default_rng(self.seed)
        if self.task == 'classification':
            self.classes, y = np.unique(y, return_inverse=True)
        self.root = self._grow(X, y, 0)
        return self

    def _grow(self, X, y, depth):
        n, d = X.shape
        if self.task == 'classification':
            counts = np.bincount(y, minlength=len(self.classes))
            value = self.classes[np.argmax(counts)]
            parent = n - np.dot(counts, counts) / n
        else:
            value = float(np.mean(y))
            parent = np.sum((y - value)**2)
        node = {'value': value}
        if n < 2*self.min_leaf or parent < 1e-10 or (self.max_depth is not None and depth >= self.max_depth):
            return node
        count = d if self.max_features is None else (max(1, int(np.sqrt(d))) if self.max_features == 'sqrt' else max(1, int(d*self.max_features)))
        features = self.rng.permutation(d)[:count]
        vals = X[:, features]
        order = np.argsort(vals, axis=0, kind='stable')
        sorted_x = np.take_along_axis(vals, order, axis=0)
        sorted_y = y[order]
        left = np.arange(1, n)[:, None]
        right = n - left
        valid = (sorted_x[:-1] < sorted_x[1:]) & (left >= self.min_leaf) & (right >= self.min_leaf)
        if not valid.any():
            return node
        if self.task == 'classification':
            l2 = np.zeros((n-1, count))
            r2 = np.zeros_like(l2)
            for k in np.flatnonzero(counts):
                c = np.cumsum(sorted_y == k, axis=0)[:-1]
                l2 += c*c
                r2 += (counts[k] - c)**2
            loss = n - l2/left - r2/right
        else:
            centered = sorted_y - value
            sums = np.cumsum(centered, axis=0)[:-1]
            total = centered.sum(axis=0)
            loss = parent - sums**2/left - (total-sums)**2/right
        loss = np.where(valid, loss, np.inf)
        i, j = np.unravel_index(np.argmin(loss), loss.shape)
        if loss[i, j] >= parent - 1e-10:
            return node
        f = features[j]
        threshold = (sorted_x[i, j] + sorted_x[i+1, j]) / 2
        mask = X[:, f] <= threshold
        node.update(feature=f, threshold=threshold, left=self._grow(X[mask], y[mask], depth+1), right=self._grow(X[~mask], y[~mask], depth+1))
        return node

    def leaf(self, x):
        node = self.root
        while 'feature' in node:
            node = node['left'] if x[node['feature']] <= node['threshold'] else node['right']
        return node

    def predict(self, X):
        return np.asarray([self.leaf(x)['value'] for x in X])


class Forest:
    def __init__(self, task, n_estimators=40, max_depth=None, min_samples_leaf=1, max_features=None, random_state=42):
        self.task, self.n, self.depth, self.min_leaf = task, n_estimators, max_depth, min_samples_leaf
        self.max_features, self.seed = max_features, random_state

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        rng = np.random.default_rng(self.seed)
        self.classes = np.unique(y)
        self.trees = []
        for _ in range(self.n):
            ids = rng.integers(0, len(X), len(X))
            tree = Tree(self.task, self.depth, self.min_leaf, self.max_features, int(rng.integers(2**31)))
            self.trees.append(tree.fit(X[ids], y[ids]))
        return self

    def predict(self, X):
        preds = np.array([tree.predict(X) for tree in self.trees])
        if self.task == 'regression':
            return preds.mean(axis=0)
        return self.classes[np.argmax(np.array([(preds == c).sum(axis=0) for c in self.classes]), axis=0)]


class Boosting:
    def __init__(self, task, n_estimators=40, learning_rate=0.1, max_depth=3, min_samples_leaf=1, random_state=42):
        self.task, self.n, self.lr, self.depth, self.min_leaf, self.seed = task, n_estimators, learning_rate, max_depth, min_samples_leaf, random_state

    @staticmethod
    def softmax(F):
        p = np.exp(F - F.max(axis=1, keepdims=True))
        return p / p.sum(axis=1, keepdims=True)

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y)
        self.stages = []
        if self.task == 'regression':
            self.base = float(y.mean())
            F = np.full(len(y), self.base)
            for m in range(self.n):
                tree = Tree('regression', self.depth, self.min_leaf, random_state=self.seed+m).fit(X, y-F)
                F += self.lr * tree.predict(X)
                self.stages.append(tree)
        else:
            self.classes, labels = np.unique(y, return_inverse=True)
            K = len(self.classes)
            Y = np.eye(K)[labels]
            self.base = np.log(Y.mean(axis=0))
            F = np.tile(self.base, (len(X), 1))
            for m in range(self.n):
                P = self.softmax(F)
                stage = []
                for k in range(K):
                    residual = Y[:, k] - P[:, k]
                    tree = Tree('regression', self.depth, self.min_leaf, random_state=self.seed+m*K+k).fit(X, residual)
                    groups = {}
                    for i, x in enumerate(X):
                        node = tree.leaf(x)
                        key = id(node)
                        if key not in groups:
                            groups[key] = [node, []]
                        groups[key][1].append(i)
                    for node, ids in groups.values():
                        den = np.sum(P[ids, k]*(1-P[ids, k]))
                        node['value'] = (K-1)/K * residual[ids].sum()/max(den, 1e-12)
                    F[:, k] += self.lr * tree.predict(X)
                    stage.append(tree)
                self.stages.append(stage)
        return self

    def predict(self, X):
        if self.task == 'regression':
            F = np.full(len(X), self.base)
            for tree in self.stages:
                F += self.lr * tree.predict(X)
            return F
        F = np.tile(self.base, (len(X), 1))
        for stage in self.stages:
            for k, tree in enumerate(stage):
                F[:, k] += self.lr * tree.predict(X)
        return self.classes[np.argmax(F, axis=1)]
