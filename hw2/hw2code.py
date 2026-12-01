import numpy as np
from collections import Counter
from sklearn.base import BaseEstimator, ClassifierMixin


def find_best_split(feature_vector, target_vector):
    """
    Векторизованная реализация поиска лучшего сплита по критерию Джини.
    """
    sort_idx = np.argsort(feature_vector)
    X_sorted = feature_vector[sort_idx]
    y_sorted = target_vector[sort_idx]

    mask = X_sorted[:-1] < X_sorted[1:]

    if not np.any(mask):
        return np.array([]), np.array([]), None, -np.inf

    thresholds = (X_sorted[:-1] + X_sorted[1:]) / 2
    thresholds = thresholds[mask]

    N = len(y_sorted)

    cum_ones = np.cumsum(y_sorted)
    cum_zeros = np.cumsum(1 - y_sorted) 

    N_l = np.arange(1, N)
    N_r = N - N_l

    O_l = cum_ones[:-1]
    Z_l = cum_zeros[:-1]
    O_r = cum_ones[-1] - O_l
    Z_r = cum_zeros[-1] - Z_l

    H_l = 1 - (O_l / N_l)**2 - (Z_l / N_l)**2
    H_r = 1 - (O_r / N_r)**2 - (Z_r / N_r)**2

    Q = - (N_l / N) * H_l - (N_r / N) * H_r

    ginis = Q[mask]

    best_idx = np.argmax(ginis)
    threshold_best = thresholds[best_idx]
    gini_best = ginis[best_idx]

    return thresholds, ginis, threshold_best, gini_best


class DecisionTree(BaseEstimator, ClassifierMixin):
    def __init__(self, feature_types, max_depth=None, min_samples_split=None,
                 min_samples_leaf=None):
        if np.any(list(map(lambda x: x != "real" and x != "categorical",
                           feature_types))):
            raise ValueError("There is unknown feature type")

        self._tree = {}

        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        if len(np.unique(sub_y)) == 1:
            node["type"] = "terminal"
            node["class"] = sub_y[0]
            return

        if self.max_depth is not None and depth >= self.max_depth:
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        if self.min_samples_split is not None and len(sub_y) < self.min_samples_split:
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        feature_best, threshold_best, gini_best, split = None, None, None, None

        for feature in range(sub_X.shape[1]): 
            feature_type = self.feature_types[feature]
            categories_map = {}

            if feature_type == "real":
                feature_vector = sub_X[:, feature]
            elif feature_type == "categorical":
                counts = Counter(sub_X[:, feature])
                clicks = Counter(sub_X[sub_y == 1, feature])
                ratio = {}
                for key, current_count in counts.items():
                    current_click = clicks.get(key, 0)
                    ratio[key] = current_click / current_count

                sorted_categories = [k for k, v in sorted(ratio.items(),
                                                          key=lambda x: x[1])]
                categories_map = dict(zip(sorted_categories,
                                          list(range(len(sorted_categories)))))

                feature_vector = np.array(list(map(lambda x: categories_map[x],
                                                   sub_X[:, feature])))
            else:
                raise ValueError

            if len(np.unique(feature_vector)) == 1:
                continue

            _, _, threshold, gini = find_best_split(feature_vector, sub_y)

            if threshold is None:
                continue

            split_mask = feature_vector < threshold
            if self.min_samples_leaf is not None:
                left_size = np.sum(split_mask)
                right_size = np.sum(~split_mask)
                if left_size < self.min_samples_leaf or right_size < self.min_samples_leaf:
                    continue

            if gini_best is None or gini > gini_best:
                feature_best = feature
                gini_best = gini
                split = split_mask

                if feature_type == "real":
                    threshold_best = threshold
                elif feature_type == "categorical":
                    threshold_best = list(map(lambda x: x[0],
                                              filter(lambda x:
                                                     x[1] < threshold,
                                                     categories_map.items())))
                else:
                    raise ValueError

        if feature_best is None:
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0] 
            return

        node["type"] = "nonterminal"
        node["feature_split"] = feature_best

        if self.feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        elif self.feature_types[feature_best] == "categorical":
            node["categories_split"] = threshold_best
        else:
            raise ValueError

        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[split], sub_y[split], node["left_child"], depth + 1)
        self._fit_node(sub_X[np.logical_not(split)],
                       sub_y[np.logical_not(split)],
                       node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        if node["type"] == "terminal":
            return node["class"]

        feature = node["feature_split"]
        feature_type = self.feature_types[feature]

        if feature_type == "real":
            if x[feature] < node["threshold"]:
                return self._predict_node(x, node["left_child"])
            else:
                return self._predict_node(x, node["right_child"])

        elif feature_type == "categorical":
            if x[feature] in node["categories_split"]:
                return self._predict_node(x, node["left_child"])
            else:
                return self._predict_node(x, node["right_child"])

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self._tree = {}
        self._fit_node(X, y, self._tree)

    def predict(self, X):
        predicted = []
        for x in X:
            predicted.append(self._predict_node(x, self._tree))
        return np.array(predicted)
