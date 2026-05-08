import time
import itertools
import numpy as np
import pandas as pd

from collections import defaultdict
from scipy.stats import spearmanr

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from sklearn.datasets import fetch_openml

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error

from qiskit import QuantumCircuit
from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
from qiskit.quantum_info import Statevector

from qiskit_aer import AerSimulator

from qiskit_machine_learning.kernels import FidelityQuantumKernel
from qiskit_machine_learning.algorithms.classifiers import QSVC
from qiskit_machine_learning.algorithms.classifiers import VQC

from qiskit_algorithms.optimizers import COBYLA

def load_german_credit(n_features=6):
    """
    German Credit dataset.
    """

    from sklearn.datasets import fetch_openml

    X, y = fetch_openml(
        "credit-g",
        version=1,
        as_frame=True,
        return_X_y=True
    )

    X = pd.get_dummies(X)

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    pca = PCA(n_components=n_features)
    X = pca.fit_transform(X)

    y = (y == "good").astype(int)

    return train_test_split(X, y, test_size=0.2, random_state=42)


def load_adult(n_features=8):

    adult = fetch_openml("adult", version=2, as_frame=True)

    X = pd.get_dummies(adult.data)
    y = (adult.target == ">50K").astype(int)

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    pca = PCA(n_components=n_features)
    X = pca.fit_transform(X)

    return train_test_split(X, y, test_size=0.2, random_state=42)


def load_reduced_mnist(n_features=8, samples=2000):

    mnist = fetch_openml("mnist_784", version=1)

    X = mnist.data[:samples]
    y = mnist.target[:samples].astype(int)

    y = (y == 0).astype(int)

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    pca = PCA(n_components=n_features)
    X = pca.fit_transform(X)

    return train_test_split(X, y, test_size=0.2, random_state=42)

def build_vqc_model(n_qubits):

    feature_map = ZZFeatureMap(
        feature_dimension=n_qubits,
        reps=2
    )

    ansatz = RealAmplitudes(
        num_qubits=n_qubits,
        reps=2
    )

    optimizer = COBYLA(maxiter=30)

    model = VQC(
        feature_map=feature_map,
        ansatz=ansatz,
        optimizer=optimizer,
        sampler=AerSimulator()
    )

    return model


def build_quantum_kernel_model(n_qubits):

    feature_map = ZZFeatureMap(
        feature_dimension=n_qubits,
        reps=2
    )

    kernel = FidelityQuantumKernel(feature_map=feature_map)

    model = QSVC(quantum_kernel=kernel)

    return model


class ClassicalSHAP:

    def __init__(self, model, x_instance):

        self.model = model
        self.x = x_instance
        self.n_features = len(x_instance)

    def value_function(self, coalition):

        x_masked = np.zeros_like(self.x)

        for i in coalition:
            x_masked[i] = self.x[i]

        pred = self.model.predict_proba(
            x_masked.reshape(1, -1)
        )[0][1]

        return pred

    def compute(self):

        shap = np.zeros(self.n_features)

        for i in range(self.n_features):

            contribs = []

            for r in range(self.n_features):

                for S in itertools.combinations(
                    [j for j in range(self.n_features) if j != i],
                    r
                ):

                    S = set(S)

                    v1 = self.value_function(S.union({i}))
                    v0 = self.value_function(S)

                    contribs.append(v1 - v0)

            shap[i] = np.mean(contribs)

        return shap


class OriginalQSHAP:

    def __init__(self, model, x_instance):

        self.model = model
        self.x = x_instance
        self.n_features = len(x_instance)

    def evaluate(self, coalition):

        x_masked = np.zeros_like(self.x)

        for i in coalition:
            x_masked[i] = self.x[i]

        pred = self.model.predict_proba(
            x_masked.reshape(1, -1)
        )[0][1]

        return pred

    def compute(self, n_samples=200):

        shap = np.zeros(self.n_features)

        for i in range(self.n_features):

            contribs = []

            for _ in range(n_samples):

                S = np.random.choice(
                    [j for j in range(self.n_features) if j != i],
                    size=np.random.randint(0, self.n_features),
                    replace=False
                )

                S = set(S)

                v1 = self.evaluate(S.union({i}))
                v0 = self.evaluate(S)

                contribs.append(v1 - v0)

            shap[i] = np.mean(contribs)

        return shap



class SampleEfficientQSHAP:

    def __init__(
        self,
        model,
        x_instance,
        epsilon=0.02,
        delta=0.05
    ):

        self.model = model
        self.x = x_instance

        self.n_features = len(x_instance)

        self.epsilon = epsilon
        self.delta = delta

    def evaluate(self, coalition):

        x_masked = np.zeros_like(self.x)

        for i in coalition:
            x_masked[i] = self.x[i]

        pred = self.model.predict_proba(
            x_masked.reshape(1, -1)
        )[0][1]

        return pred

    def confidence_width(self, samples):

        if len(samples) < 2:
            return np.inf

        samples = np.array(samples)

        var = np.var(samples)

        n = len(samples)

        width = np.sqrt(
            (2 * var * np.log(1 / self.delta)) / n
        )

        return width

    def compute(self):

        shap = np.zeros(self.n_features)

        ci_widths = np.zeros(self.n_features)

        total_samples = 0

        for i in range(self.n_features):

            strata = defaultdict(list)

            converged = False

            while not converged:

                for k in range(self.n_features):

                    S = np.random.choice(
                        [j for j in range(self.n_features) if j != i],
                        size=min(k, self.n_features - 1),
                        replace=False
                    )

                    S = set(S)

                    # Antithetic pair
                    Sa = set(range(self.n_features)) - S - {i}

                    v1 = self.evaluate(S.union({i}))
                    v0 = self.evaluate(S)

                    va1 = self.evaluate(Sa.union({i}))
                    va0 = self.evaluate(Sa)

                    delta1 = v1 - v0
                    delta2 = va1 - va0

                    delta_avg = (delta1 + delta2) / 2

                    strata[k].append(delta_avg)

                    total_samples += 1

                widths = []

                means = []

                for k in range(self.n_features):

                    vals = strata[k]

                    means.append(np.mean(vals))

                    widths.append(
                        self.confidence_width(vals)
                    )

                if np.mean(widths) < self.epsilon:
                    converged = True

            shap[i] = np.mean(means)

            ci_widths[i] = np.mean(widths)

        return shap, ci_widths, total_samples



def evaluate_metrics(true_vals, pred_vals):

    mse = mean_squared_error(true_vals, pred_vals)

    mae = mean_absolute_error(true_vals, pred_vals)

    rank_corr = spearmanr(
        true_vals,
        pred_vals
    ).correlation

    return {
        "MSE": mse,
        "MAE": mae,
        "RankCorrelation": rank_corr
    }


def run_experiment(dataset_name="german"):

    print("=" * 60)
    print(f"Running Dataset: {dataset_name}")
    print("=" * 60)

    if dataset_name == "german":
        X_train, X_test, y_train, y_test = load_german_credit()

    elif dataset_name == "adult":
        X_train, X_test, y_train, y_test = load_adult()

    else:
        X_train, X_test, y_train, y_test = load_reduced_mnist()

    n_features = X_train.shape[1]


    classical_model = LogisticRegression(max_iter=1000)

    classical_model.fit(X_train, y_train)

    x_instance = X_test[0]


    start = time.time()

    classical_shap = ClassicalSHAP(
        classical_model,
        x_instance
    )

    true_shap = classical_shap.compute()

    runtime_classical = time.time() - start

    print("\nClassical SHAP Done")

    start = time.time()

    qshap = OriginalQSHAP(
        classical_model,
        x_instance
    )

    qshap_vals = qshap.compute()

    runtime_qshap = time.time() - start

    metrics_qshap = evaluate_metrics(
        true_shap,
        qshap_vals
    )

    start = time.time()

    proposed = SampleEfficientQSHAP(
        classical_model,
        x_instance
    )

    proposed_vals, ci_widths, total_samples = proposed.compute()

    runtime_proposed = time.time() - start

    metrics_proposed = evaluate_metrics(
        true_shap,
        proposed_vals
    )

    print("\n================ RESULTS ================")

    print("\nOriginal QSHAP")
    print(metrics_qshap)
    print("Runtime:", runtime_qshap)

    print("\nSample-Efficient QSHAP")
    print(metrics_proposed)
    print("Runtime:", runtime_proposed)

    print("\nConfidence Interval Width:")
    print(np.mean(ci_widths))

    print("\nTotal Samples:")
    print(total_samples)

    reduction = (
        1 - (total_samples / 5000)
    ) * 100

    print("\nEstimated Budget Reduction:")
    print(f"{reduction:.2f}%")

    return {
        "classical": true_shap,
        "original": qshap_vals,
        "proposed": proposed_vals,
        "ci_widths": ci_widths
    }


if __name__ == "__main__":

    german_results = run_experiment("german")

    adult_results = run_experiment("adult")

    mnist_results = run_experiment("mnist")
