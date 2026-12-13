"""
The trained network as plain numpy arrays, so the app runs without TensorFlow.

The network is small (a few dense layers), so numpy computes the same probabilities as
Keras. train.py writes model/aurora_ann.npz next to the Keras file and checks that the
two agree; app.py only loads the .npz.
"""

import numpy as np

ACTIVATIONS = {
    'tanh': np.tanh,
    'relu': lambda x: np.maximum(x, 0),
    'elu': lambda x: np.where(x > 0, x, np.expm1(np.minimum(x, 0))),
    'sigmoid': lambda x: 0.5 * (1 + np.tanh(0.5 * x)),  # the same as 1 / (1 + e^-x), without overflow
}


def save(path, model, scaler):
    """Write the scaler and every Dense layer's weights, bias and activation to one .npz file.
    Dropout layers have no weights and do nothing when predicting, so they are skipped."""
    arrays = {'mean': scaler.mean_, 'scale': scaler.scale_}
    activations = []
    for layer in model.layers:
        weights = layer.get_weights()
        if weights:
            arrays[f'w{len(activations)}'], arrays[f'b{len(activations)}'] = weights
            activations.append(layer.get_config()['activation'])
    np.savez(path, activations=np.array(activations), **arrays)


class Network:
    def __init__(self, path):
        data = np.load(path)
        self.mean, self.scale = data['mean'], data['scale']
        self.activations = [str(a) for a in data['activations']]
        self.layers = [(data[f'w{i}'], data[f'b{i}']) for i in range(len(self.activations))]

    def predict(self, X):
        """The chance of aurora for each row of unscaled inputs (features.model_inputs)."""
        x = ((np.asarray(X, dtype=np.float64) - self.mean) / self.scale).astype(np.float32)  # as Keras gets it
        for (w, b), activation in zip(self.layers, self.activations):
            x = ACTIVATIONS[activation](x @ w + b)
        return x.ravel()
