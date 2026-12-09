"""Complete reference architectures; dataset adapters do not shrink the models."""
import math

import torch
from torch import nn

# The author's classification model retains attention, BatchNorm, and the flattened head.
from .upstream.ts_transformer import TSTransformerEncoderClassiregressor


class CircEWSLSTM(nn.Module):
    """circEWS: dynamic LSTM, static projection, joint nonlinear layer, binary output.

    Source: ratschlab/circEWS, lstm/model/{single_process_lstm,utils}.py.
    Dynamic/static widths remain configurable because this dataset has different inputs.
    """
    def __init__(self, features, dynamic_features, settings, observation_features=True):
        super().__init__()
        self.dynamic_features = dynamic_features
        self.observation_features = observation_features
        self.encoder = nn.LSTM(dynamic_features * (3 if observation_features else 1),
                               settings['hidden_dynamic'], batch_first=True)
        self.static = nn.Linear(features - dynamic_features, settings['hidden_static'])
        self.joint = nn.Linear(settings['hidden_dynamic'] + settings['hidden_static'], settings['hidden_joint'])
        self.output = nn.Linear(settings['hidden_joint'], 1)
        self.dropout = nn.Dropout(settings['dropout'])
        # TensorFlow's reference LSTMCell adds a forget bias of one.
        for name, value in self.encoder.named_parameters():
            if 'weight' in name:
                nn.init.xavier_uniform_(value)
            else:
                nn.init.zeros_(value)
        with torch.no_grad():
            hidden = settings['hidden_dynamic']
            self.encoder.bias_ih_l0[hidden:2*hidden].fill_(1.)
        for layer in [self.static, self.joint, self.output]:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, values, masks, deltas, lengths):
        dynamic = values[..., :self.dynamic_features]
        if self.observation_features:
            dynamic = torch.cat([dynamic, masks[..., :self.dynamic_features],
                                 torch.log1p(deltas[..., :self.dynamic_features])], -1)
        # All padded samples are after the selected endpoint; selecting lengths-1
        # gives the same valid endpoint as packing, while preserving cuDNN batching.
        encoded, _ = self.encoder(self.dropout(dynamic))
        hidden = encoded[torch.arange(len(values), device=values.device), lengths - 1]
        static = torch.tanh(self.static(self.dropout(values[:, 0, self.dynamic_features:])))
        joint = torch.tanh(self.joint(self.dropout(torch.cat([hidden, static], -1))))
        return self.output(self.dropout(joint)).squeeze(-1)


class GRUD(nn.Module):
    """GRU-D equations (4)-(6) and gated updates from Che et al., arXiv:1606.01865.

    The reset gate is applied BEFORE the recurrent matrix multiplication. A stock
    PyTorch GRUCell applies it afterwards and is not an exact substitute. Input
    decay is diagonal; hidden decay is dense; the observed training mean is zero
    after normalization. The paper's tanh candidate and decayed carry are retained.
    """
    def __init__(self, features, settings):
        super().__init__()
        self.hidden = settings['hidden']
        self.features = features
        self.dropout = settings['dropout']
        self.recurrent_dropout = settings['recurrent_dropout']
        self.decay_x_weight = nn.Parameter(torch.empty(features))
        self.decay_x_bias = nn.Parameter(torch.zeros(features))
        self.decay_h = nn.Linear(features, self.hidden)
        self.input_kernel = nn.Parameter(torch.empty(features, 3 * self.hidden))
        self.mask_kernel = nn.Parameter(torch.empty(features, 3 * self.hidden))
        self.recurrent_kernel = nn.Parameter(torch.empty(self.hidden, 3 * self.hidden))
        self.bias = nn.Parameter(torch.zeros(3 * self.hidden))
        self.output = nn.Linear(self.hidden, 1)
        nn.init.uniform_(self.decay_x_weight, -1/math.sqrt(features), 1/math.sqrt(features))
        nn.init.xavier_uniform_(self.decay_h.weight)
        nn.init.zeros_(self.decay_h.bias)
        nn.init.xavier_uniform_(self.input_kernel)
        nn.init.xavier_uniform_(self.mask_kernel)
        nn.init.orthogonal_(self.recurrent_kernel)
        nn.init.xavier_uniform_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def _dropout_masks(self, reference, width, rate):
        # Variational dropout reuses one mask per gate across all time steps.
        masks = reference.new_ones(3, len(reference), width)
        return nn.functional.dropout(masks, rate, training=self.training)

    def forward(self, values, masks, deltas, lengths):
        hidden = values.new_zeros(len(values), self.hidden)
        last = values.new_zeros(len(values), self.features)
        dx = self._dropout_masks(values, self.features, self.dropout)
        dm = self._dropout_masks(values, self.features, self.dropout)
        dh = self._dropout_masks(values, self.hidden, self.recurrent_dropout)
        wx = self.input_kernel.split(self.hidden, -1)
        wm = self.mask_kernel.split(self.hidden, -1)
        uh = self.recurrent_kernel.split(self.hidden, -1)
        biases = self.bias.split(self.hidden)
        for step in range(values.shape[1]):
            mask, delta = masks[:, step], deltas[:, step]
            gx = torch.exp(-torch.relu(delta * self.decay_x_weight + self.decay_x_bias))
            gh = torch.exp(-torch.relu(self.decay_h(delta)))
            value = mask * values[:, step] + (1-mask) * gx * last
            previous = hidden * gh
            z = torch.sigmoid((value*dx[0]) @ wx[0] + (previous*dh[0]) @ uh[0] + (mask*dm[0]) @ wm[0] + biases[0])
            r = torch.sigmoid((value*dx[1]) @ wx[1] + (previous*dh[1]) @ uh[1] + (mask*dm[1]) @ wm[1] + biases[1])
            candidate = torch.tanh((value*dx[2]) @ wx[2] + (r*previous*dh[2]) @ uh[2] + (mask*dm[2]) @ wm[2] + biases[2])
            updated = (1-z)*previous + z*candidate
            valid = (step < lengths).unsqueeze(-1)
            hidden = torch.where(valid, updated, hidden)
            last = torch.where(valid, mask*values[:, step] + (1-mask)*last, last)
        return self.output(nn.functional.dropout(hidden, self.dropout, self.training)).squeeze(-1)


class TimeSeriesTransformer(nn.Module):
    """Use the pinned original Zerveas et al. classifier without architectural edits."""
    def __init__(self, features, steps, settings, observation_features=True):
        super().__init__()
        self.observation_features = observation_features
        self.model = TSTransformerEncoderClassiregressor(
            features * (3 if observation_features else 1), steps,
            settings['d_model'], settings['heads'], settings['layers'], settings['feedforward'],
            num_classes=2, dropout=settings['dropout'], pos_encoding=settings['position'],
            activation='gelu', norm='BatchNorm')

    def forward(self, values, masks, deltas, lengths):
        inputs = torch.cat([values, masks, torch.log1p(deltas.clamp_min(0))], -1) if self.observation_features else values
        valid = torch.arange(values.shape[1], device=values.device)[None, :] < lengths[:, None]
        logits = self.model(inputs, valid)
        # Two-class softmax and sigmoid(logit_1 - logit_0) are exactly equivalent.
        return logits[:, 1] - logits[:, 0]


def make_neural_model(kind, data, config):
    """Construct a complete reference model with this dataset's input dimensions."""
    settings = config['prediction']['training'][kind]
    if kind == 'grud':
        return GRUD(len(data.feature_names), settings)
    if kind == 'lstm':
        return CircEWSLSTM(len(data.feature_names), len(config['prediction']['features']), settings,
                           config['prediction']['include_observation_features'])
    if kind == 'transformer':
        return TimeSeriesTransformer(len(data.feature_names), data.values.shape[1], settings,
                                     config['prediction']['include_observation_features'])
    raise ValueError(f'Unknown neural model: {kind}')
