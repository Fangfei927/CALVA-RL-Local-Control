from pathlib import Path

# Prepare to save the new network definition files
import sonnet as snt
import tensorflow as tf
import numpy as np
from acme.tf import networks
import tree

class DilatedConvBlock(snt.Module):
    def __init__(self, dilation_rate, name=None):
        super().__init__(name=name)
        self.dilation = dilation_rate
        self.conv = tf.keras.layers.Conv1D(
            filters=32,
            kernel_size=3,
            dilation_rate=self.dilation,
            padding='same',
            activation='relu'
        )

    def __call__(self, x):
        return self.conv(x)


class SquidwardPolicyNetwork(snt.Module):
    def __init__(self, num_dimensions, name="SquidwardPolicyNetwork"):
        super().__init__(name=name)
        self._conv = snt.Sequential([
            DilatedConvBlock(1),
            DilatedConvBlock(2),
            DilatedConvBlock(4),
            DilatedConvBlock(8),
            DilatedConvBlock(16),
            DilatedConvBlock(32),
            DilatedConvBlock(64),
            DilatedConvBlock(128),
            snt.Flatten()
        ])


        self._mlp = snt.Sequential([
            snt.LayerNorm(axis=-1, create_scale=True, create_offset=True),
            snt.nets.MLP([256, 256, 128], activate_final=True),
            networks.MultivariateNormalDiagHead(
                num_dimensions,
                tanh_mean=True,
                init_scale=0.3,
                fixed_scale=True,
                use_tfd_independent=True
            )
        ])

    def __call__(self, observations):
        x = tree.map_structure(lambda y: tf.cast(y, tf.float32), observations)
        x = tf.concat(tf.nest.flatten(x), axis=-1)
        x = tf.reshape(x, [tf.shape(x)[0], 256, -1])  # assumes N=256
        x = self._conv(x)
        return self._mlp(x)


import sonnet as snt
import tensorflow as tf
from acme.tf import networks
from acme.tf import utils as tf2_utils
import tree

class SquidwardCriticNetwork(snt.Module):
    def __init__(self, action_spec, vmin=-150., vmax=150., num_atoms=51, name="SquidwardCriticNetwork"):
        super().__init__(name=name)
        self._encoder = snt.nets.MLP([128, 256, 512], activate_final=True)
        self._lstm = snt.LSTM(hidden_size=512)
        self._decoder = snt.nets.MLP([512, 512, 256], activate_final=True)
        self._critic_net = networks.CriticMultiplexer(
            critic_network=snt.Sequential([self._decoder]),
            action_network=networks.ClipToSpec(action_spec)
        )
        self._head = networks.DiscreteValuedHead(vmin, vmax, num_atoms)

    def __call__(self, observations, actions):
        x = tree.map_structure(lambda y: tf.cast(y, tf.float32), observations)
        x = tf.concat(tf.nest.flatten(x), axis=-1)
        x = tf.reshape(x, [tf.shape(x)[0], -1])  # Flatten sequence
        x = self._encoder(x)
        x, _ = self._lstm(x, self._lstm.initial_state(batch_size=tf.shape(x)[0]))
        x = self._critic_net(x, actions)
        return self._head(x)



