import sonnet as snt
import tensorflow as tf
from acme.tf import networks
import tree

class SpongebobPolicyNetwork(snt.Module):
    def __init__(self, num_dimensions, name="SpongebobPolicyNetwork"):
        super().__init__(name=name)
        self._mlp = snt.Sequential([
            snt.LayerNorm(axis=-1, create_scale=True, create_offset=True),
            snt.nets.MLP([128, 256, 512, 512, 256, 128], activate_final=True),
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
        return self._mlp(x)
