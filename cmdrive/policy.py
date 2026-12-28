"""PPO policy whose average action always stays inside the valid range."""
from stable_baselines3.common.policies import ActorCriticPolicy
from torch import nn


class BoundedPolicy(ActorCriticPolicy):
    """The standard MLP policy with a tanh on the mean action.

    Without it, the throttle mean drifts far above 1. Every sample is then clipped to full throttle,
    so braking is never explored or learned (run 2).
    """

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.action_net = nn.Sequential(self.action_net, nn.Tanh())
