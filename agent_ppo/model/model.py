#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

Neural network model for Gorge Chase PPO.
已优化：将 Actor 与 Critic 的骨干网络分离，并调整了输出层的正交初始化参数。
"""

import torch
import torch.nn as nn
import numpy as np

from agent_ppo.conf.conf import Config


def make_fc_layer(in_features, out_features, gain=np.sqrt(2)):
    """Create a linear layer with orthogonal initialization.

    创建正交初始化的线性层，支持自定义增益 (gain)。
    """
    fc = nn.Linear(in_features, out_features)
    nn.init.orthogonal_(fc.weight.data, gain=gain)
    nn.init.zeros_(fc.bias.data)
    return fc


class Model(nn.Module):
    """Dual MLP backbones for Actor and Critic.

    分离的 MLP 骨干网络 + Actor/Critic 双头结构。
    """

    def __init__(self, device=None):
        super().__init__()
        self.model_name = "gorge_chase_optimized"
        self.device = device

        input_dim = Config.DIM_OF_OBSERVATION
        hidden_dim = 128
        mid_dim = 64
        action_num = Config.ACTION_NUM
        value_num = Config.VALUE_NUM

        # Actor Backbone / 策略网络骨干
        self.actor_backbone = nn.Sequential(
            make_fc_layer(input_dim, hidden_dim),
            nn.ReLU(),
            make_fc_layer(hidden_dim, mid_dim),
            nn.ReLU(),
        )
        # Actor Head / 策略输出头：使用 0.01 的 gain 鼓励初始阶段的随机探索
        self.actor_head = make_fc_layer(mid_dim, action_num, gain=0.01)

        # Critic Backbone / 价值网络骨干
        self.critic_backbone = nn.Sequential(
            make_fc_layer(input_dim, hidden_dim),
            nn.ReLU(),
            make_fc_layer(hidden_dim, mid_dim),
            nn.ReLU(),
        )
        # Critic Head / 价值输出头：使用 1.0 的标准 gain
        self.critic_head = make_fc_layer(mid_dim, value_num, gain=1.0)

    def forward(self, obs, inference=False):
        """
        前向传播：分别计算策略逻辑值 (logits) 和状态价值 (value)。
        """
        # Actor 分支
        actor_hidden = self.actor_backbone(obs)
        logits = self.actor_head(actor_hidden)

        # Critic 分支
        critic_hidden = self.critic_backbone(obs)
        value = self.critic_head(critic_hidden)

        return logits, value

    def set_train_mode(self):
        self.train()

    def set_eval_mode(self):
        self.eval()