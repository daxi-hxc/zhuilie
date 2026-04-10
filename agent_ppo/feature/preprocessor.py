#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

Feature preprocessor and reward design for Gorge Chase PPO.
已优化：引入了闪现激励、Buff奖励以及防原地踏步逻辑。
"""

import numpy as np

# Map size / 地图尺寸
MAP_SIZE = 128.0
MAX_MONSTER_SPEED = 5.0
MAX_DIST_BUCKET = 5.0
MAX_FLASH_CD = 2000.0
MAX_BUFF_DURATION = 50.0


def _norm(v, v_max, v_min=0.0):
    v = float(np.clip(v, v_min, v_max))
    return (v - v_min) / (v_max - v_min) if (v_max - v_min) > 1e-6 else 0.0


class Preprocessor:
    def __init__(self):
        self.reset()

    def reset(self):
        self.step_no = 0
        self.max_step = 200
        self.last_min_monster_dist_norm = 0.5
        # === 新增：用于计算位移和状态变化的持久变量 ===
        self.last_hero_pos = None  # 上一帧的位置
        self.last_flash_cd = 0.0  # 上一帧的闪现冷却

    def feature_process(self, env_obs, last_action):
        observation = env_obs["observation"]
        frame_state = observation["frame_state"]
        env_info = observation["env_info"]
        map_info = observation["map_info"]
        legal_act_raw = observation["legal_action"]

        self.step_no = observation["step_no"]
        self.max_step = env_info.get("max_step", 200)

        # Hero self features (4D)
        hero = frame_state["heroes"]
        hero_pos = hero["pos"]
        hero_x_norm = _norm(hero_pos["x"], MAP_SIZE)
        hero_z_norm = _norm(hero_pos["z"], MAP_SIZE)

        raw_flash_cd = hero["flash_cooldown"]
        flash_cd_norm = _norm(raw_flash_cd, MAX_FLASH_CD)

        raw_buff_time = hero["buff_remaining_time"]
        buff_remain_norm = _norm(raw_buff_time, MAX_BUFF_DURATION)

        hero_feat = np.array([hero_x_norm, hero_z_norm, flash_cd_norm, buff_remain_norm], dtype=np.float32)

        # Monster features (5D x 2)
        monsters = frame_state.get("monsters", [])
        monster_feats = []
        cur_min_dist_norm = 1.0  # 记录当前最近怪物距离

        for i in range(2):
            if i < len(monsters):
                m = monsters[i]
                is_in_view = float(m.get("is_in_view", 0))
                m_pos = m["pos"]
                if is_in_view:
                    m_x_norm = _norm(m_pos["x"], MAP_SIZE)
                    m_z_norm = _norm(m_pos["z"], MAP_SIZE)
                    m_speed_norm = _norm(m.get("speed", 1), MAX_MONSTER_SPEED)
                    raw_dist = np.sqrt((hero_pos["x"] - m_pos["x"]) ** 2 + (hero_pos["z"] - m_pos["z"]) ** 2)
                    dist_norm = _norm(raw_dist, MAP_SIZE * 1.41)
                    cur_min_dist_norm = min(cur_min_dist_norm, dist_norm)
                else:
                    m_x_norm, m_z_norm, m_speed_norm, dist_norm = 0.0, 0.0, 0.0, 1.0
                monster_feats.append(
                    np.array([is_in_view, m_x_norm, m_z_norm, m_speed_norm, dist_norm], dtype=np.float32))
            else:
                monster_feats.append(np.zeros(5, dtype=np.float32))

        # Local map features (16D)
        map_feat = np.zeros(16, dtype=np.float32)
        if map_info is not None and len(map_info) >= 13:
            center = len(map_info) // 2
            flat_idx = 0
            for row in range(center - 2, center + 2):
                for col in range(center - 2, center + 2):
                    if 0 <= row < len(map_info) and 0 <= col < len(map_info[0]):
                        map_feat[flat_idx] = float(map_info[row][col] != 0)
                    flat_idx += 1

        # Legal action mask (8D)
        legal_action = [1] * 8
        if isinstance(legal_act_raw, list) and legal_act_raw:
            valid_set = {int(a) for a in legal_act_raw if int(a) < 8}
            legal_action = [1 if j in valid_set else 0 for j in range(8)]
        if sum(legal_action) == 0: legal_action = [1] * 8

        # Progress features (2D)
        step_norm = _norm(self.step_no, self.max_step)
        progress_feat = np.array([step_norm, step_norm], dtype=np.float32)

        feature = np.concatenate(
            [hero_feat, monster_feats[0], monster_feats[1], map_feat, np.array(legal_action, dtype=np.float32),
             progress_feat])

        # ==================== 核心优化：奖励设计 ====================

        # 1. 基础生存奖励（微调至0.02，增强对局内的即时反馈）
        reward_val = 0.02

        # 2. 距离塑形：远离怪物奖励，靠近惩罚
        dist_shaping = 0.1 * (cur_min_dist_norm - self.last_min_monster_dist_norm)
        reward_val += dist_shaping

        # 3. 闪现支持逻辑：防止乱闪，仅在危险时鼓励闪现
        flash_reward = 0.0
        if raw_flash_cd > self.last_flash_cd:  # 说明这一帧发动了闪现（CD重置了）
            # 如果闪现时怪物离得很近（<0.2），说明是有效逃生，给大奖
            if cur_min_dist_norm < 0.2:
                flash_reward = 0.5
                # 如果闪现时怪物很远，说明在赶路，给小惩罚防止浪费技能
            else:
                flash_reward = -0.1
        reward_val += flash_reward

        # 4. Buff 使用奖励：鼓励保持 Buff 状态
        buff_reward = 0.02 if raw_buff_time > 0 else 0.0
        reward_val += buff_reward

        # 5. 防止原地踏步：鼓励有效位移
        movement_reward = 0.0
        if self.last_hero_pos is not None:
            dist_moved = np.sqrt(
                (hero_pos["x"] - self.last_hero_pos["x"]) ** 2 + (hero_pos["z"] - self.last_hero_pos["z"]) ** 2)
            # 如果位移极小（可能在撞墙或发呆），给予轻微惩罚
            if dist_moved < 0.5:
                movement_reward = -0.01
            else:
                movement_reward = 0.005  # 鼓励移动
        reward_val += movement_reward

        # 更新状态供下一帧使用
        self.last_min_monster_dist_norm = cur_min_dist_norm
        self.last_hero_pos = hero_pos
        self.last_flash_cd = raw_flash_cd

        return feature, legal_action, [reward_val]