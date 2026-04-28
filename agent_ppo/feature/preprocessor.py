#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors & Gemini Optimized

进阶版 Preprocessor：
- 精确控制闪现时机：仅在怪物进入 50 步（0.3 归一化距离）内才鼓励闪现。
- 强化赶路逻辑：确保技能冷却时通过走位维持生存。
- 严惩技能滥用：距离尚远时使用闪现将受到重罚。
- 新增宝箱奖励：在生存前提下鼓励收集宝箱。
"""

import numpy as np

# 常量定义
MAP_SIZE = 128.0
MAX_MONSTER_SPEED = 5.0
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
        self.last_hero_pos = None
        self.last_flash_cd = 0.0
        self.last_buff_time = 0.0
        self.stagnant_steps = 0
        self.last_treasure_count = 0  # 新增：记录上一帧已收集宝箱数量

    def feature_process(self, env_obs, last_action):
        observation = env_obs["observation"]
        frame_state = observation["frame_state"]
        env_info = observation["env_info"]
        map_info = observation["map_info"]
        legal_act_raw = observation["legal_action"]

        self.step_no = observation["step_no"]
        self.max_step = env_info.get("max_step", 200)

        # --- 特征提取 (保持完整，确保 16D 地图感知) ---
        hero = frame_state["heroes"]
        hero_pos = hero["pos"]
        raw_flash_cd = hero["flash_cooldown"]
        raw_buff_time = hero["buff_remaining_time"]

        hero_feat = np.array([_norm(hero_pos["x"], MAP_SIZE), _norm(hero_pos["z"], MAP_SIZE),
                              _norm(raw_flash_cd, MAX_FLASH_CD), _norm(raw_buff_time, MAX_BUFF_DURATION)],
                             dtype=np.float32)

        monsters = frame_state.get("monsters", [])
        monster_feats = []
        cur_min_dist_norm = 1.0

        for i in range(2):
            if i < len(monsters):
                m = monsters[i]
                if m.get("is_in_view", 0):
                    raw_dist = np.sqrt((hero_pos["x"] - m["pos"]["x"]) ** 2 + (hero_pos["z"] - m["pos"]["z"]) ** 2)
                    d_norm = _norm(raw_dist, MAP_SIZE * 1.41)
                    cur_min_dist_norm = min(cur_min_dist_norm, d_norm)
                    monster_feats.append(np.array([1.0, _norm(m["pos"]["x"], MAP_SIZE), _norm(m["pos"]["z"], MAP_SIZE),
                                                   _norm(m.get("speed", 1), MAX_MONSTER_SPEED), d_norm],
                                                  dtype=np.float32))
                else:
                    monster_feats.append(np.zeros(5, dtype=np.float32))
            else:
                monster_feats.append(np.zeros(5, dtype=np.float32))

        map_feat = np.zeros(16, dtype=np.float32)
        if map_info is not None:
            r_c, c_c = len(map_info) // 2, len(map_info[0]) // 2
            idx = 0
            for r in range(r_c - 2, r_c + 2):
                for c in range(c_c - 2, c_c + 2):
                    if 0 <= r < len(map_info) and 0 <= c < len(map_info[0]):
                        map_feat[idx] = 1.0 if map_info[r][c] != 0 else 0.0
                    idx += 1

        legal_action = [0] * 8
        if isinstance(legal_act_raw, list):
            for a in legal_act_raw:
                if int(a) < 8: legal_action[int(a)] = 1
        if sum(legal_action) == 0: legal_action = [1] * 8

        progress_feat = np.array([_norm(self.step_no, self.max_step)] * 2, dtype=np.float32)
        feature = np.concatenate(
            [hero_feat, monster_feats[0], monster_feats[1], map_feat, np.array(legal_action, dtype=np.float32),
             progress_feat])

        # ==================== 针对性的时机控制奖励 ====================

        reward_val = 0.05  # 基础生存奖

        # 1. 距离塑形：减小权重，把主导权交给“移动奖”和“技能时机奖”
        dist_shaping = 0.05 * (cur_min_dist_norm - self.last_min_monster_dist_norm)
        reward_val += dist_shaping

        # 2. 移动与赶路奖励：
        if self.last_hero_pos is not None:
            dist_moved = np.sqrt(
                (hero_pos["x"] - self.last_hero_pos["x"]) ** 2 + (hero_pos["z"] - self.last_hero_pos["z"]) ** 2)
            if dist_moved < 0.3:
                self.stagnant_steps += 1
                reward_val -= (0.1 + 0.05 * self.stagnant_steps)  # 停滞惩罚
            else:
                self.stagnant_steps = 0
                reward_val += 0.15 * (dist_moved / 2.0)  # [奖励：正常移动] 权重提高，确保CD时积极赶路

        # 3. 闪现时机精准控制逻辑
        if raw_flash_cd > self.last_flash_cd:  # 这一帧发动了闪现
            dist_to_monster = self.last_min_monster_dist_norm
            # 计算这一跳的实际物理位移
            jump_dist = np.sqrt(
                (hero_pos["x"] - self.last_hero_pos["x"]) ** 2 + (hero_pos["z"] - self.last_hero_pos["z"]) ** 2)

            if jump_dist < 1.0:
                reward_val -= 1.2  # [惩罚：撞墙闪现] 最严厉惩罚

            # --- 关键时机判定 ---
            elif dist_to_monster < 0.3:
                # [奖励：精准保命闪现]
                # 对应你说的 50 步左右。只有在这个距离内闪现且拉开了距离，才给大奖。
                if cur_min_dist_norm > self.last_min_monster_dist_norm:
                    reward_val += 1.5
                else:
                    reward_val -= 0.5  # 往怪物身上闪现，扣分

            else:
                # [惩罚：技能乱用/提前交闪]
                # 怪物还在 50 步开外就用闪现，给予明显惩罚。
                # 这会教导智能体：即使闪现好了，也要“憋”到怪物靠近再用。
                reward_val -= 0.8

        # 4. 技能留存奖励（静默期奖励）
        # 如果闪现 CD 已好（raw_flash_cd == 0）且怪物还远，智能体通过普通移动远离了怪物，
        # 我们给一个小奖励，表扬这种“省技能”的行为。
        if raw_flash_cd == 0 and self.last_min_monster_dist_norm >= 0.3:
            if cur_min_dist_norm > self.last_min_monster_dist_norm:
                reward_val += 0.05  # [奖励：冷静走位]

        # 5. Buff奖励
        if raw_buff_time > self.last_buff_time:
            reward_val += 2.0  # 加速 buff，高奖励

        # ==================== 新增：宝箱收集奖励 ====================
        # 优先从 env_info 获取已收集宝箱数，若不存在则尝试从 hero 获取
        current_treasure_count = env_info.get("treasures_collected",
                                              hero.get("treasure_collected_count", self.last_treasure_count))
        if current_treasure_count > self.last_treasure_count:
            # 生存优先：宝箱奖励 1.0 低于精准闪现奖励 1.5，但高于常规移动奖励，引导安全时吃宝箱
            reward_val += 1.0

        # 状态更新
        self.last_min_monster_dist_norm = cur_min_dist_norm
        self.last_hero_pos = hero_pos
        self.last_flash_cd = raw_flash_cd
        self.last_buff_time = raw_buff_time
        self.last_treasure_count = current_treasure_count  # 更新宝箱计数

        return feature, legal_action, [reward_val]