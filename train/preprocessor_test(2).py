#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
Author: Tencent AI Arena Authors / Modified
Feature preprocessor and reward design for Gorge Chase PPO.
峡谷追猎 PPO 特征预处理与奖励设计（重构版：加入模式 One-hot 特征，总维度 40维）。
"""

import numpy as np
import math

# Map size / 地图尺寸（128×128）
MAP_SIZE = 128.0
# Max monster speed / 最大怪物速度
MAX_MONSTER_SPEED = 5.0
# Max buff duration / buff最大持续时间
MAX_BUFF_DURATION = 50.0
# 局部视野半径（以英雄为中心）
VIEW_RADIUS = 10
# 地图对角线长度，用于距离归一化
MAX_DIST = MAP_SIZE * 1.414

# 逃跑模式相关阈值
ENTER_ESCAPE_THRESH = 0.15  # 进入逃跑模式的归一化距离阈值
EXIT_ESCAPE_THRESH = 0.30  # 退出逃跑模式的归一化距离阈值
OUT_OF_VIEW_EXIT_STEPS = 3  # 连续不可见帧数阈值

# 势能塑形系数 (强化)
SHAPING_COEF_MONSTER = 0.2
SHAPING_COEF_TARGET = -0.2

# 事件奖励值
TREASURE_COLLECT_REWARD = 5.0
BUFF_COLLECT_REWARD = 2.0

# 撞墙相关惩罚（重罚以防卡墙）
WALL_HIT_PENALTY = 0.5

# 探索奖励（基于区域访问）
REGION_SIZE = 16  # 将128×128地图划分为8×8个区域
EXPLORATION_BASE = 0.1  # 首次访问区域奖励
EXPLORATION_DECAY = 0.5  # 重复访问衰减因子

# 生存奖励
STEP_SURVIVAL_REWARD = 0.01


def _norm(v, v_max, v_min=0.0):
    """归一化到 [0, 1]"""
    v = float(np.clip(v, v_min, v_max))
    return (v - v_min) / (v_max - v_min) if (v_max - v_min) > 1e-6 else 0.0


def _get_rel_direction(hx, hz, tx, tz):
    """计算目标相对于英雄的方向正余弦值 (sin, cos)"""
    dx = tx - hx
    dz = tz - hz
    dist = math.hypot(dx, dz)
    if dist < 1e-5:
        return 0.0, 0.0
    return dx / dist, dz / dist


def _is_in_view(hero_x, hero_z, target_x, target_z):
    """判断目标是否在局部视野内"""
    dx = abs(hero_x - target_x)
    dz = abs(hero_z - target_z)
    return dx <= VIEW_RADIUS and dz <= VIEW_RADIUS


class Preprocessor:
    def __init__(self):
        self.reset()

    def reset(self):
        self.step_no = 0
        self.max_step = 200

        # 状态机记忆
        self.last_min_monster_dist_norm = 1.0
        self.last_min_treasure_dist_norm = 1.0
        self.last_min_buff_dist_norm = 1.0

        # 事件检测记忆
        self.last_treasure_count = 0
        self.last_buff_remaining = 0.0

        # 逃跑模式状态机
        self.escape_mode = False
        self.last_known_monster_raw_dist = MAX_DIST
        self.last_known_monster_dx = 0
        self.last_known_monster_dz = 0
        self.monster_out_of_view_steps = 0

        # 探索奖励与撞墙检测
        self.region_counts = {}
        self.last_hero_pos = None

    def feature_process(self, env_obs, last_action):
        observation = env_obs["observation"]
        frame_state = observation["frame_state"]
        env_info = observation["env_info"]
        map_info = observation["map_info"]
        legal_act_raw = observation["legal_action"]

        self.step_no = observation["step_no"]
        self.max_step = env_info.get("max_step", 200)

        # ========================= 1. 英雄自身特征 (1维) =========================
        hero = frame_state["heroes"]
        hero_x, hero_z = hero["pos"]["x"], hero["pos"]["z"]
        buff_remain_norm = _norm(hero.get("buff_remaining_time", 0), MAX_BUFF_DURATION)
        hero_feat = np.array([buff_remain_norm], dtype=np.float32)

        # ========================= 2. 怪物相对特征 (5维×2 = 10维) =========================
        monsters = frame_state.get("monsters", [])
        cur_min_monster_dist_norm = 1.0
        nearest_monster_in_view = None
        monster_feats = []

        for i in range(2):
            if i < len(monsters):
                m = monsters[i]
                mx, mz = m["pos"]["x"], m["pos"]["z"]
                if _is_in_view(hero_x, hero_z, mx, mz):
                    raw_dist = math.hypot(mx - hero_x, mz - hero_z)
                    dist_norm = _norm(raw_dist, MAX_DIST)
                    dir_cos, dir_sin = _get_rel_direction(hero_x, hero_z, mx, mz)
                    speed_norm = _norm(m.get("speed", 1), MAX_MONSTER_SPEED)

                    if dist_norm < cur_min_monster_dist_norm:
                        cur_min_monster_dist_norm = dist_norm
                        nearest_monster_in_view = (raw_dist, mx - hero_x, mz - hero_z)

                    monster_feats.append(np.array([1.0, dist_norm, dir_cos, dir_sin, speed_norm], dtype=np.float32))
                else:
                    monster_feats.append(np.array([0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32))
            else:
                monster_feats.append(np.zeros(5, dtype=np.float32))

        # ========================= 3. 宝箱与 Buff 相对特征 (4维×2 = 8维) =========================
        organs = frame_state.get("organs", [])
        cur_min_treasure_dist_norm = 1.0
        cur_min_buff_dist_norm = 1.0

        nearest_treasure_feat = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        nearest_buff_feat = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

        for organ in organs:
            if organ.get("status") != 1:
                continue
            ox, oz = organ["pos"]["x"], organ["pos"]["z"]
            if _is_in_view(hero_x, hero_z, ox, oz):
                raw_dist = math.hypot(ox - hero_x, oz - hero_z)
                dist_norm = _norm(raw_dist, MAX_DIST)
                dir_cos, dir_sin = _get_rel_direction(hero_x, hero_z, ox, oz)

                if organ["sub_type"] == 1 and dist_norm < cur_min_treasure_dist_norm:
                    cur_min_treasure_dist_norm = dist_norm
                    nearest_treasure_feat = np.array([1.0, dist_norm, dir_cos, dir_sin], dtype=np.float32)
                elif organ["sub_type"] == 2 and dist_norm < cur_min_buff_dist_norm:
                    cur_min_buff_dist_norm = dist_norm
                    nearest_buff_feat = np.array([1.0, dist_norm, dir_cos, dir_sin], dtype=np.float32)

        # ========================= 4. 雷达与逃跑状态机 =========================
        radar_feat = np.zeros(8, dtype=np.float32)
        if map_info is not None and len(map_info) > 0:
            center_row = len(map_info) // 2
            center_col = len(map_info[0]) // 2
            grid_offsets = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]
            for i, (dz, dx) in enumerate(grid_offsets):
                r, c = center_row + dz, center_col + dx
                if 0 <= r < len(map_info) and 0 <= c < len(map_info[0]):
                    radar_feat[i] = 1.0 if map_info[r][c] == 0 else 0.0
                else:
                    radar_feat[i] = 1.0

        # 更新逃跑状态
        monster_in_view = nearest_monster_in_view is not None
        if monster_in_view:
            raw_dist, dx, dz = nearest_monster_in_view
            self.monster_out_of_view_steps = 0
            if not self.escape_mode and cur_min_monster_dist_norm < ENTER_ESCAPE_THRESH:
                self.escape_mode = True
        else:
            self.monster_out_of_view_steps += 1
            if self.escape_mode and self.monster_out_of_view_steps >= OUT_OF_VIEW_EXIT_STEPS:
                self.escape_mode = False
            cur_min_monster_dist_norm = 1.0

        # ========================= 5. 确定当前模式 (One-hot 3维) =========================
        treasure_visible = nearest_treasure_feat[0] > 0.5
        buff_visible = nearest_buff_feat[0] > 0.5

        # 模式定义：[Escape, Target, Explore]
        mode_feat = np.zeros(3, dtype=np.float32)
        if self.escape_mode:
            mode_feat[0] = 1.0  # 模式 0: 逃跑
        elif treasure_visible or buff_visible:
            mode_feat[1] = 1.0  # 模式 1: 追踪目标
        else:
            mode_feat[2] = 1.0  # 模式 2: 探索

        # ========================= 6. 奖励计算 =========================
        event_reward = 0.0
        hit_wall_this_step = False
        if self.last_hero_pos is not None and last_action is not None and 0 <= last_action <= 7:
            if hero_x == self.last_hero_pos["x"] and hero_z == self.last_hero_pos["z"]:
                hit_wall_this_step = True
                event_reward -= WALL_HIT_PENALTY
        self.last_hero_pos = {"x": hero_x, "z": hero_z}

        current_treasure_count = hero.get("treasure_collected_count", 0)
        if current_treasure_count > self.last_treasure_count:
            event_reward += TREASURE_COLLECT_REWARD
            self.last_treasure_count = current_treasure_count

        current_buff_remaining = hero.get("buff_remaining_time", 0.0)
        if self.last_buff_remaining == 0.0 and current_buff_remaining > 0.0:
            event_reward += BUFF_COLLECT_REWARD
        self.last_buff_remaining = current_buff_remaining

        shaping_reward = 0.0
        exploration_reward = 0.0

        if hit_wall_this_step:
            self.last_min_monster_dist_norm = cur_min_monster_dist_norm
            self.last_min_treasure_dist_norm = cur_min_treasure_dist_norm
            self.last_min_buff_dist_norm = cur_min_buff_dist_norm
        else:
            if mode_feat[0] == 1.0:  # 逃跑
                shaping_reward = SHAPING_COEF_MONSTER * (cur_min_monster_dist_norm - self.last_min_monster_dist_norm)
                self.last_min_monster_dist_norm = cur_min_monster_dist_norm
            elif mode_feat[1] == 1.0:  # 寻宝
                if cur_min_treasure_dist_norm <= cur_min_buff_dist_norm:
                    shaping_reward = SHAPING_COEF_TARGET * (
                                cur_min_treasure_dist_norm - self.last_min_treasure_dist_norm)
                    self.last_min_treasure_dist_norm = cur_min_treasure_dist_norm
                else:
                    shaping_reward = SHAPING_COEF_TARGET * (cur_min_buff_dist_norm - self.last_min_buff_dist_norm)
                    self.last_min_buff_dist_norm = cur_min_buff_dist_norm
            else:  # 探索
                region_key = (int(hero_x // REGION_SIZE), int(hero_z // REGION_SIZE))
                visit_count = self.region_counts.get(region_key, 0)
                exploration_reward = EXPLORATION_BASE * (EXPLORATION_DECAY ** visit_count)
                self.region_counts[region_key] = visit_count + 1

        total_reward = shaping_reward + event_reward + exploration_reward + STEP_SURVIVAL_REWARD

        # ========================= 7. 动作掩码与进度 =========================
        legal_action = [1] * 8
        if isinstance(legal_act_raw, list) and legal_act_raw:
            if isinstance(legal_act_raw[0], bool):
                for j in range(min(8, len(legal_act_raw))):
                    legal_action[j] = int(legal_act_raw[j])
            else:
                valid_set = {int(a) for a in legal_act_raw if int(a) < 8}
                legal_action = [1 if j in valid_set else 0 for j in range(8)]
        if sum(legal_action) == 0:
            legal_action = [1] * 8

        step_norm = _norm(self.step_no, self.max_step)
        progress_feat = np.array([step_norm, step_norm], dtype=np.float32)

        # ========================= 8. 拼接特征 (严格 40 维) =========================
        # 1(自身) + 10(怪物) + 4(宝箱) + 4(Buff) + 8(雷达) + 8(掩码) + 2(进度) + 3(模式) = 40维
        feature = np.concatenate([
            hero_feat,  # 1
            monster_feats[0],  # 5
            monster_feats[1],  # 5
            nearest_treasure_feat,  # 4
            nearest_buff_feat,  # 4
            radar_feat,  # 8
            np.array(legal_action, dtype=np.float32),  # 8
            progress_feat,  # 2
            mode_feat  # 3 (替换了原本的 padding_feat)
        ])

        return feature, legal_action, [total_reward]