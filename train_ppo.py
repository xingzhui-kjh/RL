import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import numpy as np
import matplotlib.pyplot as plt
import csv
import os
from sim_rl_env import SimpyRLEnv

# 中心索引 -> 中心 ID 的映射(与 sim_rl_env 中 sorted(centers.keys()) 顺序一致)
CENTER_IDS = ['100', '200', '300', '400', '500', '600']

def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    """PPO 经典正交初始化:hidden 层 gain=sqrt(2),policy 输出层 gain=0.01,value 输出层 gain=1.0"""
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(ActorCritic, self).__init__()
        
        # ---- Actor 分支 与 Critic 完全分离 ----
        # 分离原因:共享特征提取器会让 critic 的 MSE 梯度实际上注入到 actor 特征中,
        # 在上一版训练里可以看到 critic V(s) 到 ep500 后增量趋近零,带动 actor 特征也损坏。
        self.actor_extractor = nn.Sequential(
            layer_init(nn.Linear(state_dim, 128)),
            nn.Tanh(),
            layer_init(nn.Linear(128, 128)),
            nn.Tanh(),
        )
        # Pre-Agent Actor — 输出 logits(不再加 Softmax),最后一层 gain=0.01 让初始分布接近均匀
        self.pre_actor = nn.Sequential(
            layer_init(nn.Linear(128, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, action_dim), std=0.01),
        )
        self.sch_actor = nn.Sequential(
            layer_init(nn.Linear(128, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, action_dim), std=0.01),
        )

        # Critic 独立网络 + 加宽到 128,避免 critic collapse
        self.critic_extractor = nn.Sequential(
            layer_init(nn.Linear(state_dim, 128)),
            nn.Tanh(),
            layer_init(nn.Linear(128, 128)),
            nn.Tanh(),
        )
        self.critic = nn.Sequential(
            layer_init(nn.Linear(128, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 1), std=1.0),
        )

    def forward(self, state):
        actor_feat = self.actor_extractor(state)
        critic_feat = self.critic_extractor(state)
        # 返回 logits(未做 softmax),由 Categorical(logits=...) 处理,数值更稳定
        return self.pre_actor(actor_feat), self.sch_actor(actor_feat), self.critic(critic_feat)

    def act(self, state, agent_type):
        state = torch.from_numpy(state).float().unsqueeze(0)
        pre_logits, sch_logits, value = self.forward(state)
        
        if agent_type == 'pre':
            dist = Categorical(logits=pre_logits)
        else:
            dist = Categorical(logits=sch_logits)
            
        action = dist.sample()
        return action.item(), dist.log_prob(action), value

    def evaluate(self, state, action, agent_type):
        pre_logits, sch_logits, value = self.forward(state)
        if agent_type == 'pre':
            dist = Categorical(logits=pre_logits)
        else:
            dist = Categorical(logits=sch_logits)
        
        action_logprobs = dist.log_prob(action)
        dist_entropy = dist.entropy()
        return action_logprobs, value, dist_entropy

    def evaluate_batch(self, states, actions, agent_types):
        # 按 agent_type 分组批量评估,加速并避免梯度耦合
        pre_logits_all, sch_logits_all, values = self.forward(states)
        n = states.size(0)
        logprobs = torch.zeros(n)
        entropies = torch.zeros(n)
        is_pre = torch.tensor([t == 'pre' for t in agent_types])
        if is_pre.any():
            dist = Categorical(logits=pre_logits_all[is_pre])
            logprobs[is_pre] = dist.log_prob(actions[is_pre])
            entropies[is_pre] = dist.entropy()
        is_sch = ~is_pre
        if is_sch.any():
            dist = Categorical(logits=sch_logits_all[is_sch])
            logprobs[is_sch] = dist.log_prob(actions[is_sch])
            entropies[is_sch] = dist.entropy()
        return logprobs, values.squeeze(-1), entropies


class RunningMeanStd:
    """Welford 在线计算均值/方差 — 用于 reward 动态归一化。
    保证 advantage 量级不随训练进度变化、critic target 也无需追赶不断变大的 reward。
    """
    def __init__(self, eps=1e-4):
        self.mean = 0.0
        self.var = 1.0
        self.count = eps

    def update(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.size == 0:
            return
        batch_mean = x.mean()
        batch_var = x.var()
        batch_count = x.size
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + (delta ** 2) * self.count * batch_count / tot_count
        new_var = M2 / tot_count
        self.mean = float(new_mean)
        self.var = float(new_var)
        self.count = tot_count

    @property
    def std(self):
        return float(np.sqrt(self.var)) + 1e-8

class PPO:
    def __init__(self, state_dim, action_dim, lr=5e-4, gamma=0.97, gae_lambda=0.95,
                 eps_clip=0.2, entropy_coef=0.01, vf_coef=0.5, max_grad_norm=0.5,
                 k_epochs=15, value_clip=0.2):
        self.policy = ActorCritic(state_dim, action_dim)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        self.policy_old = ActorCritic(state_dim, action_dim)
        self.policy_old.load_state_dict(self.policy.state_dict())
        self.MseLoss = nn.MSELoss()
        
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.eps_clip = eps_clip
        self.entropy_coef = entropy_coef
        self._init_entropy_coef = entropy_coef
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm
        self.k_epochs = k_epochs
        self.value_clip = value_clip
        # 学习率线性衰减(由训练 loop 调用 anneal_lr 设置)
        self._init_lr = lr
        # reward 动态归一化
        self.reward_rms = RunningMeanStd()

    def select_action(self, state, agent_type):
        with torch.no_grad():
            action, logprob, value = self.policy_old.act(state, agent_type)
        return action, logprob, value

    def anneal_lr(self, frac):
        """frac: 当前剩余训练比例(1.0 → 0.0),线性衰减学习率"""
        new_lr = max(self._init_lr * frac, 1e-5)
        for g in self.optimizer.param_groups:
            g['lr'] = new_lr

    def anneal_entropy(self, frac):
        """frac: 当前剩余训练比例。后期降低熵促使策略收敛,不再挥霉。"""
        # 从初始 1.0× 线性降到 0.1×,防止后期过强探索遮盖已学到的优势动作
        self.entropy_coef = self._init_entropy_coef * (0.1 + 0.9 * frac)

    def update(self, memory):
        old_states = torch.stack(memory['states']).detach()
        old_actions = torch.cat(memory['actions']).detach()
        old_logprobs = torch.stack(memory['logprobs']).detach().squeeze(-1)
        old_agent_types = memory['agent_types']
        rewards = memory['rewards']
        is_terminals = memory['is_terminals']

        # ---------- reward 动态归一化 ----------
        # 根据近期 reward 的 std 缩放，使 advantage 量级不随训练漂移。
        # 这也让 critic target 不会被极端 reward 拖动，避免上一版出现的 critic 学不到状态区分、只追均值问题。
        self.reward_rms.update(np.asarray(rewards, dtype=np.float64))
        rewards_norm = np.asarray(rewards, dtype=np.float32) / (self.reward_rms.std + 1e-8)

        # 用当前 critic 估计每个状态的 V(s),用于 GAE
        with torch.no_grad():
            _, _, old_values_t = self.policy_old.forward(old_states)
            old_values_t = old_values_t.squeeze(-1)
            old_values = old_values_t.numpy()

        # ---------- 计算 GAE 优势 + return ----------
        # delta_t = r_t + gamma * V(s_{t+1}) * (1-done_t) - V(s_t)
        # A_t = delta_t + gamma * lambda * (1-done_t) * A_{t+1}
        # return_t = A_t + V(s_t)
        T = len(rewards_norm)
        advantages = np.zeros(T, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(T)):
            next_value = 0.0 if (t == T - 1 or is_terminals[t]) else old_values[t + 1]
            next_nonterminal = 0.0 if is_terminals[t] else 1.0
            delta = rewards_norm[t] + self.gamma * next_value * next_nonterminal - old_values[t]
            gae = delta + self.gamma * self.gae_lambda * next_nonterminal * gae
            advantages[t] = gae
        returns = advantages + old_values
        advantages_t = torch.tensor(advantages, dtype=torch.float32)
        returns_t = torch.tensor(returns, dtype=torch.float32)
        # advantage 标准化
        if advantages_t.numel() > 1 and advantages_t.std() > 1e-8:
            advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std() + 1e-7)
        # --------------------------------------------

        # Optimize policy for K epochs
        for _ in range(self.k_epochs):
            logprobs, state_values, dist_entropys = self.policy.evaluate_batch(
                old_states, old_actions, old_agent_types
            )
            
            ratios = torch.exp(logprobs - old_logprobs)
            surr1 = ratios * advantages_t
            surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages_t
            
            policy_loss = -torch.min(surr1, surr2).mean()
            # ---- value loss clipping (PPO 经典改进,限制 critic 单次更新步长) ----
            v_pred = state_values
            v_pred_clipped = old_values_t + torch.clamp(v_pred - old_values_t, -self.value_clip, self.value_clip)
            v_loss_unclipped = (v_pred - returns_t).pow(2)
            v_loss_clipped = (v_pred_clipped - returns_t).pow(2)
            value_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
            entropy_bonus = dist_entropys.mean()
            
            loss = policy_loss + self.vf_coef * value_loss - self.entropy_coef * entropy_bonus
            
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()
            
        self.policy_old.load_state_dict(self.policy.state_dict())

def train(log_dir='logs'):
    # 状态维度变为 20:
    #   4 (task) + 12 (centers) + 4 (全局进度:sim_time, pending_adjust, pending_execute, done_ratio)
    state_dim = 20
    action_dim = 6 # 6 compute centers
    
    # gamma 0.97 —— 缩短有效信用传播距离，减小“距离远的隐始 credit 干扰当前动作优势估计”的问题。
    ppo_agent = PPO(state_dim, action_dim, gamma=0.97)
    
    epochs = 1000
    makespans = []
    
    memory = {'states': [], 'actions': [], 'logprobs': [], 'rewards': [], 'is_terminals': [], 'agent_types': []}
    update_every = 20 # 每 N 个 episode 更新一次,在低信噪比下需要更大 batch 减小 advantage 估计噪声

    # ---------- 准备日志文件 ----------
    os.makedirs(log_dir, exist_ok=True)
    step_log_path = os.path.join(log_dir, 'step_log.csv')
    epoch_log_path = os.path.join(log_dir, 'epoch_log.csv')
    action_dist_path = os.path.join(log_dir, 'action_dist.csv')

    step_file = open(step_log_path, 'w', newline='', encoding='utf-8')
    step_writer = csv.writer(step_file)
    step_writer.writerow([
        'epoch', 'step', 'agent_type', 'task_id', 'action_idx', 'center_id',
        'reward', 'value', 'logprob',
        'p_100', 'p_200', 'p_300', 'p_400', 'p_500', 'p_600',
        'task_cpu', 'task_mem', 'task_data', 'task_dur',
        'c100_cpu', 'c100_mem', 'c200_cpu', 'c200_mem',
        'c300_cpu', 'c300_mem', 'c400_cpu', 'c400_mem',
        'c500_cpu', 'c500_mem', 'c600_cpu', 'c600_mem',
        # 新增 4 列进度特征
        'sim_time_n', 'pending_adjust', 'pending_execute', 'done_ratio',
        'done'
    ])

    epoch_file = open(epoch_log_path, 'w', newline='', encoding='utf-8')
    epoch_writer = csv.writer(epoch_file)
    epoch_writer.writerow(['epoch', 'makespan', 'avg_time', 'total_reward', 'steps',
                           'pre_decisions', 'sch_decisions'])

    action_dist_file = open(action_dist_path, 'w', newline='', encoding='utf-8')
    action_dist_writer = csv.writer(action_dist_file)
    action_dist_writer.writerow(['epoch', 'agent_type'] + [f'count_{c}' for c in CENTER_IDS])
    # ----------------------------------
    
    for epoch in range(epochs):
        env = SimpyRLEnv('RL')
        state_info, _, done, stats = env.reset()
        step_count = 0
        pre_cnt, sch_cnt = 0, 0
        action_counter = {'pre': [0] * 6, 'sch': [0] * 6}
        # 缓存本 episode 的 step 行,等 reward 反向归功完成后再写日志
        ep_step_rows = []
        # 本 episode 在 memory['rewards'] 里占据的起始索引
        ep_reward_start = len(memory['rewards'])

        while not done:
            agent_type, state, task_id = state_info
            
            # 拿到动作分布、value 等以便记录
            state_tensor = torch.from_numpy(state).float().unsqueeze(0)
            with torch.no_grad():
                pre_logits, sch_logits, value = ppo_agent.policy_old.forward(state_tensor)
                logits = pre_logits if agent_type == 'pre' else sch_logits
                dist = Categorical(logits=logits)
                action_t = dist.sample()
                logprob_t = dist.log_prob(action_t)
                probs = torch.softmax(logits, dim=-1)
            action = action_t.item()
            
            memory['states'].append(torch.from_numpy(state).float())
            memory['actions'].append(torch.tensor([action]))
            memory['logprobs'].append(logprob_t)
            memory['agent_types'].append(agent_type)
            
            next_state_info, _r, done, stats = env.step(action)
            step_count += 1
            if agent_type == 'pre':
                pre_cnt += 1
            else:
                sch_cnt += 1
            action_counter[agent_type][action] += 1

            # 缓存 step 日志(reward 列稍后填,先用占位)
            probs_list = probs.squeeze(0).tolist()
            ep_step_rows.append([
                epoch + 1, step_count, agent_type, task_id, action, CENTER_IDS[action],
                None,  # reward 占位
                f'{value.item():.6f}', f'{logprob_t.item():.6f}',
                *[f'{p:.4f}' for p in probs_list],
                state[0], state[1], state[2], state[3],
                state[4], state[5], state[6], state[7],
                state[8], state[9], state[10], state[11],
                state[12], state[13], state[14], state[15],
                state[16], state[17], state[18], state[19],
                int(done),
            ])

            # 占位:实际 reward 在 episode 结束后由 env.compute_per_step_rewards() 反向填回
            memory['rewards'].append(0.0)
            memory['is_terminals'].append(done)
            
            state_info = next_state_info

        # ===== Episode 结束:把 task_credit 按 decision_history 反向归功到每个 step =====
        per_step_rewards = env.compute_per_step_rewards()
        # 长度应严格等于本 episode 的 step 数
        assert len(per_step_rewards) == step_count, \
            f"reward length mismatch: {len(per_step_rewards)} vs {step_count}"
        # 覆盖到 memory['rewards']
        for i, r in enumerate(per_step_rewards):
            memory['rewards'][ep_reward_start + i] = r
        # 把 reward 填回 step 行并写出
        for row, r in zip(ep_step_rows, per_step_rewards):
            row[6] = f'{r:.6f}'
            step_writer.writerow(row)
        total_reward = float(sum(per_step_rewards))
            
        print(f"Epoch {epoch+1}, Makespan: {stats['makespan']:.1f}, "
              f"Steps: {step_count}, TotalR: {total_reward:.3f}, "
              f"pre/sch: {pre_cnt}/{sch_cnt}")
        makespans.append(stats['makespan'])

        # ----- 写入 epoch 日志 -----
        epoch_writer.writerow([
            epoch + 1, f"{stats['makespan']:.2f}", f"{stats.get('avg_time', 0):.2f}",
            f'{total_reward:.4f}', step_count, pre_cnt, sch_cnt
        ])
        for at in ('pre', 'sch'):
            action_dist_writer.writerow([epoch + 1, at] + action_counter[at])
        step_file.flush(); epoch_file.flush(); action_dist_file.flush()
        
        if (epoch + 1) % update_every == 0 and len(memory['states']) > 0:
            # lr / entropy 衰减:前 70% epoch 保持初值让 critic 充分学习,后 30% 才线性衰减到 0
            anneal_start = 0.7
            progress = epoch / float(epochs)
            if progress < anneal_start:
                frac = 1.0
            else:
                frac = max((1.0 - progress) / (1.0 - anneal_start), 0.0)
            ppo_agent.anneal_lr(frac)
            ppo_agent.anneal_entropy(frac)
            ppo_agent.update(memory)
            memory = {'states': [], 'actions': [], 'logprobs': [], 'rewards': [], 'is_terminals': [], 'agent_types': []}
            
    step_file.close(); epoch_file.close(); action_dist_file.close()
    print(f"\n日志已保存至: {os.path.abspath(log_dir)}")
    return makespans, ppo_agent

def evaluate_baseline(method):
    env = SimpyRLEnv(method)
    state_info, _, done, stats = env.reset()
    while not done:
        state_info, _, done, stats = env.step(0)
    stats = env.get_stats()
    return stats['makespan']

if __name__ == '__main__':
    print("Training RL (GNN+PPO)...")
    rl_makespans, agent = train()
    
    print("Evaluating Rule-based...")
    rule_makespan = evaluate_baseline('Rule')
    print(f"Rule-based Makespan: {rule_makespan}")
    
    print("Evaluating Heuristic (Random)...")
    heur_makespan = evaluate_baseline('Heuristic')
    print(f"Heuristic Makespan: {heur_makespan}")
    
    # Plot results
    plt.figure(figsize=(10, 5))
    plt.plot(rl_makespans, label='RL (GNN+PPO) Learning Curve', color='blue', marker='o')
    plt.axhline(y=rule_makespan, color='r', linestyle='--', label='Rule-based')
    plt.axhline(y=heur_makespan, color='g', linestyle='-.', label='Heuristic (Random)')
    plt.xlabel('Epochs')
    plt.ylabel('Makespan (lower is better)')
    plt.title('Performance Comparison: RL vs Rule-based vs Heuristic')
    plt.legend()
    plt.grid(True)
    plt.savefig('comparison_result.png')
    print("Comparison chart saved as 'comparison_result.png'")

