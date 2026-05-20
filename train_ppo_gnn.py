"""HGNN+PPO training: 双阶段 PPO 上把 MLP feature extractor 替换为异构图编码器.

与 train_ppo.py 共享:
  - episode 反向归功 (compute_per_step_rewards)
  - GAE + clipped surrogate + value clipping + reward running norm
  - 学习率/熵 anneal schedule
  - csv 日志 (epoch_log, action_dist, step_log_summary)

区别:
  - 状态由 sim_rl_env.build_graph_state 返回的 dict 结构
  - ActorCritic 用 gnn_encoder.HGNNActorCritic, pointer-style logits
  - PPO update 中状态批量化用 graph_batch_to_tensors
"""
import argparse
import csv
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

from gnn_encoder import HGNNActorCritic, graph_batch_to_tensors, single_graph_to_tensors
from sim_rl_env import SimpyRLEnv, TASK_FEAT_DIM, CENTER_FEAT_DIM

CENTER_IDS = ['100', '200', '300', '400', '500', '600']


class RunningMeanStd:
    """Welford 在线均值/方差 — reward 动态归一化"""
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
        tot = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot
        M2 = self.var * self.count + batch_var * batch_count + (delta ** 2) * self.count * batch_count / tot
        new_var = M2 / tot
        self.mean = float(new_mean)
        self.var = float(new_var)
        self.count = tot

    @property
    def std(self):
        return float(np.sqrt(self.var)) + 1e-8


class PPOHGNN:
    def __init__(self, num_centers=6,
                 d_model=32, n_layers=2, n_heads=4,
                 lr=5e-4, gamma=0.97, gae_lambda=0.95,
                 eps_clip=0.2, entropy_coef=0.005, vf_coef=0.5,
                 max_grad_norm=0.5, k_epochs=15, value_clip=0.2,
                 share_encoder=True):
        self.policy = HGNNActorCritic(
            task_feat_dim=TASK_FEAT_DIM, center_feat_dim=CENTER_FEAT_DIM,
            num_centers=num_centers, d_model=d_model, n_layers=n_layers, n_heads=n_heads,
            share_encoder=share_encoder,
        )
        self.policy_old = HGNNActorCritic(
            task_feat_dim=TASK_FEAT_DIM, center_feat_dim=CENTER_FEAT_DIM,
            num_centers=num_centers, d_model=d_model, n_layers=n_layers, n_heads=n_heads,
            share_encoder=share_encoder,
        )
        self.policy_old.load_state_dict(self.policy.state_dict())
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.eps_clip = eps_clip
        self.entropy_coef = entropy_coef
        self._init_entropy_coef = entropy_coef
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm
        self.k_epochs = k_epochs
        self.value_clip = value_clip
        self._init_lr = lr
        self.reward_rms = RunningMeanStd()

    def anneal_lr(self, frac):
        new_lr = max(self._init_lr * frac, 1e-5)
        for g in self.optimizer.param_groups:
            g['lr'] = new_lr

    def anneal_entropy(self, frac):
        self.entropy_coef = self._init_entropy_coef * (0.1 + 0.9 * frac)

    def act(self, graph, agent_type):
        """state = graph dict (np arrays).  返回 (action, logprob, value, probs)"""
        batch = single_graph_to_tensors(graph)
        with torch.no_grad():
            pre_logits, sch_logits, value = self.policy_old(batch)
        logits = pre_logits if agent_type == 'pre' else sch_logits
        dist = Categorical(logits=logits)
        action_t = dist.sample()
        logprob_t = dist.log_prob(action_t)
        probs = torch.softmax(logits, dim=-1).squeeze(0)
        return action_t.item(), logprob_t.squeeze(0), value.squeeze(0), probs

    def _forward_batch(self, graphs):
        """对 graph 列表批量 forward, 返回 pre_logits, sch_logits, value (列表向量)"""
        batch = graph_batch_to_tensors(graphs)
        pre_logits, sch_logits, value = self.policy(batch)
        return pre_logits, sch_logits, value

    def _forward_batch_old(self, graphs):
        batch = graph_batch_to_tensors(graphs)
        with torch.no_grad():
            pre_logits, sch_logits, value = self.policy_old(batch)
        return pre_logits, sch_logits, value

    def update(self, memory):
        graphs = memory['graphs']            # list of dict[np.ndarray]
        actions = torch.cat(memory['actions']).detach()
        old_logprobs = torch.stack(memory['logprobs']).detach()
        agent_types = memory['agent_types']
        rewards = memory['rewards']
        is_terminals = memory['is_terminals']
        n = len(graphs)

        # reward 动态归一化
        self.reward_rms.update(np.asarray(rewards, dtype=np.float64))
        rewards_norm = np.asarray(rewards, dtype=np.float32) / (self.reward_rms.std + 1e-8)

        # 用 old policy 估计当前每个状态的 V(s)
        _, _, old_value_t = self._forward_batch_old(graphs)
        old_value_t = old_value_t.squeeze(-1)
        old_values = old_value_t.numpy()

        # GAE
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
        if advantages_t.numel() > 1 and advantages_t.std() > 1e-8:
            advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std() + 1e-7)

        agent_mask_pre = torch.tensor([t == 'pre' for t in agent_types])
        agent_mask_sch = ~agent_mask_pre

        for _ in range(self.k_epochs):
            pre_logits, sch_logits, values = self._forward_batch(graphs)
            values = values.squeeze(-1)

            logprobs = torch.zeros(n)
            entropies = torch.zeros(n)
            if agent_mask_pre.any():
                dist = Categorical(logits=pre_logits[agent_mask_pre])
                logprobs[agent_mask_pre] = dist.log_prob(actions[agent_mask_pre])
                entropies[agent_mask_pre] = dist.entropy()
            if agent_mask_sch.any():
                dist = Categorical(logits=sch_logits[agent_mask_sch])
                logprobs[agent_mask_sch] = dist.log_prob(actions[agent_mask_sch])
                entropies[agent_mask_sch] = dist.entropy()

            ratios = torch.exp(logprobs - old_logprobs)
            surr1 = ratios * advantages_t
            surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages_t
            policy_loss = -torch.min(surr1, surr2).mean()
            # value clipping
            v_clipped = old_value_t + torch.clamp(values - old_value_t, -self.value_clip, self.value_clip)
            v_loss_unclipped = (values - returns_t).pow(2)
            v_loss_clipped = (v_clipped - returns_t).pow(2)
            value_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
            entropy_bonus = entropies.mean()

            loss = policy_loss + self.vf_coef * value_loss - self.entropy_coef * entropy_bonus
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()

        self.policy_old.load_state_dict(self.policy.state_dict())


def train(log_dir='logs_gnn', epochs=300, update_every=20):
    print(f"[HGNN-PPO] log_dir={log_dir} epochs={epochs} update_every={update_every}")
    agent = PPOHGNN(num_centers=6, d_model=32, n_layers=2, n_heads=4, share_encoder=True)
    print(f"[HGNN-PPO] policy params: {sum(p.numel() for p in agent.policy.parameters()):,}")

    os.makedirs(log_dir, exist_ok=True)
    epoch_log_path = os.path.join(log_dir, 'epoch_log.csv')
    action_dist_path = os.path.join(log_dir, 'action_dist.csv')
    step_log_path = os.path.join(log_dir, 'step_log.csv')

    epoch_file = open(epoch_log_path, 'w', newline='', encoding='utf-8')
    epoch_writer = csv.writer(epoch_file)
    epoch_writer.writerow(['epoch', 'makespan', 'avg_time', 'total_reward', 'steps',
                           'pre_decisions', 'sch_decisions', 'value_min', 'value_max'])

    action_dist_file = open(action_dist_path, 'w', newline='', encoding='utf-8')
    action_dist_writer = csv.writer(action_dist_file)
    action_dist_writer.writerow(['epoch', 'agent_type'] + [f'count_{c}' for c in CENTER_IDS])

    step_file = open(step_log_path, 'w', newline='', encoding='utf-8')
    step_writer = csv.writer(step_file)
    step_writer.writerow([
        'epoch', 'step', 'agent_type', 'task_id', 'action_idx', 'center_id',
        'reward', 'value', 'logprob',
        'p_100', 'p_200', 'p_300', 'p_400', 'p_500', 'p_600',
        # focal task feats
        'foc_cpu', 'foc_mem', 'foc_data', 'foc_dur', 'foc_n_pretask', 'foc_n_pending',
        'done',
    ])

    memory = {'graphs': [], 'actions': [], 'logprobs': [], 'rewards': [],
              'is_terminals': [], 'agent_types': []}
    makespans = []

    for epoch in range(epochs):
        env = SimpyRLEnv('RL', state_mode='graph')
        state_info, _, done, stats = env.reset()
        step_count = 0
        pre_cnt = sch_cnt = 0
        action_counter = {'pre': [0]*6, 'sch': [0]*6}
        ep_value_min = float('inf')
        ep_value_max = -float('inf')
        ep_step_rows = []
        ep_reward_start = len(memory['rewards'])

        while not done:
            agent_type, graph, task_id = state_info

            action, logprob_t, value_t, probs = agent.act(graph, agent_type)
            value_val = value_t.item()
            ep_value_min = min(ep_value_min, value_val)
            ep_value_max = max(ep_value_max, value_val)

            memory['graphs'].append(graph)
            memory['actions'].append(torch.tensor([action]))
            memory['logprobs'].append(logprob_t.detach())
            memory['agent_types'].append(agent_type)

            next_state_info, _r, done, stats = env.step(action)
            step_count += 1
            if agent_type == 'pre':
                pre_cnt += 1
            else:
                sch_cnt += 1
            action_counter[agent_type][action] += 1

            # focal task stat from graph
            foc = graph['task_feat'][0]
            n_pre = int(graph['masks']['tt'][0].sum()) - 1   # 减去 self-loop
            n_pending = int(graph['valid_task'].sum()) - 1   # 减 focal
            ep_step_rows.append([
                epoch + 1, step_count, agent_type, task_id, action, CENTER_IDS[action],
                None,                                # reward 后填
                f'{value_val:.6f}', f'{logprob_t.item():.6f}',
                *[f'{p:.4f}' for p in probs.tolist()],
                f'{foc[0]:.4f}', f'{foc[1]:.4f}', f'{foc[2]:.4f}', f'{foc[3]:.4f}',
                n_pre, n_pending,
                int(done),
            ])

            memory['rewards'].append(0.0)
            memory['is_terminals'].append(done)
            state_info = next_state_info

        # episode end: reward 反向归功
        per_step_rewards = env.compute_per_step_rewards()
        assert len(per_step_rewards) == step_count, \
            f"reward length mismatch: {len(per_step_rewards)} vs {step_count}"
        for i, r in enumerate(per_step_rewards):
            memory['rewards'][ep_reward_start + i] = r
        for row, r in zip(ep_step_rows, per_step_rewards):
            row[6] = f'{r:.6f}'
            step_writer.writerow(row)
        total_reward = float(sum(per_step_rewards))

        makespans.append(stats['makespan'])
        print(f"Epoch {epoch+1}, Makespan: {stats['makespan']:.1f}, "
              f"Steps: {step_count}, TotalR: {total_reward:.3f}, "
              f"pre/sch: {pre_cnt}/{sch_cnt}, "
              f"V[min,max]=[{ep_value_min:.3f},{ep_value_max:.3f}]")

        epoch_writer.writerow([
            epoch + 1, f"{stats['makespan']:.2f}", f"{stats.get('avg_time', 0):.2f}",
            f'{total_reward:.4f}', step_count, pre_cnt, sch_cnt,
            f'{ep_value_min:.4f}', f'{ep_value_max:.4f}',
        ])
        for at in ('pre', 'sch'):
            action_dist_writer.writerow([epoch+1, at] + action_counter[at])
        epoch_file.flush(); action_dist_file.flush(); step_file.flush()

        if (epoch + 1) % update_every == 0 and len(memory['graphs']) > 0:
            anneal_start = 0.7
            progress = epoch / float(epochs)
            frac = 1.0 if progress < anneal_start else max((1.0 - progress) / (1.0 - anneal_start), 0.0)
            agent.anneal_lr(frac)
            agent.anneal_entropy(frac)
            agent.update(memory)
            memory = {'graphs': [], 'actions': [], 'logprobs': [], 'rewards': [],
                      'is_terminals': [], 'agent_types': []}

    epoch_file.close(); action_dist_file.close(); step_file.close()
    print(f"\n[HGNN-PPO] logs saved to: {os.path.abspath(log_dir)}")
    return makespans, agent


def evaluate_baseline(method):
    env = SimpyRLEnv(method)
    state_info, _, done, stats = env.reset()
    while not done:
        state_info, _, done, stats = env.step(0)
    return env.get_stats()['makespan']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--update-every', type=int, default=20)
    parser.add_argument('--log-dir', type=str, default='logs_gnn')
    parser.add_argument('--no-baselines', action='store_true')
    args = parser.parse_args()

    print("Training RL (HGNN+PPO)...")
    rl_makespans, _ = train(log_dir=args.log_dir, epochs=args.epochs,
                            update_every=args.update_every)

    if args.no_baselines:
        return

    print("Evaluating Rule-based...")
    rule_m = evaluate_baseline('Rule')
    print(f"Rule-based Makespan: {rule_m}")
    print("Evaluating Heuristic (Random)...")
    heur_m = evaluate_baseline('Heuristic')
    print(f"Heuristic Makespan: {heur_m}")

    plt.figure(figsize=(10, 5))
    plt.plot(rl_makespans, label='RL (HGNN+PPO)', color='blue')
    plt.axhline(y=rule_m, color='r', linestyle='--', label='Rule-based')
    plt.axhline(y=heur_m, color='g', linestyle='-.', label='Heuristic (Random)')
    plt.xlabel('Epochs')
    plt.ylabel('Makespan (lower is better)')
    plt.title('HGNN+PPO vs Baselines')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(args.log_dir, 'comparison_result_gnn.png'))
    print(f"Comparison chart saved: {args.log_dir}/comparison_result_gnn.png")


if __name__ == '__main__':
    main()
