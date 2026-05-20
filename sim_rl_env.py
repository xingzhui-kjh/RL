import time
import csv
import random
import simpy
import numpy as np

# 定义数据实体
class Data:
    def __init__(self, data_id, size):
        self.data_id = data_id
        self.size = size
        self.centers = []
        self.node = []

# 定义算力中心实体
class ComputeCenter:
    def __init__(self, env, center_id, cpu_count, gpu_count, memory):
        self.env = env
        self.center_id = center_id
        self.cpu_count = cpu_count
        self.gpu_count = gpu_count
        self.memory = memory
        self.remaining_cpu_count = cpu_count
        self.remaining_gpu_count = gpu_count
        self.remaining_memory = memory
        self.resource_released_event = env.event()

    def release_resources(self, cpu, gpu, mem):
        self.remaining_cpu_count += cpu
        self.remaining_gpu_count += gpu
        self.remaining_memory += mem
        self.resource_released_event.succeed()
        self.resource_released_event = self.env.event()

# 定义网络链路实体
class NetworkLink:
    def __init__(self, link_id, from_center_id, to_center_id, bandwidth):
        self.link_id = link_id
        self.from_center_id = from_center_id
        self.to_center_id = to_center_id
        self.bandwidth = bandwidth
        self.process_number = 0

# 定义任务实体
class Task:
    def __init__(self, task_id, execution_time, resource_requirement, data_id, data_size, pretask):
        self.task_id = task_id
        self.submit_time = 0
        self.end_time = 0
        self.start_time = None
        self.resource_requirement = resource_requirement
        self.execution_time = execution_time
        self.data_id = data_id
        self.policy = []
        self.data_size = data_size
        self.compute_resource_id = None
        self.pretask = pretask
        self.trans_data = 0
        self.entered_adjust_time = 0
        self.entered_execute_time = 0

class NetworkManager:
    def __init__(self, env, links, datas):
        self.env = env
        self.links = links
        self.datas = datas
        self.active_transfers = []
        env.process(self.run())

    def run(self):
        while True:
            yield self.env.timeout(1)
            completed = []
            for transfer in self.active_transfers:
                task = transfer['task']
                t_type = transfer['type']
                
                if t_type == 'upload':
                    # task.trans_data += 100000 * random.uniform(0.8, 1)
                    # 去除随机抖动以降低环境方差，让 critic 能学到状态间的真实价值差异
                    task.trans_data += 100000
                    if task.trans_data >= task.data_size:
                        data = Data(task.data_id, task.data_size)
                        center = task.policy[0]
                        data.node.append(center[:2])
                        self.datas[task.data_id] = data
                        task.trans_data = 0
                        completed.append(transfer)
                        
                elif t_type in ['move', 'load']:
                    link_id = transfer['link_id']
                    if link_id is not None:
                        link = self.links[link_id]
                        bw = link.bandwidth
                        pn = link.process_number
                        if pn > 0:
                            # task.trans_data += (bw / pn) * random.uniform(0.8, 1)
                            task.trans_data += (bw / pn)
                        if task.trans_data >= transfer['data_size']:
                            if t_type == 'move':
                                transfer['data'].node.append(transfer['node'])
                            else:
                                transfer['data'].centers.append(transfer['center'])
                            link.process_number -= 1
                            task.trans_data = 0
                            completed.append(transfer)

            for transfer in completed:
                self.active_transfers.remove(transfer)
                transfer['event'].succeed()

    def add_upload(self, task):
        event = self.env.event()
        self.active_transfers.append({'task': task, 'type': 'upload', 'event': event})
        return event

    def add_move(self, task, data, node, link_id):
        event = self.env.event()
        if link_id is not None:
            self.links[link_id].process_number += 1
        self.active_transfers.append({
            'task': task, 'type': 'move', 'data': data, 'node': node, 
            'link_id': link_id, 'data_size': data.size, 'event': event
        })
        return event

    def add_load(self, task, data, center, link_id):
        event = self.env.event()
        if link_id is not None:
            self.links[link_id].process_number += 1
        self.active_transfers.append({
            'task': task, 'type': 'load', 'data': data, 'center': center, 
            'link_id': link_id, 'data_size': data.size, 'event': event
        })
        return event


def Is_data_in_node(datas, data_id, center):
    node = center[:2]
    if data_id not in datas:
        return 3, None
    data = datas[data_id]
    if node in data.node:
        if center in data.centers:
            return 0, data
        return 1, data
    else:
        return 2, data

def find_links(links, f, t):
    for value in links.values():
        if value.from_center_id == f and value.to_center_id == t:
            return value.link_id, value.bandwidth, value.process_number
    return None, 0, 0

def find_idle_link(links, nodes, des_node):
    number = 5
    id = None
    band = 0
    for node in nodes:
        link_id, bandwidth, process_number = find_links(links, node, des_node)
        if process_number < number:
            number = process_number
            id = link_id
            band = bandwidth
    return id, band, number

def estimate_center(task, centers, full_tasks, links):
    max_difference = float('-inf')
    selected_center = None
    for center in centers.values():
        cpu_difference = center.remaining_cpu_count - task.resource_requirement['cpu']
        gpu_difference = center.remaining_gpu_count - task.resource_requirement['gpu']
        memory_difference = center.remaining_memory - task.resource_requirement['memory']
        total_difference = cpu_difference + gpu_difference + memory_difference

        c = center.center_id
        n = c[:2]
        link_id, bandwidth, process_number = find_links(links, c, n)
        if total_difference > max_difference and process_number < 3:
            max_difference = total_difference
            selected_center = center.center_id
    if selected_center == None:
        selected_center = random.choice(list(centers.keys()))
    return selected_center

def estimate_center_data_exist(task, centers, full_tasks, des_center, des_node, links):
    return estimate_center(task, centers, full_tasks, links)

def estimate_data_upload_time(task, links):
    center = task.policy[0]
    node = center[:2]
    bandwidth_first = 100000
    link_id, bandwidth_second, process_number = find_links(links, node, center)
    if process_number >= 5:
        return 10 ** 20
    time1 = task.data_size / (bandwidth_first * random.uniform(0.8, 1))
    time2 = task.data_size / ((bandwidth_second/(process_number + 1)) * random.uniform(0.8, 1))
    return time1 + time2

def estimate_task_waiting_time(env, adjust_tasks, executing_tasks):
    return 0

def get_center_index(center_id):
    return int(center_id) // 100 - 1

class RLInterface:
    def __init__(self, env, total_tasks_hint=50, state_mode: str = 'flat'):
        self.env = env
        self.request_queue = simpy.Store(env)
        self.current_action_event = None
        self.done = False
        # 拆分 pre/sch 的 credit 字典 —— 让两个 agent 拿到不同的、各自能影响的信号
        # pre 决定数据放在哪里(影响 submit -> entered_execute 之间的时间)
        # sch 决定真正执行在哪里(影响 entered_execute -> end 之间的时间)
        self.task_credit_pre = {}
        self.task_credit_sch = {}
        # 顺序记录每次返回给 RL 的决策 (task_id, agent_type) — 训练侧用它把 credit 反向分发到 step
        self.decision_history = []
        # 暴露给 build_state 用,用于计算仿真进度类特征
        self.total_tasks_hint = max(total_tasks_hint, 1)
        # 状态模式: 'flat' -> 20 维向量 (MLP-PPO); 'graph' -> 异构图 dict (HGNN-PPO)
        assert state_mode in ('flat', 'graph'), f"unknown state_mode={state_mode}"
        self.state_mode = state_mode

def build_state(task, centers, global_state, all_tasks, env=None, rl_intf=None,
                total_tasks=50, sim_time_scale=10000.0):
    """构造 20 维归一化状态:
      [0:4]   当前任务特征
      [4:16]  6 个中心剩余 cpu/mem
      [16:20] 全局进度特征 (sim_time, pending_adjust, pending_execute, done_ratio)
        —— 关键:让 critic 能区分早/晚期状态(否则它只能学一个常数 baseline)。
    """
    state = []
    # [task_cpu, task_mem, task_data, task_dur]
    state.extend([
        task.resource_requirement['cpu'] / 1000.0,     # 任务 cpu (trace 最大 ~12846 → 截到 ~13)
        task.resource_requirement['memory'] / 10.0,    # 任务 mem (trace 最大 ~6 → ~0.6)
        task.data_size / 1e7,                          # 任务数据量 (trace 最大 ~5.5e7 → ~5.5)
        task.execution_time / 100.0,                   # 执行时长 (trace 最大 ~144 → ~1.4)
    ])
    
    # 6 个中心的剩余资源
    for c in sorted(centers.keys()):
        center = centers[c]
        state.extend([
            center.remaining_cpu_count / 2000.0,       # 中心 cpu (容量 500~2000 → 0~1)
            center.remaining_memory / 20.0,            # 中心 mem (容量 10~20 → 0~1)
        ])

    # ---- 全局进度特征 ----
    sim_now = float(env.now) if env is not None else 0.0
    pending_adjust = len(global_state.get('pending_adjust', ())) if isinstance(global_state, dict) else 0
    pending_execute = len(global_state.get('pending_execute', ())) if isinstance(global_state, dict) else 0
    done_count = sum(1 for t in all_tasks if getattr(t, 'end_time', 0) > 0)
    total = max(total_tasks, 1)
    state.extend([
        sim_now / sim_time_scale,                      # 仿真时间归一化 (~0~1.5)
        pending_adjust / total,                        # 当前等待 adjust 比例
        pending_execute / total,                       # 当前等待 execute 比例
        done_count / total,                            # 已完成任务比例
    ])
    return np.array(state, dtype=np.float32)


# ============================================================
#   build_graph_state: 给 HGNN 用的异构图状态
# ============================================================
TASK_FEAT_DIM = 8       # [cpu, mem, data, dur, is_focal, is_done, is_pretask_of_focal, is_pending]
CENTER_FEAT_DIM = 4     # [remaining_cpu_n, remaining_mem_n, cap_cpu_n, cap_mem_n]
T_MAX = 16              # 图中 task 节点数上限,不足补零


def _network_link_matrix(centers, links):
    """构造 C×C 邻接矩阵: cc[i, j] = 1 表示 center i 可以连到 center j.

    本仿真里所有 center 都可达 (多跳网络),因此我们用全连接矩阵;
    HGNN 的 multi-head attention 会自动学到哪些中心对当前决策更重要。
    """
    C = len(centers)
    return np.ones((C, C), dtype=np.float32)


def build_graph_state(focal_task, centers, links, global_state, all_tasks, env, rl_intf,
                      sim_time_scale: float = 10000.0,
                      t_max: int = T_MAX):
    """构造异构图状态.

    返回 dict:
      task_feat   : (T_MAX, TASK_FEAT_DIM)  -- focal 恒为 index 0
      center_feat : (C, CENTER_FEAT_DIM)
      valid_task  : (T_MAX,)                -- 1 表示真实 task, 0 表示 padding
      masks: dict
        tt: (T_MAX, T_MAX)  task <- task (前驱依赖 + self-loop)
        tc: (T_MAX, C)      task <- center (valid task 行全 1, 其余 0)
        ct: (C, T_MAX)      center <- task (valid task 列全 1, 其余 0)
        cc: (C, C)          center <- center (网络拓扑 + self-loop)
    """
    center_ids = list(sorted(centers.keys()))
    C = len(center_ids)
    cap_cpu = {cid: max(centers[cid].cpu_count, 1.0) for cid in center_ids}
    cap_mem = {cid: max(centers[cid].memory, 1.0) for cid in center_ids}

    # ---------- 选 task 节点: focal + 前驱 + pending ----------
    chosen_ids = [focal_task.task_id]
    seen = {focal_task.task_id}
    # 1) focal 的前驱
    if focal_task.pretask:
        for pre_id in focal_task.pretask:
            if pre_id and pre_id != '0' and pre_id not in seen:
                chosen_ids.append(pre_id)
                seen.add(pre_id)
                if len(chosen_ids) >= t_max:
                    break
    # 2) 当前 pending 的任务 (避免重复加入 focal/前驱)
    pending = list(global_state.get('pending_adjust', ())) + list(global_state.get('pending_execute', ()))
    pending_sorted = sorted(pending, key=lambda t: (t.submit_time, t.task_id))
    for t in pending_sorted:
        if t.task_id not in seen:
            chosen_ids.append(t.task_id)
            seen.add(t.task_id)
            if len(chosen_ids) >= t_max:
                break
    # 3) 再用近期已提交但未在 pending 列表里的任务填充
    if len(chosen_ids) < t_max:
        for t in all_tasks:
            if t.task_id not in seen:
                chosen_ids.append(t.task_id)
                seen.add(t.task_id)
                if len(chosen_ids) >= t_max:
                    break

    id_to_task = {t.task_id: t for t in all_tasks}
    pretask_lookup = {tid: set([p for p in id_to_task[tid].pretask
                                if p and p != '0']) if tid in id_to_task else set()
                      for tid in chosen_ids}

    # ---------- task_feat ----------
    task_feat = np.zeros((t_max, TASK_FEAT_DIM), dtype=np.float32)
    valid_task = np.zeros((t_max,), dtype=np.float32)
    focal_pretask_set = pretask_lookup.get(focal_task.task_id, set())
    pending_set = set(t.task_id for t in pending_sorted)
    for i, tid in enumerate(chosen_ids):
        t = id_to_task.get(tid)
        if t is None:
            continue
        valid_task[i] = 1.0
        task_feat[i, 0] = t.resource_requirement['cpu'] / 1000.0
        task_feat[i, 1] = t.resource_requirement['memory'] / 10.0
        task_feat[i, 2] = t.data_size / 1e7
        task_feat[i, 3] = t.execution_time / 100.0
        task_feat[i, 4] = 1.0 if i == 0 else 0.0
        task_feat[i, 5] = 1.0 if getattr(t, 'end_time', 0) > 0 else 0.0
        task_feat[i, 6] = 1.0 if tid in focal_pretask_set else 0.0
        task_feat[i, 7] = 1.0 if tid in pending_set else 0.0

    # ---------- center_feat ----------
    center_feat = np.zeros((C, CENTER_FEAT_DIM), dtype=np.float32)
    for c, cid in enumerate(center_ids):
        cen = centers[cid]
        center_feat[c, 0] = cen.remaining_cpu_count / 2000.0
        center_feat[c, 1] = cen.remaining_memory / 20.0
        center_feat[c, 2] = cap_cpu[cid] / 2000.0
        center_feat[c, 3] = cap_mem[cid] / 20.0

    # ---------- masks ----------
    # tt: target i 接收来源 j (j 是 i 的前驱) + self-loop
    tt = np.zeros((t_max, t_max), dtype=np.float32)
    id_to_idx = {tid: i for i, tid in enumerate(chosen_ids)}
    for i, tid in enumerate(chosen_ids):
        tt[i, i] = 1.0  # self-loop
        for pre_id in pretask_lookup.get(tid, set()):
            if pre_id in id_to_idx:
                j = id_to_idx[pre_id]
                tt[i, j] = 1.0
    # tc: task i 接收来自 center c (valid task 才接收)
    tc = np.zeros((t_max, C), dtype=np.float32)
    for i in range(t_max):
        if valid_task[i] > 0:
            tc[i, :] = 1.0
    # ct: center c 接收来自 task i
    ct = np.zeros((C, t_max), dtype=np.float32)
    for i in range(t_max):
        if valid_task[i] > 0:
            ct[:, i] = 1.0
    # cc: 网络链路
    cc = _network_link_matrix(centers, links)

    # ---------- 额外: 在 task_feat 里也写一份 sim 进度 (可选: 这里在 focal 行最后一维兼用,但保持设计简洁,不加)
    return {
        'task_feat': task_feat,
        'center_feat': center_feat,
        'valid_task': valid_task,
        'masks': {'tt': tt, 'tc': tc, 'ct': ct, 'cc': cc},
    }

def pre_schedule_decision_rl(env, task, datas, centers, links, global_state, tasks, rl_intf, method="RL"):
    data_exist = False
    if task.data_id in datas:
        data_exist = True
    
    is_hotspot = task.data_size > 1000 # dummy hotspot trigger

    if method == "RL" and is_hotspot:
        if getattr(rl_intf, 'state_mode', 'flat') == 'graph':
            state = build_graph_state(task, centers, links, global_state, tasks, env, rl_intf)
        else:
            state = build_state(task, centers, global_state, tasks,
                                env=env, rl_intf=rl_intf,
                                total_tasks=rl_intf.total_tasks_hint)
        action_event = env.event()
        yield rl_intf.request_queue.put(('pre', state, task.task_id, action_event))
        action = yield action_event
        # action is index 0-5
        center_id = list(sorted(centers.keys()))[action]
        task.policy.append(center_id)
        task.pre_agent_used = True  # 记录该任务的 pre 决策是 RL 做的,以便后续归功
    elif method == "Heuristic":
        center_id = estimate_center(task, centers, tasks, links)
        task.policy.append(center_id)
    else: # Rule
        center_id = estimate_center(task, centers, tasks, links)
        task.policy.append(center_id)

    data_upload_time = estimate_data_upload_time(task, links)
    task.policy.append('data_load') # simplified
    
def Generating_adjustment_rl(env, task, datas, centers, links, global_state, tasks, rl_intf, method="RL"):
    if method == "RL":
        if getattr(rl_intf, 'state_mode', 'flat') == 'graph':
            state = build_graph_state(task, centers, links, global_state, tasks, env, rl_intf)
        else:
            state = build_state(task, centers, global_state, tasks,
                                env=env, rl_intf=rl_intf,
                                total_tasks=rl_intf.total_tasks_hint)
        action_event = env.event()
        yield rl_intf.request_queue.put(('sch', state, task.task_id, action_event))
        action = yield action_event
        center_id = list(sorted(centers.keys()))[action]
        task.policy[0] = center_id
    elif method == "Heuristic":
        center_id = random.choice(list(centers.keys()))
        task.policy[0] = center_id
    else:
        center_id = estimate_center(task, centers, tasks, links)
        task.policy[0] = center_id

def wait_for_idle_link(env, links, nodes, des_node):
    while True:
        link_id, bw, pn = find_idle_link(links, nodes, des_node)
        if pn < 5:
            return link_id
        yield env.timeout(1)

def wait_for_idle_link_single(env, links, f, t):
    while True:
        link_id, bw, pn = find_links(links, f, t)
        if pn < 5:
            return link_id
        yield env.timeout(1)

def task_process(env, task, datas, centers, links, network_mgr, task_events, global_state, all_tasks, rl_intf, method):
    task.submit_time = env.now
    
    yield env.process(pre_schedule_decision_rl(env, task, datas, centers, links, global_state, all_tasks, rl_intf, method))
    
    result, data = Is_data_in_node(datas, task.data_id, task.policy[0])
    if result == 3:
        yield network_mgr.add_upload(task)
    elif result == 2:
        node = task.policy[0][:2]
        link_id = yield env.process(wait_for_idle_link(env, links, data.node, node))
        yield network_mgr.add_move(task, data, node, link_id)
    
    result, data = Is_data_in_node(datas, task.data_id, task.policy[0])
    if result == 1 and task.policy[1] == 'data_load':
        center = task.policy[0]
        node = center[:2]
        link_id = yield env.process(wait_for_idle_link_single(env, links, center, node))
        yield network_mgr.add_load(task, data, center, link_id)
        
    global_state['pending_adjust'].add(task)
    task.entered_adjust_time = env.now
    
    if task.pretask and task.pretask[-1] != '0' and task.pretask[-1] != '':
        for pre_id in task.pretask:
            if pre_id in task_events:
                yield task_events[pre_id]
                
    yield env.process(Generating_adjustment_rl(env, task, datas, centers, links, global_state, all_tasks, rl_intf, method))
    global_state['pending_adjust'].remove(task)
    
    flag, data = Is_data_in_node(datas, task.data_id, task.policy[0])
    if flag == 2:
        node = task.policy[0][:2]
        link_id = yield env.process(wait_for_idle_link(env, links, data.node, node))
        yield network_mgr.add_move(task, data, node, link_id)
    elif flag == 1:
        center = task.policy[0]
        node = center[:2]
        link_id = yield env.process(wait_for_idle_link_single(env, links, center, node))
        yield network_mgr.add_load(task, data, center, link_id)
        
    global_state['pending_execute'].add(task)
    task.entered_execute_time = env.now
    
    center = centers[task.policy[0]]
    # Ensure task doesn't require more than center's max capacity to prevent deadlock
    if task.resource_requirement['cpu'] > center.cpu_count:
        task.resource_requirement['cpu'] = center.cpu_count
    if task.resource_requirement['gpu'] > center.gpu_count:
        task.resource_requirement['gpu'] = center.gpu_count
    if task.resource_requirement['memory'] > center.memory:
        task.resource_requirement['memory'] = center.memory
        
    while True:
        if center.remaining_cpu_count >= task.resource_requirement['cpu'] and \
           center.remaining_gpu_count >= task.resource_requirement['gpu'] and \
           center.remaining_memory >= task.resource_requirement['memory']:
            
            center.remaining_cpu_count -= task.resource_requirement['cpu']
            center.remaining_gpu_count -= task.resource_requirement['gpu']
            center.remaining_memory -= task.resource_requirement['memory']
            break
        else:
            yield center.resource_released_event
            
    global_state['pending_execute'].remove(task)
    
    task.start_time = env.now
    task.compute_resource_id = task.policy[0]
    
    yield env.timeout(task.execution_time)
    
    center.release_resources(
        task.resource_requirement['cpu'],
        task.resource_requirement['gpu'],
        task.resource_requirement['memory']
    )
    
    task.end_time = env.now
    
    # === per-task reward shaping ===
    # 改回"两个 agent 同时拿到完整任务耗时 credit"。
    # 上一版尝试过把生命周期按阶段拆分给 pre/sch 各自一段(submit->execute 给 pre,
    # execute->end 给 sch),实测 sch_seg ~= execution_time 远小于 pre_seg,导致
    # sch agent 收到的信号弱 1~2 个数量级,策略学不动。
    # 由于两个 actor 网络参数独立、动作空间独立,即使它们看到相同的 advantage 数值,
    # 也会基于各自的 (state, action) 元组独立计算梯度,不会互相干扰。
    if method == "RL":
        duration = task.end_time - task.submit_time
        # /5000 让单个 credit ~ O(0.1~1),整 episode 总和 ~ -50~-200
        credit = -duration / 5000.0
        if getattr(task, 'pre_agent_used', False):
            rl_intf.task_credit_pre[task.task_id] = (
                rl_intf.task_credit_pre.get(task.task_id, 0.0) + credit
            )
        rl_intf.task_credit_sch[task.task_id] = (
            rl_intf.task_credit_sch.get(task.task_id, 0.0) + credit
        )
    
    if task.task_id in task_events:
        task_events[task.task_id].succeed()

def task_generator(env, remaining_tasks, datas, centers, links, network_mgr, task_events, global_state, all_tasks, rl_intf, method):
    while remaining_tasks:
        yield env.timeout(100)
        raw_task = remaining_tasks.pop(0)
        
        task_id = raw_task['task_id']
        num_cpu = float(raw_task['plan_cpu'])
        num_memory = float(raw_task['plan_mem'])
        execution_time = int(float(raw_task['end_time'])) - int(float(raw_task['start_time'])) 
        data_id = raw_task['data_id']
        data_size = int(raw_task['data_size'])
        pretask = raw_task['pretask']
        if pretask == '[]' or pretask == '':
            pretask = []
        else:
            pretask = [str(x) for x in pretask[1:-1].split(", ")]
            
        task = Task(task_id, execution_time, {'cpu': num_cpu, 'gpu': 0, 'memory': num_memory, 'mlu': 0, 'dcu': 0}, data_id, data_size, pretask)
        all_tasks.append(task)
        if task.task_id not in task_events:
            task_events[task.task_id] = env.event()
            
        env.process(task_process(env, task, datas, centers, links, network_mgr, task_events, global_state, all_tasks, rl_intf, method))

class DummyCenter:
    def __init__(self, center_id, cpu_count, gpu_count, memory):
        self.center_id = center_id
        self.cpu_count = cpu_count
        self.gpu_count = gpu_count
        self.memory = memory

class SimpyRLEnv:
    def __init__(self, method="RL", state_mode: str = 'flat'):
        self.method = method
        self.state_mode = state_mode
        self.env = None
        
    def reset(self):
        self.env = simpy.Environment()
        # total_tasks_hint 用于 build_state 里的进度类特征归一化
        self.rl_intf = RLInterface(self.env, total_tasks_hint=50, state_mode=self.state_mode)
        self.datas = {}
        self.last_decision_time = 0.0
        self.last_step_id = None  # (task_id, agent_type) of the previously returned decision
        
        # centers_dict = {
        #     '100': DummyCenter('100', 15000, 1000, 10000), 
        #     '200': DummyCenter('200', 8000, 500, 8000), 
        #     '300': DummyCenter('300', 5000, 300, 5000),
        #     '400': DummyCenter('400', 15000, 1000, 10000), 
        #     '500': DummyCenter('500', 15000, 1000, 10000), 
        #     '600': DummyCenter('600', 15000, 1000, 10000)
        # }
        # 资源配置说明:
        #   - trace 中 plan_cpu 最大 12846,平均 351,需要中心容量足够大且有梯度差异
        #   - plan_mem 最大 5.9,所以 mem 设小一些即可,主要在 cpu 上形成竞争
        #   - 100/400 大中心、500/600 中等、200/300 小中心,形成明显的"快/慢"梯度
        centers_dict = {
            '100': DummyCenter('100', 2000, 10, 20),
            '200': DummyCenter('200', 800,  50, 10),
            '300': DummyCenter('300', 500,  30, 10),
            '400': DummyCenter('400', 2000, 10, 20),
            '500': DummyCenter('500', 1500, 10, 20),
            '600': DummyCenter('600', 1500, 10, 20),
        }
        links_dict = {
            '1':NetworkLink('1', '10', '100', 300000), 
            '2':NetworkLink('2', '20', '200', 300000), 
            '3':NetworkLink('3', '30', '300', 300000), 
            '4':NetworkLink('4', '40', '400', 300000),
            '5':NetworkLink('5', '50', '500', 300000),
            '6':NetworkLink('6', '60', '600', 300000),
            '7':NetworkLink('7', '10', '20', 125000),
            '8':NetworkLink('8', '20', '30', 125000),
            '9':NetworkLink('9', '30', '10', 125000),
            '10':NetworkLink('10', '40', '50', 125000),
            '11':NetworkLink('11', '50', '60', 125000),
            '12':NetworkLink('12', '60', '40', 125000),
            '13':NetworkLink('13', '10', '40', 10000),
            '14':NetworkLink('14', '20', '40', 10000),
            '15':NetworkLink('15', '30', '40', 10000),
            '16':NetworkLink('16', '10', '50', 10000),
            '17':NetworkLink('17', '20', '50', 10000),
            '18':NetworkLink('18', '30', '50', 10000),
            '19':NetworkLink('19', '10', '60', 10000),
            '20':NetworkLink('20', '20', '60', 10000),
            '21':NetworkLink('21', '30', '60', 10000),
            '101':NetworkLink('101', '100', '10', 300000), 
            '102':NetworkLink('102', '200', '20', 300000), 
            '103':NetworkLink('103', '300', '30', 300000), 
            '104':NetworkLink('104', '400', '40', 300000),
            '105':NetworkLink('105', '500', '50', 300000),
            '106':NetworkLink('106', '600', '60', 300000),
            '107':NetworkLink('107', '20', '10', 125000),
            '108':NetworkLink('108', '30', '20', 125000),
            '109':NetworkLink('109', '10', '30', 125000),
            '110':NetworkLink('110', '50', '40', 125000),
            '111':NetworkLink('111', '60', '50', 125000),
            '112':NetworkLink('112', '40', '60', 125000),
            '113':NetworkLink('113', '40', '10', 10000),
            '114':NetworkLink('114', '40', '20', 10000),
            '115':NetworkLink('115', '40', '30', 10000),
            '116':NetworkLink('116', '50', '10', 10000),
            '117':NetworkLink('117', '50', '20', 10000),
            '118':NetworkLink('118', '50', '30', 10000),
            '119':NetworkLink('119', '60', '10', 10000),
            '120':NetworkLink('120', '60', '20', 10000),
            '121':NetworkLink('121', '60', '30', 10000),
        }
        
        self.centers = {}
        for cid, c in centers_dict.items():
            self.centers[cid] = ComputeCenter(self.env, c.center_id, c.cpu_count, c.gpu_count, c.memory)
            
        self.global_state = {'pending_adjust': set(), 'pending_execute': set()}
        self.task_events = {}
        self.all_tasks = []
        self.network_mgr = NetworkManager(self.env, links_dict, self.datas)
        
        tasks, remaining_tasks = self.read_tasks_from_csv('trace50.csv', num_tasks=50)
        
        for task in tasks:
            self.all_tasks.append(task)
            self.task_events[task.task_id] = self.env.event()
            self.env.process(task_process(self.env, task, self.datas, self.centers, links_dict, self.network_mgr, self.task_events, self.global_state, self.all_tasks, self.rl_intf, self.method))
            
        self.env.process(task_generator(self.env, remaining_tasks, self.datas, self.centers, links_dict, self.network_mgr, self.task_events, self.global_state, self.all_tasks, self.rl_intf, self.method))
        
        self.all_done_event = self.env.event()
        def monitor(env):
            while True:
                yield env.timeout(10)
                if not remaining_tasks:
                    if len(self.all_tasks) == 0 or all(t.end_time > 0 for t in self.all_tasks):
                        self.all_done_event.succeed()
                        break
        self.env.process(monitor(self.env))
        
        return self._step_env()

    def read_tasks_from_csv(self, file_path, num_tasks):
        tasks = []
        try:
            with open(file_path, newline='', encoding='utf-8-sig') as csvfile:
                remaining_tasks = list(csv.DictReader(csvfile))
                indices_to_remove = []
                for i, row in enumerate(remaining_tasks):
                    if i >= num_tasks:
                        break
                    task_id = row['task_id']
                    num_cpu = float(row['plan_cpu'])
                    num_memory = float(row['plan_mem'])
                    execution_time = int(float(row['end_time'])) - int(float(row['start_time'])) 
                    data_id = row['data_id']
                    data_size = int(row['data_size'])
                    pretask = row['pretask']
                    if pretask == '[]' or pretask == '':
                        pretask = []
                    else:
                        pretask = [str(x) for x in pretask[1:-1].split(", ")]
                    task = Task(task_id, execution_time, {'cpu': num_cpu, 'gpu': 0,'memory': num_memory, 'mlu': 0, 'dcu': 0}, data_id, data_size, pretask)
                    tasks.append(task)
                    indices_to_remove.append(i)
                for index in sorted(indices_to_remove, reverse=True):
                    del remaining_tasks[index]
            return tasks, remaining_tasks
        except FileNotFoundError:
            return [], []

    def _step_env(self):
        try:
            # Run until next decision or simulation ends or max time reached
            get_event = self.rl_intf.request_queue.get()
            timeout_event = self.env.timeout(10000000) # 10M sim ticks max
            events_to_wait = [get_event, self.all_done_event, timeout_event]
            result = self.env.run(until=simpy.events.AnyOf(self.env, events_to_wait))

            # 注意:本函数总是返回 reward=0,真实 per-step reward 在 episode 结束后由
            # compute_per_step_rewards() 根据 task_credit + decision_history 一次性反向填回。
            if self.all_done_event in result or timeout_event in result:
                self.rl_intf.done = True
                stats = self.get_stats()
                if timeout_event in result:
                    stats['makespan'] = 10000000 # Penalize max timeout
                return None, 0.0, True, stats

            # The event triggered was request_queue.get()
            req = result[get_event]
            agent_type, state, task_id, action_event = req
            self.rl_intf.current_action_event = action_event
            # 记录本次决策(顺序与训练侧 memory 中的 step 索引严格对齐)
            self.rl_intf.decision_history.append((task_id, agent_type))
            self.last_decision_time = self.env.now
            return (agent_type, state, task_id), 0.0, False, {}
        except Exception as e:
            print("SimPy error:", e)
            self.rl_intf.done = True
            return None, 0, True, self.get_stats()

    def compute_per_step_rewards(self):
        """episode 结束后调用:按 decision_history 顺序把 pre/sch 各自的 credit 取出。
        返回长度严格等于 len(decision_history),与训练侧 memory['rewards'] 一一对应。
        """
        rewards = []
        used_pre = set()
        used_sch = set()
        for task_id, agent_type in self.rl_intf.decision_history:
            if agent_type == 'pre':
                r = self.rl_intf.task_credit_pre.get(task_id, 0.0)
                used_pre.add(task_id)
            else:
                r = self.rl_intf.task_credit_sch.get(task_id, 0.0)
                used_sch.add(task_id)
            rewards.append(r)
        # 残余 credit(若 timeout 导致部分任务未归功),累加到最后一个 step 上避免信号丢失
        residual = (
            sum(v for k, v in self.rl_intf.task_credit_pre.items() if k not in used_pre)
            + sum(v for k, v in self.rl_intf.task_credit_sch.items() if k not in used_sch)
        )
        if rewards:
            rewards[-1] += residual
        return rewards

    def step(self, action):
        if not self.rl_intf.done and self.rl_intf.current_action_event:
            self.rl_intf.current_action_event.succeed(action)
            self.rl_intf.current_action_event = None
        return self._step_env()

    def get_stats(self):
        All_Time = []
        for task in self.all_tasks:
            duration_time = task.end_time - task.submit_time
            if duration_time > 0:
                All_Time.append(duration_time)
        makespan = max([t.end_time for t in self.all_tasks]) if self.all_tasks else 0
        avg_time = sum(All_Time) / len(All_Time) if All_Time else 0
        return {'makespan': makespan, 'avg_time': avg_time}

