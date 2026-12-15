"""无人艇 TD3 基线，包含 UE 通信、奖励、经验回放、训练和测试。

在项目根目录运行，已验证 Python 3.9、NumPy 2.0.2 和 PyTorch 2.5.1。
打开 UE 4.27 的 项目1-仿真端/项目1.uproject，启用 Water、TcpSocketPlugin 和 ObjectDeliverer。
先启动 Python，出现 Waiting for UE 后，在 UE 编辑器中点击播放。
测试 9 月 22 日最佳模型用 python USV/usv_td3_baseline.py
从头训练用 python USV/usv_td3_baseline.py --mode train
可用 --checkpoint 指定其他权重。
"""
import argparse
import csv
import json
import math
import random
import shutil
import socket
import threading
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

STATE_DIM, ACTION_DIM = 24, 2
RESULTS_DIR = Path(__file__).resolve().parents[1] / 'USV-TD3-BASELINE-results'
DEFAULT_CHECKPOINT = (RESULTS_DIR / '2026_09_22_10_54_59_308912' / 'model'
                      / 'td3_best_training.pth')


# UE 数据包解析，沿用耀的 TCPdata 协议和归一化方式。
def deal(data):
    """解析 19 路测距、航速、目标距离、姿态、方向和末尾的标定数据。"""
    fields = data.rstrip('\x00').split(',')
    if len(fields) < 28:
        raise ValueError('Incomplete UE telemetry packet')
    max_distance, sensor_range, reach = map(float, fields[-3:])
    if max_distance <= 0 or sensor_range <= 0:
        raise ValueError('UE normalization distances must be positive')

    sensors = np.asarray(fields[:19], dtype=np.float64) / sensor_range
    sensors[sensors == 0] = 1
    warning = int(np.any(sensors < 1600 / sensor_range))
    block = int(np.any(sensors < 400 / sensor_range))
    backing = int(sensors[10] < 1500 / sensor_range)
    speed = float(fields[19]) / 1000
    distance = float(fields[20]) / max_distance
    posture = (np.asarray(fields[21:23], dtype=np.float64) + 180) / 360
    overturn = int(np.any((posture > 210 / 360) | (posture < 150 / 360)))
    angle = (float(fields[24]) + 180) / 360 - 0.5
    return distance, posture, sensors, warning, block, overturn, reach, speed, angle, backing


def transition_reward(before, after, return_components=False):
    """按 9 月 22 日训练时的权重计算奖励，碰撞、倾覆或到达终点时结束。"""
    distance, _, _, warning, block, overturn, reach, speed, angle, _ = after
    if speed <= 0.2:
        speed_reward = -0.7
    elif speed < 0.4:
        speed_reward = 0.5
    elif speed < 0.65:
        speed_reward = 0.8
    else:
        speed_reward = -1.0

    components = dict(
        heading_progress=float(abs(before[8]) - abs(angle)) * 300,
        collision=-20.0 if block == 1 else 0.0,
        overturn=-10.0 if overturn == 1 else 0.0,
        reach=20.0 if reach == 1 else 0.0,
        clearance=-1.0 if warning == 1 else 0.2,
        distance_progress=float(before[0] - distance) * 200,
        goal_distance=0.0,
        heading_alignment=0.0,
        speed=speed_reward,
        step_cost=-0.5,
        posture=0.0,
    )
    reward = sum(components.values())
    terminated = int(block == 1 or overturn == 1 or reach == 1)
    if return_components:
        return reward, terminated, components
    return reward, terminated


def observation(packet):
    d, posture, sensors, _, _, _, _, speed, angle, _ = packet
    state = np.concatenate((sensors, posture, [angle, speed, d])).astype(np.float32)
    if state.shape != (STATE_DIM,) or not np.isfinite(state).all():
        raise ValueError('Invalid UE observation; check packet format and normalization divisors')
    return state


def warmup_action():
    """Explore with sign probabilities: ++ 40%, -- 10%, +-/-+ 25% each."""
    action = np.random.uniform(-1, 1, ACTION_DIM).astype(np.float32)
    # Transfer 60% of the original 25% double-negative mass to double-positive.
    if np.all(action < 0) and np.random.random() < 0.6:
        action = -action
    return action


def thrust(action):
    action = np.asarray(action)
    if action.shape != (2,) or not np.isfinite(action).all():
        raise ValueError('Invalid action')
    return (np.clip(action, -1, 1) * 3500).astype(np.int32)


class UEEnvironment:
    """Legacy request/reply transport, not a fixed simulation-step protocol.

    A reply counter confirms the requested command was sent. It cannot prove
    UE applied that command or finished resetting; UE has no such acknowledgement.
    """
    def __init__(self, args):
        self.args = args
        self.condition = threading.Condition()
        self.command = (0, 0, 0)
        self.command_id = 0
        self.sent_id = -1
        self.sequence = 0
        self.packet = None
        self.error = None
        self.stop = threading.Event()
        self.connection = None
        self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server.bind((args.host, args.port))
        self.server.listen(1)
        self.server.settimeout(.5)
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self):
        try:
            print(f'Waiting for UE at {self.args.host}:{self.args.port}', flush=True)
            while not self.stop.is_set():
                try:
                    self.connection, address = self.server.accept()
                    break
                except socket.timeout:
                    continue
            if self.connection is None:
                return
            print(f'UE connected: {address}', flush=True)
            self.connection.settimeout(self.args.timeout)
            while not self.stop.is_set():
                data = self.connection.recv(65536)
                if not data:
                    raise ConnectionError('UE disconnected')
                # Preserve the original UE wire format; a recv is assumed to
                # contain one full telemetry packet, as in the supplied code.
                packet = deal(data.decode('utf-8'))
                observation(packet)
                with self.condition:
                    command, command_id = self.command, self.command_id
                left, right, reset = command
                message = f'123,{left},{right},0,0,0,{reset},321'
                self.connection.sendall(message.encode())
                with self.condition:
                    self.packet = packet
                    self.sequence += 1
                    self.sent_id = command_id
                    self.condition.notify_all()
        except Exception as exc:
            if not self.stop.is_set():
                with self.condition:
                    self.error = exc
                    self.condition.notify_all()
        finally:
            if self.connection is not None:
                self.connection.close()

    def _wait(self, predicate):
        with self.condition:
            if not self.condition.wait_for(lambda: self.error is not None or predicate(), self.args.timeout):
                raise TimeoutError('UE telemetry/command timeout; check Play and TCP connection')
            if self.error is not None:
                raise RuntimeError(f'UE communication failed: {self.error}') from self.error

    def _command(self, left, right, reset=0):
        with self.condition:
            self.command = (int(left), int(right), int(reset))
            self.command_id += 1
            requested = self.command_id
        self._wait(lambda: self.sent_id >= requested)

    def _fresh(self):
        with self.condition:
            previous = self.sequence
        self._wait(lambda: self.sequence > previous)
        with self.condition:
            return self.packet

    def reset(self):
        self._wait(lambda: self.packet is not None)
        self._command(0, 0, 1)
        time.sleep(.2)
        self._command(0, 0, 0)
        time.sleep(self.args.reset_settle)
        packet = self._fresh()
        if any(packet[i] for i in (4, 5, 6)):
            raise RuntimeError('UE reset returned a terminal state; check reset handling')
        return packet

    def step(self, action):
        self._command(*thrust(action))
        time.sleep(self.args.step_sleep)
        return self._fresh()

    def idle(self):
        self._command(0, 0)

    def close(self):
        try:
            if self.connection is not None and self.error is None:
                self.idle()
        finally:
            self.stop.set()
            if self.connection is not None:
                try:
                    self.connection.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            self.server.close()
            self.thread.join(timeout=2)


class ReplayBuffer:
    def __init__(self, capacity):
        self.states = np.empty((capacity, STATE_DIM), dtype=np.float32)
        self.next_states = np.empty_like(self.states)
        self.actions = np.empty((capacity, ACTION_DIM), dtype=np.float32)
        self.rewards = np.empty((capacity, 1), dtype=np.float32)
        self.terminated = np.empty((capacity, 1), dtype=np.float32)
        self.capacity, self.size, self.position = capacity, 0, 0

    def add(self, state, action, reward, next_state, terminated):
        if not all(np.isfinite(x).all() for x in (state, action, reward, next_state)):
            raise ValueError('Refusing non-finite replay data')
        i = self.position
        self.states[i], self.actions[i] = state, action
        self.rewards[i], self.next_states[i] = reward, next_state
        self.terminated[i] = terminated
        self.position = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, device):
        indices = np.random.randint(self.size, size=batch_size)
        return tuple(torch.as_tensor(x[indices], device=device) for x in
                     (self.states, self.actions, self.rewards, self.next_states, self.terminated))


def log_csv(root, name, row):
    path = root / f'{name}.csv'
    exists = path.exists()
    with path.open('a', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


class Actor(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.fc1 = nn.Linear(STATE_DIM, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, ACTION_DIM)

    def forward(self, state):
        return self.fc3(F.relu(self.fc2(F.relu(self.fc1(state))))).tanh()


class Critic(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.fc1 = nn.Linear(STATE_DIM + ACTION_DIM, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, 1)

    def forward(self, state, action):
        return self.fc3(F.relu(self.fc2(F.relu(self.fc1(torch.cat((state, action), dim=-1))))))


def bellman_target(reward, terminated, q1, q2, gamma):
    return reward + gamma * (1 - terminated) * torch.minimum(q1, q2)


class TD3:
    model_names = ('actor', 'actor_target', 'critic_1', 'critic_1_target',
                   'critic_2', 'critic_2_target')

    def __init__(self, args):
        self.args = args
        self.device = torch.device(args.device)
        self.actor = Actor(args.hidden).to(self.device)
        self.critic_1 = Critic(args.hidden).to(self.device)
        self.critic_2 = Critic(args.hidden).to(self.device)
        self.actor_target = deepcopy(self.actor).requires_grad_(False)
        self.critic_1_target = deepcopy(self.critic_1).requires_grad_(False)
        self.critic_2_target = deepcopy(self.critic_2).requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=args.lr)
        self.critic_parameters = list(self.critic_1.parameters()) + list(self.critic_2.parameters())
        self.q_optimizer = torch.optim.Adam(self.critic_parameters, lr=args.lr)
        self.updates = 0

    @torch.no_grad()
    def act(self, state, deterministic=False):
        state = torch.as_tensor(state, dtype=torch.float32, device=self.device).reshape(1, -1)
        action = self.actor(state)
        if not deterministic:
            action = action + torch.randn_like(action) * self.args.exploration_noise
        return action.clamp(-1, 1)[0].cpu().numpy()

    def update(self, replay):
        states, actions, rewards, next_states, terminated = replay.sample(self.args.batch_size, self.device)
        with torch.no_grad():
            noise = (torch.randn_like(actions) * self.args.policy_noise).clamp(
                -self.args.noise_clip, self.args.noise_clip)
            next_actions = (self.actor_target(next_states) + noise).clamp(-1, 1)
            target = bellman_target(rewards, terminated,
                self.critic_1_target(next_states, next_actions),
                self.critic_2_target(next_states, next_actions), self.args.gamma)
        q1, q2 = self.critic_1(states, actions), self.critic_2(states, actions)
        loss1, loss2 = F.mse_loss(q1, target), F.mse_loss(q2, target)
        critic_loss = loss1 + loss2
        self.q_optimizer.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic_parameters, self.args.max_grad_norm, error_if_nonfinite=True)
        self.q_optimizer.step()
        self.updates += 1
        actor_loss_value = None
        if self.updates % self.args.policy_delay == 0:
            self.critic_1.requires_grad_(False)
            try:
                actor_loss = -self.critic_1(states, self.actor(states)).mean()
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.args.max_grad_norm, error_if_nonfinite=True)
                self.actor_optimizer.step()
                actor_loss_value = actor_loss.item()
            finally:
                self.critic_1.requires_grad_(True)
            with torch.no_grad():
                for name in ('actor', 'critic_1', 'critic_2'):
                    for source, target_param in zip(getattr(self, name).parameters(),
                                                   getattr(self, name + '_target').parameters()):
                        target_param.lerp_(source, self.args.tau)
        metrics = dict(update=self.updates, critic_loss=critic_loss.item(),
            critic_1_loss=loss1.item(), critic_2_loss=loss2.item(), actor_loss=actor_loss_value,
            q1_mean=q1.mean().item(), q2_mean=q2.mean().item(), target_q_mean=target.mean().item())
        if not all(v is None or math.isfinite(v) for v in metrics.values()):
            raise FloatingPointError('Non-finite TD3 update')
        return metrics

    def save(self, path, total_steps):
        payload = dict(algorithm='usv_td3_baseline_v2', config=vars(self.args),
                       updates=self.updates, total_steps=total_steps)
        for name in self.model_names + ('actor_optimizer', 'q_optimizer'):
            payload[name] = getattr(self, name).state_dict()
        torch.save(payload, path)

    def load(self, path, training=False):
        path = Path(path)
        if path.is_dir():
            # Original TD3 checkpoints use the same fc1/fc2/fc3 parameter names.
            if training:
                raise ValueError('Legacy directories support test only; resume needs a v2 checkpoint')
            for name in self.model_names:
                getattr(self, name).load_state_dict(torch.load(path / (name + '.pth'),
                    map_location=self.device, weights_only=True))
            return 0
        payload = torch.load(path, map_location=self.device, weights_only=True)
        if payload.get('algorithm') != 'usv_td3_baseline_v2':
            raise ValueError('Expected a TD3 v2 checkpoint or a legacy TD3 model directory')
        for name in self.model_names:
            getattr(self, name).load_state_dict(payload[name])
        if training:
            for name in ('actor_optimizer', 'q_optimizer'):
                getattr(self, name).load_state_dict(payload[name])
        self.updates = payload['updates']
        return payload['total_steps']


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('train', 'test'), default='test')
    p.add_argument('--episode', type=int, default=301)
    p.add_argument('--iteration', type=int, default=20, help='test episodes')
    p.add_argument('--max_episode_steps', type=int, default=250)
    p.add_argument('--step_sleep', type=float, default=.5)
    p.add_argument('--reset_settle', type=float, default=.5)
    p.add_argument('--timeout', type=float, default=120)
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=8085)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--hidden', type=int, default=256)
    p.add_argument('--lr', '--learning_rate', dest='lr', type=float, default=3e-4)
    p.add_argument('--gamma', type=float, default=.99)
    p.add_argument('--tau', type=float, default=.005)
    p.add_argument('--policy_noise', type=float, default=.2)
    p.add_argument('--noise_clip', type=float, default=.5)
    p.add_argument('--exploration_noise', type=float, default=.1)
    p.add_argument('--policy_delay', type=int, default=2)
    p.add_argument('--max_grad_norm', type=float, default=10.)
    p.add_argument('--update_schedule', choices=('episode', 'step_budget'), default='episode')
    p.add_argument('--updates_per_step', type=float, default=1.,
                   help='step_budget: updates per eligible step, applied while idle after each episode')
    p.add_argument('--capacity', type=int, default=200000)
    p.add_argument('--batch_size', type=int, default=256)
    p.add_argument('--learning_starts', type=int, default=1000)
    p.add_argument('--updates_per_episode', type=int, default=50)
    p.add_argument('--log_interval', type=int, default=10, help='print every N steps')
    p.add_argument('--checkpoint', default=None)
    p.add_argument('--directory', default=str(RESULTS_DIR))
    p.add_argument('--experiment_name', default=None)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args(argv)
    if args.mode == 'test' and not args.checkpoint:
        args.checkpoint = str(DEFAULT_CHECKPOINT)
    for name in ('episode', 'iteration', 'max_episode_steps', 'step_sleep', 'timeout', 'hidden', 'lr',
                 'policy_delay', 'max_grad_norm', 'updates_per_step', 'capacity', 'batch_size', 'learning_starts', 'updates_per_episode', 'log_interval'):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            p.error(f'{name} must be positive and finite')
    if args.capacity < max(args.batch_size, args.learning_starts):
        p.error('capacity must be >= batch_size and learning_starts')
    if not (0 <= args.gamma <= 1 and 0 < args.tau <= 1 and args.reset_settle >= 0):
        p.error('invalid gamma, tau or reset_settle')
    for name in ('policy_noise', 'noise_clip', 'exploration_noise'):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) < 0:
            p.error(name + ' must be nonnegative and finite')
    if not math.isfinite(args.reset_settle):
        p.error('reset_settle must be finite')
    return args


def main(argv=None):
    args = arguments(argv)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    agent = TD3(args)
    total_steps = agent.load(args.checkpoint, args.mode == 'train') if args.checkpoint else 0
    name = args.experiment_name or datetime.now().strftime('%Y_%m_%d_%H_%M_%S_%f')
    root = Path(args.directory) / (name if args.mode == 'train' else 'test_' + name)
    root.mkdir(parents=True, exist_ok=False)
    (root / 'model').mkdir()
    (root / 'config.json').write_text(json.dumps(vars(args), indent=2, ensure_ascii=False), encoding='utf-8')
    shutil.copy2(__file__, root / Path(__file__).name)
    replay = ReplayBuffer(args.capacity) if args.mode == 'train' else None
    outcomes, returns = [], []
    best_score = (-1., -float('inf'))
    update_budget = 0.
    collected = 0  # replay is intentionally fresh on resume
    environment = None
    try:
        environment = UEEnvironment(args)
        for episode in range(args.episode if args.mode == 'train' else args.iteration):
            packet = environment.reset()
            policy_episode = collected >= args.learning_starts
            initial_distance = float(packet[0])
            slow_steps = 0
            episode_return = 0.
            start = time.monotonic()
            for step in range(1, args.max_episode_steps + 1):
                state = observation(packet)
                warmup = args.mode == 'train' and collected < args.learning_starts
                action = warmup_action() if warmup else agent.act(state, args.mode == 'test')
                after = environment.step(action)
                next_state = observation(after)
                reward, terminated = transition_reward(packet, after)
                truncated = step == args.max_episode_steps and not terminated
                if not math.isfinite(float(reward)):
                    raise FloatingPointError('Non-finite reward')
                if replay is not None:
                    replay.add(state, action, reward, next_state, bool(terminated))
                    if replay.size >= max(args.batch_size, args.learning_starts):
                        update_budget += args.updates_per_step
                total_steps += 1
                collected += 1
                episode_return += float(reward)
                slow_steps += int(after[7] <= .2)
                command = thrust(action)
                log_csv(root, 'steps', dict(episode=episode, step=step, total_step=total_steps,
                    before_distance=float(packet[0]), before_heading=float(packet[8]),
                    distance=float(after[0]), heading=float(after[8]), speed=float(after[7]),
                    left=int(command[0]), right=int(command[1]), reward=float(reward),
                    warning=int(after[3]), collision=int(after[4]), overturn=int(after[5]),
                    reach=int(after[6]), timeout=int(truncated), min_sensor=float(np.min(after[2]))))
                if step % args.log_interval == 0 or terminated or truncated:
                    print(f'LIVE ep={episode} step={step} distance={float(after[0]):.3f} reward={reward:.3f}', flush=True)
                packet = after
                if terminated or truncated:
                    break
            environment.idle()
            reason = 'collision' if packet[4] else 'overturn' if packet[5] else 'reach' if packet[6] else 'timeout'
            outcomes.append(int(reason == 'reach'))
            returns.append(episode_return)
            score = (float(np.mean(outcomes[-100:])), float(np.mean(returns[-100:])))
            log_csv(root, 'episodes', dict(episode=episode, reason=reason, success=outcomes[-1],
                success_rate_100=score[0], steps=step, episode_return=episode_return,
                initial_distance=initial_distance, final_distance=float(packet[0]), elapsed_s=time.monotonic()-start,
                total_step=total_steps, low_speed_fraction=slow_steps/step))
            print(f'OUTCOME ep={episode} {reason} return={episode_return:.2f} success100={score[0]:.1%}', flush=True)
            if args.mode == 'train':
                # Save the policy that actually produced these outcomes before updating it.
                if policy_episode and score > best_score:
                    best_score = score
                    agent.save(root / 'model' / 'td3_best_training.pth', total_steps)
                if replay.size >= max(args.batch_size, args.learning_starts):
                    # Avoid changing UE action durations by learning only while idle.
                    count = args.updates_per_episode if args.update_schedule == 'episode' else int(update_budget)
                    if args.update_schedule == 'step_budget':
                        update_budget -= count
                    for _ in range(count):
                        metrics = agent.update(replay)
                        log_csv(root, 'updates', dict(episode=episode, total_step=total_steps, **metrics))
                    print(f'UPDATE n={agent.updates} count={count}', flush=True)
                agent.save(root / 'model' / 'td3_latest.pth', total_steps)
    finally:
        if environment is not None:
            environment.close()
    print(f'Finished. Results: {root.resolve()}', flush=True)


if __name__ == '__main__':
    main()
