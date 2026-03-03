import tkinter as tk
from tkinter import messagebox, filedialog
import numpy as np
import pickle
import time
import threading
import os

EMPTY = 0
AGENT = 1
OPPONENT = 2

def state_to_key(state):
    return ''.join(str(x) for x in state)

def check_winner(state):
    s = state
    wins = [(0,1,2),(3,4,5),(6,7,8),(0,3,6),(1,4,7),(2,5,8),(0,4,8),(2,4,6)]
    for (a,b,c) in wins:
        if s[a] != EMPTY and s[a] == s[b] == s[c]:
            return s[a]
    return 0

def is_draw(state):
    return all(x != EMPTY for x in state) and check_winner(state) == 0

def available_actions(state):
    return [i for i, v in enumerate(state) if v == EMPTY]

class QAgent:
    def __init__(self, alpha=0.8, gamma=0.95, epsilon=1.0, min_epsilon=0.1, decay=0.9995):
        self.Q = {}
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.min_epsilon = min_epsilon
        self.decay = decay

    def ensure_state(self, state):
        k = state_to_key(state)
        if k not in self.Q:
            self.Q[k] = np.zeros(9, dtype=float)
        return self.Q[k]

    def choose_action(self, state, valid_actions, explore=True):
        assert len(valid_actions) > 0
        q = self.ensure_state(state)
        if explore and np.random.rand() < self.epsilon:
            return np.random.choice(valid_actions)
        values = q[list(valid_actions)]
        max_val = np.max(values)
        best_actions = [a for a, val in zip(valid_actions, values) if val == max_val]
        return np.random.choice(best_actions)

    def update(self, s, a, r, s_next, valid_actions_next, terminal):
        q_s = self.ensure_state(s)
        q_s_a = q_s[a]
        if terminal:
            target = r
        else:
            q_next = self.ensure_state(s_next)
            if len(valid_actions_next) == 0:
                max_q_next = 0.0
            else:
                max_q_next = np.max(q_next[list(valid_actions_next)])
            target = r + self.gamma * max_q_next
        q_s[a] = q_s_a + self.alpha * (target - q_s_a)

    def decay_epsilon(self):
        self.epsilon = max(self.min_epsilon, self.epsilon * self.decay)

    def save(self, filepath):
        with open(filepath, 'wb') as f:
            pickle.dump({
                'Q': self.Q,
                'alpha': self.alpha,
                'gamma': self.gamma,
                'epsilon': self.epsilon,
                'min_epsilon': self.min_epsilon,
                'decay': self.decay
            }, f)

    def load(self, filepath):
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.Q = data.get('Q', {})
            self.alpha = data.get('alpha', self.alpha)
            self.gamma = data.get('gamma', self.gamma)
            self.epsilon = data.get('epsilon', self.epsilon)
            self.min_epsilon = data.get('min_epsilon', self.min_epsilon)
            self.decay = data.get('decay', self.decay)

def step(state, action, player):
    if state[action] != EMPTY:
        raise ValueError("Illegal action")
    next_state = list(state)
    next_state[action] = player
    next_state = tuple(next_state)
    winner = check_winner(next_state)
    done = (winner != 0) or is_draw(next_state)
    base_step_penalty = -0.01
    if done:
        if winner == AGENT:
            reward = 1.0
        elif winner == OPPONENT:
            reward = -1.0
        else:
            reward = 0.5
    else:
        reward = base_step_penalty
    return next_state, reward, done, winner

def train(agent: QAgent, episodes=20000, opponent_policy='random', report_every=1000):
    stats = {'wins': 0, 'losses': 0, 'draws': 0}
    history = []
    for ep in range(1, episodes + 1):
        state = tuple([EMPTY] * 9)
        done = False
        current_player = AGENT if np.random.rand() < 0.5 else OPPONENT
        while not done:
            if current_player == AGENT:
                valid = available_actions(state)
                a = agent.choose_action(state, valid, explore=True)
                s_next, r, done, winner = step(state, a, AGENT)
                next_valid = available_actions(s_next) if not done else []
                agent.update(state, a, r, s_next, next_valid, terminal=done)
                state = s_next
                current_player = OPPONENT
                if done:
                    if winner == AGENT:
                        stats['wins'] += 1
                    elif winner == OPPONENT:
                        stats['losses'] += 1
                    else:
                        stats['draws'] += 1
            else:
                valid = available_actions(state)
                if opponent_policy == 'random':
                    a = np.random.choice(valid)
                else:
                    a = np.random.choice(valid)
                s_next, r_op, done, winner = step(state, a, OPPONENT)
                state = s_next
                current_player = AGENT
                if done:
                    if winner == AGENT:
                        stats['wins'] += 1
                    elif winner == OPPONENT:
                        stats['losses'] += 1
                    else:
                        stats['draws'] += 1
        agent.decay_epsilon()
        if ep % report_every == 0:
            total = stats['wins'] + stats['losses'] + stats['draws']
            win_rate = stats['wins'] / total if total > 0 else 0.0
            history.append((ep, stats['wins'], stats['losses'], stats['draws'], win_rate))
            stats = {'wins': 0, 'losses': 0, 'draws': 0}
    return history

def evaluate(agent: QAgent, episodes=1000, opponent_policy='random', deterministic=True):
    old_epsilon = agent.epsilon
    if deterministic:
        agent.epsilon = 0.0
    wins = losses = draws = 0
    for ep in range(episodes):
        state = tuple([EMPTY] * 9)
        done = False
        current_player = AGENT if np.random.rand() < 0.5 else OPPONENT
        while not done:
            if current_player == AGENT:
                valid = available_actions(state)
                a = agent.choose_action(state, valid, explore=False)
                state, r, done, winner = step(state, a, AGENT)
                current_player = OPPONENT
                if done:
                    if winner == AGENT:
                        wins += 1
                    elif winner == OPPONENT:
                        losses += 1
                    else:
                        draws += 1
            else:
                valid = available_actions(state)
                a = np.random.choice(valid)
                state, r, done, winner = step(state, a, OPPONENT)
                current_player = AGENT
                if done:
                    if winner == AGENT:
                        wins += 1
                    elif winner == OPPONENT:
                        losses += 1
                    else:
                        draws += 1
    if deterministic:
        agent.epsilon = old_epsilon
    total = wins + losses + draws
    win_rate = wins / total if total > 0 else 0.0
    return {'wins': wins, 'losses': losses, 'draws': draws, 'win_rate': win_rate}

class TicTacToeUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Tic-Tac-Toe Q-Learning (Agent = X)")
        self.agent = QAgent(alpha=0.8, gamma=0.95, epsilon=1.0, min_epsilon=0.05, decay=0.999)
        self.state = tuple([EMPTY] * 9)
        self.buttons = []
        self.info_vars = {}
        self.training_thread = None
        self.training_stop = False
        self.create_widgets()
        self.update_ui_from_state()

    def create_widgets(self):
        frm = tk.Frame(self.root)
        frm.pack(padx=10, pady=10)
        board_frame = tk.Frame(frm)
        board_frame.grid(row=0, column=0, rowspan=4, padx=10)
        for i in range(9):
            b = tk.Button(board_frame, text=' ', font=('Arial', 30), width=3, height=1,
                          command=lambda idx=i: self.human_move(idx))
            b.grid(row=i // 3, column=i % 3)
            self.buttons.append(b)
        controls = tk.Frame(frm)
        controls.grid(row=0, column=1, sticky='nw')
        tk.Label(controls, text="Alpha (learning rate):").grid(row=0, column=0, sticky='w')
        self.alpha_entry = tk.Entry(controls, width=8)
        self.alpha_entry.insert(0, str(self.agent.alpha))
        self.alpha_entry.grid(row=0, column=1)
        tk.Label(controls, text="Gamma (discount):").grid(row=1, column=0, sticky='w')
        self.gamma_entry = tk.Entry(controls, width=8)
        self.gamma_entry.insert(0, str(self.agent.gamma))
        self.gamma_entry.grid(row=1, column=1)
        tk.Label(controls, text="Epsilon start:").grid(row=2, column=0, sticky='w')
        self.epsilon_entry = tk.Entry(controls, width=8)
        self.epsilon_entry.insert(0, str(self.agent.epsilon))
        self.epsilon_entry.grid(row=2, column=1)
        tk.Label(controls, text="Min epsilon:").grid(row=3, column=0, sticky='w')
        self.min_eps_entry = tk.Entry(controls, width=8)
        self.min_eps_entry.insert(0, str(self.agent.min_epsilon))
        self.min_eps_entry.grid(row=3, column=1)
        tk.Label(controls, text="Decay (per ep):").grid(row=4, column=0, sticky='w')
        self.decay_entry = tk.Entry(controls, width=8)
        self.decay_entry.insert(0, str(self.agent.decay))
        self.decay_entry.grid(row=4, column=1)
        tk.Label(controls, text="Train episodes:").grid(row=5, column=0, sticky='w')
        self.train_entry = tk.Entry(controls, width=10)
        self.train_entry.insert(0, "10000")
        self.train_entry.grid(row=5, column=1)
        self.train_btn = tk.Button(controls, text="Train (background)", command=self.start_training)
        self.train_btn.grid(row=6, column=0, columnspan=2, pady=(6,2))
        self.stop_train_btn = tk.Button(controls, text="Stop Training", command=self.stop_training)
        self.stop_train_btn.grid(row=7, column=0, columnspan=2, pady=(2,6))
        self.eval_btn = tk.Button(controls, text="Evaluate (1000 games)", command=self.evaluate_agent)
        self.eval_btn.grid(row=8, column=0, columnspan=2, pady=(2,6))
        self.play_agent_btn = tk.Button(controls, text="Play: Human vs Agent", command=self.reset_for_human)
        self.play_agent_btn.grid(row=9, column=0, columnspan=2, pady=(2,2))
        self.agent_vs_random_btn = tk.Button(controls, text="Agent vs Random (1 game)", command=self.agent_vs_random)
        self.agent_vs_random_btn.grid(row=10, column=0, columnspan=2, pady=(2,6))
        self.save_btn = tk.Button(controls, text="Save Q-table", command=self.save_q)
        self.save_btn.grid(row=11, column=0, pady=(2,2))
        self.load_btn = tk.Button(controls, text="Load Q-table", command=self.load_q)
        self.load_btn.grid(row=11, column=1, pady=(2,2))
        info_frame = tk.Frame(frm)
        info_frame.grid(row=1, column=1, sticky='nw', pady=(10,0))
        self.info_vars['status'] = tk.StringVar()
        self.info_vars['status'].set("Status: Ready")
        tk.Label(info_frame, textvariable=self.info_vars['status']).pack(anchor='w')
        self.info_vars['epsilon'] = tk.StringVar()
        self.info_vars['epsilon'].set(f"Epsilon: {self.agent.epsilon:.3f}")
        tk.Label(info_frame, textvariable=self.info_vars['epsilon']).pack(anchor='w')
        self.info_vars['last_reward'] = tk.StringVar()
        self.info_vars['last_reward'].set("Last reward: N/A")
        tk.Label(info_frame, textvariable=self.info_vars['last_reward']).pack(anchor='w')
        self.info_vars['episode'] = tk.StringVar()
        self.info_vars['episode'].set("Episode: 0")
        tk.Label(info_frame, textvariable=self.info_vars['episode']).pack(anchor='w')
        bottom_frame = tk.Frame(self.root)
        bottom_frame.pack(pady=(6,10))
        tk.Button(bottom_frame, text="Reset Q-table", command=self.reset_q).pack(side='left', padx=6)
        tk.Button(bottom_frame, text="Reset Board", command=self.reset_board).pack(side='left', padx=6)
        tk.Button(bottom_frame, text="Quit", command=self.on_quit).pack(side='left', padx=6)

    def update_params_from_inputs(self):
        try:
            a = float(self.alpha_entry.get())
            g = float(self.gamma_entry.get())
            eps = float(self.epsilon_entry.get())
            min_eps = float(self.min_eps_entry.get())
            dec = float(self.decay_entry.get())
        except Exception as e:
            messagebox.showerror("Parameter error", "Please enter valid numeric parameters.")
            return
        self.agent.alpha = a
        self.agent.gamma = g
        self.agent.epsilon = eps
        self.agent.min_epsilon = min_eps
        self.agent.decay = dec
        self.info_vars['epsilon'].set(f"Epsilon: {self.agent.epsilon:.3f}")

    def update_ui_from_state(self, highlight_action=None):
        for i, v in enumerate(self.state):
            if v == EMPTY:
                text = ' '
            elif v == AGENT:
                text = 'X'
            else:
                text = 'O'
            self.buttons[i].config(text=text)
            if highlight_action is not None and i == highlight_action:
                self.buttons[i].config(bg='yellow')
            else:
                self.buttons[i].config(bg='SystemButtonFace')

    def human_move(self, idx):
        if any([self.train_btn['state'] == 'disabled', self.training_thread is not None and self.training_thread.is_alive()]):
            messagebox.showinfo("Busy", "Training is running—please stop training to play.")
            return
        if self.state[idx] != EMPTY:
            return
        self.state = list(self.state)
        self.state[idx] = OPPONENT
        self.state = tuple(self.state)
        self.update_ui_from_state()
        winner = check_winner(self.state)
        if winner == OPPONENT:
            self.info_vars['status'].set("Status: Human (O) wins!")
            return
        if is_draw(self.state):
            self.info_vars['status'].set("Status: Draw!")
            return
        valid = available_actions(self.state)
        a = self.agent.choose_action(self.state, valid, explore=False)
        self.state, r, done, winner = step(self.state, a, AGENT)
        self.update_ui_from_state(highlight_action=a)
        self.info_vars['last_reward'].set(f"Last reward: {r:.3f}")
        if done:
            if winner == AGENT:
                self.info_vars['status'].set("Status: Agent (X) wins!")
            elif winner == OPPONENT:
                self.info_vars['status'].set("Status: Human (O) wins!")
            else:
                self.info_vars['status'].set("Status: Draw!")
        else:
            self.info_vars['status'].set("Status: Your turn (O)")

    def reset_board(self):
        self.state = tuple([EMPTY] * 9)
        self.update_ui_from_state()
        self.info_vars['status'].set("Status: Board reset")
        self.info_vars['last_reward'].set("Last reward: N/A")

    def reset_q(self):
        if messagebox.askyesno("Reset Q-table", "Are you sure you want to reset the Q-table?"):
            self.agent.Q = {}
            self.info_vars['status'].set("Status: Q-table reset")

    def save_q(self):
        self.update_params_from_inputs()
        path = filedialog.asksaveasfilename(defaultextension='.qtable', filetypes=[('Q-table', '*.qtable'), ('All files', '*.*')])
        if not path:
            return
        try:
            self.agent.save(path)
            self.info_vars['status'].set(f"Status: Saved Q-table to {os.path.basename(path)}")
        except Exception as e:
            messagebox.showerror("Save error", str(e))

    def load_q(self):
        path = filedialog.askopenfilename(defaultextension='.qtable', filetypes=[('Q-table', '*.qtable'), ('All files', '*.*')])
        if not path:
            return
        try:
            self.agent.load(path)
            self.info_vars['status'].set(f"Status: Loaded Q-table from {os.path.basename(path)}")
            self.info_vars['epsilon'].set(f"Epsilon: {self.agent.epsilon:.3f}")
        except Exception as e:
            messagebox.showerror("Load error", str(e))

    def start_training(self):
        try:
            episodes = int(self.train_entry.get())
        except:
            messagebox.showerror("Input error", "Please enter a valid integer for episodes.")
            return
        self.update_params_from_inputs()
        if self.training_thread and self.training_thread.is_alive():
            messagebox.showinfo("Training", "Training already in progress.")
            return
        self.training_stop = False
        self.train_btn.config(state='disabled')
        self.stop_train_btn.config(state='normal')
        self.training_thread = threading.Thread(target=self._training_worker, args=(episodes,), daemon=True)
        self.training_thread.start()

    def stop_training(self):
        self.training_stop = True
        self.stop_train_btn.config(state='disabled')
        self.info_vars['status'].set("Status: stopping training...")

    def _training_worker(self, episodes):
        batch = 500
        ep_done = 0
        start_time = time.time()
        while ep_done < episodes and not self.training_stop:
            run = min(batch, episodes - ep_done)
            history = train(self.agent, episodes=run, opponent_policy='random', report_every=run)
            ep_done += run
            self.info_vars['episode'].set(f"Episode: {ep_done}")
            self.info_vars['epsilon'].set(f"Epsilon: {self.agent.epsilon:.4f}")
            self.info_vars['status'].set(f"Status: Training... {ep_done}/{episodes}")
            eval_res = evaluate(self.agent, episodes=200, deterministic=True)
            self.info_vars['last_reward'].set(f"Eval win rate (200): {eval_res['win_rate']:.3f}")
            time.sleep(0.01)
        elapsed = time.time() - start_time
        self.train_btn.config(state='normal')
        self.stop_train_btn.config(state='disabled')
        if self.training_stop:
            self.info_vars['status'].set(f"Status: Training stopped at {ep_done} episodes. Time: {elapsed:.1f}s")
        else:
            self.info_vars['status'].set(f"Status: Training complete ({ep_done} episodes). Time: {elapsed:.1f}s")
        self.training_thread = None

    def evaluate_agent(self):
        self.update_params_from_inputs()
        self.info_vars['status'].set("Status: Evaluating...")
        self.root.update()
        res = evaluate(self.agent, episodes=1000, deterministic=True)
        msg = f"Evaluation (1000 games) - Wins: {res['wins']}, Losses: {res['losses']}, Draws: {res['draws']}\nWin rate: {res['win_rate']:.3f}"
        messagebox.showinfo("Evaluation Results", msg)
        self.info_vars['status'].set("Status: Evaluation complete")
        self.info_vars['last_reward'].set(f"Eval win rate: {res['win_rate']:.3f}")

    def agent_vs_random(self):
        if self.training_thread and self.training_thread.is_alive():
            messagebox.showinfo("Busy", "Training is running—please stop training to run demonstration.")
            return
        self.reset_board()
        t = threading.Thread(target=self._agent_vs_random_worker, daemon=True)
        t.start()

    def _agent_vs_random_worker(self):
        self.info_vars['status'].set("Status: Agent vs Random (running)...")
        state = tuple([EMPTY] * 9)
        self.state = state
        self.update_ui_from_state()
        current_player = AGENT if np.random.rand() < 0.5 else OPPONENT
        while True:
            time.sleep(0.4)
            if current_player == AGENT:
                valid = available_actions(state)
                a = self.agent.choose_action(state, valid, explore=False)
                state, r, done, winner = step(state, a, AGENT)
                self.state = state
                self.update_ui_from_state(highlight_action=a)
                self.info_vars['last_reward'].set(f"Last reward: {r:.3f}")
                if done:
                    if winner == AGENT:
                        self.info_vars['status'].set("Status: Agent (X) wins!")
                    elif winner == OPPONENT:
                        self.info_vars['status'].set("Status: Opponent (O) wins!")
                    else:
                        self.info_vars['status'].set("Status: Draw!")
                    break
                current_player = OPPONENT
            else:
                valid = available_actions(state)
                a = np.random.choice(valid)
                state, r, done, winner = step(state, a, OPPONENT)
                self.state = state
                self.update_ui_from_state(highlight_action=a)
                if done:
                    if winner == AGENT:
                        self.info_vars['status'].set("Status: Agent (X) wins!")
                    elif winner == OPPONENT:
                        self.info_vars['status'].set("Status: Opponent (O) wins!")
                    else:
                        self.info_vars['status'].set("Status: Draw!")
                    break
                current_player = AGENT

    def reset_for_human(self):
        self.reset_board()
        self.info_vars['status'].set("Status: Human vs Agent - You are O")

    def on_quit(self):
        if messagebox.askokcancel("Quit", "Do you really want to quit?"):
            self.training_stop = True
            self.root.destroy()

def main():
    root = tk.Tk()
    app = TicTacToeUI(root)
    root.mainloop()

if __name__ == '__main__':
    main()
