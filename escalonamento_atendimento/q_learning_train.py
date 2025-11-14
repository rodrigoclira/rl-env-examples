import numpy as np
import matplotlib.pyplot as plt
from scheduling_env import SchedulingEnv


class QLearningAgent:
    """Agente Q-Learning para ambiente discreto"""

    def __init__(self, n_actions, state_bins, learning_rate=0.1, discount_factor=0.95, epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.01):
        self.n_actions = n_actions
        self.state_bins = state_bins
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min

        # Q-table: dimensões baseadas nos bins de discretização
        q_shape = tuple(state_bins) + (n_actions,)
        self.q_table = np.zeros(q_shape)

    def discretize_state(self, state, env_bounds):
        """Discretiza o estado contínuo em bins"""
        discretized = []
        for i, (s, bins) in enumerate(zip(state, self.state_bins)):
            low, high = env_bounds[i]
            bin_edges = np.linspace(low, high, bins + 1)
            idx = np.digitize(s, bin_edges) - 1
            idx = np.clip(idx, 0, bins - 1)
            discretized.append(idx)
        return tuple(discretized)

    def get_action(self, state):
        """Escolhe ação usando epsilon-greedy"""
        if np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)
        else:
            return np.argmax(self.q_table[state])

    def update(self, state, action, reward, next_state, done):
        """Atualiza Q-table usando Q-Learning"""
        current_q = self.q_table[state][action]

        if done:
            target_q = reward
        else:
            target_q = reward + self.gamma * np.max(self.q_table[next_state])

        # Atualização Q-Learning
        self.q_table[state][action] = current_q + self.lr * (target_q - current_q)

    def decay_epsilon(self):
        """Decai epsilon para reduzir exploração ao longo do tempo"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


def train_q_learning(episodes=1000, render_interval=100):
    """Treina agente Q-Learning no ambiente de escalonamento de atendimento"""

    env = SchedulingEnv(max_doctors=5)

    # Definir bins para discretização dos estados
    # [fila_espera, medicos_disponiveis, hora]
    state_bins = [21, 6, 24]  # Discretização para cada dimensão

    # Limites do ambiente
    env_bounds = [
        (0, 20),   # fila_espera
        (0, 5),    # medicos_disponiveis
        (0, 23)    # hora
    ]

    agent = QLearningAgent(
        n_actions=env.action_space.n,
        state_bins=state_bins,
        learning_rate=0.1,
        discount_factor=0.95,
        epsilon=1.0,
        epsilon_decay=0.995,
        epsilon_min=0.01
    )

    # Métricas de treinamento
    episode_rewards = []
    moving_avg_rewards = []
    patients_served = []
    avg_queue_size = []

    print("Iniciando treinamento do sistema de escalonamento de atendimento...\n")

    for episode in range(episodes):
        state, _ = env.reset()
        state_discrete = agent.discretize_state(state, env_bounds)
        total_reward = 0
        done = False
        queue_sizes = []

        while not done:
            # Escolhe e executa ação
            action = agent.get_action(state_discrete)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            queue_sizes.append(next_state[0])

            next_state_discrete = agent.discretize_state(next_state, env_bounds)

            # Atualiza Q-table
            agent.update(state_discrete, action, reward, next_state_discrete, done)

            state_discrete = next_state_discrete
            total_reward += reward

        # Decai epsilon
        agent.decay_epsilon()

        # Armazena métricas
        episode_rewards.append(total_reward)
        patients_served.append(env.total_patients_served)
        avg_queue_size.append(np.mean(queue_sizes))
        moving_avg = np.mean(episode_rewards[-100:]) if len(episode_rewards) >= 100 else np.mean(episode_rewards)
        moving_avg_rewards.append(moving_avg)

        # Exibe progresso
        if (episode + 1) % render_interval == 0:
            avg_patients = np.mean(patients_served[-100:]) if len(patients_served) >= 100 else np.mean(patients_served)
            avg_queue = np.mean(avg_queue_size[-100:]) if len(avg_queue_size) >= 100 else np.mean(avg_queue_size)
            print(f"Episódio {episode + 1}/{episodes} | "
                  f"Reward: {total_reward:.2f} | "
                  f"Média (100 eps): {moving_avg:.2f} | "
                  f"Pacientes: {avg_patients:.1f} | "
                  f"Fila média: {avg_queue:.1f} | "
                  f"Epsilon: {agent.epsilon:.3f}")

    print("\nTreinamento concluído!\n")

    # Plota resultados
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Reward por episódio
    axes[0, 0].plot(episode_rewards, alpha=0.6, label='Reward por episódio')
    axes[0, 0].plot(moving_avg_rewards, linewidth=2, label='Média móvel (100 eps)')
    axes[0, 0].set_xlabel('Episódio')
    axes[0, 0].set_ylabel('Reward Total')
    axes[0, 0].set_title('Progresso do Treinamento - Q-Learning')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Média móvel
    axes[0, 1].plot(moving_avg_rewards, color='orange')
    axes[0, 1].set_xlabel('Episódio')
    axes[0, 1].set_ylabel('Reward Médio (100 episódios)')
    axes[0, 1].set_title('Média Móvel de Recompensas')
    axes[0, 1].grid(True, alpha=0.3)

    # Pacientes atendidos
    axes[1, 0].plot(patients_served, alpha=0.6, color='green')
    patients_moving_avg = [np.mean(patients_served[max(0, i-100):i+1]) for i in range(len(patients_served))]
    axes[1, 0].plot(patients_moving_avg, linewidth=2, color='darkgreen', label='Média móvel')
    axes[1, 0].set_xlabel('Episódio')
    axes[1, 0].set_ylabel('Pacientes Atendidos')
    axes[1, 0].set_title('Pacientes Atendidos por Episódio')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # Tamanho médio da fila
    axes[1, 1].plot(avg_queue_size, alpha=0.6, color='red')
    queue_moving_avg = [np.mean(avg_queue_size[max(0, i-100):i+1]) for i in range(len(avg_queue_size))]
    axes[1, 1].plot(queue_moving_avg, linewidth=2, color='darkred', label='Média móvel')
    axes[1, 1].set_xlabel('Episódio')
    axes[1, 1].set_ylabel('Tamanho Médio da Fila')
    axes[1, 1].set_title('Fila Média por Episódio')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('escalonamento_atendimento/training_results.png', dpi=150)
    print("Gráfico salvo em: escalonamento_atendimento/training_results.png")

    return agent, env, env_bounds


def test_agent(agent, env, env_bounds, num_episodes=5):
    """Testa o agente treinado"""
    print("\n" + "="*70)
    print("TESTANDO AGENTE DE ESCALONAMENTO")
    print("="*70 + "\n")

    total_rewards = []
    total_patients = []
    total_avg_queue = []

    for episode in range(num_episodes):
        state, _ = env.reset()
        state_discrete = agent.discretize_state(state, env_bounds)
        episode_reward = 0
        done = False
        step = 0
        queue_sizes = []

        print(f"\n--- Episódio de Teste {episode + 1} ---")

        while not done:
            # Usa política gananciosa (epsilon = 0)
            action = np.argmax(agent.q_table[state_discrete])

            if action < 5:
                action_name = f"Alocar para Médico {action}"
            else:
                action_name = "Adiar atendimento"

            state_cont, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            queue_sizes.append(state_cont[0])

            if step % 24 == 0:  # Mostra alguns passos
                print(f"Step {step}: Fila={int(state[0])} | "
                      f"Médicos disponíveis={int(state[1])}/5 | "
                      f"Hora={int(state[2]):02d}:00 | "
                      f"Ação={action_name} | "
                      f"Reward={reward:.2f}")

            state = state_cont
            state_discrete = agent.discretize_state(state_cont, env_bounds)
            episode_reward += reward
            step += 1

        total_rewards.append(episode_reward)
        total_patients.append(env.total_patients_served)
        total_avg_queue.append(np.mean(queue_sizes))
        print(f"\nReward total: {episode_reward:.2f} | "
              f"Pacientes atendidos: {env.total_patients_served} | "
              f"Fila média: {np.mean(queue_sizes):.2f}")

    print(f"\n{'='*70}")
    print(f"RESULTADOS EM {num_episodes} EPISÓDIOS DE TESTE:")
    print(f"Reward médio: {np.mean(total_rewards):.2f} ± {np.std(total_rewards):.2f}")
    print(f"Pacientes atendidos (média): {np.mean(total_patients):.2f} ± {np.std(total_patients):.2f}")
    print(f"Tamanho médio da fila: {np.mean(total_avg_queue):.2f} ± {np.std(total_avg_queue):.2f}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    # Treina o agente
    agent, env, env_bounds = train_q_learning(episodes=1000, render_interval=100)

    # Testa o agente
    test_agent(agent, env, env_bounds, num_episodes=5)
