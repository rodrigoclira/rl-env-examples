import numpy as np
import matplotlib.pyplot as plt
from solar_energy_env import SolarEnergyEnv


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
    """Treina agente Q-Learning no ambiente de energia solar"""

    env = SolarEnergyEnv()

    # Definir bins para discretização dos estados
    # [hora, radiação, bateria, demanda]
    state_bins = [24, 10, 10, 10]  # Discretização para cada dimensão

    # Limites do ambiente
    env_bounds = [
        (0, 23),    # hora
        (0, 100),   # radiação
        (0, 100),   # bateria
        (0, 100)    # demanda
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

    print("Iniciando treinamento...\n")

    for episode in range(episodes):
        state, _ = env.reset()
        state_discrete = agent.discretize_state(state, env_bounds)
        total_reward = 0
        done = False

        while not done:
            # Escolhe e executa ação
            action = agent.get_action(state_discrete)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            next_state_discrete = agent.discretize_state(next_state, env_bounds)

            # Atualiza Q-table
            agent.update(state_discrete, action, reward, next_state_discrete, done)

            state_discrete = next_state_discrete
            total_reward += reward

        # Decai epsilon
        agent.decay_epsilon()

        # Armazena métricas
        episode_rewards.append(total_reward)
        moving_avg = np.mean(episode_rewards[-100:]) if len(episode_rewards) >= 100 else np.mean(episode_rewards)
        moving_avg_rewards.append(moving_avg)

        # Exibe progresso
        if (episode + 1) % render_interval == 0:
            print(f"Episódio {episode + 1}/{episodes} | "
                  f"Reward: {total_reward:.2f} | "
                  f"Média (100 eps): {moving_avg:.2f} | "
                  f"Epsilon: {agent.epsilon:.3f}")

    print("\nTreinamento concluído!\n")

    # Plota resultados
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(episode_rewards, alpha=0.6, label='Reward por episódio')
    plt.plot(moving_avg_rewards, linewidth=2, label='Média móvel (100 eps)')
    plt.xlabel('Episódio')
    plt.ylabel('Reward Total')
    plt.title('Progresso do Treinamento - Q-Learning')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(moving_avg_rewards)
    plt.xlabel('Episódio')
    plt.ylabel('Reward Médio (100 episódios)')
    plt.title('Média Móvel de Recompensas')
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('energia_solar/training_results.png', dpi=150)
    print("Gráfico salvo em: energia_solar/training_results.png")

    return agent, env, env_bounds


def test_agent(agent, env, env_bounds, num_episodes=10):
    """Testa o agente treinado"""
    print("\n" + "="*60)
    print("TESTANDO AGENTE TREINADO")
    print("="*60 + "\n")

    total_rewards = []

    for episode in range(num_episodes):
        state, _ = env.reset()
        state_discrete = agent.discretize_state(state, env_bounds)
        episode_reward = 0
        done = False
        step = 0

        print(f"\n--- Episódio de Teste {episode + 1} ---")

        while not done:
            # Usa política gananciosa (epsilon = 0)
            action = np.argmax(agent.q_table[state_discrete])

            actions_names = ['Vender', 'Armazenar', 'Usar Bateria', 'Comprar Rede']

            state_cont, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            print(f"Step {step}: Ação={actions_names[action]} | Reward={reward:.2f}")

            state_discrete = agent.discretize_state(state_cont, env_bounds)
            episode_reward += reward
            step += 1

        total_rewards.append(episode_reward)
        print(f"\nReward total do episódio: {episode_reward:.2f}")

    print(f"\n{'='*60}")
    print(f"Reward médio em {num_episodes} episódios de teste: {np.mean(total_rewards):.2f}")
    print(f"Desvio padrão: {np.std(total_rewards):.2f}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    # Treina o agente
    agent, env, env_bounds = train_q_learning(episodes=1000, render_interval=100)

    # Testa o agente
    test_agent(agent, env, env_bounds, num_episodes=5)
