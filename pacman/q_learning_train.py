import numpy as np
import matplotlib.pyplot as plt
from pacman_env import PacmanEnv


class QLearningAgentPacman:
    """
    Agente Q-Learning para Pacman com feature engineering.

    Devido ao espaço de estados muito grande do Pacman,
    usamos features extraídas ao invés do estado completo.
    """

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

    def extract_features(self, state, grid_size):
        """
        Extrai features relevantes do estado bruto para reduzir dimensionalidade.

        Features:
        1. Posição do Pacman (discretizada em quadrantes)
        2. Distância ao fantasma mais próximo (discretizada)
        3. Se há powerup ativo (booleano)
        4. Número de pastilhas restantes (discretizado)
        5. Direção do fantasma mais próximo (4 direções + sem fantasma próximo)
        """
        pacman_x, pacman_y = int(state[0]), int(state[1])

        # Feature 1: Quadrante do Pacman (0-3)
        quadrant = (pacman_x // (grid_size // 2)) * 2 + (pacman_y // (grid_size // 2))
        quadrant = min(quadrant, 3)

        # Feature 2-3: Distância e direção ao fantasma mais próximo
        num_ghosts = (len(state) - 4) // 2  # Calcula número de fantasmas
        min_dist = float('inf')
        ghost_direction = 4  # 0=cima, 1=baixo, 2=esquerda, 3=direita, 4=nenhum próximo

        for i in range(num_ghosts):
            ghost_x = int(state[2 + i*2])
            ghost_y = int(state[2 + i*2 + 1])
            dist = abs(pacman_x - ghost_x) + abs(pacman_y - ghost_y)  # Manhattan distance

            if dist < min_dist:
                min_dist = dist
                # Determina direção
                dx = ghost_x - pacman_x
                dy = ghost_y - pacman_y
                if abs(dx) > abs(dy):
                    ghost_direction = 1 if dx > 0 else 0  # baixo ou cima
                else:
                    ghost_direction = 3 if dy > 0 else 2  # direita ou esquerda

        # Discretiza distância: 0=muito perto(<3), 1=perto(3-6), 2=longe(>6)
        if min_dist < 3:
            dist_category = 0
        elif min_dist < 6:
            dist_category = 1
        else:
            dist_category = 2

        # Feature 4: Powerup ativo (0 ou 1)
        powerup_active = 1 if state[-2] > 0 else 0

        # Feature 5: Pastilhas restantes (discretizado em 4 categorias)
        pellets = int(state[-1])
        if pellets > 30:
            pellets_category = 3
        elif pellets > 15:
            pellets_category = 2
        elif pellets > 5:
            pellets_category = 1
        else:
            pellets_category = 0

        return (quadrant, dist_category, ghost_direction, powerup_active, pellets_category)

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


def train_q_learning(episodes=2000, render_interval=200, grid_size=10):
    """Treina agente Q-Learning no ambiente Pacman"""

    env = PacmanEnv(grid_size=grid_size, num_ghosts=3)

    # Features: [quadrante(4), distância_fantasma(3), direção_fantasma(5), powerup(2), pellets(4)]
    state_bins = [4, 3, 5, 2, 4]

    agent = QLearningAgentPacman(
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
    pellets_collected = []
    survival_steps = []

    print("Iniciando treinamento do Pacman com Q-Learning...\n")
    print("Nota: O Pacman é um ambiente complexo, então o treinamento pode levar mais tempo.\n")

    for episode in range(episodes):
        state, _ = env.reset()
        state_features = agent.extract_features(state, grid_size)
        total_reward = 0
        done = False
        steps = 0

        while not done:
            # Escolhe e executa ação
            action = agent.get_action(state_features)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            steps += 1

            next_state_features = agent.extract_features(next_state, grid_size)

            # Atualiza Q-table
            agent.update(state_features, action, reward, next_state_features, done)

            state_features = next_state_features
            total_reward += reward

        # Decai epsilon
        agent.decay_epsilon()

        # Armazena métricas
        episode_rewards.append(total_reward)
        pellets_collected.append(env.pellets_collected)
        survival_steps.append(steps)
        moving_avg = np.mean(episode_rewards[-100:]) if len(episode_rewards) >= 100 else np.mean(episode_rewards)
        moving_avg_rewards.append(moving_avg)

        # Exibe progresso
        if (episode + 1) % render_interval == 0:
            avg_pellets = np.mean(pellets_collected[-100:]) if len(pellets_collected) >= 100 else np.mean(pellets_collected)
            avg_steps = np.mean(survival_steps[-100:]) if len(survival_steps) >= 100 else np.mean(survival_steps)
            print(f"Episódio {episode + 1}/{episodes} | "
                  f"Reward: {total_reward:.2f} | "
                  f"Média (100 eps): {moving_avg:.2f} | "
                  f"Pastilhas: {avg_pellets:.1f} | "
                  f"Steps: {avg_steps:.1f} | "
                  f"Epsilon: {agent.epsilon:.3f}")

    print("\nTreinamento concluído!\n")

    # Plota resultados
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Reward por episódio
    axes[0, 0].plot(episode_rewards, alpha=0.6, label='Reward por episódio')
    axes[0, 0].plot(moving_avg_rewards, linewidth=2, label='Média móvel (100 eps)')
    axes[0, 0].set_xlabel('Episódio')
    axes[0, 0].set_ylabel('Reward Total')
    axes[0, 0].set_title('Progresso do Treinamento - Pacman Q-Learning')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Média móvel
    axes[0, 1].plot(moving_avg_rewards, color='orange')
    axes[0, 1].set_xlabel('Episódio')
    axes[0, 1].set_ylabel('Reward Médio (100 episódios)')
    axes[0, 1].set_title('Média Móvel de Recompensas')
    axes[0, 1].grid(True, alpha=0.3)

    # Pastilhas coletadas
    axes[1, 0].plot(pellets_collected, alpha=0.6, color='green')
    pellets_moving_avg = [np.mean(pellets_collected[max(0, i-100):i+1]) for i in range(len(pellets_collected))]
    axes[1, 0].plot(pellets_moving_avg, linewidth=2, color='darkgreen', label='Média móvel')
    axes[1, 0].set_xlabel('Episódio')
    axes[1, 0].set_ylabel('Pastilhas Coletadas')
    axes[1, 0].set_title('Pastilhas Coletadas por Episódio')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # Steps de sobrevivência
    axes[1, 1].plot(survival_steps, alpha=0.6, color='blue')
    steps_moving_avg = [np.mean(survival_steps[max(0, i-100):i+1]) for i in range(len(survival_steps))]
    axes[1, 1].plot(steps_moving_avg, linewidth=2, color='darkblue', label='Média móvel')
    axes[1, 1].set_xlabel('Episódio')
    axes[1, 1].set_ylabel('Steps de Sobrevivência')
    axes[1, 1].set_title('Duração do Episódio')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('pacman/training_results.png', dpi=150)
    print("Gráfico salvo em: pacman/training_results.png")

    return agent, env


def test_agent(agent, env, num_episodes=5):
    """Testa o agente treinado com visualização"""
    print("\n" + "="*70)
    print("TESTANDO AGENTE PACMAN")
    print("="*70 + "\n")

    total_rewards = []
    total_pellets = []
    total_steps = []

    for episode in range(num_episodes):
        state, _ = env.reset()
        state_features = agent.extract_features(state, env.grid_size)
        episode_reward = 0
        done = False
        step = 0

        print(f"\n--- Episódio de Teste {episode + 1} ---")

        # Mostra estado inicial
        env.render('ansi')

        while not done and step < 100:  # Limita visualização
            # Usa política gananciosa (epsilon = 0)
            action = np.argmax(agent.q_table[state_features])

            actions_names = ['Cima', 'Baixo', 'Esquerda', 'Direita', 'Parado']

            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            state_features = agent.extract_features(state, env.grid_size)
            episode_reward += reward
            step += 1

            # Mostra alguns frames
            if step % 20 == 0 or done:
                print(f"\nStep {step}: Ação={actions_names[action]} | Reward acumulado={episode_reward:.2f}")
                env.render('ansi')

        total_rewards.append(episode_reward)
        total_pellets.append(env.pellets_collected)
        total_steps.append(step)
        print(f"\nReward total: {episode_reward:.2f} | "
              f"Pastilhas: {env.pellets_collected}/{env.initial_pellets} | "
              f"Steps: {step}")

    print(f"\n{'='*70}")
    print(f"RESULTADOS EM {num_episodes} EPISÓDIOS DE TESTE:")
    print(f"Reward médio: {np.mean(total_rewards):.2f} ± {np.std(total_rewards):.2f}")
    print(f"Pastilhas coletadas (média): {np.mean(total_pellets):.2f} ± {np.std(total_pellets):.2f}")
    print(f"Steps médios: {np.mean(total_steps):.2f} ± {np.std(total_steps):.2f}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    # Treina o agente
    agent, env = train_q_learning(episodes=2000, render_interval=200, grid_size=10)

    # Testa o agente
    test_agent(agent, env, num_episodes=3)
