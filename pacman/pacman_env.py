import gymnasium as gym
from gymnasium import spaces
import numpy as np


class PacmanEnv(gym.Env):
    """
    Ambiente simplificado do Pac-Man para Reinforcement Learning.

    Elementos:
    - Pac-Man (agente): navega pelo labirinto
    - Pastilhas: pontos normais (+10)
    - Power Pellets: pontos especiais (+50, fantasmas ficam vulneráveis)
    - Fantasmas: inimigos que perseguem o Pac-Man
    - Paredes: obstáculos

    Objetivo: Maximizar pontuação coletando pastilhas enquanto evita (ou come) fantasmas

    Observações:
    - Posição do Pac-Man (x, y)
    - Posições dos fantasmas (x, y) para cada fantasma
    - Estado de power-up (tempo restante)
    - Número de pastilhas restantes

    Ações:
    - 0: Cima
    - 1: Baixo
    - 2: Esquerda
    - 3: Direita
    - 4: Ficar parado
    """

    metadata = {'render_modes': ['human', 'ansi']}

    def __init__(self, grid_size=10, num_ghosts=3):
        super(PacmanEnv, self).__init__()

        self.grid_size = grid_size
        self.num_ghosts = num_ghosts

        # Ações: 0=cima, 1=baixo, 2=esquerda, 3=direita, 4=ficar parado
        self.action_space = spaces.Discrete(5)

        # Observação:
        # [pacman_x, pacman_y, ghost1_x, ghost1_y, ..., ghostN_x, ghostN_y, powerup_time, pellets_left]
        obs_size = 2 + (num_ghosts * 2) + 2  # pacman(2) + ghosts(2*N) + powerup(1) + pellets(1)

        self.observation_space = spaces.Box(
            low=0,
            high=max(grid_size, 100),  # 100 para pellets
            shape=(obs_size,),
            dtype=np.float32
        )

        # Parâmetros do jogo
        self.pellet_reward = 10
        self.power_pellet_reward = 50
        self.ghost_eaten_reward = 200
        self.death_penalty = -500
        self.powerup_duration = 10  # steps com power-up ativo

        self.reset()

    def _create_maze(self):
        """Cria um labirinto simples"""
        # 0 = caminho livre, 1 = parede, 2 = pastilha, 3 = power pellet
        maze = np.zeros((self.grid_size, self.grid_size), dtype=int)

        # Adiciona paredes nas bordas
        maze[0, :] = 1
        maze[-1, :] = 1
        maze[:, 0] = 1
        maze[:, -1] = 1

        # Adiciona algumas paredes internas aleatórias
        num_walls = self.grid_size // 2
        for _ in range(num_walls):
            x, y = np.random.randint(1, self.grid_size-1, 2)
            maze[x, y] = 1

        # Adiciona pastilhas normais
        for i in range(1, self.grid_size-1):
            for j in range(1, self.grid_size-1):
                if maze[i, j] == 0 and np.random.random() < 0.4:
                    maze[i, j] = 2

        # Adiciona power pellets (4 cantos aproximados)
        power_positions = [
            (2, 2),
            (2, self.grid_size-3),
            (self.grid_size-3, 2),
            (self.grid_size-3, self.grid_size-3)
        ]
        for x, y in power_positions:
            if maze[x, y] == 0:
                maze[x, y] = 3

        return maze

    def _get_free_position(self):
        """Retorna uma posição livre no labirinto"""
        while True:
            x, y = np.random.randint(1, self.grid_size-1, 2)
            if self.maze[x, y] == 0:
                return x, y

    def _is_valid_move(self, x, y):
        """Verifica se a posição é válida (não é parede)"""
        if x < 0 or x >= self.grid_size or y < 0 or y >= self.grid_size:
            return False
        return self.maze[x, y] != 1

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Cria labirinto
        self.maze = self._create_maze()

        # Posição inicial do Pac-Man
        self.pacman_pos = np.array([self.grid_size // 2, self.grid_size // 2])
        if self.maze[self.pacman_pos[0], self.pacman_pos[1]] == 1:
            self.pacman_pos = np.array(self._get_free_position())

        # Posições iniciais dos fantasmas
        self.ghost_positions = []
        for _ in range(self.num_ghosts):
            ghost_pos = self._get_free_position()
            self.ghost_positions.append(list(ghost_pos))

        # Estado do jogo
        self.powerup_timer = 0
        self.score = 0
        self.steps = 0
        self.pellets_collected = 0

        # Conta pastilhas iniciais
        self.initial_pellets = np.sum((self.maze == 2) | (self.maze == 3))
        self.pellets_remaining = self.initial_pellets

        return self._get_observation(), {}

    def _get_observation(self):
        """Retorna o estado atual do jogo"""
        obs = [self.pacman_pos[0], self.pacman_pos[1]]

        # Adiciona posições dos fantasmas
        for ghost_pos in self.ghost_positions:
            obs.extend(ghost_pos)

        # Adiciona estado de powerup e pastilhas restantes
        obs.append(self.powerup_timer)
        obs.append(self.pellets_remaining)

        return np.array(obs, dtype=np.float32)

    def _move_ghosts(self):
        """Move fantasmas em direção ao Pac-Man (comportamento simples)"""
        for i, ghost_pos in enumerate(self.ghost_positions):
            # Se está no modo vulnerável, fantasma se move aleatoriamente (fugindo)
            if self.powerup_timer > 0:
                direction = np.random.randint(0, 4)
            else:
                # Move em direção ao Pac-Man
                dx = np.sign(self.pacman_pos[0] - ghost_pos[0])
                dy = np.sign(self.pacman_pos[1] - ghost_pos[1])

                # Escolhe direção com maior diferença
                if abs(self.pacman_pos[0] - ghost_pos[0]) > abs(self.pacman_pos[1] - ghost_pos[1]):
                    if dx > 0:
                        direction = 1  # baixo
                    else:
                        direction = 0  # cima
                else:
                    if dy > 0:
                        direction = 3  # direita
                    else:
                        direction = 2  # esquerda

            # Aplica movimento
            new_pos = ghost_pos.copy()
            if direction == 0:  # cima
                new_pos[0] -= 1
            elif direction == 1:  # baixo
                new_pos[0] += 1
            elif direction == 2:  # esquerda
                new_pos[1] -= 1
            elif direction == 3:  # direita
                new_pos[1] += 1

            # Só move se for posição válida
            if self._is_valid_move(new_pos[0], new_pos[1]):
                self.ghost_positions[i] = new_pos

    def step(self, action):
        reward = 0
        self.steps += 1

        # Move Pac-Man
        new_pos = self.pacman_pos.copy()
        if action == 0:  # cima
            new_pos[0] -= 1
        elif action == 1:  # baixo
            new_pos[0] += 1
        elif action == 2:  # esquerda
            new_pos[1] -= 1
        elif action == 3:  # direita
            new_pos[1] += 1
        # action == 4: ficar parado

        # Verifica se movimento é válido
        if self._is_valid_move(new_pos[0], new_pos[1]):
            self.pacman_pos = new_pos
        else:
            # Penalidade pequena por tentar atravessar parede
            reward -= 1

        # Verifica coleta de pastilhas
        cell = self.maze[self.pacman_pos[0], self.pacman_pos[1]]
        if cell == 2:  # Pastilha normal
            reward += self.pellet_reward
            self.maze[self.pacman_pos[0], self.pacman_pos[1]] = 0
            self.pellets_collected += 1
            self.pellets_remaining -= 1
        elif cell == 3:  # Power pellet
            reward += self.power_pellet_reward
            self.maze[self.pacman_pos[0], self.pacman_pos[1]] = 0
            self.powerup_timer = self.powerup_duration
            self.pellets_collected += 1
            self.pellets_remaining -= 1

        # Move fantasmas
        self._move_ghosts()

        # Verifica colisão com fantasmas
        terminated = False
        for i, ghost_pos in enumerate(self.ghost_positions):
            if self.pacman_pos[0] == ghost_pos[0] and self.pacman_pos[1] == ghost_pos[1]:
                if self.powerup_timer > 0:
                    # Come fantasma!
                    reward += self.ghost_eaten_reward
                    # Reseta posição do fantasma
                    self.ghost_positions[i] = list(self._get_free_position())
                else:
                    # Morre!
                    reward += self.death_penalty
                    terminated = True

        # Atualiza powerup
        if self.powerup_timer > 0:
            self.powerup_timer -= 1

        # Pequena penalidade por step para incentivar eficiência
        reward -= 0.1

        # Verifica se coletou todas as pastilhas
        if self.pellets_remaining == 0:
            reward += 500  # Bônus por completar
            terminated = True

        # Termina se passou muito tempo
        if self.steps >= 500:
            terminated = True

        self.score += reward

        return self._get_observation(), reward, terminated, False, {}

    def render(self, mode='human'):
        """Renderiza o estado atual do jogo"""
        if mode == 'ansi':
            grid = np.full((self.grid_size, self.grid_size), ' ', dtype=str)

            # Paredes
            grid[self.maze == 1] = '#'
            # Pastilhas
            grid[self.maze == 2] = '.'
            # Power pellets
            grid[self.maze == 3] = 'O'

            # Fantasmas
            for ghost_pos in self.ghost_positions:
                if self.powerup_timer > 0:
                    grid[ghost_pos[0], ghost_pos[1]] = 'X'  # Vulnerável
                else:
                    grid[ghost_pos[0], ghost_pos[1]] = 'G'

            # Pac-Man
            grid[self.pacman_pos[0], self.pacman_pos[1]] = 'P'

            print("\n" + "="*self.grid_size*2)
            for row in grid:
                print(' '.join(row))
            print(f"Score: {self.score:.1f} | Powerup: {self.powerup_timer} | Pellets: {self.pellets_remaining}/{self.initial_pellets}")
            print("="*self.grid_size*2)

        elif mode == 'human':
            print(f"Pacman: {self.pacman_pos} | "
                  f"Ghosts: {self.ghost_positions} | "
                  f"Powerup: {self.powerup_timer} | "
                  f"Score: {self.score:.1f} | "
                  f"Pellets: {self.pellets_remaining}")
