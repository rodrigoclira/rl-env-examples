import gymnasium as gym
from gymnasium import spaces
import numpy as np


class SolarEnergyEnv(gym.Env):
    """
    Ambiente de Gestão de Energia Solar para Reinforcement Learning.

    O agente gerencia um sistema de energia solar com bateria e conexão à rede.

    Estados:
    - hora_do_dia: 0-23 (hora do dia)
    - radiacao_solar: 0-100 (índice de radiação solar)
    - nivel_bateria: 0-100 (percentual de carga da bateria)
    - demanda_energia: 0-100 (demanda atual de energia)

    Ações:
    - 0: Vender energia excedente para a rede
    - 1: Armazenar energia na bateria
    - 2: Usar energia da bateria
    - 3: Comprar energia da rede

    Recompensas:
    - Positiva: vender energia, usar energia solar/bateria eficientemente
    - Negativa: comprar energia da rede, desperdiçar energia, bateria vazia quando necessário
    """

    metadata = {'render_modes': ['human']}

    def __init__(self):
        super(SolarEnergyEnv, self).__init__()

        # Espaços de ação e observação
        self.action_space = spaces.Discrete(4)

        # Estado: [hora, radiação, bateria, demanda]
        self.observation_space = spaces.Box(
            low=np.array([0, 0, 0, 0]),
            high=np.array([23, 100, 100, 100]),
            dtype=np.float32
        )

        # Parâmetros do sistema
        self.max_battery_capacity = 100
        self.battery_efficiency = 0.9  # 90% de eficiência
        self.solar_panel_capacity = 50  # Capacidade máxima de geração

        # Preços (em unidades monetárias fictícias)
        self.price_sell = 0.5  # Preço de venda
        self.price_buy = 1.0   # Preço de compra

        self.reset()

    def _get_solar_radiation(self, hour):
        """Calcula radiação solar baseada na hora do dia (curva sinusoidal)"""
        if 6 <= hour <= 18:
            # Pico ao meio-dia
            return 100 * np.sin(np.pi * (hour - 6) / 12)
        return 0

    def _get_energy_demand(self):
        """Simula demanda de energia com variação aleatória"""
        # Demanda base varia com hora do dia
        hour = self.current_hour
        if 6 <= hour <= 9 or 17 <= hour <= 22:
            base_demand = 60  # Picos manhã e noite
        elif 10 <= hour <= 16:
            base_demand = 40  # Demanda moderada
        else:
            base_demand = 20  # Demanda baixa (madrugada)

        # Adiciona variação aleatória
        return np.clip(base_demand + np.random.randn() * 10, 0, 100)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Estado inicial
        self.current_hour = np.random.randint(0, 24)
        self.battery_level = 50.0  # Começa com bateria pela metade
        self.total_reward = 0
        self.steps = 0

        # Calcula valores iniciais
        self.solar_radiation = self._get_solar_radiation(self.current_hour)
        self.energy_demand = self._get_energy_demand()

        state = np.array([
            self.current_hour,
            self.solar_radiation,
            self.battery_level,
            self.energy_demand
        ], dtype=np.float32)

        return state, {}

    def step(self, action):
        # Geração solar atual
        solar_generation = (self.solar_radiation / 100) * self.solar_panel_capacity

        reward = 0
        energy_deficit = self.energy_demand - solar_generation

        # Processa ação
        if action == 0:  # Vender energia excedente
            if solar_generation > self.energy_demand:
                excess = solar_generation - self.energy_demand
                reward += excess * self.price_sell
            else:
                # Penalidade por tentar vender quando não há excedente
                reward -= 5
                # Precisa comprar da rede
                reward -= energy_deficit * self.price_buy

        elif action == 1:  # Armazenar na bateria
            if solar_generation > self.energy_demand:
                excess = solar_generation - self.energy_demand
                storage = min(excess * self.battery_efficiency,
                            self.max_battery_capacity - self.battery_level)
                self.battery_level += storage
                reward += 2  # Pequena recompensa por armazenar
            else:
                # Não há energia para armazenar
                reward -= 5
                # Precisa comprar da rede
                reward -= energy_deficit * self.price_buy

        elif action == 2:  # Usar bateria
            if energy_deficit > 0:
                battery_use = min(energy_deficit, self.battery_level)
                self.battery_level -= battery_use
                remaining_deficit = energy_deficit - battery_use

                if remaining_deficit > 0:
                    # Ainda precisa comprar um pouco da rede
                    reward -= remaining_deficit * self.price_buy
                else:
                    # Conseguiu suprir com bateria
                    reward += 3
            else:
                # Não precisava da bateria
                reward -= 2

        elif action == 3:  # Comprar da rede
            if energy_deficit > 0:
                reward -= energy_deficit * self.price_buy
            else:
                # Penalidade por comprar quando não precisa
                reward -= 10

        # Penalidade por bateria muito baixa ou muito cheia
        if self.battery_level < 10:
            reward -= 5
        if self.battery_level > 95 and solar_generation > self.energy_demand:
            reward -= 3  # Desperdiçando energia solar

        # Avança o tempo
        self.steps += 1
        self.current_hour = (self.current_hour + 1) % 24
        self.solar_radiation = self._get_solar_radiation(self.current_hour)
        self.energy_demand = self._get_energy_demand()

        # Próximo estado
        state = np.array([
            self.current_hour,
            self.solar_radiation,
            self.battery_level,
            self.energy_demand
        ], dtype=np.float32)

        # Episódio termina após 24 horas (1 dia)
        terminated = self.steps >= 24
        truncated = False

        self.total_reward += reward

        return state, reward, terminated, truncated, {}

    def render(self):
        print(f"Hora: {int(self.current_hour):02d}:00 | "
              f"Radiação: {self.solar_radiation:.1f}% | "
              f"Bateria: {self.battery_level:.1f}% | "
              f"Demanda: {self.energy_demand:.1f} | "
              f"Reward Total: {self.total_reward:.2f}")
