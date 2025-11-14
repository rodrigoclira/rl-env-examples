import gymnasium as gym
from gymnasium import spaces
import numpy as np


class IrrigationEnv(gym.Env):
    """
    Ambiente de Irrigação Inteligente para Reinforcement Learning.

    O agente controla um sistema de irrigação agrícola.

    Estados:
    - umidade_solo: 0-100 (percentual de umidade do solo)
    - previsao_chuva: 0-100 (probabilidade de chuva nas próximas horas)
    - fase_cultura: 0-3 (germinação=0, crescimento=1, floração=2, colheita=3)

    Ações:
    - 0: Não irrigar
    - 1: Irrigar pouco (10-20% de água)
    - 2: Irrigar muito (30-50% de água)

    Recompensas:
    - Positiva: manter umidade ideal para a fase da cultura, economizar água
    - Negativa: umidade inadequada, desperdício de água, irrigar quando vai chover
    """

    metadata = {'render_modes': ['human']}

    def __init__(self):
        super(IrrigationEnv, self).__init__()

        # Espaços de ação e observação
        self.action_space = spaces.Discrete(3)

        # Estado: [umidade_solo, previsao_chuva, fase_cultura]
        self.observation_space = spaces.Box(
            low=np.array([0, 0, 0]),
            high=np.array([100, 100, 3]),
            dtype=np.float32
        )

        # Parâmetros do sistema
        # Umidade ideal para cada fase da cultura (min, max)
        self.ideal_humidity = {
            0: (60, 80),   # Germinação: precisa bastante água
            1: (50, 70),   # Crescimento: moderado
            2: (65, 85),   # Floração: precisa mais água
            3: (40, 60)    # Colheita: menos água
        }

        # Custo da água
        self.water_cost_light = 2   # Custo de irrigar pouco
        self.water_cost_heavy = 5   # Custo de irrigar muito

        self.reset()

    def _evapotranspiration(self):
        """Calcula evapotranspiração (perda de água do solo)"""
        # Depende da fase da cultura e condições ambientais
        base_evap = {0: 5, 1: 8, 2: 10, 3: 6}[self.crop_phase]

        # Adiciona variação aleatória
        evap = base_evap + np.random.randn() * 2
        return max(0, evap)

    def _rain_occurs(self):
        """Determina se vai chover baseado na previsão"""
        return np.random.random() * 100 < self.rain_forecast

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Estado inicial
        self.soil_humidity = np.random.uniform(40, 70)
        self.rain_forecast = np.random.uniform(0, 100)
        self.crop_phase = 0  # Começa na germinação
        self.day = 0
        self.total_reward = 0
        self.total_water_used = 0

        state = np.array([
            self.soil_humidity,
            self.rain_forecast,
            self.crop_phase
        ], dtype=np.float32)

        return state, {}

    def step(self, action):
        reward = 0

        # Aplica irrigação baseada na ação
        water_added = 0
        if action == 0:  # Não irrigar
            water_added = 0
        elif action == 1:  # Irrigar pouco
            water_added = np.random.uniform(10, 20)
            reward -= self.water_cost_light
            self.total_water_used += water_added
        elif action == 2:  # Irrigar muito
            water_added = np.random.uniform(30, 50)
            reward -= self.water_cost_heavy
            self.total_water_used += water_added

        # Aplica irrigação ao solo
        self.soil_humidity = min(100, self.soil_humidity + water_added)

        # Verifica se vai chover
        if self._rain_occurs():
            rain_amount = np.random.uniform(15, 35)
            self.soil_humidity = min(100, self.soil_humidity + rain_amount)

            # Penalidade se irrigou muito antes da chuva
            if action == 2:
                reward -= 10  # Desperdiçou água
            elif action == 1:
                reward -= 5

        # Evapontranspiração (perda de água)
        evap = self._evapotranspiration()
        self.soil_humidity = max(0, self.soil_humidity - evap)

        # Avalia se a umidade está ideal para a fase
        min_ideal, max_ideal = self.ideal_humidity[self.crop_phase]

        if min_ideal <= self.soil_humidity <= max_ideal:
            # Umidade ideal!
            reward += 15
        elif self.soil_humidity < min_ideal:
            # Solo muito seco - penalidade proporcional ao déficit
            deficit = min_ideal - self.soil_humidity
            reward -= deficit * 0.5
        else:
            # Solo muito úmido - penalidade menor
            excess = self.soil_humidity - max_ideal
            reward -= excess * 0.3

        # Bônus por economizar água quando possível
        if action == 0 and min_ideal <= self.soil_humidity <= max_ideal:
            reward += 5  # Não irrigou e umidade está boa

        # Penalidade por irrigar muito quando previsão de chuva é alta
        if action == 2 and self.rain_forecast > 70:
            reward -= 8

        # Avança o dia
        self.day += 1

        # Atualiza fase da cultura (ciclo de 30 dias)
        if self.day % 8 == 0:
            self.crop_phase = min(3, self.crop_phase + 1)

        # Nova previsão de chuva para o próximo passo
        # Mantém alguma correlação com previsão anterior
        self.rain_forecast = np.clip(
            self.rain_forecast + np.random.randn() * 20,
            0, 100
        )

        # Próximo estado
        state = np.array([
            self.soil_humidity,
            self.rain_forecast,
            self.crop_phase
        ], dtype=np.float32)

        # Episódio termina após 32 dias (um ciclo completo da cultura)
        terminated = self.day >= 32
        truncated = False

        self.total_reward += reward

        return state, reward, terminated, truncated, {}

    def render(self):
        phases = ['Germinação', 'Crescimento', 'Floração', 'Colheita']
        min_ideal, max_ideal = self.ideal_humidity[self.crop_phase]

        print(f"Dia: {self.day:02d} | "
              f"Fase: {phases[self.crop_phase]} | "
              f"Umidade: {self.soil_humidity:.1f}% (ideal: {min_ideal}-{max_ideal}%) | "
              f"Prev.Chuva: {self.rain_forecast:.1f}% | "
              f"Água usada: {self.total_water_used:.1f} | "
              f"Reward: {self.total_reward:.2f}")
