import gymnasium as gym
from gymnasium import spaces
import numpy as np


class SchedulingEnv(gym.Env):
    """
    Ambiente de Escalonamento de Atendimento Médico para Reinforcement Learning.

    O agente gerencia a alocação de pacientes para médicos em um pronto-socorro.

    Estados:
    - fila_espera: 0-20 (número de pacientes aguardando)
    - medicos_disponiveis: 0-5 (número de médicos disponíveis)
    - hora: 0-23 (hora do dia)

    Ações:
    - 0-4: Alocar paciente para médico 0-4 (se disponível)
    - 5: Adiar atendimento (paciente continua na fila)

    Recompensas:
    - Positiva: atender pacientes eficientemente, reduzir fila
    - Negativa: fila muito grande, tempo de espera alto, médicos ociosos
    """

    metadata = {'render_modes': ['human']}

    def __init__(self, max_doctors=5):
        super(SchedulingEnv, self).__init__()

        self.max_doctors = max_doctors

        # Espaços de ação e observação
        # Ações: 0-4 = alocar para médico, 5 = adiar
        self.action_space = spaces.Discrete(max_doctors + 1)

        # Estado: [fila_espera, medicos_disponiveis, hora]
        self.observation_space = spaces.Box(
            low=np.array([0, 0, 0]),
            high=np.array([20, max_doctors, 23]),
            dtype=np.float32
        )

        # Parâmetros do sistema
        self.max_queue_size = 20

        # Tempo médio de atendimento (em steps)
        self.avg_service_time = 3

        # Taxa de chegada de pacientes por hora
        self.arrival_rates = {
            # Madrugada: baixa
            range(0, 6): 0.1,
            # Manhã: alta
            range(6, 12): 0.6,
            # Tarde: média
            range(12, 18): 0.4,
            # Noite: alta
            range(18, 22): 0.5,
            # Noite tardia: baixa
            range(22, 24): 0.2
        }

        self.reset()

    def _get_arrival_rate(self, hour):
        """Retorna taxa de chegada de pacientes baseada na hora"""
        for time_range, rate in self.arrival_rates.items():
            if hour in time_range:
                return rate
        return 0.3  # taxa padrão

    def _new_patients_arrive(self):
        """Simula chegada de novos pacientes"""
        arrival_rate = self._get_arrival_rate(self.current_hour)
        # Distribuição de Poisson para chegadas
        new_patients = np.random.poisson(arrival_rate)
        return new_patients

    def _update_doctors(self):
        """Atualiza status dos médicos (libera médicos que terminaram atendimento)"""
        for i in range(self.max_doctors):
            if self.doctor_busy_until[i] > 0:
                self.doctor_busy_until[i] -= 1

    def _get_available_doctors(self):
        """Retorna número de médicos disponíveis"""
        return np.sum(self.doctor_busy_until == 0)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Estado inicial
        self.queue_size = np.random.randint(0, 5)  # Começa com fila pequena
        self.current_hour = np.random.randint(0, 24)
        self.step_count = 0
        self.total_reward = 0

        # Status dos médicos (0 = disponível, >0 = ocupado por N steps)
        self.doctor_busy_until = np.zeros(self.max_doctors, dtype=int)

        # Métricas
        self.total_patients_served = 0
        self.total_wait_time = 0
        self.patients_waiting_time = []  # Tempo de espera de cada paciente na fila

        state = np.array([
            self.queue_size,
            self._get_available_doctors(),
            self.current_hour
        ], dtype=np.float32)

        return state, {}

    def step(self, action):
        reward = 0

        # Atualiza médicos (libera os que terminaram atendimento)
        self._update_doctors()

        available_doctors = self._get_available_doctors()

        # Processa ação
        if action < self.max_doctors:  # Alocar para médico específico
            doctor_id = action

            # Verifica se o médico está disponível e há pacientes na fila
            if self.doctor_busy_until[doctor_id] == 0 and self.queue_size > 0:
                # Aloca paciente para o médico
                self.doctor_busy_until[doctor_id] = self.avg_service_time

                # Remove paciente da fila
                self.queue_size -= 1
                self.total_patients_served += 1

                # Recompensa por atender paciente
                reward += 10

                # Bônus por reduzir fila grande
                if self.queue_size > 10:
                    reward += 5

                # Penalidade proporcional ao tempo que paciente esperou
                # (simplificado: assume que pacientes esperaram em média fila/2 steps)
                if len(self.patients_waiting_time) > 0:
                    wait_penalty = min(self.patients_waiting_time) * 0.5
                    reward -= wait_penalty
                    self.patients_waiting_time.pop(0)

            else:
                # Penalidade por tentar alocar para médico ocupado ou sem pacientes
                reward -= 5

        else:  # action == 5: Adiar atendimento
            if self.queue_size > 0:
                # Penalidade por adiar quando há pacientes esperando
                # Penalidade maior se há médicos disponíveis
                if available_doctors > 0:
                    reward -= 8  # Desperdício de recurso
                else:
                    reward -= 3  # Não tinha opção
            else:
                # Sem penalidade se não há pacientes
                reward += 1

        # Incrementa tempo de espera dos pacientes na fila
        for i in range(len(self.patients_waiting_time)):
            self.patients_waiting_time[i] += 1

        # Chegada de novos pacientes
        new_patients = self._new_patients_arrive()
        self.queue_size = min(self.max_queue_size, self.queue_size + new_patients)

        # Adiciona tempo de espera para novos pacientes
        for _ in range(new_patients):
            self.patients_waiting_time.append(0)

        # Penalidade por fila muito grande
        if self.queue_size > 15:
            reward -= 10
        elif self.queue_size > 10:
            reward -= 5

        # Penalidade por médicos ociosos quando há fila
        idle_doctors = available_doctors
        if self.queue_size > 0 and idle_doctors > 0:
            reward -= idle_doctors * 2

        # Bônus por manter fila pequena
        if self.queue_size < 3:
            reward += 2

        # Avança o tempo
        self.step_count += 1
        if self.step_count % 4 == 0:  # A cada 4 steps = 1 hora
            self.current_hour = (self.current_hour + 1) % 24

        # Próximo estado
        state = np.array([
            self.queue_size,
            self._get_available_doctors(),
            self.current_hour
        ], dtype=np.float32)

        # Episódio termina após 96 steps (24 horas, 4 steps por hora)
        terminated = self.step_count >= 96
        truncated = False

        self.total_reward += reward

        return state, reward, terminated, truncated, {}

    def render(self):
        available = self._get_available_doctors()
        busy = self.max_doctors - available

        print(f"Hora: {int(self.current_hour):02d}:00 | "
              f"Fila: {int(self.queue_size):2d} pacientes | "
              f"Médicos: {available}/{self.max_doctors} disponíveis | "
              f"Atendidos: {self.total_patients_served} | "
              f"Reward: {self.total_reward:.2f}")
