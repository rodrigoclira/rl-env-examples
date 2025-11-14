# Ambientes de Aprendizagem por Reforço com Gymnasium

Este repositório contém implementações de diferentes ambientes customizados usando Gymnasium para aprendizagem por reforço, juntamente com implementações de Q-Learning para validação.

## Ambientes Implementados

### 1. Gestão de Energia Solar
Ambiente que simula um sistema de gerenciamento de energia solar com bateria e conexão à rede elétrica.

**Estados:**
- Hora do dia (0-23)
- Radiação solar (0-100%)
- Nível de bateria (0-100%)
- Demanda de energia (0-100)

**Ações:**
- 0: Vender energia excedente para a rede
- 1: Armazenar energia na bateria
- 2: Usar energia da bateria
- 3: Comprar energia da rede

**Objetivo:** Maximizar lucro e eficiência energética

### 2. Irrigação Inteligente
Sistema de irrigação agrícola que otimiza o uso de água baseado em condições ambientais.

**Estados:**
- Umidade do solo (0-100%)
- Previsão de chuva (0-100%)
- Fase da cultura (0=germinação, 1=crescimento, 2=floração, 3=colheita)

**Ações:**
- 0: Não irrigar
- 1: Irrigar pouco
- 2: Irrigar muito

**Objetivo:** Manter umidade ideal enquanto economiza água

### 3. Escalonamento de Atendimento Médico
Gerenciamento de alocação de pacientes para médicos em um pronto-socorro.

**Estados:**
- Fila de espera (0-20 pacientes)
- Médicos disponíveis (0-5)
- Hora do dia (0-23)

**Ações:**
- 0-4: Alocar paciente para médico específico
- 5: Adiar atendimento

**Objetivo:** Minimizar fila e tempo de espera, maximizar eficiência

### 4. Pacman Simplificado
Versão simplificada do clássico jogo Pac-Man para RL.

**Elementos:**
- Pac-Man (agente): navega pelo labirinto
- Pastilhas: pontos normais (+10)
- Power Pellets: pontos especiais (+50, fantasmas ficam vulneráveis)
- Fantasmas: inimigos que perseguem o Pac-Man
- Paredes: obstáculos

**Ações:**
- 0: Cima
- 1: Baixo
- 2: Esquerda
- 3: Direita
- 4: Ficar parado

**Objetivo:** Maximizar pontuação coletando pastilhas enquanto evita (ou come) fantasmas

## Instalação

### Pré-requisitos
- Python 3.8 ou superior
- pip

### Instalar Dependências

```bash
pip install -r requirements.txt
```

## Como Usar

### Estrutura do Projeto

```
rl-env-examples/
├── energia_solar/
│   ├── __init__.py
│   ├── solar_energy_env.py      # Ambiente Gymnasium
│   └── q_learning_train.py      # Treinamento Q-Learning
├── irrigacao_inteligente/
│   ├── __init__.py
│   ├── irrigation_env.py        # Ambiente Gymnasium
│   └── q_learning_train.py      # Treinamento Q-Learning
├── escalonamento_atendimento/
│   ├── __init__.py
│   ├── scheduling_env.py        # Ambiente Gymnasium
│   └── q_learning_train.py      # Treinamento Q-Learning
├── pacman/
│   ├── __init__.py
│   ├── pacman_env.py            # Ambiente Gymnasium
│   └── q_learning_train.py      # Treinamento Q-Learning
├── requirements.txt
└── README.md
```

### Executar Treinamento

Para treinar um agente em qualquer ambiente, navegue até a pasta correspondente e execute o script de treinamento:

#### Energia Solar
```bash
cd energia_solar
python q_learning_train.py
```

#### Irrigação Inteligente
```bash
cd irrigacao_inteligente
python q_learning_train.py
```

#### Escalonamento de Atendimento
```bash
cd escalonamento_atendimento
python q_learning_train.py
```

#### Pacman
```bash
cd pacman
python q_learning_train.py
```

### Usar os Ambientes Customizados

Você pode importar e usar os ambientes em seus próprios scripts:

```python
# Exemplo: Energia Solar
import sys
sys.path.append('energia_solar')
from solar_energy_env import SolarEnergyEnv

env = SolarEnergyEnv()
state, info = env.reset()

for _ in range(100):
    action = env.action_space.sample()  # Ação aleatória
    state, reward, terminated, truncated, info = env.step(action)
    env.render()

    if terminated or truncated:
        state, info = env.reset()
```

## Algoritmo Q-Learning

Todos os ambientes incluem uma implementação de Q-Learning com:

- **Discretização de Estados:** Estados contínuos são discretizados em bins para criar uma Q-table gerenciável
- **Epsilon-Greedy:** Exploração vs. exploitação com decay de epsilon
- **Métricas de Treinamento:** Rewards, médias móveis, e métricas específicas do ambiente
- **Visualizações:** Gráficos salvos automaticamente mostrando o progresso do treinamento
- **Teste do Agente:** Avaliação do agente treinado com política gananciosa

### Parâmetros de Q-Learning

Os parâmetros padrão podem ser ajustados em cada script:

- `learning_rate` (α): 0.1 - taxa de aprendizado
- `discount_factor` (γ): 0.95 - fator de desconto
- `epsilon_start`: 1.0 - exploração inicial
- `epsilon_decay`: 0.995 - taxa de decay
- `epsilon_min`: 0.01 - exploração mínima
- `episodes`: 1000-2000 - número de episódios de treinamento

## Resultados

Após o treinamento, cada ambiente gera:

1. **Gráficos de Treinamento:** Salvos como `training_results.png` em cada pasta
   - Reward por episódio
   - Média móvel de rewards
   - Métricas específicas do ambiente

2. **Console Output:** Métricas durante o treinamento e teste
   - Progresso do treinamento
   - Performance do agente treinado
   - Estatísticas de teste

## Características dos Ambientes

### Características Comuns
- Interface Gymnasium padrão (`reset()`, `step()`, `render()`)
- Espaços de observação e ação bem definidos
- Funções de recompensa cuidadosamente projetadas
- Documentação completa

### Desafios Específicos

**Energia Solar:**
- Variação temporal (hora do dia)
- Equilíbrio entre vender, armazenar e usar energia
- Previsibilidade da geração solar

**Irrigação Inteligente:**
- Incerteza (previsão de chuva)
- Diferentes necessidades por fase da cultura
- Trade-off entre saúde da planta e custo da água

**Escalonamento:**
- Variação temporal de demanda
- Múltiplos recursos (médicos)
- Minimização de tempo de espera vs. eficiência

**Pacman:**
- Ambiente parcialmente observável
- Múltiplos agentes (fantasmas)
- Espaço de estados muito grande (requer feature engineering)

## Extensões Possíveis

Cada ambiente pode ser estendido com:

1. **Algoritmos mais avançados:** Deep Q-Learning (DQN), A3C, PPO
2. **Features adicionais:** Mais variáveis de estado, novos desafios
3. **Visualizações:** Renderização gráfica, animações
4. **Multi-agente:** Múltiplos agentes cooperativos ou competitivos
5. **Transfer Learning:** Treinar em um ambiente e transferir para outro

## Contribuindo

Sugestões de melhorias e novos ambientes são bem-vindas!

## Licença

MIT License

## Referências

- [Gymnasium Documentation](https://gymnasium.farama.org/)
- [Reinforcement Learning: An Introduction (Sutton & Barto)](http://incompleteideas.net/book/the-book.html)
- [Q-Learning Algorithm](https://en.wikipedia.org/wiki/Q-learning)
