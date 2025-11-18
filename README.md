# Global Solution 2025.2 — Sistema de Gestão de Riscos com IA

## 📋 Sobre o Projeto

Este projeto implementa uma prova de conceito computacional inteligente que une **planejamento heurístico (A*)** e **aprendizado supervisionado (Regressão Linear e Gradiente Descendente)** para demonstrar como a IA pode apoiar decisões autônomas no contexto de gestão de riscos no futuro do trabalho.

## 🎯 Objetivos

1. **Implementar algoritmo A*** para encontrar caminhos ótimos em grafos de gestão de riscos
2. **Implementar regressão linear** (simples e múltipla) do zero e comparar com bibliotecas
3. **Implementar gradiente descendente** manualmente e comparar com métodos analíticos
4. **Integrar A* com ML** para criar um sistema híbrido de apoio à decisão

## 📁 Estrutura do Projeto

```
GS2-NEURO/
├── dataset/
│   ├── insurance.csv              # Dataset de seguros
│   ├── train.csv                  # Dataset de treino (regressão simples)
│   ├── test.csv                   # Dataset de teste (regressão simples)
│   ├── dataset_fraude_cartuchos.xlsx  # Dataset de fraude
│   └── breastcancer.csv          # Dataset de câncer de mama
├── 01_algoritmo_a_star.ipynb      # Implementação do A*
├── 02_regressao_linear_simples.ipynb  # Regressão linear simples
├── 03_regressao_linear_multipla.ipynb # Regressão linear múltipla
├── 04_gradiente_descendente.ipynb     # Gradiente descendente
├── 05_integracao_hibrida.ipynb        # Integração A* + ML
├── requirements.txt               # Dependências do projeto
└── README.md                      # Este arquivo
```

## 🚀 Como Usar

### 1. Instalação das Dependências

```bash
pip install -r requirements.txt
```

### 2. Executar os Notebooks

Execute os notebooks na ordem numérica:

1. **01_algoritmo_a_star.ipynb**: Implementa o algoritmo A* para gestão de riscos
2. **02_regressao_linear_simples.ipynb**: Regressão linear simples com train.csv/test.csv
3. **03_regressao_linear_multipla.ipynb**: Regressão múltipla com insurance.csv
4. **04_gradiente_descendente.ipynb**: Gradiente descendente manual
5. **05_integracao_hibrida.ipynb**: Integração híbrida A* + ML

## 📊 Componentes do Projeto

### 1. Algoritmo A* (Notebook 01)

- **Objetivo**: Encontrar o caminho de menor risco/custo em um grafo de decisões
- **Grafo**: 20 nós representando etapas de um processo de gestão de riscos
- **Implementação**: A* do zero com função heurística, fila de prioridade e backtracking
- **Visualização**: Grafo completo com caminho ótimo destacado

**Resultados Esperados**:
- Caminho ótimo do nó inicial (0) ao objetivo (19)
- Ordem de expansão dos nós
- Custo total e análise de riscos

### 2. Regressão Linear Simples (Notebook 02)

- **Dataset**: train.csv e test.csv
- **Implementação Manual**: Cálculo de β₀ e β₁ usando fórmulas matemáticas
- **Comparação**: Scikit-learn LinearRegression
- **Métricas**: MSE e R²

**Fórmulas Implementadas**:
- β₁ = Σ(xi - x̄)(yi - ȳ) / Σ(xi - x̄)²
- β₀ = ȳ - β₁x̄

### 3. Regressão Linear Múltipla (Notebook 03)

- **Dataset**: insurance.csv
- **Features**: age, bmi, children, sex, smoker, region
- **Target**: charges (custo de seguro)
- **Pré-processamento**: Encoding de variáveis categóricas, normalização
- **Implementação**: Forma matricial β = (XᵀX)⁻¹Xᵀy

### 4. Gradiente Descendente (Notebook 04)

- **Implementação Manual**: Algoritmo iterativo de otimização
- **Função de Custo**: MSE = (1/2m) Σ(hθ(x) - y)²
- **Atualização**: θⱼ := θⱼ - α * (∂J/∂θⱼ)
- **Comparações**: Solução analítica e SGDRegressor

### 5. Integração Híbrida (Notebook 05)

- **Objetivo**: Combinar A* com ML para melhorar decisões
- **Processo**:
  1. Treinar modelo ML para prever riscos
  2. Executar A* com pesos originais (baseline)
  3. Atualizar pesos do grafo com previsões do ML
  4. Re-executar A* com pesos atualizados
  5. Comparar resultados

## 🔧 Tecnologias Utilizadas

- **Python 3.x**
- **Jupyter Notebook**
- **Bibliotecas**:
  - pandas: Manipulação de dados
  - numpy: Cálculos numéricos
  - matplotlib/seaborn: Visualizações
  - scikit-learn: Modelos de ML e métricas
  - networkx: Visualização de grafos
  - openpyxl: Leitura de arquivos Excel

## 📈 Resultados e Interpretações

### Algoritmo A*

O A* demonstra eficiência ao:
- Usar heurística para guiar a busca
- Considerar custo acumulado e estimativa até objetivo
- Expandir apenas nós promissores

**Aplicação Prática**: Identifica automaticamente o caminho mais seguro em processos de gestão, reduzindo carga cognitiva dos gestores.

### Regressão Linear

As implementações manuais produzem resultados idênticos às bibliotecas (dentro da tolerância de ponto flutuante), validando:
- Correção das fórmulas matemáticas
- Compreensão dos fundamentos de ML

### Gradiente Descendente

O gradiente descendente converge para a solução analítica, demonstrando:
- Eficácia do método iterativo
- Importância do learning rate
- Convergência suave com hiperparâmetros adequados

### Integração Híbrida

A combinação A* + ML mostra:
- **Adaptabilidade**: Sistema aprende com dados históricos
- **Precisão**: Previsões de risco mais realistas
- **Eficiência**: Otimização automática de processos
- **Aprendizado Contínuo**: Modelo melhora com mais dados

## 🎓 Aprendizados e Aplicações no Futuro do Trabalho

### Redução de Carga Cognitiva

- **Antes**: Gestores analisam manualmente múltiplos caminhos e riscos
- **Depois**: Sistema identifica automaticamente o caminho ótimo

### Decisões Baseadas em Dados

- **Antes**: Decisões baseadas em intuição e experiência
- **Depois**: Decisões apoiadas por modelos treinados em dados históricos

### Otimização Automática

- **Antes**: Processos otimizados manualmente, quando possível
- **Depois**: Otimização contínua e automática de fluxos de trabalho

### Aprendizado Contínuo

- **Antes**: Conhecimento estático baseado em regras fixas
- **Depois**: Sistema aprende e se adapta com novos dados

## 📝 Notas Técnicas

### Decisões de Design

1. **Grafo de 20 nós**: Balanceia complexidade e clareza visual
2. **Heurística simples**: Diferença de IDs multiplicada por 2 (adequada para este caso)
3. **Normalização**: Usada no gradiente descendente para melhor convergência
4. **Dados sintéticos**: Para treinar modelo ML no notebook de integração (simula histórico real)

### Limitações e Melhorias Futuras

1. **Heurística mais sofisticada**: Poderia usar distância euclidiana ou outras métricas
2. **Mais features no ML**: Incluir mais variáveis contextuais
3. **Validação cruzada**: Para melhor avaliação dos modelos
4. **Dados reais**: Substituir dados sintéticos por histórico real de projetos

## 👥 Autores

Projeto desenvolvido para a Global Solution 2025.2 — O Futuro do Trabalho

## 📄 Licença

Este projeto é parte de um trabalho acadêmico.

## 🙏 Agradecimentos

- Datasets fornecidos pelo curso
- Bibliotecas open-source utilizadas
- Comunidade Python e Machine Learning

---

**Última atualização**: 2025


