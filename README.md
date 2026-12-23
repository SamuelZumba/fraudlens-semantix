# FraudLens | Triagem inteligente de fraude
**Projeto de Parceria EBAC × Semantix · Ciência de Dados**

> **97 de 114 fraudes identificadas** em um período posterior ao treino, com revisão hipotética de 799 entre 92.198 transações (0,87%). O protótipo prioriza investigação humana; não autoriza nem bloqueia compras.

![Resumo executivo do projeto](visualizacoes/dashboard.png)

## Coleta de dados

### O problema

Um time de prevenção a fraude precisa ordenar transações para uma fila de revisão. Quando a fraude é rara, a simples acurácia esconde falhas: um sistema que não investiga nenhuma compra pode acertar quase tudo sem detectar uma única fraude. A proposta é demonstrar, com dados públicos, como classificação binária pode identificar sinais estatísticos e ajudar a distribuir a capacidade de investigação.

### Fonte e dicionário

- **Fonte pública:** Machine Learning Group da Université Libre de Bruxelles (ULB) e Worldline, [Credit Card Fraud Detection — Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). A descrição pública informa transações de titulares europeus de cartões em setembro de 2013, ao longo de dois dias.
- **Cópia analisada:** CSV originalmente disponibilizado na atividade EBAC, com 284.807 linhas e 31 colunas, compatível com as contagens e schema da fonte pública. Não houve comparação byte a byte com o arquivo do Kaggle.
- **Proveniência complementar:** [BERD — registro do dataset](https://berd-platform.de/records/qcqqe-g6q16).
- **Integridade:** SHA-256 da cópia analisada: `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`.

| Campo | Significado | Uso |
|---|---|---|
| V1–V28 | Componentes PCA disponibilizados pelos autores | Preditores numéricos |
| Amount | Valor da transação | Preditor numérico |
| Time | Segundos desde a primeira transação | Divisão cronológica, excluído do modelo |
| Class | 0 = legítima; 1 = fraude | Variável-alvo |

Não há nomes, números de cartão ou identificadores diretos. O arquivo bruto não é republicado no GitHub; consulte as condições da fonte, baixe-o e siga as instruções em [dados/README.md](dados/README.md).

### Análise exploratória e diagnóstico

Foram encontrados 492 casos de fraude, ausência de nulos e 1.081 duplicatas exatas. Após a deduplicação, restaram 283.726 registros e 473 fraudes. A análise exclusivamente no treino mostrou:

- Classes desequilibradas (272 fraudes de 144.236 transações).
- Valor assimétrico, com mediana 23,49 nas legítimas e 11,85 nas fraudes; valores extremos foram mantidos.
- V17, V14 e V12 possuem as maiores correlações absolutas com o alvo, sem interpretar os componentes como atributos originais.
- A prevalência varia entre os blocos de tempo, de 0,447% para 0,109% no período de treino. A ordem temporal importa.

![Distribuições](visualizacoes/eda_classes_valores.png)

## Modelagem

### Método e prevenção de vazamento

A abordagem é uma classificação supervisionada binária. Após a higiene determinística, as partições são feitas por tempo, sem misturar instantes:

| Bloco | Período relativo | Transações | Fraudes |
|---|---|---:|---:|
| Treino | 0–24 h | 144.236 | 272 |
| Validação | 24–36 h | 47.292 | 87 |
| Teste | 36–48 h | 92.198 | 114 |

Mediana para imputação e padronização (logística) são ajustadas apenas nos folds de treino; o resultado final nunca é feature. Foram empregados três folds expansivos e GridSearchCV por Average Precision (AP). Pesos de classe tratam desbalanceamento sem sintetizar transações futuras. A base já é numérica; não exige encoding de texto.

| Candidato | AP média em CV | Desvio padrão |
|---|---:|---:|
| Regressão logística balanceada | 0,6141 | 0,1036 |
| Gradient Boosting | **0,7901** | 0,0516 |

Gradient Boosting foi escolhido antes do teste. O melhor grid usou sete nós-folha máximos e peso de classe balanceado. A capacidade assumida de 1% de revisões determinou o limiar 0,421879 na validação, posteriormente congelado. A capacidade de 1% é um cenário ilustrativo, não política comercial real.

### Teste final e interpretação

| Métrica | Modelo final | Sem alertas |
|---|---:|---:|
| Average Precision | **0,7925** | 0,0012 |
| ROC-AUC | 0,9728 | 0,5000 |
| Recall | 85,09% | 0% |
| Precisão | 12,14% | 0% |
| F1 | 0,2125 | 0 |
| Acurácia | 99,22% | 99,88% |
| Alertas | 799 | 0 |
| Fraudes alertadas | 97 | 0 |
| Fraudes não alertadas | 17 | 114 |

![Curva Precision–Recall e matriz de confusão](visualizacoes/avaliacao_teste.png)

AP mede qualidade do ranking diante da raridade. O modelo concentra a investigação, enquanto a referência sem alertas não detecta fraudes apesar da maior acurácia. Dos 799 alertas, 702 eram legítimos. A precisão modesta exige revisão humana. A importância por permutação destacou V14, V4 e V10; os componentes PCA não permitem explicar a causa original.

## Conclusões

O estudo demonstra uma estratégia de triagem de transações baseada em ML, não um sistema de autorização de pagamento. A decisão sugerida é testar um piloto *offline*, com acompanhamento humano, validar custos e limites de capacidade antes de eventual operação. A comparação de cenários deve ponderar fraude não detectada e atrito por falso alerta; não há dados para monetizar esses resultados.

**Limitações:** dois dias históricos, rótulos potencialmente tardios, ausência de identificação de clientes, momento de ajuste da PCA original não documentado, deduplicação sem chave de transação e escores não calibrados. Não há evidência de generalização para outros mercados, datas ou grupos. Antes de produção, avaliar deriva, calibração, qualidade de rótulos, estabilidade temporal, equidade com dados apropriados e governança.

### Como reproduzir

1. Baixe o CSV conforme [dados/README.md](dados/README.md), salve como `dados/creditcard.csv`.
2. Com Python 3.12, crie o ambiente e execute:
   ```bash
   pip install -r requirements.txt
   python -m unittest discover -s tests
   jupyter notebook FraudLens_Projeto_Semantix.ipynb
   ```
3. Execute todas as células. Alternativamente: `python FraudLens_Projeto_Semantix.py`.
4. Veja as tabelas agregadas em `resultados/`. Abra `visualizacoes/dashboard.html` no navegador para explorar cenários de capacidade de validação (não altera a avaliação de teste).

### Organização

- `FraudLens_Projeto_Semantix.ipynb` — notebook com código, resultados e comentários.
- `FraudLens_Projeto_Semantix.py` — execução sem notebook.
- `src/metodologia.py` — funções de higiene, divisão, pipeline, métricas e limiar.
- `tests/` — cinco testes unitários.
- `resultados/` — auditoria, métricas, comparação, importância e modelo.
- `visualizacoes/` — gráficos e dashboard executivo.
- `docs/RELATORIO_TECNICO.md` — documentação detalhada nos três tópicos exigidos.
- `dados/README.md` — fonte e instruções para obter os dados.

Projeto educacional independente; nenhuma aprovação, endosso ou validação comercial da Semantix é alegada.
