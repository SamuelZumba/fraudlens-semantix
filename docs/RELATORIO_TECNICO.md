# FraudLens — Relatório técnico
Projeto de Parceria EBAC × Semantix | Ciência de Dados

## 1. Coleta de dados

### 1.1 Problema e relevância
O objetivo é apoiar um analista de fraude diante de recursos limitados para investigar transações. O evento de interesse é raro: em 284.807 transações brutas, 492 são rotuladas como fraude (0,173%). Uma política sem alertas falha exatamente na classe de maior interesse. A ML pode classificar e estabelecer um ranking de risco relativo, deixando a decisão final a cargo de revisão humana. O indicador não é uma probabilidade calibrada nem uma recomendação de bloquear um cliente.

### 1.2 Procedência
A fonte pública é *Credit Card Fraud Detection*, disponibilizada por Machine Learning Group - ULB, fruto da colaboração com Worldline. Referências:
- Kaggle: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
- BERD: https://berd-platform.de/records/qcqqe-g6q16

A descrição da fonte informa dados europeus de setembro de 2013, em dois dias, componentes PCA V1 a V28, tempo relativo, valor e classe. A cópia fornecida pela EBAC tem contagens e esquema compatíveis. Não há identificador direto de titular, cartão ou comerciante. A origem está documentada em `dados/README.md`; o CSV bruto fica excluído do repositório público.

### 1.3 Qualidade e EDA
A auditoria detectou 0 nulos, 0 infinitos, 1.081 cópias exatas. Foram removidas 1.081 linhas, das quais 19 fraudes, resultando em 283.726 registros e 473 casos positivos. Como não há ID de transação, a deduplicação é uma premissa explícita; transações idênticas reais podem ser removidas. Valores extremos não foram descartados. Dados completos dispensam imputação efetiva, mas a mediana no pipeline torna o fluxo robusto a ausentes numéricos futuros.

A EDA de relações com o alvo utiliza apenas treino. Técnicas: comparação de frequências, describe por classe, histograma de log(1 + Amount), regra IQR, correlação de Pearson e série de taxas por seis horas. No treino, a prevalência é 0,189%; Amount possui medianas de 23,49 (legítimas) e 11,85 (fraudes), e médias de 90,51 e 119,37, respectivamente. O IQR sinaliza 16.032 valores acima de 191,02. V17 (r = −0,372), V14 (r = −0,343) e V12 (r = −0,276) apresentam maior correlação absoluta; não representam atributos originais identificáveis. A taxa de fraude no treino varia de 0,447% a 0,109% entre a primeira e a última janela de seis horas. A assimetria dos valores, a sobreposição das classes e a variação temporal justificam uma abordagem multivariada e a separação cronológica.

## 2. Modelagem

### 2.1 Estratégia experimental
Foi fixada uma janela de treino de 0–24 horas (144.236 registros, 272 fraudes), validação de 24–36 horas (47.292, 87 positivas) e teste de 36–48 horas (92.198, 114 positivas). Time é usado somente para ordenar e dividir; Class não participa de X. Os 29 preditores são componentes PCA e Amount. A imputação por mediana e a escala da regressão logística são ajustadas dentro do pipeline a cada fold, e o boosting dispensa padronização. O alvo e as características dos períodos futuros não orientam a seleção. A PCA foi efetuada pelos autores da base; o protocolo original de ajuste é desconhecido, portanto não se certifica ausência absoluta de vazamento anterior à entrega dos dados.

### 2.2 Seleção por validação cruzada
A validação temporal é expansiva, com três folds: treino até a hora 6 e validação de 6–12h; treino até 12h e validação de 12–18h; treino até 18h e validação de 18–24h. A busca da regressão logística balanceada testa C em 0,1, 1 e 10; boosting testa max_leaf_nodes em 7 e 15, com e sem pesos balanceados. A métrica de seleção é AP (Average Precision), sensível ao ranking em classe rara. A regressão obteve AP média 0,6141, DP 0,1036. Gradient Boosting alcançou 0,7901, DP 0,0516. O modelo final escolhido usa max_leaf_nodes=7 e class_weight=balanced. A pequena quantidade de positivos, as janelas curtas e o intervalo entre folds aconselham cautela ao extrapolar.

### 2.3 Limiar e avaliação
A hipótese de capacidade de até 1% de revisões na validação permite comparar cenários. Em capacidade de 0,25%, 118 alertas recuperam 69 das 87 fraudes; em 0,5%, 236 alertas recuperam 74; em 1%, 472 recuperam 77; em 2%, 945 recuperam 78. O limiar de 0,42187932 foi congelado antes do teste. É uma referência operacional hipotética, não uma afirmação sobre capacidade real da empresa.

Na avaliação independente, o modelo apresentou AP 0,7925, ROC-AUC 0,9728, precisão 12,14%, recall 85,09%, F1 0,2125 e acurácia 99,22%. A referência sem alertas tem acurácia 99,88%, mas recall zero. A matriz: 91.382 legítimas não alertadas, 702 legítimas alertadas, 17 fraudes não alertadas e 97 fraudes alertadas. O recall tem IC Wilson ilustrativo 95% de 77,4% a 90,5%; a precisão, 10,1% a 14,6%. Os intervalos assumem independência, hipótese não verificável sem identificadores. O volume foi 799 alertas de 92.198 (0,87%), inferior à capacidade de referência, mas a taxa pode variar futuramente.

A importância por permutação no teste foi calculada depois da escolha; V14 lidera a queda média de AP (0,4012), seguido de V4 (0,0605) e V10 (0,0461). Essa análise explica contribuição ao ranking, não causalidade. Não se atribui significado humano a componentes anonimizados.

## 3. Conclusões

### 3.1 Recomendação de negócio
A triagem permitiu capturar 85,09% das fraudes históricas do teste com revisão hipotética de 0,87% das transações. O valor de negócio é concentrar atenção humana; não bloquear automaticamente. A equipe deveria revisar alertas conforme prioridades, registrar desfechos e reavaliar a capacidade. Os 702 falsos alertas representam carga operacional; as 17 fraudes não alertadas representam risco residual. Sem custos reais, valores de perdas, chargeback e capacidade dos analistas, não é possível afirmar redução monetária de fraude ou ROI.

### 3.2 Plano para piloto responsável
Primeiro, repetir avaliação em janela maior e mais recente, com disponibilidade temporal dos rótulos, IDs anonimizados para evitar dependência e critérios de governança. Depois, calibrar escores, validar por segmentos consentidos e apropriados, testar em sombra, revisar limites e medir desempenho com rótulos amadurecidos. Monitorar AP, recall, taxa de alertas, precisão, volume, deriva de dados e falsa sinalização; definir responsáveis por investigação, rollback e auditoria. Não há condições para implantação real com apenas dois dias de 2013.

### 3.3 Reprodutibilidade
O notebook preserva os outputs calculados sobre a base real, o código reutilizável está em src/metodologia.py e cinco testes unitários verificam regras do fluxo. A documentação está organizada em coleta, modelagem e conclusões; as visualizações e o dashboard HTML comunicam desempenho e hipóteses de revisão. As dependências são fixadas em requirements.txt, o modelo é persistido com o limiar e o CSV original é obtido na fonte descrita. O projeto é educacional, não um produto de produção nem endosso da Semantix.
