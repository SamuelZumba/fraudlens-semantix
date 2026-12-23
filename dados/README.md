# Fonte pública e dados locais

Baixe o conjunto [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), publicado pelo Machine Learning Group da ULB, em colaboração com Worldline. Extraia o arquivo `creditcard.csv` nesta pasta. Alternativamente use a cópia EBAC `Base_M43_Pratique_CREDIT_CARD_FRAUD.csv`, renomeando-a para `creditcard.csv`.

A cópia EBAC analisada possui SHA-256:
`76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`

O tamanho esperado é 284.807 linhas e 31 colunas, com 492 fraudes na base bruta. A descrição pública coincide com esses atributos, mas não foi feita comparação byte a byte com o Kaggle. Consulte as condições de uso da fonte. O CSV fica excluído do repositório público para evitar replicação desnecessária de registros e ultrapassar o limite de arquivo do GitHub.

Nenhum nome ou número de cartão é necessário. V1–V28 são componentes PCA da base publicada. Time é tempo em segundos desde o início, Amount é valor, Class é o rótulo.
