# # FraudLens | Triagem de fraude em transações de cartão

# **Projeto de parceria EBAC × Semantix — Ciência de Dados.**
#
# Problema: operações de pagamento precisam priorizar transações que merecem revisão, mesmo quando fraudes são raras. Revisar todas as compras é impraticável; revisar nenhuma pode deixar fraudes passar. O projeto testa se características anonimizadas permitem ordenar transações por risco, com foco em apoiar uma fila de revisão humana em vez de negar compras automaticamente.
#
# Tarefa: classificação binária supervisionada, Class = 1 (fraude) e Class = 0 (legítima). O resultado será um escore de risco relativo e um alerta, sem alegar probabilidade calibrada. Meta de avaliação: maximizar a qualidade do ranking (Average Precision) e estudar uma capacidade ilustrativa de até 1% de alertas no bloco de validação.

from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    PrecisionRecallDisplay, RocCurveDisplay, average_precision_score
)
from sklearn.inspection import permutation_importance
from src.metodologia import (
    FEATURES, SEED, limpar, dividir, folds_temporais,
    criar_pipeline, limiar_capacidade, avaliar, wilson
)
sns.set_theme(style="whitegrid", font_scale=.95)
OUT=Path("resultados"); OUT.mkdir(exist_ok=True)
VIS=Path("visualizacoes"); VIS.mkdir(exist_ok=True)
arquivo=Path("dados/creditcard.csv")
df=pd.read_csv(arquivo)
print("Dimensão:",df.shape)
print("Tipos:",df.dtypes.value_counts().to_dict())
print("SHA256:",hashlib.sha256(arquivo.read_bytes()).hexdigest())
print("Fraudes brutas:",int(df.Class.sum()))
print("Colunas:",", ".join(df.columns))

# **Coleta e procedência.** Credit Card Fraud Detection, colaboração Worldline e Machine Learning Group da Université Libre de Bruxelles, disponibilizada publicamente no Kaggle: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud . A cópia utilizada é o CSV fornecido anteriormente na EBAC, com schema e contagens compatíveis com a descrição pública (transações europeias de setembro de 2013 em dois dias). Não alego verificação byte a byte com o Kaggle. V1–V28 são componentes PCA já anonimizados; Time é tempo relativo, Amount é valor, Class é rótulo. Não há nome, número de cartão ou identificadores pessoais no arquivo. O dado bruto fica fora do GitHub; a origem é referenciada.

# ## Coleta de dados | Qualidade e divisão cronológica

print("Ausentes:",int(df.isna().sum().sum()))
print("Infinitos:",int(np.isinf(df.select_dtypes("number")).sum().sum()))
print("Duplicatas exatas:",int(df.duplicated().sum()))
print("Colunas categóricas textuais:",df.select_dtypes("object").shape[1])
print("Time crescente:",df.Time.is_monotonic_increasing)
audit=pd.DataFrame({"tipo":df.dtypes.astype(str),
                    "nulos":df.isna().sum(), "nulos_pct":100*df.isna().mean()})
audit.to_csv(OUT/"auditoria.csv")
dados=limpar(df)
print("Após limpeza:",dados.shape)
print("Fraudes removidas com duplicatas:",int(df.Class.sum()-dados.Class.sum()))
treino,val,teste=dividir(dados)
partes=pd.DataFrame([{"bloco":nome,"n":len(d),
                      "fraudes":int(d.Class.sum()),"taxa":d.Class.mean(),
                      "inicio_h":d.Time.min()/3600,"fim_h":d.Time.max()/3600}
                     for nome,d in [("Treino",treino),("Validação",val),
                                    ("Teste",teste)]])
print(partes.round(4).to_string(index=False))
partes.to_csv(OUT/"particoes.csv",index=False)
assert "Time" not in FEATURES and "Class" not in FEATURES
X_train,y_train=treino[FEATURES],treino.Class
X_val,y_val=val[FEATURES],val.Class
X_test,y_test=teste[FEATURES],teste.Class
print("X treino/val/teste:",X_train.shape,X_val.shape,X_test.shape)

# **Justificativa.** A base tem apenas campos numéricos; não precisa de encoding textual. A limpeza remove cópias exatamente iguais, preservando o primeiro registro de cada grupo, para reduzir repetição de observações; sem ID não é possível distinguir uma cópia de transações genuinamente idênticas, portanto essa é uma hipótese documentada. Não removo valores extremos, pois podem ser transações válidas ou fraudes. A divisão usa a ordem do Time: primeiras 24h para treino, 12h seguintes para validação de limiar e restante para teste. O Time é excluído de X para reduzir dependência da origem temporal arbitrária. Transformações com parâmetros ficam dentro do pipeline. O teste não é usado na seleção.

# ## Coleta de dados | EDA: frequência, valor e outliers

# EDA de relações com o alvo usa apenas o bloco de treino.
print("Estatísticas Amount no treino:")
print(treino.groupby("Class").Amount.describe().round(2).to_string())
c=treino.Class.value_counts().sort_index()
q1,q3=treino.Amount.quantile([.25,.75])
lim=q3+1.5*(q3-q1)
print("Amount extremo (IQR):",int((treino.Amount>lim).sum()),
      "| limite:",round(lim,2))
fig,ax=plt.subplots(1,2,figsize=(11,3.7))
ax[0].bar(["Legítima","Fraude"],c,color=["#146e79","#d87241"])
ax[0].set_yscale("log");ax[0].set_title("Classes no treino (escala log)")
for i,v in enumerate(c): ax[0].text(i,v*1.12,f"{v:,}",ha="center")
ax[0].set_ylim(1,max(c)*4)
sns.histplot(data=treino.assign(log_valor=np.log1p(treino.Amount)),
             x="log_valor",hue="Class",common_norm=False,
             stat="density",bins=35,ax=ax[1],element="step")
ax[1].set(title="Distribuição do valor por classe",xlabel="log(1 + Amount)")
plt.tight_layout();fig.savefig(VIS/"eda_classes_valores.png",dpi=145)
plt.show()

# **Insight.** No treino, há 272 fraudes em 144.236 registros (0,189%). A fraude é uma classe rara e a acurácia isolada é inadequada (prever tudo como legítimo gera resultado aparentemente alto). O valor financeiro é assimétrico: medianas de 23,49 (legítimas) e 11,85 (fraudes), embora as médias sejam 90,51 e 119,37. A regra IQR sinaliza 16.032 valores acima de 191,02; mantê-los evita excluir padrões relevantes. O log é somente para visualização da distribuição; a entrada do modelo continua em Amount original. A sobreposição de valores impede uma regra confiável baseada apenas no montante.

# ## Coleta de dados | EDA: associação e variação temporal

# Correlação e série de taxas em blocos de 6 horas.
assoc=treino[FEATURES+["Class"]].corr().Class.drop("Class")
top=assoc.reindex(assoc.abs().sort_values(ascending=False).index).head(8)
print("Maiores correlações absolutas com fraude:")
print(top.round(3).to_string())
h=treino.assign(janela=(treino.Time//21600).astype(int))
taxa=h.groupby("janela").Class.agg(["size","sum","mean"])
print("Blocos de seis horas (treino):")
print(taxa.round(5).to_string())
fig,ax=plt.subplots(1,2,figsize=(10.8,3.9))
ax[0].barh(top.index[::-1],top.values[::-1],
           color=["#d87241" if x<0 else "#146e79" for x in top.values[::-1]])
ax[0].set(title="Correlação Pearson com Class",xlabel="r")
ax[0].axvline(0,color="gray",lw=.8)
ax[1].plot((taxa.index+.5)*6,taxa["mean"]*100,marker="o",color="#146e79")
ax[1].set(title="Taxa de fraude no treino",xlabel="Hora desde início",
          ylabel="Fraudes (%)",ylim=(0,None))
plt.tight_layout();fig.savefig(VIS/"eda_associacoes_tempo.png",dpi=145)
plt.show()

# **Insight.** V17 (r = −0,372), V14 (r = −0,343) e V12 (r = −0,276) lideram a associação linear com o alvo. Os componentes transformados podem ter poder preditivo, mas não têm significado original conhecido: não cabe afirmar que V14 representa localização, renda ou outro atributo. A taxa de fraude cai de 0,447% nas primeiras seis horas para 0,109% nas últimas seis horas do treino, reforçando a opção por validação temporal. **Síntese da EDA:** as cinco abordagens (frequência de classes, estatística descritiva, histograma, IQR, correlação e série temporal) indicam desbalanceamento forte, distribuição de valor sobreposta, atributos PCA informativos e variação temporal. Não há dados de cliente nem rótulos de disponibilidade temporal para investigar comportamento por pessoa ou quando cada fraude foi confirmada.

# ## Modelagem | Comparação de algoritmos e validação temporal

folds=folds_temporais(treino)
for i,(a,b) in enumerate(folds,1):
    print(f"Fold {i}: treino {len(a):,} ({y_train.iloc[a].sum()} fraudes);",
          f"val {len(b):,} ({y_train.iloc[b].sum()} fraudes)")
grids={
    "Logística balanceada":("logistica",{"modelo__C":[.1,1,10]}),
    "Gradient boosting":("boosting",{"modelo__max_leaf_nodes":[7,15],
                        "modelo__class_weight":[None,"balanced"]})
}
buscas={};rows=[]
for nome,(tipo,grid) in grids.items():
    busca=GridSearchCV(criar_pipeline(tipo),grid,cv=folds,
                       scoring="average_precision",n_jobs=1,refit=True)
    busca.fit(X_train,y_train)
    buscas[nome]=busca
    idx=busca.best_index_
    row={"modelo":nome,"AP_CV":busca.best_score_,
         "DP":busca.cv_results_["std_test_score"][idx],
         "parametros":str(busca.best_params_)}
    rows.append(row)
    print(nome,busca.best_params_)
    print("AP por fold:",[round(busca.cv_results_[f"split{i}_test_score"][idx],4)
                         for i in range(len(folds))])
ranking=pd.DataFrame(rows).sort_values("AP_CV",ascending=False)
print(ranking[["modelo","AP_CV","DP"]].round(4).to_string(index=False))
ranking.to_csv(OUT/"validacao_temporal.csv",index=False)
nome_final=ranking.iloc[0].modelo
final=buscas[nome_final].best_estimator_
print("Selecionado antes da validação de limiar e do teste:",nome_final)

# **Rigor técnico.** Regressão logística com pesos de classe é referência linear; boosting de árvores permite interações e não linearidade. A busca otimiza Average Precision (AP), que privilegia a recuperação da classe rara sem ignorar falsos alertas. Imputação por mediana e padronização da logística são ajustadas exclusivamente no fold de treino; boosting usa mediana sem escala. Pesos de classe são calculados apenas no treino de cada modelo. Não uso oversampling porque a classe rara possui poucos exemplos e a estratégia temporal não pode criar observações futuras. Os folds são expansivos e não compartilham instantes entre treino e validação. Boosting venceu (AP 0,7901 ± 0,0516 contra logística 0,6141 ± 0,1036); a variabilidade dos folds impede extrapolar essa vantagem para qualquer período.

# ## Modelagem | Política de alertas e limiar independente

prob_val=final.predict_proba(X_val)[:,1]
capacidade=.01
limiar=limiar_capacidade(prob_val,capacidade)
rows=[]
for cap in [.0025,.005,.01,.02]:
    t=limiar_capacidade(prob_val,cap)
    met=avaliar(y_val,prob_val,t)
    rows.append({"capacidade":cap,"limiar":t,**met})
trade=pd.DataFrame(rows)
print(trade[["capacidade","limiar","alertas","precisao","recall","fp","tp"]]
      .round(4).to_string(index=False))
trade.to_csv(OUT/"cenarios_validacao.csv",index=False)
print("Limiar congelado:",round(limiar,8))
print("Capacidade definida:",f"{capacidade:.1%} da validação")
assert (prob_val>=limiar).sum()<=int(len(val)*capacidade)
fig,ax=plt.subplots(figsize=(8,3.5))
ax.plot(trade.capacidade*100,trade.recall*100,"o-",label="Recall")
ax.plot(trade.capacidade*100,trade.precisao*100,"s-",label="Precisão")
ax.axvline(1,color="gray",ls="--",label="Cenário escolhido")
ax.set(xlabel="Capacidade na validação (%)",ylabel="Métrica (%)",
       title="Mais revisões, diferentes compromissos");ax.legend()
plt.tight_layout();fig.savefig(VIS/"politica_alertas.png",dpi=145)
plt.show()

# **Política.** A capacidade de 1% é uma hipótese operacional para tornar a avaliação concreta, não uma exigência do cliente. O limiar é definido pela distribuição de escores da validação, respeitando o orçamento de revisões nesse bloco; empates não extrapolam a capacidade. Na validação, 0,25% de capacidade gera 118 alertas e recupera 69 fraudes; 1% gera 472 alertas e recupera 77. A decisão de 1% privilegia cobertura com capacidade hipotética; os demais cenários ilustram o compromisso precisão/recall. Com o limiar fixo, a taxa de alertas pode variar em dados futuros. O escore não é probabilidade calibrada; não se deve interpretá-lo como chance percentual individual de fraude.

# ## Modelagem | Avaliação final em dados posteriores

prob_test=final.predict_proba(X_test)[:,1]
met=avaliar(y_test,prob_test,limiar)
sem_alerta=avaliar(y_test,np.zeros(len(y_test)),.5)
print(pd.DataFrame({"Modelo final":met,"Sem alertas":sem_alerta})
      .round(4).to_string())
pd.DataFrame([{"modelo":nome_final,**met},{"modelo":"Sem alertas",**sem_alerta}]
             ).to_csv(OUT/"metricas_teste.csv",index=False)
lo_r,hi_r=wilson(met["tp"],met["tp"]+met["fn"])
lo_p,hi_p=wilson(met["tp"],met["alertas"])
print(f"IC Wilson 95% recall: {lo_r:.1%}–{hi_r:.1%}")
print(f"IC Wilson 95% precisão: {lo_p:.1%}–{hi_p:.1%}")
pred=(prob_test>=limiar).astype(int)
fig,ax=plt.subplots(1,2,figsize=(10.4,3.8))
PrecisionRecallDisplay.from_predictions(y_test,prob_test,ax=ax[0],name="Modelo")
ax[0].axhline(y_test.mean(),ls="--",color="gray",label="Prevalência")
ax[0].set_title("Precision–Recall no teste");ax[0].legend()
sns.heatmap([[met["tn"],met["fp"]],[met["fn"],met["tp"]]],
            annot=True,fmt="d",cbar=False,cmap="Blues",
            xticklabels=["Não alerta","Alerta"],yticklabels=["Legítima","Fraude"],
            ax=ax[1])
ax[1].set(title="Matriz de confusão",xlabel="Predição",ylabel="Real")
plt.tight_layout();fig.savefig(VIS/"avaliacao_teste.png",dpi=145)
plt.show()
fig,ax=plt.subplots(figsize=(5.5,3.7))
RocCurveDisplay.from_predictions(y_test,prob_test,ax=ax,name="Modelo")
ax.plot([0,1],[0,1],"--",color="gray");ax.set_title("ROC no teste")
plt.tight_layout();fig.savefig(VIS/"roc.png",dpi=145)
plt.show()

# **Interpretação.** AP mede a qualidade do ranking sob desbalanceamento e deve ser lida contra a prevalência do teste. Recall informa quantas fraudes foram encaminhadas à revisão; precisão indica quantos alertas realmente eram fraudes; F1 sintetiza o compromisso. Falsos positivos consomem capacidade e podem causar atrito; falsos negativos são fraudes não alertadas. Acurácia e ROC-AUC complementam, mas não substituem AP e a matriz. No teste, AP = 0,7925 contra prevalência 0,00124, ROC-AUC = 0,9728, recall de 85,09% e precisão de 12,14%. Houve 97 fraudes alertadas de 114; 702 falsos alertas, 17 não alertadas. A acurácia sem alertas (99,88%) é superior à do modelo (99,22%), embora não detecte fraude alguma. Os intervalos de Wilson são ilustrativos e assumem observações independentes; dependência entre transações pode tornar o intervalo otimista.

# ## Conclusões | Importância e limites de interpretação

# Importância por permutação pós-avaliação; não escolhe novos atributos.
imp=permutation_importance(final,X_test,y_test,scoring="average_precision",
                           n_repeats=3,random_state=SEED,n_jobs=1)
fi=pd.DataFrame({"variavel":FEATURES,"importancia":imp.importances_mean,
                 "desvio":imp.importances_std}).sort_values("importancia",ascending=False)
print(fi.head(10).round(4).to_string(index=False))
fi.to_csv(OUT/"importancia.csv",index=False)
fig,ax=plt.subplots(figsize=(7.8,3.7))
top=fi.head(8).iloc[::-1]
ax.barh(top.variavel,top.importancia,xerr=top.desvio,color="#146e79")
ax.set(title="Importância por permutação no teste",xlabel="Queda de AP ± DP")
plt.tight_layout();fig.savefig(VIS/"importancia.png",dpi=145)
plt.show()
res={"modelo":nome_final,"limiar":limiar,"capacidade_validacao":capacidade,
     "n_teste":len(teste),"prevalencia":float(y_test.mean()),
     "AP_CV":float(ranking.iloc[0].AP_CV),**met}
(OUT/"resumo.json").write_text(json.dumps(res,indent=2,ensure_ascii=False))
joblib.dump({"pipeline":final,"limiar":limiar,"features":FEATURES},
            OUT/"modelo_final.joblib")
print(f"Fraudes identificadas: {met['tp']}/{int(y_test.sum())}")
print(f"Alertas: {met['alertas']} de {len(y_test)} ({met['taxa_alertas']:.2%})")
print(f"Falsos positivos por mil transações: {met['fp_por_1000']:.2f}")

# **Conclusões e uso responsável.** A triagem encaminhou 0,87% das transações à revisão no teste, com 85,09% de cobertura. V14 liderou a importância por permutação (queda de AP de 0,401), seguido de V4 (0,060) e V10 (0,046); são sinais estatísticos, não causas nem atributos identificáveis. A triagem possibilita concentrar a revisão em uma pequena parcela das compras, mas não deve virar bloqueio automático. Encaminhar alertas para profissionais, registrar decisões, observar falsos positivos e falsos negativos, ajustar capacidade com dados posteriores e avaliar calibração. Monitorar prevalência, taxa de alertas, AP e recall após confirmação dos rótulos; revalidar com uma janela temporal maior e segmentos relevantes antes de qualquer piloto real.
#
# A base contém somente dois dias de 2013, não informa identidade ou estabelecimento nem quando o rótulo ficou disponível. O pipeline impede aprender transformações sobre o teste localmente, mas a origem do ajuste da PCA publicada não é informada; por isso não se pode certificar ausência absoluta de vazamento na preparação original. O modelo não demonstra causalidade, nem sua validade em cartões de outros períodos ou países. Não estima retorno financeiro ou custos sem dados de chargeback, revisão e operação. A visualização executiva resume os compromissos sem expor registros individuais.
