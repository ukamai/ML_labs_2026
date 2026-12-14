from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from sklearn.datasets import load_digits, load_diabetes
from sklearn.model_selection import train_test_split, StratifiedKFold, KFold
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from algorithms import KNN, Logistic, Linear, Tree, Forest, Boosting
SEED=42
TASKS=('classification','regression')
NAMES={1:'KNN',2:'Logistic / Linear Regression',3:'Decision Tree',4:'Random Forest',5:'Gradient Boosting'}

def data(task):
    if task=='classification':
        ds=load_digits(); X,y=ds.data/16,ds.target
    else:
        ds=load_diabetes(scaled=False); X,y=ds.data,ds.target
    return train_test_split(X,y,test_size=.25,random_state=SEED,stratify=y if task=='classification' else None)

def metrics(task,y,pred):
    if task=='classification':
        return {'accuracy':accuracy_score(y,pred),'f1_macro':f1_score(y,pred,average='macro',zero_division=0)}
    return {'mae':mean_absolute_error(y,pred),'rmse':np.sqrt(mean_squared_error(y,pred)),'r2':r2_score(y,pred)}

def transform(kind,X,V):
    if kind=='raw': return X,V
    if kind=='poly':
        p=PolynomialFeatures(2,include_bias=False); X,V=p.fit_transform(X),p.transform(V)
    s=StandardScaler(); return s.fit_transform(X),s.transform(V)

def candidates(lab,task):
    c=task=='classification'
    if lab==1:
        b={'n_neighbors':5,'weights':'uniform','p':2}
        return [('Бейзлайн','raw',b),('Стандартизация','scale',b),('Взвешивание','raw',{**b,'weights':'distance'}),('k=3, веса','raw',{**b,'n_neighbors':3,'weights':'distance'}),('k=11, веса и масштаб','scale',{**b,'n_neighbors':11,'weights':'distance'}),('Манхэттен k=7','raw' if c else 'scale',{**b,'n_neighbors':7,'p':1,'weights':'distance'})]
    if lab==2:
        if c:
            b={'C':1.,'max_iter':3000}
            return [('Бейзлайн','raw',b),('Стандартизация','scale',b),('Сильнее регуляризация','scale',{**b,'C':.1}),('Слабее регуляризация','scale',{**b,'C':10.}),('C=10 без масштаба','raw',{**b,'C':10.})]
        return [('Бейзлайн','raw',{}),('Стандартизация','scale',{}),('Квадраты и взаимодействия','poly',{})]
    if lab==3:
        b={'max_depth':None,'min_samples_leaf':1}
        return [('Бейзлайн','raw',b),('Ограничение глубины','raw',{**b,'max_depth':8 if c else 4}),('Укрупнение листа','raw',{**b,'min_samples_leaf':3 if c else 10}),('Два ограничения','raw',{'max_depth':12 if c else 5,'min_samples_leaf':2 if c else 8})]
    if lab==4:
        b={'n_estimators':40,'max_depth':None,'min_samples_leaf':1,'max_features':'sqrt' if c else 1.0}
        return [('Бейзлайн','raw',b),('Больше деревьев','raw',{**b,'n_estimators':80}),('Ограничение глубины и листьев','raw',{**b,'max_depth':12 if c else 5,'min_samples_leaf':2 if c else 5}),('Доля признаков','raw',{**b,'max_features':.5})]
    b={'n_estimators':40,'learning_rate':.1,'max_depth':3,'min_samples_leaf':1}
    return [('Бейзлайн','raw',b),('Больше итераций','raw',{**b,'n_estimators':80}),('Мелкие деревья','raw',{**b,'max_depth':2,'min_samples_leaf':3}),('Меньший шаг','raw',{**b,'learning_rate':.05,'n_estimators':80})]

def make(lab,task,params,custom=False):
    c=task=='classification'
    if custom:
        if lab==2: return Logistic(**params) if c else Linear(**params)
        return {1:KNN,3:Tree,4:Forest,5:Boosting}[lab](task,**params)
    cls={1:(KNeighborsClassifier,KNeighborsRegressor),2:(LogisticRegression,LinearRegression),3:(DecisionTreeClassifier,DecisionTreeRegressor),4:(RandomForestClassifier,RandomForestRegressor),5:(GradientBoostingClassifier,GradientBoostingRegressor)}[lab][0 if c else 1]
    return cls(**params,**({'random_state':SEED} if lab>=3 or (lab==2 and c) else {}))

def search(lab,task,X,y):
    cv=(StratifiedKFold if task=='classification' else KFold)(n_splits=3,shuffle=True,random_state=SEED)
    rows=[]; opts=candidates(lab,task)
    for i,(name,prep,params) in enumerate(opts):
        scores=[]
        for tr,va in cv.split(X,y):
            A,B=transform(prep,X[tr],X[va]); pred=make(lab,task,params).fit(A,y[tr]).predict(B)
            m=metrics(task,y[va],pred); scores.append(m['f1_macro' if task=='classification' else 'rmse'])
        rows.append({'id':i,'hypothesis':name,'preprocessing':prep,'params':str(params),'cv_mean':np.mean(scores),'cv_std':np.std(scores)})
    frame=pd.DataFrame(rows); best=int(frame.cv_mean.idxmax() if task=='classification' else frame.cv_mean.idxmin())
    return frame,opts[best]

def evaluate(lab,task,variant,config,X,y,V,z,custom=False):
    name,prep,params=config; A,B=transform(prep,X,V); model=make(lab,task,params,custom)
    start=perf_counter(); model.fit(A,y); fit_time=perf_counter()-start
    start=perf_counter(); pred=model.predict(B)
    return {'lab':lab,'algorithm':NAMES[lab],'task':task,'variant':variant,'hypothesis':name,'preprocessing':prep,'params':str(params),'fit_seconds':fit_time,'predict_seconds':perf_counter()-start,**metrics(task,z,pred)}

def conclusions(frame):
    for task in TASKS:
        t=frame[frame.task==task].set_index('variant'); metric='f1_macro' if task=='classification' else 'rmse'; sign=1 if task=='classification' else -1
        print('\n',task,metric)
        for a,b in [('sklearn improved','sklearn baseline'),('custom baseline','sklearn baseline'),('custom improved','sklearn improved'),('custom improved','custom baseline')]:
            av,bv=t.loc[a,metric],t.loc[b,metric]; delta=av-bv
            verdict='совпадение' if abs(delta)<1e-8 else ('лучше' if sign*delta>0 else 'хуже')
            print(f'{a} против {b}: {av:.4f} / {bv:.4f}; Δ={delta:+.4f} ({verdict}).')
        print('Выбранная по CV конфигурация:',t.loc['sklearn improved','hypothesis'])
