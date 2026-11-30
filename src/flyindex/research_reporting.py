from __future__ import annotations
import base64
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile
import numpy as np
import pandas as pd
from .config import ROOT,Config,save_json
from .brain import FlyBrain
from .research_workload import OUT,QUERY_NUMBERS,INDEXES
from .research_evaluation import paired_interval

LABELS={'no_secondary':'Без индексов','static_train_best':'Статический train','random':'Случайный','random_hybrid8':'Случайный + проверка 8','supabase_adapter':'Supabase + адаптер','hyrise_drop_adapter':'Hyrise Drop + адаптер','greedy':'Жадный','dqn_mlp':'DQN MLP','dqn_mlp_hybrid8':'DQN MLP + проверка 8','flywire':'FlyWire RL','flywire_hybrid8':'FlyWire + проверка 8','shuffled':'Перемешанный граф','shuffled_hybrid8':'Перемешанный + проверка 8','disconnected':'Без связей','disconnected_hybrid8':'Без связей + проверка 8','optimizer_oracle':'Перебор по планировщику','flywire_hybrid8_sticky':'FlyWire + проверка + порог смены'}
PLOT_METHODS=('no_secondary','random','supabase_adapter','hyrise_drop_adapter','greedy','dqn_mlp','dqn_mlp_hybrid8','flywire','flywire_hybrid8','shuffled','disconnected','random_hybrid8','optimizer_oracle')

def markdown_table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join('---' for _ in headers)+' |',*['| '+' | '.join(map(str,r))+' |' for r in rows]])

def solver_benchmark(contexts):
    path=OUT/'solver_benchmark.csv'
    if path.exists():
        return pd.read_csv(path)
    brain=FlyBrain(Config(),'flywire',propagation='event')
    rng=np.random.default_rng(822);rows=[]
    for ci in (0,50,150):
        for repeat in range(3):
            values={};stats={};elapsed={}
            for solver in rng.permutation(['dense','event']):
                brain.propagation=solver
                tick=time.perf_counter();values[solver],stats[solver]=brain.encode(contexts['train'][ci]);elapsed[solver]=time.perf_counter()-tick
            difference=float(np.max(np.abs(values['dense']-values['event'])))
            equal=stats['dense']==stats['event']
            if difference>1e-5 or not equal:
                raise RuntimeError(f'Event solver differs: max feature delta={difference}, spike summary equal={equal}')
            rows.append({'train_context':ci,'repeat':repeat,'dense_seconds':elapsed['dense'],'event_seconds':elapsed['event'],'speedup':elapsed['dense']/elapsed['event'],'max_feature_abs_difference':difference,'spike_summary_equal':equal})
    frame=pd.DataFrame(rows);frame.to_csv(path,index=False)
    return frame

def export_data(config,bank_list,records,table):
    flat=[]
    for r in records:
        flat.append({k:v for k,v in r.items() if k!='weights'}|{f'weight_q{qid}':r['weights'][i] for i,qid in enumerate(QUERY_NUMBERS)})
    pd.DataFrame(flat).to_csv(OUT/'workload_contexts.csv',index=False)
    rows=[]
    for si,scale in enumerate(config.scales):
        for bi,bank in enumerate(bank_list):
            for ai,mask in enumerate(table['masks']):
                for qi,qid in enumerate(QUERY_NUMBERS):
                    rows.append({'scale':scale,'split':bank['split'],'bank_id':bank['id'],'query_number':qid,'query_sha256':bank['query_sha256'][qi],'action':ai,'mask':int(mask),'estimated_index_bytes':float(table['sizes'][si,ai]),'postgres_cost':float(table['costs'][si,bi,ai,qi])})
    frame=pd.DataFrame(rows)
    frame.to_csv(OUT/'optimizer_measurements.csv',index=False)
    frame.to_parquet(OUT/'optimizer_measurements.parquet',index=False)
    dictionary={
        'optimizer_measurements.csv':'One measured EXPLAIN Total Cost per (scale, parameter bank, feasible configuration, query); no wall-time units.',
        'workload_contexts.csv':'Independent frequency mixtures within parameter banks; each context has 8 frequencies, input descriptors are in banks.json.',
        'evaluation.csv':'One held-out decision per method/seed/context; expected objective and regret use the fixed shared catalog.',
        'physical_queries.csv':'Actual EXPLAIN ANALYZE Execution Time, Planning Time and client wall time; warm cache, randomized configuration/query order.',
        'physical_workloads.csv':'Frequency-weighted sums of per-query median times; reused measurements, not independent replay experiments.',
        'dynamic_windows.csv':'Real chronological windows, including live brain encoding, planning, DDL and query wall time. Two traces at each fixed scale.',
        'dynamic_queries.csv':'Every measured SQL execution inside chronological windows.',
        'solver_benchmark.csv':'Paired dense/event runs on train inputs; speed and numerical agreement.',
        'activity-*.csv':'Spikes, active neurons and measured encoder time for every feature-generation context.',
        'paired_comparisons.csv':'Paired crossed bootstrap; learning seeds and SQL parameter banks resampled, scales fixed strata.',
        'training.json':'Validation checkpoint history and training duration for each of 20 final models.',
        'banks.json':'All exact SQL, constants, hashes and bank-generation seeds.',
        'protocol.json':'Protocol frozen before test metrics; local record, not external preregistration.'}
    save_json(OUT/'data_dictionary.json',dictionary)

def manifest(config):
    from datetime import datetime
    from zoneinfo import ZoneInfo
    import psutil
    files={}
    for folder in (ROOT/'src/flyindex',ROOT/'tests'):
        for path in sorted(folder.glob('*.py')):
            files[str(path.relative_to(ROOT)).replace('\\','/')]=hashlib.sha256(path.read_bytes()).hexdigest()
    source=json.loads((ROOT/'data/connectome/source.json').read_text())
    for record in source['files']:
        actual=hashlib.sha256((ROOT/'data/connectome'/record['file']).read_bytes()).hexdigest()
        if actual!=record['sha256']:
            raise RuntimeError('Connectome source hash mismatch: '+record['file'])
    packages={p:importlib.metadata.version(p) for p in ('numpy','scipy','pandas','pyarrow','duckdb','torch','stable-baselines3','psycopg','Markdown','python-docx')}
    freeze=subprocess.check_output([sys.executable,'-m','pip','freeze','--exclude-editable'],text=True)
    (OUT/'requirements-research.lock.txt').write_text(freeze+'\n',encoding='utf-8')
    try:
        head=subprocess.check_output(['git','-c','safe.directory='+str(ROOT).replace('\\','/'),'rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    except (subprocess.CalledProcessError,FileNotFoundError):
        head=None
    result={'created_at':datetime.now(ZoneInfo('Asia/Yekaterinburg')).isoformat(),'config':config.dump(),'config_fingerprint':config.fingerprint(),'python':sys.version,'platform':platform.platform(),'cpu_count':psutil.cpu_count(),'ram_bytes':psutil.virtual_memory().total,'packages':packages,'git_base_commit':head,'source_code_sha256':files,'connectome':source,'hyrise':json.loads((ROOT/'data/vendor/hyrise/source.json').read_text()),'protocol_sha256':hashlib.sha256((OUT/'protocol.json').read_bytes()).hexdigest(),'analysis_plan_sha256':hashlib.sha256((OUT/'analysis_plan.json').read_bytes()).hexdigest(),'free_disk_gib':{str(ROOT.anchor):shutil.disk_usage(ROOT).free/2**30},'database_sources':'DuckDB 1.4.2 tpch extension; standard generator with modified subset of 8 SQL templates; not a TPC-certified result','biological_claim':'fixed complete connectome, LIF approximation, artificial input/output, plastic readout only','learning_budget':'20 final runs x 50000 episodes; no additional V2 hyperparameter search after inspecting test outcomes','solver_change':'event-based CSC propagation added after train-only equivalence/speed checks and before test metrics; old partial dense feature extraction discarded'}
    save_json(OUT/'manifest.json',result)
    return result

def generate_report(config):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import markdown
    data=pd.read_csv(OUT/'evaluation.csv')
    physical=pd.read_csv(OUT/'physical_workloads.csv')
    dynamic=pd.read_csv(OUT/'dynamic_windows.csv')
    bench=pd.read_csv(OUT/'solver_benchmark.csv')
    figures=OUT/'figures';figures.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
    summary=data.groupby(['split','scale','method'])[['cost_ratio','reward','regret','estimated_index_mb','configuration_checks_modelled']].mean().reset_index()
    summary.to_csv(OUT/'summary_by_scale.csv',index=False)
    comparisons=[]
    pairs=[('flywire_hybrid8','flywire'),('flywire_hybrid8','dqn_mlp_hybrid8'),('flywire','shuffled'),('flywire','disconnected'),('dqn_mlp_hybrid8','random_hybrid8'),('hyrise_drop_adapter','greedy')]
    for split in ('test','ood'):
        subset=data[data['split']==split]
        for method,reference in pairs:
            comparisons.append({'split':split,**paired_interval(subset,method,reference)})
    pd.DataFrame(comparisons).drop(columns=['parameter_banks_per_scale']).to_csv(OUT/'paired_comparisons.csv',index=False)
    save_json(OUT/'paired_comparisons.json',comparisons)
    fig,axes=plt.subplots(1,2,figsize=(16,7),layout='constrained')
    for ax,split,title in zip(axes,('test','ood'),('Новые параметры SQL','Новые параметры и сдвиг нагрузки')):
        values=data[data['split']==split].groupby('method').cost_ratio.mean().reindex(PLOT_METHODS)
        ax.barh(range(len(values)),values.values,color=['#24845f' if m=='flywire_hybrid8' else '#6b86a6' for m in PLOT_METHODS])
        ax.set_yticks(range(len(values)),[LABELS[m] for m in PLOT_METHODS]);ax.invert_yaxis();ax.set_title(title);ax.set_xlabel('Относительная стоимость; меньше лучше');ax.axvline(1,color='gray',ls='--');ax.grid(axis='x',alpha=.2)
    fig.savefig(figures/'cost_quality.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    for ax,split in zip(axes,('test','ood')):
        for variant,color in [('flywire','#24845f'),('dqn_mlp','#526eab')]:
            methods=[variant,*[variant+f'_hybrid{k}' for k in (4,8,16)]]
            means=[float(data[(data['split']==split)&(data.method==m)].regret.mean()) for m in methods]
            ax.plot([0,4,8,16],means,'o-',label=LABELS[variant],color=color)
        ax.set_title(split.upper());ax.set_xlabel('Проверенных конфигураций при выборе');ax.set_ylabel('Разрыв до верхней границы по награде');ax.set_xticks([0,4,8,16]);ax.legend();ax.grid(alpha=.2)
    fig.savefig(figures/'hybrid_tradeoff.png',dpi=150);plt.close(fig)
    totals=dynamic.groupby(['scale','trace_id','method'])[['total_wall_seconds','workload_wall_seconds','decision_seconds','encoding_seconds','ddl_seconds','changed']].sum().reset_index()
    totals['other_seconds']=np.maximum(0,totals.total_wall_seconds-totals.workload_wall_seconds-totals.ddl_seconds-totals.decision_seconds)
    totals.to_csv(OUT/'dynamic_totals.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    for ax,scale in zip(axes,config.scales):
        group=totals[totals.scale==scale].groupby('method')[['workload_wall_seconds','ddl_seconds','decision_seconds','other_seconds']].mean()
        order=['no_secondary','greedy','dqn_mlp_hybrid8','flywire','flywire_hybrid8','flywire_hybrid8_sticky'];group=group.reindex(order)
        left=np.zeros(len(group))
        for column,label,color in [('workload_wall_seconds','SQL','#6b86a6'),('ddl_seconds','Перестройка','#e2b355'),('decision_seconds','Подбор','#55a483'),('other_seconds','Прочее','#b5b8bc')]:
            ax.barh(range(len(group)),group[column],left=left,label=label,color=color);left+=group[column].values
        ax.set_yticks(range(len(group)),[LABELS[m] for m in order]);ax.invert_yaxis();ax.set_title(f'TPC-H SF={scale}: среднее двух трасс');ax.set_xlabel('Секунды на 6 окон × 12 запросов');ax.legend(fontsize=8);ax.grid(axis='x',alpha=.15)
    fig.savefig(figures/'dynamic_cost.png',dpi=150);plt.close(fig)
    # Publication-sized figures retain legibility at the manuscript's print width.
    fig,ax=plt.subplots(figsize=(6.1,3.8),layout='constrained')
    for variant,color in [('flywire','#24845f'),('dqn_mlp','#526eab')]:
        for split,style in [('test','-'),('ood','--')]:
            methods=[variant,*[variant+f'_hybrid{k}' for k in (4,8,16)]]
            means=[float(data[(data['split']==split)&(data.method==m)].regret.mean()) for m in methods]
            ax.plot([0,4,8,16],means,marker='o',ls=style,color=color,label=('FW' if variant=='flywire' else 'MLP')+' / '+split.upper())
    ax.set_xlabel('Проверок конфигураций / Verified configurations');ax.set_ylabel('Regret');ax.set_xticks([0,4,8,16]);ax.legend(ncol=2,fontsize=9);ax.grid(alpha=.2)
    fig.savefig(figures/'journal_hybrid.png',dpi=300);plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(6.1,6.0),layout='constrained')
    order=['no_secondary','greedy','dqn_mlp_hybrid8','flywire','flywire_hybrid8','flywire_hybrid8_sticky']
    for ax,scale in zip(axes,config.scales):
        group=totals[totals.scale==scale].groupby('method')[['workload_wall_seconds','ddl_seconds','decision_seconds','other_seconds']].mean().reindex(order)
        left=np.zeros(len(group))
        for column,label,color in [('workload_wall_seconds','SQL','#6b86a6'),('ddl_seconds','DDL','#e2b355'),('decision_seconds','Policy','#55a483'),('other_seconds','Other','#b5b8bc')]:
            ax.barh(np.arange(1,7),group[column],left=left,label=label,color=color);left+=group[column].values
        ax.set_yticks(np.arange(1,7));ax.invert_yaxis();ax.set_title(f'SF={scale}');ax.set_xlabel('Время, с / Time, s');ax.grid(axis='x',alpha=.15)
    axes[0].legend(ncol=4,fontsize=9,loc='upper center',bbox_to_anchor=(.5,1.28),frameon=False)
    fig.savefig(figures/'journal_dynamic.png',dpi=300);plt.close(fig)
    train=json.loads((OUT/'training.json').read_text())
    fig,ax=plt.subplots(figsize=(10,5),layout='constrained')
    for variant in ('dqn_mlp','flywire','shuffled','disconnected'):
        runs=[r for r in train if r['variant']==variant]
        matrix=np.array([[v['validation_reward'] for v in run['history']] for run in runs])
        steps=[v['steps'] for v in runs[0]['history']]
        ax.plot(steps,matrix.mean(0),label=LABELS[variant]);ax.fill_between(steps,matrix.min(0),matrix.max(0),alpha=.12)
    ax.set_xlabel('Эпизоды');ax.set_ylabel('Награда validation');ax.legend();ax.grid(alpha=.2)
    fig.savefig(figures/'learning.png',dpi=150);plt.close(fig)
    report_tables=[]
    for split in ('test','ood'):
        grouped=data[data['split']==split].groupby('method').mean(numeric_only=True)
        rows=[[LABELS[m],f'{grouped.loc[m,"cost_ratio"]:.4f}',f'{grouped.loc[m,"reward"]:.4f}',f'{grouped.loc[m,"regret"]:.4f}',f'{grouped.loc[m,"configuration_checks_modelled"]:.1f}'] for m in PLOT_METHODS]
        report_tables.append(f'## {split.upper()}: новые параметры SQL\n\n'+markdown_table(['Метод','Относительная стоимость','Награда','Regret','Проверок наборов¹'],rows))
    ci_rows=[[r['split'],LABELS[r['method']]+' − '+LABELS[r['reference']],f'{r["mean_difference"]:+.5f}',f'[{r["ci95_low"]:+.5f}; {r["ci95_high"]:+.5f}]'] for r in comparisons]
    phy_rows=[]
    for method,g in physical.groupby('method'):
        phy_rows.append([LABELS[method],f'{g.speedup.median():.2f}×',f'{g.build_seconds.median():.3f}',f'{g.actual_index_bytes.mean()/2**20:.2f}'])
    dyn_rows=[]
    for (scale,method),g in totals.groupby(['scale','method']):
        baseline=totals[(totals.scale==scale)&(totals.method=='no_secondary')].total_wall_seconds.mean()
        dyn_rows.append([scale,LABELS[method],f'{g.total_wall_seconds.mean():.3f}',f'{baseline/g.total_wall_seconds.mean():.2f}×',f'{g.decision_seconds.mean():.3f}',f'{g.changed.mean():.1f}'])
    results={}
    for split in ('test','ood'):
        g=data[data['split']==split].groupby('method')[['reward','cost_ratio','regret']].mean()
        results[split]={'flywire_reward':float(g.loc['flywire','reward']),'flywire_hybrid8_reward':float(g.loc['flywire_hybrid8','reward']),'flywire_regret':float(g.loc['flywire','regret']),'flywire_hybrid8_regret':float(g.loc['flywire_hybrid8','regret']),'flywire_hybrid8_cost_ratio':float(g.loc['flywire_hybrid8','cost_ratio']),'mlp_hybrid8_reward':float(g.loc['dqn_mlp_hybrid8','reward'])}
    results['solver_median_speedup']=float(bench.speedup.median())
    results['solver_max_abs_difference']=float(bench.max_feature_abs_difference.max())
    results['final_models']=len(list((OUT/'models').glob('*.zip')))
    results['measured_optimizer_rows']=int(np.prod(np.load(OUT/'planner_tables.npz')['costs'].shape))
    results['live_dynamic_query_executions']=len(pd.read_csv(OUT/'dynamic_queries.csv'))
    results['live_trace_count']=len(totals)
    results['dynamic_mean_seconds']={str(scale):{str(method):float(group.total_wall_seconds.mean()) for method,group in totals[totals.scale==scale].groupby('method')} for scale in config.scales}
    dynamic_observations=[]
    for scale in config.scales:
        times=results['dynamic_mean_seconds'][str(scale)]
        dynamic_observations.append(f'При SF={scale} среднее полное время исходного FlyWire — {times["flywire"]:.3f} с, гибрида — {times["flywire_hybrid8"]:.3f} с, MLP-гибрида — {times["dqn_mlp_hybrid8"]:.3f} с, варианта без дополнительных индексов — {times["no_secondary"]:.3f} с.')
    if all(results['dynamic_mean_seconds'][str(s)]['flywire_hybrid8']>results['dynamic_mean_seconds'][str(s)]['no_secondary'] for s in config.scales):
        dynamic_observations.append('На обоих масштабах затраты гибрида на коротких трассах не окупились относительно отсутствия дополнительных индексов. Это наблюдаемый отрицательный результат данного сценария, а не утверждение о невозможности окупаемости на длинных нагрузках.')
    save_json(OUT/'summary.json',results)
    text=f'''# FlyIndex: второй этап исследования

## Назначение

Проверка переноса выбора индексов на новые параметры аналитических SQL, практической пользы проверки предложений агента и вычислительной цены полного коннектома. Это воспроизводимый вычислительный эксперимент, а не доказательство превосходства биологического мозга над промышленными советчиками.

Вклад этого этапа — воспроизводимый стенд, адаптация опубликованного коннектома к задаче и эмпирическая проверка инженерных улучшений. Не заявляется изобретение DQN, reservoir computing, событийного суммирования сигналов или самого принципа проверки конфигураций оптимизатором.

Две базы TPC-H, SF={config.scales[0]} и SF={config.scales[1]}; подмножество Q3, Q4, Q6, Q10, Q12, Q14, Q19, Q22 с изменяемыми константами. Применены первичные и внешние ключи. Это **TPC-H-derived workload**, не официальный TPC-H Power/Throughput Benchmark и не сертифицированный показатель производительности.

## Что улучшено

1. Событийный расчёт синаптических сигналов: суммируются столбцы матрицы только для нейронов, выдавших импульс. Направленность, знаки, веса, задержки и физиология LIF не меняются. В девяти парных проверках на трёх train-входах медиана ускорения **{results['solver_median_speedup']:.2f}×**, максимальное различие выходных признаков {results['solver_max_abs_difference']:.3g}. Это проверка на выбранных входах, не формальное доказательство равенства всех траекторий при любом входе.
2. Гибридный выбор: агент ранжирует наборы, планировщик проверяет до восьми, включая исходное предложение и пустой набор. При точных оценках такой выбор по построению не ухудшает целевую награду относительно исходного предложения; это инженерная гарантия внутри оценочной модели, а не новое биологическое свойство. Параметр k=8 зафиксирован заранее, k=4 и 16 — дополнительные кривые компромисса.
3. Последовательные реальные трассы с полной ценой решения. Включены нейронная симуляция, HypoPG/EXPLAIN, DDL и клиентское время исполнения SQL. Отдельный фиксированный порог смены конфигурации 0,02 проверяет возможность уменьшить перестройки. Этот порог не оптимизировался по test.

## Дизайн и защита от утечки

12 кандидатов, включая составные и покрывающие B-tree; максимум три индекса. Бюджет {config.budget_mb_at_sf01:g} МиБ на SF=0,1 и пропорционально масштабу. Общее допустимое пространство состоит из {len(np.load(OUT/'planner_tables.npz')['masks'])} конфигураций, допустимых на обеих базах; первичные ключи остаются у всех методов. Фактический объём индексов проверяется при создании.

Четыре train-банка SQL, два validation, четыре test и четыре OOD. Тексты/хеши параметризованных запросов между частями не пересекаются. Всего 256 train-контекстов, 64 validation, 128 test, 128 OOD. Частоты Dirichlet(0,6), в OOD — Dirichlet(0,12), расширенные интервалы предикатов и увеличенная условная доля записи. Все методы получают идентичные базы и запросы. Масштабы представлены в train; это **не** проверка переноса на неизвестный масштаб или неизвестный шаблон SQL.

Вход: восемь частот запросов, три числовых описателя SQL-параметров, масштаб и доля записи. Абсолютная начальная дата и строковые константы не представлены полностью, что ограничивает представление состояния. Для мозга используется весь граф FlyWire v783: 138 639 нейронов и 15 091 983 ненулевые парные связи. Входные нейроны назначены искусственно. Чтение активности — фиксированный population pooling, нормализация и PCA до 32 компонент, обученные только на train. Связи коннектома фиксированы, обучается линейный выход. Полной биологической точности и обучения внутренних синапсов не заявляется.

Четыре RL-варианта × пять seeds {list(config.seeds)} × {config.steps:,} эпизодов: обычный DQN MLP, FlyWire, перемешанный граф, граф без связей. DQN — Stable-Baselines3, gamma=0: статическая задача остаётся контекстным бандитом. Общий бюджет итогового обучения — {4*len(config.seeds)*config.steps:,} эпизодов. Лучшие checkpoint/seed выбираются только по validation. Полная таблица стоимостей используется для симуляции выбранной награды и эталона; агенту не передаются оптимальные действия как разметка.

Динамическая часть использует эти офлайн обученные политики. Это измерение последовательного применения, **не обучение многошаговой политики с учётом будущих нагрузок**. В начале окна доступна его смесь запросов; будущие окна скрыты. Веса нейросети во время трассы не меняются.

Награда: `1 − weighted_cost / baseline_cost − (0.02 + 0.25 × write_fraction) × size / budget`. Штраф записи эвристический. Реальные операции записи в этом этапе не измерялись; предыдущий опыт с ROLLBACK не заменяет долговечную запись COMMIT. Оценочная стоимость PostgreSQL не является временем в секундах.

## Контрольные методы

Supabase Index Advisor 0.2.1 реально вызывается для каждого запроса. Адаптер сводит его одиночные рекомендации к общему каталогу и бюджету. Он не умеет генерировать наши INCLUDE-индексы, что ограничивает сопоставимость конечных систем. Полные ответы сохранены.

Hyrise Drop — неизменённый метод `_calculate_best_indexes` из зафиксированного commit платформы Hyrise. Подключение использует явный адаптер каталога, взвешенной стоимости и штрафов; если набор не проходит общий бюджет, уменьшается итоговая мощность. Инициализация платформы заменена передачей адаптера стоимости. Это не запуск коммерческого продукта IBM/SQL Server, и не весь исходный стенд Hyrise. Поиск Drop может оценивать промежуточные наборы вне конечного ограничения трёх индексов.

Жадный выбор, статический лучший train-набор, случайный выбор, случайный список + такая же проверка восьми наборов и полный перебор по планировщику дополняют сравнение. Последний оптимален только в нашем ограниченном каталоге по нашей награде. В перемешанном контроле переназначаются конечные вершины рёбер: степени сохраняются до объединения дублей; число уникальных ненулевых пар после объединения может уменьшиться.

{chr(10).join(report_tables)}

¹Число проверок наборов — модель онлайн-затрат по алгоритму. Офлайн оценки предвычислены. Для Supabase это два EXPLAIN на запрос, для Hyrise — обращения адаптера с повторным использованием кеша. Эти значения не заменяют фактически измеренное время подбора в последовательных трассах. Подготовка таблицы стоимостей для обучения/эталона учитывается отдельно в `planner_collection.json`.

![Качество выбора](figures/cost_quality.png)

![Цена проверки предложений](figures/hybrid_tradeoff.png)

## Парные различия и неопределённость

{markdown_table(['Часть','Разность методов по награде','Средняя разность','Условный 95% bootstrap CI'],ci_rows)}

Пересэмплируются seeds обучения и банки SQL-параметров; масштабы считаются фиксированными стратами. Один и тот же банк пересэмплируется совместно для двух масштабов, сохраняя зависимость повторных измерений одинакового SQL. Сначала усредняются смеси внутри банка, поэтому переиспользованные измерения SQL не объявляются независимыми повторениями базы. 2000 повторов. Интервалы условны относительно двух конкретных баз, единственного входного отображения и единственного коннектома. Четырёх test-банков на масштаб мало для широких выводов. Первые две пары в каждой части — заранее выбранные основные сравнения; остальные исследовательские, без утверждений об общей статистической значимости и без поправки на множественные сравнения.

## Физическое выполнение

{markdown_table(['Метод','Медиана ускорения SQL','Медиана создания, с','Средний объём, МиБ'],phy_rows)}

Первые четыре контекста каждой части/масштаба выбраны до просмотра результатов и покрывают все четыре банка. Для каждого различного набора/банка создан настоящий индекс, выполнен один прогрев и три измеряемых повтора запросов в случайном порядке. Представлен частотно-взвешенный результат медиан шаблонов. Общие измерения повторно используются разными методами и смесями; это описательные показатели, а не независимые реплики.

## Полная цена последовательного применения

{markdown_table(['SF','Метод','Полное время трассы, с','Ускорение к no-index','Подбор, с','Смен набора'],dyn_rows)}

Две фиксированные трассы на масштаб, по шесть окон и 12 запросов в окне. Переход от test к OOD происходит после третьего окна. Для всех методов одинаковы конкретные запросы и их порядок; порядок методов рандомизирован. Измерено **{results['live_dynamic_query_executions']} реальных выполнений SQL**. Данные только читаются. EXPLAIN ANALYZE вносит собственные накладные расходы, одинаковый режим применяется ко всем методам. JIT и параллельные планы отключены, кэш тёплый, клиентов-конкурентов нет. Запуск/подключение и одинаковый прогрев исключены из временных окон. Загрузка модели и коннектома однократная, до трассы; сам расчёт активности выполняется и измеряется в каждом окне без использования кеша признаков.

Полное время включает подбор и DDL. На коротком окне из 12 SQL даже более удачные индексы могут не окупить нейронную симуляцию и проверки. Различие качества SQL и полной цены инструмента следует интерпретировать отдельно. Для больших окон точка окупаемости требует отдельного измерения; линейную экстраполяцию нельзя выдавать за выполненный эксперимент. Всего четыре сценария — недостаточно для убедительной оценки вероятности выигрыша на произвольной динамике.

{' '.join(dynamic_observations)}

![Полная цена](figures/dynamic_cost.png)

![Обучение](figures/learning.png)

## Как использовать данные в научной работе

Полные исходные измерения, тексты SQL и seeds приложены. `data_dictionary.json` описывает файлы; `manifest.json` фиксирует версии и SHA-256 исходников; `requirements-research.lock.txt` — зависимости. `paper_draft.ru.tex` — редактируемая заготовка разделов статьи; `references.bib` — библиография. Перед публикацией нужны авторская редактура, дополнительные базы/seed входного отображения, более длинные трассы, долговечные записи и одинаковый внешний бюджет настройки конкурентов.

Гибридная проверка сама по себе не доказывает ценность биологической архитектуры: для этого нужно сопоставлять FlyWire с MLP и с контрольными графами при одинаковой проверке. Ускорение событийного симулятора относится к вычислительному алгоритму. Возможный отрицательный результат сравнения анатомии остаётся результатом исследования и не исключается из отчёта.

## Источники

- [Shiu et al., Nature 2024](https://www.nature.com/articles/s41586-024-07763-9), [код модели](https://github.com/philshiu/Drosophila_brain_model).
- [Dorkenwald et al., Nature 2024](https://www.nature.com/articles/s41586-024-07558-y), FlyWire.
- [Hyrise Index Selection Evaluation](https://github.com/hyrise/index_selection_evaluation), [статья VLDB 2020](https://www.vldb.org/pvldb/vol13/p2382-kossmann.pdf). Исходники и MIT-лицензия сохранены локально.
- [SWIRL, EDBT 2022](https://openproceedings.org/2022/conf/edbt/paper-37.pdf): релевантная работа; оригинальная TensorFlow-версия здесь не запускалась, сравнения с SWIRL в результатах нет.
- [DuckDB TPC-H extension](https://duckdb.org/docs/stable/core_extensions/tpch), [Supabase Index Advisor](https://github.com/supabase/index_advisor), [HypoPG](https://github.com/HypoPG/hypopg), [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3).
'''
    # The prose lives in the established repository artifact format as well as a
    # standalone printable HTML document; no external Page or hosting is needed.
    (OUT/'REPORT.ru.md').write_text(text,encoding='utf-8')
    rendered=markdown.markdown(text,extensions=['tables','fenced_code'])
    for p in figures.glob('*.png'):
        rendered=rendered.replace('src="figures/'+p.name+'"','src="data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()+'"')
    style='body{font:16px/1.6 system-ui;max-width:1250px;margin:36px auto;padding:20px;color:#172b26}h1,h2{line-height:1.25}table{border-collapse:collapse;width:100%;font-size:13px}th,td{border-bottom:1px solid #ccd7d1;padding:7px;text-align:left}thead{background:#edf4f0}img{max-width:100%}code{background:#edf4f0;padding:2px}a{color:#16634a}@media print{body{margin:0;font-size:11pt}img,table{break-inside:avoid}}'
    (OUT/'REPORT.ru.html').write_text('<!doctype html><html lang="ru"><meta charset="utf-8"><title>FlyIndex — исследование V2</title><style>'+style+'</style>'+rendered+'</html>',encoding='utf-8')
    _paper_draft(config,results,comparisons)
    from .research_manuscript import generate_manuscript
    audit=generate_manuscript()
    results['manuscript_characters']=audit['characters_with_spaces']
    results['manuscript_reference_count']=audit['references_count']
    save_json(OUT/'summary.json',results)
    return results

def _paper_draft(config,results,comparisons):
    test=results['test'];ood=results['ood']
    text=r'''\documentclass[12pt,a4paper]{article}
\usepackage{fontspec}
\setmainfont{Times New Roman}
\usepackage{polyglossia}
\setdefaultlanguage{russian}
\setotherlanguage{english}
\usepackage{graphicx,booktabs,geometry,hyperref}
\geometry{margin=25mm}
\title{Коннектом Drosophila melanogaster в задаче выбора индексов PostgreSQL: проверка гипотезы и гибридный агент}
\author{Авторы: заполнить}
\date{Ноябрь 2026}
\begin{document}
\maketitle
\begin{abstract}
Исследована возможность использовать полную коннектомную LIF-модель мозга Drosophila как резервуар с обучаемым выходом для выбора индексов. Предложены событийный алгоритм симуляции и проверка ограниченного списка рекомендаций планировщиком. Эксперимент проведён на двух масштабах TPC-H с подмножеством восьми параметризованных запросов, раздельными SQL-параметрами train/validation/test/OOD и пятью seeds обучения. Раздельно измерены качество конфигураций и полная цена последовательного применения. Результаты не устанавливают универсального преимущества биологической архитектуры.
\end{abstract}
\section{Введение}
Автоматический выбор индексов балансирует стоимость SQL, хранение и накладные расходы настройки. Коннектомные модели позволяют проверить, полезна ли измеренная биологическая топология как индуктивное предположение. В работе используется модель Shiu et al.\cite{shiu2024} на данных FlyWire\cite{dorkenwald2024}; биологическая достоверность интерфейса SQL не предполагается.
\section{Методы}
Воспроизведён полный граф из 138639 нейронов и 15091983 парных соединений. LIF-динамика дискретизирована с шагом 1 мс; знаки и веса связей фиксированы. Вход искусственный, выход линейный с train-only PCA. RL-часть статической задачи является контекстным бандитом. Каждый из четырёх вариантов обучен на 50000 эпизодах с пятью seeds. Контроли включают MLP, перемешанный и отключённый графы. Гибридная политика проверяет восемь конфигураций с помощью HypoPG, сохраняя исходное предложение и пустой набор.

Использованы TPC-H SF=0.1 и SF=0.3, Q3/Q4/Q6/Q10/Q12/Q14/Q19/Q22 с новыми константами в test. Это модифицированное подмножество, не официальный TPC-H Benchmark. Сравниваются Supabase с адаптером, готовая Drop-эвристика платформы Hyrise\cite{kossmann2020} с явным адаптером, жадный поиск и полный перебор конечного каталога. SWIRL\cite{swirl2022} рассматривается в связанных работах, но его оригинальная реализация в данном эксперименте не запускалась.
\section{Результаты}
'''
    text+=f'На test средняя награда исходного FlyWire составила {test["flywire_reward"]:.5f}, гибрида — {test["flywire_hybrid8_reward"]:.5f}; средний разрыв до эталона уменьшился с {test["flywire_regret"]:.5f} до {test["flywire_hybrid8_regret"]:.5f}. На OOD соответствующие значения награды: {ood["flywire_reward"]:.5f} и {ood["flywire_hybrid8_reward"]:.5f}. Медиана ускорения событийной симуляции на выбранных train-входах: {results["solver_median_speedup"]:.2f} раза.\n'
    text+=r'''
\begin{figure}[ht]\centering\includegraphics[width=\linewidth]{figures/cost_quality.png}\caption{Относительная стоимость PostgreSQL. Стоимость не является временем исполнения.}\end{figure}
\begin{figure}[ht]\centering\includegraphics[width=\linewidth]{figures/dynamic_cost.png}\caption{Физические трассы: цена SQL, создания индексов и выбора.}\end{figure}
\section{Ограничения и достоверность}
Два масштаба представляют фиксированные базы с одним генератором; входное отображение и пуассоновский seed фиксированы. Четыре банка test на масштаб ограничивают переносимость вывода. Bootstrap пересэмплирует seeds и банки; не следует трактовать повторно используемые измерения как независимые реплики. Динамические трассы короткие и read-only. Цена записи в награде эвристическая. Внутренние синапсы мозга не обучаются; правило биологической пластичности и анатомическое соответствие сенсоров не проверялись.

Дополнительная проверка рекомендаций не доказывает преимущества коннектома: необходимо сопоставление с такими же гибридами на MLP и случайных предложениях. В статье следует сохранить отрицательные результаты и различать выигрыш в SQL и выигрыш по полному времени работы инструмента. Полные таблицы и условные интервалы находятся в REPORT.ru.html и paired\_comparisons.csv.
\section{Воспроизводимость}
Публикуемый пакет включает точные SQL, конфигурации, seeds, сырые EXPLAIN-стоимости, реальные времена, исходники методики, контрольные суммы и зависимости. Для генерации используйте команду \texttt{python -m flyindex research run}; версии и аппаратные условия находятся в manifest.json. Данный текст является заготовкой: перед подачей необходимы авторская редактура, проверка ссылок и расширение экспериментальной выборки.
\bibliographystyle{plain}
\bibliography{references}
\end{document}
'''
    (OUT/'paper_draft.ru.tex').write_text(text,encoding='utf-8')
    bib=r'''@article{shiu2024,
  author={Shiu, Philip K. and Sterne, Gabriella R. and Spiller, Nico and others},
  title={A Drosophila computational brain model reveals sensorimotor processing},
  journal={Nature}, volume={634}, pages={210--219}, year={2024}, doi={10.1038/s41586-024-07763-9}}
@article{dorkenwald2024,
  author={Dorkenwald, Sven and Matsliah, Arie and Sterling, Amy R. and others},
  title={Neuronal wiring diagram of an adult brain},
  journal={Nature}, year={2024}, doi={10.1038/s41586-024-07558-y}}
@article{kossmann2020,
  author={Kossmann, Jan and Halfpap, Stefan and Jankrift, Marcel and Schlosser, Rainer},
  title={Magic mirror in my hand, which is the best in the land? An Experimental Evaluation of Index Selection Algorithms},
  journal={Proceedings of the VLDB Endowment}, volume={13}, number={11}, pages={2382--2395}, year={2020},
  url={https://www.vldb.org/pvldb/vol13/p2382-kossmann.pdf}}
@inproceedings{swirl2022,
  author={Kossmann, Jan and Kastius, Alexander and Schlosser, Rainer},
  title={SWIRL: Selection of Workload-aware Indexes using Reinforcement Learning},
  booktitle={EDBT}, year={2022}, doi={10.48786/edbt.2022.06}}
'''
    (OUT/'references.bib').write_text(bib,encoding='utf-8')

def package_artifacts():
    entries=[]
    for path in sorted(OUT.rglob('*')):
        if path.is_file() and 'cache' not in path.relative_to(OUT).parts and not path.name.endswith('.partial.csv') and path.name!='checksums.json':
            entries.append({'path':str(path.relative_to(OUT)).replace('\\','/'),'bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    save_json(OUT/'checksums.json',entries)
    bundle=ROOT/'artifacts/research_v2_bundle.zip'
    with zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for entry in entries:
            archive.write(OUT/entry['path'],'artifacts/research_v2/'+entry['path'])
        archive.write(OUT/'checksums.json','artifacts/research_v2/checksums.json')
        # Include implementation and tests, independent of the historical repo ZIP.
        for folder in (ROOT/'src/flyindex',ROOT/'tests'):
            for path in sorted(folder.glob('*.py')):
                archive.write(path,str(path.relative_to(ROOT)).replace('\\','/'))
        archive.write(ROOT/'pyproject.toml','pyproject.toml')
        archive.write(ROOT/'LICENSE','LICENSE')
        archive.write(ROOT/'README.md','README.md')
        archive.write(ROOT/'requirements.lock.txt','requirements.lock.txt')
        for path in sorted((ROOT/'scripts').glob('*')):
            if path.is_file() and path.suffix in ('.py','.ps1'):
                archive.write(path,'scripts/'+path.name)
        for path in sorted((ROOT/'docs').glob('*')):
            if path.is_file() and path.suffix in ('.md','.rst'):
                archive.write(path,'docs/'+path.name)
        for path in sorted((ROOT/'data/vendor/hyrise').rglob('*')):
            if path.is_file() and (path.suffix in ('.py','.json') or path.name=='LICENSE'):
                archive.write(path,str(path.relative_to(ROOT)).replace('\\','/'))
    digest=hashlib.sha256(bundle.read_bytes()).hexdigest()
    bundle.with_suffix('.zip.sha256').write_text(digest+'  '+bundle.name+'\n',encoding='ascii')
    return {'file':str(bundle),'bytes':bundle.stat().st_size,'sha256':digest}
