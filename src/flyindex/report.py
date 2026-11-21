from __future__ import annotations
import base64
import html
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from .config import ROOT
from .workload import CANDIDATES

LABELS={'no_secondary':'Без дополнительных индексов','random':'Случайный выбор','static_train_best':'Один набор по train','supabase_adapter':'Supabase + адаптер бюджета','greedy':'Жадный выбор','dqn_mlp':'DQN, обычная MLP','flywire':'FlyWire + RL-выход','shuffled':'Перемешанный граф + RL','disconnected':'Без связей + RL','optimizer_oracle':'Полный перебор по планировщику'}
ORDER=list(LABELS)

def interval(group, column='cost_ratio', draws=1000):
    """Crossed bootstrap of training seeds and held-out workload contexts."""
    matrix=group.pivot(index='seed',columns='context',values=column).to_numpy()
    rng=np.random.default_rng(986)
    samples=[]
    for _ in range(draws):
        si=rng.integers(matrix.shape[0],size=matrix.shape[0])
        ci=rng.integers(matrix.shape[1],size=matrix.shape[1])
        samples.append(float(matrix[si[:,None],ci[None,:]].mean()))
    return float(matrix.mean()),*map(float,np.quantile(samples,[0.025,0.975]))

def table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join('---' for _ in headers)+' |',*['| '+' | '.join(map(str,row))+' |' for row in rows]])

def generate_report(config):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    frame=pd.read_csv(ROOT/'artifacts/evaluation.csv')
    physical=pd.read_csv(ROOT/'artifacts/physical_workloads.csv')
    train=json.loads((ROOT/'artifacts/training.json').read_text())
    manifest=json.loads((ROOT/'artifacts/manifest.json').read_text())
    brain=json.loads((ROOT/'artifacts/brain-flywire.json').read_text())
    costs=json.loads((ROOT/'artifacts/candidate_space.json').read_text())
    dataset=json.loads((ROOT/'artifacts/dataset.json').read_text())
    plots=ROOT/'artifacts/figures';plots.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
    fig,axes=plt.subplots(1,2,figsize=(15,7),layout='constrained')
    for ax,split,title in zip(axes,('test','ood'),('Новые смеси запросов','Сдвиг частот и доли записи')):
        values=[interval(frame[(frame['split']==split)&(frame.method==m)]) for m in ORDER]
        means=np.array([x[0] for x in values]); lower=np.maximum(0,means-np.array([x[1] for x in values])); upper=np.maximum(0,np.array([x[2] for x in values])-means)
        ax.barh(range(len(ORDER)),means,xerr=np.vstack([lower,upper]),color=['#237d55' if m=='flywire' else '#6487ab' for m in ORDER],capsize=3)
        ax.set_yticks(range(len(ORDER)),[LABELS[m] for m in ORDER]);ax.invert_yaxis();ax.set_xlabel('Относительная стоимость PostgreSQL; меньше лучше');ax.set_title(title);ax.axvline(1,color='gray',ls='--');ax.grid(axis='x',alpha=.15)
    fig.savefig(plots/'optimizer_comparison.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,6),layout='constrained')
    for variant in ('flywire','shuffled','disconnected','dqn_mlp'):
        all_runs=[t for t in train if t['variant']==variant]
        for j,t in enumerate(all_runs):
            ax.plot([r['steps'] for r in t['history']],[r['validation_reward'] for r in t['history']],label=LABELS[variant] if j==0 else None,alpha=.65)
    ax.set_xlabel('Эпизоды обучения');ax.set_ylabel('Награда на validation');ax.legend();ax.grid(alpha=.2)
    fig.savefig(plots/'learning.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,6),layout='constrained')
    p=physical.groupby('method').speedup.median().reindex(ORDER)
    ax.barh(range(len(ORDER)),p.values,color=['#237d55' if m=='flywire' else '#6487ab' for m in ORDER]);ax.set_yticks(range(len(ORDER)),[LABELS[m] for m in ORDER]);ax.invert_yaxis();ax.axvline(1,color='gray',ls='--');ax.set_xlabel('Медиана ускорения взвешенного времени запросов');ax.grid(axis='x',alpha=.15)
    fig.savefig(plots/'physical_comparison.png',dpi=160);plt.close(fig)
    sections=[]
    for split,label in (('test','Test'),('ood','OOD')):
        rows=[]
        for m in ORDER:
            g=frame[(frame['split']==split)&(frame.method==m)]
            mean,lo,hi=interval(g)
            rows.append([LABELS[m],f'{mean:.4f} [{lo:.4f}; {hi:.4f}]',f'{(1-mean)*100:.2f}%',f'{g.regret.mean():.4f}',f'{g.index_mb.mean():.2f}'])
        sections.append(f'## {label}: оценки планировщика\n\n'+table(['Метод','Относительная стоимость, 95% CI','Снижение стоимости','Regret по награде','Индексы, МиБ'],rows))
    prows=[]
    for m in ORDER:
        g=physical[physical.method==m]
        prows.append([LABELS[m],f'{g.speedup.median():.2f}×',f'{g.speedup.min():.2f}–{g.speedup.max():.2f}×',f'{g.actual_index_mb.mean():.2f}',f'{g.build_seconds.mean():.3f}'])
    testfly=frame[(frame['split']=='test')&(frame.method=='flywire')]
    flycost=testfly.cost_ratio.mean(); flyspeed=physical[physical.method=='flywire'].speedup.median()
    best=frame[frame['split']=='test'].groupby('method').reward.mean().drop('optimizer_oracle').idxmax()
    seedcosts=testfly.groupby('seed').cost_ratio.mean()
    comparison=frame[frame['split']=='test'].groupby('method').reward.mean()
    superiority='выше' if comparison['flywire']>comparison['shuffled'] else 'не выше'
    writes_path=ROOT/'artifacts/write_batches.csv'
    write_text=''
    if writes_path.exists():
        writes=pd.read_csv(writes_path).groupby('mask').batch_ms.median()
        write_text=f'Реальные тесты записи: медиана пакета без дополнительных индексов {writes.loc[0]:.2f} мс; диапазон по измеренным наборам {writes.min():.2f}–{writes.max():.2f} мс. Пакет: 500 INSERT orders, 500 INSERT items и 500 UPDATE orders, затем ROLLBACK. Время включает транзакцию и обмен с сервером; это диагностический тест, не измерение долговечности COMMIT.\n'
    text=f'''# FlyIndex: мозг Drosophila как агент выбора индексов PostgreSQL

Эксперимент завершён: {manifest['time']}. Конфигурация `{manifest['config_fingerprint']}`.

На отложенных смесях запросов FlyWire + RL снизил среднюю **оценочную стоимость планировщика на {(1-flycost)*100:.2f}%**. В физическом тесте медиана ускорения взвешенного времени составила **{flyspeed:.2f}×**. Это разные метрики; ускорение нельзя выводить из стоимости EXPLAIN. Лучший средний результат по награде среди методов без полного перебора: **{LABELS[best]}**. Превосходство биологической модели заранее не предполагалось.

## Что именно реализовано

Использован полный граф FlyWire v783 из репозитория Shiu et al.: **{brain['neurons']:,} нейронов, {brain['nonzero_connections']:,} ненулевых направленных соединений**, из них {brain['positive_connections']:,} положительных и {brain['negative_connections']:,} отрицательных. Знаки и величины весов взяты из поля `Excitatory x Connectivity`, множитель 0,275 мВ. Исходные индексы нейронов и их FlyWire ID сохранены. Нейроны LIF: потенциал покоя и сброса −52 мВ, порог −45 мВ, постоянные 20 и 5 мс, рефрактерность 2,2 мс, задержка 1,8 мс.

Реализован разреженный симулятор с точным решением подпороговых уравнений на каждом шаге. Шаг {config.dt_ms:g} мс округляет задержку до целого числа шагов, рефрактерность — вверх. Это самостоятельная дискретная реализация модели Shiu, а не побитовая репродукция Brian2. Полный граф не урезан; активность может охватывать лишь часть сети.

SQL-нагрузка кодируется 13 числами: частоты 12 шаблонов и доля записи. Они управляют пуассоновской стимуляцией {config.sensor_neurons} фиксированных нейронов. Биологическая сенсорная интерпретация этого назначения **не установлена**. На входе нет сведений о награде или оптимальном действии. Выход — {config.readout_neurons} популяционных средних частот и столько же средних мембранных потенциалов за {config.brain_ms} мс. Нормализация обучена исключительно на train. Затем одинаковая для всех спайковых вариантов PCA, также обученная только на train без наград, ограничивает выход 32 компонентами. Композиция PCA и линейной головы остаётся линейным выходом над нейронной активностью.

Связи внутри мозга фиксированы. Подкреплением обучается **линейный выход над активностью мозга**, выбирающий целый набор индексов. Обучение выполняет готовый DQN из Stable-Baselines3 с gamma=0: один эпизод — одна нагрузка и один набор. Формально это контекстный бандит, частный случай RL. Здесь нет обучения всех синапсов мозга, биологически подтверждённой дофаминовой пластичности, STDP или последовательного управления индексами при изменении базы. Поэтому корректное название — **модель на основе коннектома с обучаемым RL-выходом**, а не полностью биологически точный обученный мозг.

## База и постановка задачи

PostgreSQL 17.11 установлен отдельно на E:, без Docker и системной службы; только `127.0.0.1:{config.port}`, пароль SCRAM. База синтетической торговли: {dataset['customers']:,} customers, {config.rows:,} orders и {dataset['items']:,} items, первичные и внешние ключи, перекос распределений. Это собственный воспроизводимый микробенчмарк, **не сертифицированный TPC-H**.

Кандидатов {len(CANDIDATES)}: одиночные и составные B-tree. Лимит — {config.max_indexes} дополнительных индекса и {config.budget_mb:g} МиБ; первичные ключи остаются у всех методов. Из 93 наборов {len(costs['masks'])} допустимы по оценке HypoPG. Кандидаты и SQL: `candidate_space.json`. Оптимизируется выбор из фиксированного каталога; автоматическое извлечение произвольных SQL и генерация кандидатов за пределами каталога не реализованы.

Награда: `1 − C(workload, indexes)/C(workload, no_secondary) − (α + β × write_fraction) × size/budget`, α={config.storage_penalty}, β={config.write_penalty}. C — взвешенная стоимость планировщика. Штраф записи — заданная эвристика, не модель фактической стоимости UPDATE. Время создания индексов измерено отдельно и не входит в награду. Агент получает награду только выбранного действия; перебор для эталона не используется как обучающая разметка.

## Протокол и сравнение

Train {config.train_contexts}, validation {config.validation_contexts}, test {config.test_contexts}, OOD {config.ood_contexts} независимых смесей. Test содержит новые частоты тех же шаблонов и тех же констант SQL; это **не** проверка новых запросов, схем, масштабов или параметров предикатов. OOD усиливает неравномерность частот (Dirichlet 0,12 вместо 0,6) и увеличивает долю записи с [0; 0,25] до [0,35; 0,65].

Каждая из четырёх итоговых RL-моделей обучена на {config.steps:,} эпизодах с seeds {list(config.seeds)}. Чекпойнт и seed для физического опыта выбраны исключительно по validation. Все seeds показаны в test/OOD. DQN-MLP получает исходные 13 признаков, использует два скрытых слоя по 64 нейрона, те же награды, действия и бюджет взаимодействий итогового прогона.

До просмотра test-метрик выполнены три пилотных обучения FlyWire с 1024-мерной головой (ещё 90 000 эпизодов). По validation выявлено переобучение и введено ограничение размерности PCA для всех спайковых вариантов. Пилотные модели и логи сохранены. Поэтому общий бюджет разработки FlyWire больше бюджета обычного DQN, и строго равного бюджета настройки гиперпараметров не заявляется.

Supabase Index Advisor 0.2.1 запущен как реальное расширение с HypoPG 1.4.3. Он рекомендует индексы для отдельного запроса. Наш явно обозначенный адаптер ранжирует его рекомендации по частотам и оценочной выгоде и выбирает допустимый набор. Исходные ответы сохранены в `supabase_advisor.json`. Инструмент рекомендует преимущественно одиночные индексы; у RL/greedy есть и составные, так что это сравнение конечных систем, а не изоляция одного алгоритма поиска. Не заявляется сравнение со всеми промышленными или SOTA-советчиками.

Жадный метод выбирает следующий индекс только при росте награды. Статический эталон использует один лучший по train набор. Полный перебор — верхняя граница **по оценке планировщика в нашем каталоге**, не абсолютный оптимум реального времени. Контроли: случайный выбор; перемешивание конечных вершин при сохранении исходных степеней до объединения дублей; полное удаление рекуррентных связей. Вход, pooling и обучение в абляциях совпадают.

{chr(10).join(sections)}

CI получены пересэмплированием seeds и контекстов (1000 bootstrap-повторов). Для детерминированных методов пересэмплируются только контексты. Интервалы условны относительно единственной базы, коннектома и способа входного кодирования; три seeds не дают сильного вывода о воспроизводимости на других установках.

![Сравнение по оценкам планировщика](figures/optimizer_comparison.png)

## Реальное выполнение запросов

{table(['Метод','Медиана ускорения','Диапазон','Индексы, МиБ','Создание, с'],prows)}

Для первых {config.physical_contexts} заранее фиксированных контекстов каждого из test/OOD физически созданы выбранные индексы. Проверен фактический размер. На каждом различном наборе выполнены все SQL: один прогрев и {config.physical_repeats} измеряемых повторов в случайном порядке. Наборы тоже измерены в случайном порядке. Сохранены EXPLAIN ANALYZE, BUFFERS, время планирования и клиентское время; в таблице используется серверный Execution Time.

Время нагрузки — **сумма медиан времени шаблонов с весами частот**. Одни измерения шаблона повторно используются для нескольких смесей; это не независимые полные прогоны трасс. Физические результаты описательные, без утверждения статистической значимости. Кэш тёплый, параллельные планы и JIT отключены, конкурирующих клиентов нет; холодный кэш, много пользователей, WAL при COMMIT и дисковая конкуренция не исследованы.

{write_text}
![Реальные времена](figures/physical_comparison.png)

## Обучение и проверка роли биологии

![Обучение](figures/learning.png)

Средняя награда FlyWire на test {superiority} результата с перемешанным графом. Это наблюдение в данном протоколе, а не доказательство преимущества или бесполезности анатомии вообще. Если контроль без связей близок к FlyWire, значительная часть эффекта может приходиться на кодирование нагрузки и обучаемый выход. Дисперсия среднего cost ratio FlyWire между seeds: минимум {seedcosts.min():.4f}, максимум {seedcosts.max():.4f}. Необходимо расширять проверку на другие SQL, размеры баз, входные отображения и биологические правила пластичности.

Время извлечения признаков полного мозга: {brain['feature_seconds']:.1f} с на {sum(len(v) for v in brain['activity'].values())} контекстов. Оно не включено в столбец `head_inference_ms` в CSV. Низкое время выбора выходом нельзя выдавать за время полного решения: при новом входе нужен проход симулятора. GPU не использован: эта реализация выполняет разреженный расчёт на CPU, избегая тяжёлой установки CUDA.

## Артефакты и воспроизведение

`manifest.json` содержит версии, конфигурацию и SHA-256 исходных данных; `dataset.json` — структуру базы; `evaluation.csv` — каждое предсказание и метрики; `physical_queries.csv`, `physical_workloads.csv`, `write_batches.csv`, `index_builds.csv` — сырые замеры; `models/` — веса DQN и нормализация; `deployment.json` и `recommended_indexes.sql` — реально применённая рекомендация. Команды находятся в README проекта. Исходные данные, зависимости и кластер лежат на E: и не входят в Git.

## Источники и лицензии

1. [Shiu et al., модель мозга и MIT-лицензия](https://github.com/philshiu/Drosophila_brain_model), commit `{brain['source_commit']}`. [Статья Nature: A Drosophila computational brain model reveals sensorimotor processing](https://www.nature.com/articles/s41586-024-07763-9).
2. [Dorkenwald et al., Neuronal wiring diagram of an adult brain](https://www.nature.com/articles/s41586-024-07558-y); [FlyWire данные](https://zenodo.org/records/10676866). Здесь используется именно переработанный файл из репозитория Shiu; его provenance и лицензию следует учитывать при дальнейшем распространении.
3. [Supabase Index Advisor](https://github.com/supabase/index_advisor), PostgreSQL License; версия/commit в `data/vendor/index_advisor/source.json`.
4. [HypoPG](https://github.com/HypoPG/hypopg), PostgreSQL License. [Источник Windows-сборки](https://github.com/HypoPG/hypopg/issues/112): вложение участника проекта, не сборка из нашего исходного кода; SHA-256 сохранён. [EDB PostgreSQL](https://www.postgresql.org/download/windows/) и [опубликованная контрольная сумма архива](https://github.com/EnterpriseDB/edb-installers/issues/682).
5. [Stable-Baselines3 DQN](https://stable-baselines3.readthedocs.io/en/master/modules/dqn.html), MIT. Это готовая реализация алгоритма; наша задача и среда разработаны в проекте.
'''
    (ROOT/'artifacts/REPORT.ru.md').write_text(text,encoding='utf-8')
    # A lightweight standalone printable report without a web server.
    image_tags=''.join(f'<h2>{html.escape(title)}</h2><img src="data:image/png;base64,{base64.b64encode((plots/name).read_bytes()).decode()}" />' for title,name in [('Оценки PostgreSQL','optimizer_comparison.png'),('Реальное выполнение','physical_comparison.png'),('Обучение','learning.png')])
    page=f'<!doctype html><html lang="ru"><meta charset="utf-8"><title>FlyIndex — отчёт</title><style>body{{font:16px/1.55 system-ui;max-width:1150px;margin:40px auto;padding:20px;color:#182a24}}pre{{white-space:pre-wrap;font:14px/1.6 system-ui}}img{{width:100%}}@media print{{body{{margin:0}}img{{break-inside:avoid}}}}</style><h1>FlyIndex: результаты эксперимента</h1><p>FlyWire: снижение стоимости {(1-flycost)*100:.2f}%; медиана физического ускорения {flyspeed:.2f}×.</p>{image_tags}<h2>Полный текст отчёта</h2><pre>{html.escape(text)}</pre></html>'
    (ROOT/'artifacts/REPORT.ru.html').write_text(page,encoding='utf-8')
    print(f'Report: {ROOT / "artifacts/REPORT.ru.md"}',flush=True)
    return {'flywire_test_cost_reduction':float(1-flycost),'flywire_physical_median_speedup':float(flyspeed),'best_reward_method':best}
