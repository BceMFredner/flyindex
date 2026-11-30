"""Editable journal draft using the author instructions found in work/.

Author identities are deliberately left blank. A draft is never marked ready to
submit automatically, even when mechanical length/style checks pass.
"""
from __future__ import annotations
import json
import re
from pathlib import Path
from docx import Document
from docx.shared import Pt,Mm,Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from .config import save_json
from .research_workload import OUT

# Factual bibliographic metadata and primary-source links, checked for this draft.
REFERENCES=[
 ('agarwal','Agarwal R., Schwarzer M., Castro P. S. et al.','Deep Reinforcement Learning at the Edge of the Statistical Precipice','Advances in Neural Information Processing Systems. 2021. Vol. 34','https://proceedings.neurips.cc/paper_files/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html'),
 ('dorkenwald','Dorkenwald S., Matsliah A., Sterling A. R. et al.','Neuronal wiring diagram of an adult brain','Nature. 2024. Vol. 634','https://doi.org/10.1038/s41586-024-07558-y'),
 ('eckstein','Eckstein N., Bates A. S., Champion A. et al.','Neurotransmitter classification from electron microscopy images at synaptic sites in Drosophila melanogaster','Cell. 2024. Vol. 187. P. 2574–2594.e23','https://doi.org/10.1016/j.cell.2024.03.016'),
 ('efron','Efron B.','Bootstrap Methods: Another Look at the Jackknife','The Annals of Statistics. 1979. Vol. 7, no. 1. P. 1–26','https://doi.org/10.1214/aos/1176344552'),
 ('harris','Harris C. R., Millman K. J., van der Walt S. J. et al.','Array programming with NumPy','Nature. 2020. Vol. 585. P. 357–362','https://doi.org/10.1038/s41586-020-2649-2'),
 ('kakaria','Kakaria K. S., de Bivort B. L.','Ring Attractor Dynamics Emerge from a Spiking Model of the Entire Protocerebral Bridge','Frontiers in Behavioral Neuroscience. 2017. Vol. 11. Article 8','https://doi.org/10.3389/fnbeh.2017.00008'),
 ('mirror','Kossmann J., Halfpap S., Jankrift M., Schlosser R.','Magic mirror in my hand, which is the best in the land? An Experimental Evaluation of Index Selection Algorithms','Proceedings of the VLDB Endowment. 2020. Vol. 13, no. 11. P. 2382–2395','https://doi.org/10.14778/3407790.3407832'),
 ('swirl','Kossmann J., Kastius A., Schlosser R.','SWIRL: Selection of Workload-aware Indexes using Reinforcement Learning','Proceedings of EDBT. 2022. P. 155–168','https://doi.org/10.48786/edbt.2022.06'),
 ('lan','Lan H., Bao Z., Peng Y.','An Index Advisor Using Deep Reinforcement Learning','Proceedings of CIKM. 2020. P. 2105–2108','https://doi.org/10.1145/3340531.3412106'),
 ('maass','Maass W., Natschläger T., Markram H.','Real-Time Computing Without Stable States: A New Framework for Neural Computation Based on Perturbations','Neural Computation. 2002. Vol. 14, no. 11. P. 2531–2560','https://doi.org/10.1162/089976602760407955'),
 ('mnih','Mnih V., Kavukcuoglu K., Silver D. et al.','Human-level control through deep reinforcement learning','Nature. 2015. Vol. 518. P. 529–533','https://doi.org/10.1038/nature14236'),
 ('raffin','Raffin A., Hill A., Gleave A. et al.','Stable-Baselines3: Reliable Reinforcement Learning Implementations','Journal of Machine Learning Research. 2021. Vol. 22, no. 268. P. 1–8','https://www.jmlr.org/papers/v22/20-1364.html'),
 ('schlegel','Schlegel P., Yin Y., Bates A. S. et al.','Whole-brain annotation and multi-connectome cell typing of Drosophila','Nature. 2024. Vol. 634','https://doi.org/10.1038/s41586-024-07686-5'),
 ('schlosser','Schlosser R., Kossmann J., Boissier M.','Efficient Scalable Multi-attribute Index Selection Using Recursive Strategies','Proceedings of ICDE. 2019. P. 1238–1249','https://doi.org/10.1109/ICDE.2019.00113'),
 ('shiu','Shiu P. K., Sterne G. R., Spiller N. et al.','A Drosophila computational brain model reveals sensorimotor processing','Nature. 2024. Vol. 634. P. 210–219','https://doi.org/10.1038/s41586-024-07763-9'),
 ('tanaka','Tanaka G., Yamane T., Héroux J. B. et al.','Recent advances in physical reservoir computing: A review','Neural Networks. 2019. Vol. 115. P. 100–123','https://doi.org/10.1016/j.neunet.2019.03.005'),
 ('valentin','Valentin G., Zuliani M., Zilio D. C. et al.','DB2 Advisor: An Optimizer Smart Enough to Recommend Its Own Indexes','Proceedings of ICDE. 2000. P. 101–110','https://doi.org/10.1109/ICDE.2000.839397'),
 ('virtanen','Virtanen P., Gommers R., Oliphant T. E. et al.','SciPy 1.0: fundamental algorithms for scientific computing in Python','Nature Methods. 2020. Vol. 17. P. 261–272','https://doi.org/10.1038/s41592-019-0686-2'),
 ('wang','Wang T., Yoneki E.','AutoIndexer: A Reinforcement Learning-Enhanced Index Advisor Towards Scaling Workloads','arXiv preprint. 2025. arXiv:2507.23084','https://arxiv.org/abs/2507.23084'),
 ('yu','Yu T., Zou Z., Sun W., Yan Y.','Refactoring Index Tuning Process with Benefit Estimation','Proceedings of the VLDB Endowment. 2024. Vol. 17, no. 7. P. 1528–1541','https://doi.org/10.14778/3654621.3654622'),
]

def _plain(text):
    text=re.sub(r'\[([^]]+)\]\([^)]+\)',r'\1',text)
    return text.replace('**','').replace('`','').replace('¹','')

def generate_manuscript():
    results=json.loads((OUT/'summary.json').read_text(encoding='utf-8'))
    report=(OUT/'REPORT.ru.md').read_text(encoding='utf-8')
    sections={}
    chunks=re.split(r'(?m)^## (.+)\n',report)
    for i in range(1,len(chunks),2):
        sections[chunks[i]]=chunks[i+1]
    numbers={key:i+1 for i,(key,*_) in enumerate(REFERENCES)}
    def cite(*keys):
        return '['+', '.join(str(numbers[k]) for k in keys)+']'
    test=results['test'];ood=results['ood']
    ru=(
        'Актуальность. Автоматический выбор вторичных индексов требует согласования скорости запросов, ограничений хранения и затрат на настройку. Появление полных коннектомов позволяет исследовать биологические топологии как вычислительные представления состояния, однако польза такого представления для реляционных баз данных не следует из его анатомической достоверности. '
        'Проблема. Необходимо отделить влияние реальной связности мозга от влияния входного кодирования, обучаемого выхода и проверки решений планировщиком. '
        'Методы. Использован полный граф FlyWire v783 и импульсные нейроны LIF; внутренние связи фиксированы, линейный выход обучается подкреплением. Сравниваются обычный DQN, исходный, перемешанный и отключённый графы; выполнено по пять запусков каждой архитектуры. На двух масштабах TPC-H использовано восемь модифицированных шаблонов с раздельными параметрами train, validation, test и OOD. Предложены событийная передача импульсов и гибридная проверка восьми конфигураций PostgreSQL. Раздельно измерены оценочная награда и полная цена последовательного применения. '
        f'Результаты. На test разрыв исходного FlyWire до эталона уменьшился с {test["flywire_regret"]:.5f} до {test["flywire_hybrid8_regret"]:.5f} после проверки предложений; на OOD — с {ood["flywire_regret"]:.5f} до {ood["flywire_hybrid8_regret"]:.5f}. Медиана ускорения событийного симулятора составила {results["solver_median_speedup"]:.2f} раза в парных проверках выбранных входов. '
        'Выводы. Проверка предложений улучшает качество внутри заданной модели стоимости, но сама по себе не подтверждает преимущество биологической топологии. Накладные расходы и перестройка индексов должны включаться в итоговую оценку. Сформирован открываемый пакет исходных измерений, точных SQL, контрольных сумм и кода воспроизведения. Обобщение ограничено двумя фиксированными базами, одной схемой и одним входным отображением.')
    en=(
        'Background. Automatic secondary-index selection must balance query performance, storage constraints and tuning overhead. Complete connectomes make it possible to investigate biological wiring as a computational state representation, yet anatomical fidelity does not imply usefulness for relational database optimization. '
        'Problem. The effect of actual brain topology must be separated from input encoding, the trainable readout and optimizer-based verification. '
        'Methods. We use the complete FlyWire v783 graph and a leaky integrate-and-fire approximation. Recurrent weights remain fixed; a linear readout is trained with reinforcement learning. Ordinary DQN, the original graph, rewired connectivity and a disconnected control are evaluated with five training seeds each. Two TPC-H scale factors and eight modified query templates are used, with disjoint SQL-parameter banks for training, validation, test and distribution shift. We implement event-based synaptic propagation and a hybrid selector that validates eight configurations using PostgreSQL. Estimated objective quality is distinguished from end-to-end sequential execution time. '
        f'Results. The test-set optimizer regret decreases from {test["flywire_regret"]:.5f} to {test["flywire_hybrid8_regret"]:.5f} after hybrid validation, and OOD regret decreases from {ood["flywire_regret"]:.5f} to {ood["flywire_hybrid8_regret"]:.5f}. The paired solver microbenchmark yields a median speedup of {results["solver_median_speedup"]:.2f} while preserving measured outputs on the selected inputs. '
        'Conclusions. Verification improves decisions within the specified cost model but does not establish an advantage of biological wiring. Decision latency and index-reconfiguration time must be included when assessing a practical advisor. Raw measurements, exact SQL, checksums, trained models and reproducibility code are provided. Generalization is limited by two fixed databases, one schema, one input mapping and short read-only traces.')
    doc=Document();section=doc.sections[0]
    section.page_width=Mm(210);section.page_height=Mm(297)
    section.top_margin=section.bottom_margin=section.left_margin=section.right_margin=Mm(25)
    for name in ('Normal','Title','Heading 1','Heading 2','Heading 3','Caption'):
        style=doc.styles[name];style.font.name='Times New Roman';style.font.size=Pt(12)
        style.paragraph_format.line_spacing=1
        style.paragraph_format.space_after=Pt(0)
        style.paragraph_format.first_line_indent=Mm(1.25)
    captions=[]
    def paragraph(text,bold=False,center=False):
        p=doc.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER if center else WD_ALIGN_PARAGRAPH.JUSTIFY
        p.add_run(text).bold=bold
        return p
    def heading(text):
        p=doc.add_paragraph();p.paragraph_format.first_line_indent=Mm(0);p.add_run(text).bold=True
    paragraph('УДК: [уточнить автору]',False)
    paragraph('КОННЕКТОМ DROSOPHILA MELANOGASTER В ЗАДАЧЕ ВЫБОРА ИНДЕКСОВ POSTGRESQL: ГИБРИДНЫЙ АГЕНТ И ВОСПРОИЗВОДИМАЯ ОЦЕНКА',True,True)
    paragraph('[Фамилия, инициалы; организация; полный адрес; e-mail — заполнить автору]',center=True)
    heading('Аннотация');paragraph(ru)
    paragraph('Ключевые слова: коннектом; Drosophila; обучение с подкреплением; выбор индексов; PostgreSQL; импульсная сеть; воспроизводимость; гибридный агент')
    paragraph('DROSOPHILA MELANOGASTER CONNECTOME FOR POSTGRESQL INDEX SELECTION: A HYBRID AGENT AND REPRODUCIBLE EVALUATION',True,True)
    paragraph('[Author names; affiliation; full address; e-mail — to be completed]',center=True)
    heading('Abstract');paragraph(en)
    paragraph('Keywords: connectome; Drosophila; reinforcement learning; index selection; PostgreSQL; spiking network; reproducibility; hybrid advisor')
    heading('Введение / Introduction')
    paragraphs=[
        'Выбор индексов является задачей физического проектирования базы данных. Полезность отдельного индекса зависит от набора запросов, распределений значений, уже существующих структур и ограничений хранения. Классические советчики используют оценку оптимизатора для исследования возможных конфигураций; необходимость учитывать взаимодействие индексов и стоимость поиска отражена в работах по DB2 Advisor и рекурсивным стратегиям многоколоночного выбора '+cite('valentin','schlosser')+'. Сравнение отдельных реализаций требует общего каталога, согласованных бюджетов и воспроизводимого стенда, чему посвящена платформа Hyrise '+cite('mirror')+'.',
        'Обучение с подкреплением позволяет перенести часть вычислительных затрат в предварительное обучение. Подходы к выбору индексов с DQN и workload-aware RL исследуют представление запросов, структуру пространства действий и взаимодействие кандидатов '+cite('lan','swirl')+'. Развитие этого направления включает адаптацию к масштабированию нагрузки '+cite('wang')+'. Альтернативный путь ускорения состоит в обучаемой оценке выгоды конфигураций, сокращающей число обращений к планировщику '+cite('yu')+'. В настоящей работе эти исследования задают контекст, но их опубликованные проценты выигрыша не переносятся на наш стенд. Оригинальная TensorFlow-реализация SWIRL и AutoIndexer не запускались, поэтому прямого экспериментального превосходства над ними не заявляется.',
        'Реконструкция мозга взрослой Drosophila создала открытый граф нейронных соединений '+cite('dorkenwald')+'. Его систематическая аннотация уточняет классы и типы клеток '+cite('schlegel')+', а предсказание нейромедиаторов по электронной микроскопии предоставляет основу для определения знака взаимодействий '+cite('eckstein')+'. Эти данные существенно подробнее случайного графа, однако они описывают нервную систему конкретного животного и не содержат готового соответствия между SQL и нейронной активностью. Поэтому анатомическую структуру следует рассматривать как проверяемое индуктивное предположение, а не как заранее более эффективную архитектуру.',
        'Импульсные модели отдельных цепей Drosophila связывают топологию с вычислительной динамикой '+cite('kakaria')+'. Полномозговая LIF-модель Shiu и соавторов показывает возможность изучать сенсомоторное преобразование на основе связности и предполагаемой идентичности медиаторов '+cite('shiu')+'. Наш перенос к выбору индексов меняет задачу, интерфейс входа и выходные действия, поэтому биологические результаты исходной статьи не служат подтверждением качества советчика баз данных. В исследовании сохраняются сам граф и его знаковые веса, но обучается инженерный линейный выход.',
        'Использование фиксированной динамической сети с обучаемым считыванием связано с reservoir computing и liquid state machines '+cite('maass')+'. Обзор физических резервуаров подчёркивает разнообразие реализаций и способов обучения выхода '+cite('tanaka')+'. Здесь биологическая сеть служит таким резервуаром, но каждый статический контекст обрабатывается со сбросом состояния. Следовательно, эксперимент не проверяет преимущество долговременной памяти мозга. Это существенное ограничение: последовательность изменения индексов сама по себе не превращает обученную политику в рекуррентного агента с памятью прошлых нагрузок.',
        'Для отделения вклада топологии от общей нелинейности нужны графовые абляции и обычная нейросетевая модель с теми же наградами. Применена готовая реализация DQN, восходящего к подходу глубокого Q-обучения '+cite('mnih')+', в библиотеке Stable-Baselines3 '+cite('raffin')+'. Использование единой библиотеки снижает число различий реализации между конкурирующими вариантами. Численные операции и разреженные матрицы реализованы средствами NumPy и SciPy '+cite('harris','virtanen')+'; версии этих пакетов являются частью экспериментальных условий, а не несущественной деталью воспроизведения.',
        'Сравнение нескольких seeds требует явного учёта неопределённости. Bootstrap используется как способ получить условные интервальные оценки '+cite('efron')+', а методологические проблемы оценки RL при небольшом числе запусков обсуждаются в работе Agarwal и соавторов '+cite('agarwal')+'. Мы не считаем разные частотные смеси одного SQL-банка независимыми повторениями измерения базы. Кроме того, различаем качество конфигурации, время принятия решения и полное время применения: высокий выигрыш отдельного запроса может быть перекрыт дорогой перестройкой индексов или нейронной симуляцией.'
    ]
    for p in paragraphs: paragraph(p)
    heading('Цель работы / Research objective')
    paragraph('Цель — проверить пригодность полного коннектома Drosophila в качестве резервуара для агента выбора индексов PostgreSQL и определить, какие улучшения дают воспроизводимый инженерный эффект. Рассматриваются три независимых вопроса: повышает ли биологическая связность качество выбора по сравнению с контрольными архитектурами; насколько проверка ограниченного списка предложений приближает решение к эталону; окупаются ли подбор и перестройка в полной цене последовательной работы. Проверка событийной реализации нейронной динамики выделена в самостоятельный вычислительный эксперимент.')
    heading('Материалы и методы / Materials and methods')
    table_count=[0]
    def blocks(text,table_caption=('Результаты измерений','Measurement results')):
        lines=text.strip().splitlines();i=0
        while i<len(lines):
            line=lines[i].strip()
            if not line:
                i+=1;continue
            if line.startswith('!['):
                i+=1;continue
            if line.startswith('|'):
                table_count[0]+=1
                paragraph(f'Таблица {table_count[0]}. {table_caption[0]}',center=True)
                paragraph(f'Table {table_count[0]}. {table_caption[1]}',center=True)
                group=[]
                while i<len(lines) and lines[i].strip().startswith('|'):
                    row=[_plain(c.strip()) for c in lines[i].strip().strip('|').split('|')]
                    if not all(set(c)<=set('-: ') for c in row): group.append(row)
                    i+=1
                table=doc.add_table(rows=0,cols=len(group[0]));table.style='Table Grid'
                for row in group:
                    cells=table.add_row().cells
                    for c,t in zip(cells,row):c.text=t
                continue
            paragraph(_plain(line));i+=1
    blocks(sections['Дизайн и защита от утечки'])
    blocks(sections['Что улучшено'])
    blocks(sections['Контрольные методы'])
    heading('Результаты исследования и обсуждение / Results and discussion')
    for name in ('TEST: новые параметры SQL','OOD: новые параметры SQL'):
        heading(name)
        label=name.split(':')[0]
        blocks(sections[name],('Результаты выбора индексов: '+label,'Index-selection results: '+label))
    heading('Парные сравнения / Paired comparisons')
    blocks(sections['Парные различия и неопределённость'],('Парные различия награды','Paired differences in reward'))
    heading('Измерение исполнения / Execution measurement')
    blocks(sections['Физическое выполнение'],('Физическое выполнение выбранных конфигураций','Physical execution with selected configurations'))
    heading('Последовательное применение / Sequential application')
    blocks(sections['Полная цена последовательного применения'],('Полная цена последовательных трасс','End-to-end cost of sequential traces'))
    for i,(file,ru_caption,en_caption) in enumerate([
        ('journal_hybrid.png','Разрыв до эталона в зависимости от числа проверок; FW — FlyWire, MLP — обычный DQN','Optimizer regret versus the number of verified configurations; FW denotes FlyWire and MLP denotes ordinary DQN'),
        ('journal_dynamic.png','Полная цена работы: 1 — без дополнительных индексов; 2 — жадный выбор; 3 — MLP с проверкой; 4 — FlyWire; 5 — FlyWire с проверкой; 6 — FlyWire с проверкой и порогом смены','End-to-end cost: 1 — no secondary indexes; 2 — greedy; 3 — verified MLP; 4 — FlyWire; 5 — verified FlyWire with switching threshold')],1):
        doc.add_picture(str(OUT/'figures'/file),width=Inches(6.1))
        paragraph(f'Рис. {i}. {ru_caption}',center=True);paragraph(f'Fig. {i}. {en_caption}',center=True)
    heading('Ограничения и воспроизводимость / Limitations and reproducibility')
    paragraph('Результаты условны относительно единственного коннектома, одного отображения входов на нейроны и одной реализации генератора данных на каждом масштабе. Размеры баз являются фиксированными условиями, а не случайной выборкой промышленных систем. Число банков параметров ограничено. Общие пуассоновские случайные числа уменьшают шум сравнения входов, но не дают независимых повторений сенсорного кодирования. Не исследованы альтернативные сенсорные отображения, повреждения графа, правило дофаминовой пластичности или перенос на другую схему. Нельзя отождествлять обучение линейного выхода с обучением всех синапсов мозга.')
    paragraph('Гибридный метод использует информацию оптимизатора в момент выбора. Его улучшение по оценочной награде ожидаемо, поскольку исходное предложение входит в проверяемый список. Самостоятельная ценность обучения заключается в качестве ранжирования при ограниченном числе проверок; для её оценки нужен случайный список той же длины. Отдельная гипотеза о роли анатомии проверяется только сравнением исходного и контрольных графов с одинаковым механизмом проверки. Положительный результат гибрида по отношению к непроверяемому агенту не следует интерпретировать как доказательство превосходства биологической связности.')
    paragraph('Награда использует эвристический штраф записи, а физические трассы выполняют только чтение. Следующий этап должен включать фиксируемые транзакции INSERT/UPDATE/DELETE, измерение WAL и устойчивость при конкуренции клиентов. Для больших окон необходимо отдельно проверить амортизацию стоимости выбора и DDL. Измеренный короткий сценарий не позволяет линейно экстраполировать ускорение на суточную промышленную нагрузку. Результаты no-index, точные SQL и все отрицательные сравнения сохраняются вместе с положительными результатами.')
    paragraph('Пакет воспроизведения содержит таблицу отдельных EXPLAIN-оценок, частоты запросов, параметры банков, результаты каждого seed, реальные времена отдельных запросов и окон, контрольные суммы кода и данные о версиях. Источники исходного графа и программных компонентов закреплены. Публикуемые результаты относятся к изменённому подмножеству TPC-H, поэтому метрики TPC-H Power, Throughput и официальные рейтинги не приводятся. Конфигурации выбираются в одном общем конечном каталоге; его расширение меняет саму задачу и требует нового обучения и нового протокола.')
    heading('Заключение / Conclusions')
    paragraph(f'Выполнен воспроизводимый эксперимент с полным коннектомом Drosophila в задаче выбора индексов. Событийная передача сигналов ускорила вычисление на выбранных входах в медиане в {results["solver_median_speedup"]:.2f} раза при совпадении измеренных признаков в пределах зафиксированной проверки. Проверка восьми предложений уменьшила средний regret FlyWire на test с {test["flywire_regret"]:.5f} до {test["flywire_hybrid8_regret"]:.5f}, на OOD — с {ood["flywire_regret"]:.5f} до {ood["flywire_hybrid8_regret"]:.5f}. Эти результаты подтверждают полезность инженерных улучшений в данном протоколе, но не устанавливают универсального преимущества биологической топологии. Полная цена применения должна оцениваться с учётом расчёта активности, обращений к оптимизатору и перестроек. Сформированы исходные данные и код для независимой проверки, дальнейшего расширения набора нагрузок и подготовки научной публикации.')
    if 'dynamic_mean_seconds' in results:
        for scale,times in results['dynamic_mean_seconds'].items():
            paragraph(f'В коротких трассах SF={scale} среднее полное время FlyWire-гибрида составило {times["flywire_hybrid8"]:.3f} с, обычного MLP-гибрида — {times["dqn_mlp_hybrid8"]:.3f} с, варианта без дополнительных индексов — {times["no_secondary"]:.3f} с. Эти значения включают настройку и не должны заменяться одним показателем ускорения SQL. Для рассмотренного горизонта затраты на настройку не окупились относительно базового режима; требуется отдельная проверка более длинных окон.')
    heading('Благодарности / Acknowledgements')
    paragraph('[При наличии гранта указать фонд, название и номер; при отсутствии удалить этот блок. Финансирование не выдумано.]')
    body_text='\n'.join(p.text for p in doc.paragraphs)
    cited_numbers={int(n) for group in re.findall(r'\[([\d,\s]+)\]',body_text) for n in re.findall(r'\d+',group)}
    heading('Список литературы')
    for i,(_,authors,title,venue,url) in enumerate(REFERENCES,1):
        paragraph(f'{i}. {authors} {title} // {venue}. {url}')
    heading('References')
    for i,(_,authors,title,venue,url) in enumerate(REFERENCES,1):
        paragraph(f'{i}. {authors} “{title}.” {venue}. {url}.')
    path=OUT/'MANUSCRIPT.ru.docx';doc.save(path)
    # Reopen the produced artifact rather than only inspecting source strings.
    written=Document(path)
    all_text='\n'.join([p.text for p in written.paragraphs]+[c.text for t in written.tables for row in t.rows for c in row.cells])
    audit={'characters_with_spaces':len(all_text),'required_character_range':[20000,40000],'length_ok':20000<=len(all_text)<=40000,'russian_abstract_characters':len(ru),'english_abstract_characters':len(en),'abstracts_at_least_1000_characters':len(ru)>=1000 and len(en)>=1000,'references_count':len(REFERENCES),'reference_count_ok':len(REFERENCES)>=20,'reference_urls':[r[-1] for r in REFERENCES],'foreign_language_reference_fraction':1.0,'all_references_cited_in_text':set(range(1,len(REFERENCES)+1)).issubset(cited_numbers),'paper_size_mm':[210,297],'font':'Times New Roman','font_size_pt':12,'line_spacing':1,'first_line_indent_mm':1.25,'indent_note':'Literal 1.25 mm in the supplied journal rules; author should confirm whether the journal intended 1.25 cm.','bilingual_figure_captions':True,'bilingual_table_captions':True,'author_fields_complete':False,'ready_to_submit':False,'remaining_author_work':['fill author identities and affiliations','verify UDC','review bibliography punctuation and Chicago/GOST conversion','review content and journal-specific editorial requirements','confirm funding statement or remove placeholder']}
    save_json(OUT/'manuscript_validation.json',audit)
    save_json(OUT/'bibliography.json',[{'key':k,'number':i+1,'authors':a,'title':t,'venue':v,'url':u} for i,(k,a,t,v,u) in enumerate(REFERENCES)])
    authors=Document();authors.styles['Normal'].font.name='Times New Roman';authors.styles['Normal'].font.size=Pt(12)
    authors.add_heading('Данные авторов / Author details',0)
    for name in ['ФИО полностью / Full name','Организация и подразделение / Organization and department','Должность / Position','Учёная степень и звание / Academic degree and rank','Полный адрес с индексом / Full postal address','Рабочий телефон / Work telephone','Контактный телефон / Contact telephone','E-mail','Название статьи / Article title']:
        authors.add_paragraph(name+': ______________________________')
    authors.save(OUT/'AUTHOR_DETAILS.docx')
    return audit
