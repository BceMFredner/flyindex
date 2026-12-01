"""Build the journal manuscript from frozen research data.

The original work/*.doc and work/*.txt inputs and research artifacts are read-only.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import unicodedata
import zipfile

import pandas as pd
from docx import Document
from docx.shared import Mm,Pt,Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from flyindex.research_manuscript import REFERENCES

DATA=ROOT/'artifacts/research_v2'
WORK=ROOT/'work'
OUTPUT=WORK/'Статья_FlyIndex.docx'

EXTRA_REFERENCES=[
 ('chaudhuri','Chaudhuri S., Narasayya V. R.','An Efficient Cost-Driven Index Selection Tool for Microsoft SQL Server','Proceedings of VLDB. 1997. P. 146–155','https://www.vldb.org/conf/1997/P146.PDF'),
 ('gerstner','Gerstner W., Kistler W. M., Naud R., Paninski L.','Neuronal Dynamics: From Single Neurons to Networks and Models of Cognition','Cambridge: Cambridge University Press. 2014','https://neuronaldynamics.epfl.ch/'),
 ('henderson','Henderson P., Islam R., Bachman P. et al.','Deep Reinforcement Learning That Matters','Proceedings of AAAI. 2018. Vol. 32, no. 1. P. 3207–3214','https://doi.org/10.1609/aaai.v32i1.11694'),
 ('huang','Huang S., Ontañón S.','A Closer Look at Invalid Action Masking in Policy Gradient Algorithms','Proceedings of FLAIRS. 2022. Vol. 35','https://doi.org/10.32473/flairs.v35i.130584'),
 ('jaeger','Jaeger H., Haas H.','Harnessing Nonlinearity: Predicting Chaotic Systems and Saving Energy in Wireless Communication','Science. 2004. Vol. 304, no. 5667. P. 78–80','https://doi.org/10.1126/science.1091277'),
 ('jolliffe','Jolliffe I. T., Cadima J.','Principal component analysis: a review and recent developments','Philosophical Transactions of the Royal Society A. 2016. Vol. 374. Article 20150202','https://doi.org/10.1098/rsta.2015.0202'),
 ('kingma','Kingma D. P., Ba J.','Adam: A Method for Stochastic Optimization','Proceedings of ICLR. 2015','https://arxiv.org/abs/1412.6980'),
 ('lukosevicius','Lukoševičius M., Jaeger H.','Reservoir computing approaches to recurrent neural network training','Computer Science Review. 2009. Vol. 3, no. 3. P. 127–149','https://doi.org/10.1016/j.cosrev.2009.03.005'),
 ('paszke','Paszke A., Gross S., Massa F. et al.','PyTorch: An Imperative Style, High-Performance Deep Learning Library','Advances in Neural Information Processing Systems. 2019. Vol. 32','https://arxiv.org/abs/1912.01703'),
 ('sutton','Sutton R. S., Barto A. G.','Reinforcement Learning: An Introduction','2nd ed. Cambridge, MA: MIT Press. 2018','https://mitpress.mit.edu/9780262039246/reinforcement-learning/'),
]

def ascii_key(value):
    return unicodedata.normalize('NFKD',value).encode('ascii','ignore').decode().casefold()

refs=list(REFERENCES)+EXTRA_REFERENCES
refs=[(k,a,t, 'Nature. 2024. Vol. 634. P. 124–138' if k=='dorkenwald' else 'Nature. 2024. Vol. 634. P. 139–152' if k=='schlegel' else v,u) for k,a,t,v,u in refs]
refs.sort(key=lambda r:(ascii_key(r[1]),ascii_key(r[2])))
numbers={r[0]:i+1 for i,r in enumerate(refs)}
used=set()

def cite(*keys):
    used.update(keys)
    return '['+', '.join(str(numbers[k]) for k in sorted(keys,key=lambda k:numbers[k]))+']'

def ru(value,digits=5):
    rounded=round(float(value),digits)
    return f'{0.0 if rounded==0 else rounded:.{digits}f}'.replace('.',',')

def plain_authors(value):
    return value.replace(' et al.',' [et al.]').strip()

def gost(entry):
    _,authors,title,venue,url=entry
    people=[p.strip() for p in authors.replace(' et al.','').split(',')]
    many='et al.' in authors or len(people)>3
    if many:
        text=f'{title} / {plain_authors(authors)} // {venue}.'
    else:
        text=f'{authors} {title} // {venue}.'
    if entry[0] in ('gerstner','sutton'):
        text=f'{title} / {plain_authors(authors)}. {venue}.'
    if 'doi.org/' in url:
        return text+' DOI: '+url.split('doi.org/',1)[1]+'.'
    return text+' URL: '+url+' (дата обращения: 29.11.2026).'

def chicago_authors(value):
    people=[p.strip() for p in value.replace(' et al.','').split(',')]
    result=[]
    for i,person in enumerate(people):
        match=re.fullmatch(r'(.+?)\s+((?:[A-Z]\.\s*)+)',person)
        if not match:
            result.append(person);continue
        family,given=match.groups();given=given.strip()
        result.append(f'{family}, {given}' if i==0 else f'{given} {family}')
    text=', '.join(result)
    if 'et al.' in value:text+=', et al.'
    return text

def chicago(entry):
    key,authors,title,venue,url=entry
    year=re.search(r'\b(?:19|20)\d{2}\b',venue).group()
    vol=re.search(r'Vol\.\s*([\w]+)',venue)
    issue=re.search(r'no\.\s*([\w]+)',venue)
    pages=re.search(r'P\.\s*([\d–\-e]+)',venue)
    article=re.search(r'Article\s+(\w+)',venue)
    publication=re.split(r'\.\s*(?:19|20)\d{2}',venue)[0]
    if key in ('gerstner','sutton'):
        description=('Cambridge: Cambridge University Press' if key=='gerstner' else '2nd ed. Cambridge, MA: MIT Press')
        return f'{chicago_authors(authors)}. {year}. {title}. {description}. {url}.'
    suffix=(' '+vol.group(1) if vol else '')
    if issue:suffix+=' ('+issue.group(1)+')'
    if pages:suffix+=': '+pages.group(1)
    if article:suffix+=': '+article.group(1)
    return f'{chicago_authors(authors)}. {year}. “{title}.” {publication}{suffix}. {url}.'

def load_data():
    summary=json.loads((DATA/'summary.json').read_text(encoding='utf-8'))
    evaluation=pd.read_csv(DATA/'evaluation.csv')
    paired=pd.read_csv(DATA/'paired_comparisons.csv')
    physical=pd.read_csv(DATA/'physical_workloads.csv')
    dynamic=pd.read_csv(DATA/'dynamic_totals.csv')
    return summary,evaluation,paired,physical,dynamic

def build():
    summary,evaluation,paired,physical,dynamic=load_data()
    test=summary['test'];ood=summary['ood']
    gap_test=(1-test['flywire_hybrid8_regret']/test['flywire_regret'])*100
    gap_ood=(1-ood['flywire_hybrid8_regret']/ood['flywire_regret'])*100
    doc=Document()
    section=doc.sections[0]
    section.page_width=Mm(210);section.page_height=Mm(297)
    section.left_margin=Mm(30);section.right_margin=Mm(15)
    section.top_margin=Mm(32.5);section.bottom_margin=Mm(20)
    section.header_distance=section.footer_distance=Mm(10)
    for name in ('Normal','Title','Subtitle','Heading 1','Heading 2','Heading 3','Caption'):
        style=doc.styles[name]
        style.font.name='Times New Roman';style.font.size=Pt(12)
        style.font.color.rgb=None
        style.paragraph_format.line_spacing=1
        style.paragraph_format.space_before=Pt(0);style.paragraph_format.space_after=Pt(0)
        style.paragraph_format.first_line_indent=Mm(10)
        style._element.get_or_add_rPr().append(OxmlElement('w:lang'))
        style._element.rPr[-1].set(qn('w:val'),'ru-RU')
    blocks=[];table_count=0;figure_count=0
    def para(text,bold=False,align=WD_ALIGN_PARAGRAPH.JUSTIFY,indent=True,keep=False):
        p=doc.add_paragraph();p.alignment=align
        p.paragraph_format.first_line_indent=Mm(10 if indent else 0)
        p.paragraph_format.keep_with_next=keep
        p.paragraph_format.widow_control=True
        p.add_run(text).bold=bold
        blocks.append({'kind':'paragraph','text':text})
        return p
    def heading(text,major=False):
        p=para(text.upper() if major else text,True,WD_ALIGN_PARAGRAPH.CENTER,False,True)
        p.paragraph_format.space_before=Pt(12);p.paragraph_format.space_after=Pt(6)
    def no_border(table):
        pr=table._tbl.tblPr
        border=OxmlElement('w:tblBorders')
        for edge in ('top','left','bottom','right','insideH','insideV'):
            e=OxmlElement('w:'+edge);e.set(qn('w:val'),'nil');border.append(e)
        pr.append(border)
    def title_row(author,title):
        t=doc.add_table(rows=1,cols=2);t.autofit=False
        t.columns[0].width=Mm(35);t.columns[1].width=Mm(130)
        no_border(t)
        for cell,text,width in zip(t.rows[0].cells,(author,title),(35,130)):
            cell.width=Mm(width)
            p=cell.paragraphs[0];p.paragraph_format.first_line_indent=Mm(0)
            p.paragraph_format.keep_with_next=True;p.paragraph_format.space_after=Pt(6)
            p.add_run(text).bold=True
        blocks.append({'kind':'title','author':author,'title':title})
    para('УДК [указать]',indent=False)
    ru_title='КОННЕКТОМНАЯ МОДЕЛЬ МОЗГА DROSOPHILA MELANOGASTER В ЗАДАЧЕ ВЫБОРА ИНДЕКСОВ POSTGRESQL'
    en_title='A CONNECTOME-BASED DROSOPHILA MELANOGASTER BRAIN MODEL FOR POSTGRESQL INDEX SELECTION'
    title_row('[Фамилия И.О.]¹',ru_title)
    para('¹ [Полное название организации, улица, дом, город, индекс, страна]',indent=False)
    para('e-mail: [электронный адрес]',indent=False)
    para('Аннотация',True,WD_ALIGN_PARAGRAPH.CENTER,False)
    abstract_ru=(
        'Актуальность. Автоматический выбор индексов требует согласования скорости запросов, объёма хранения и затрат на настройку. '
        'Открытые коннектомы позволяют проверить биологическую топологию как представление состояния интеллектуального советчика. '
        'Проблема состоит в отделении пользы реальной связности от эффекта обучаемого выхода и проверки решений оптимизатором. '
        'Методы. Полный граф FlyWire v783 использован как импульсный LIF-резервуар с фиксированными связями и обучаемым линейным выходом. '
        'На двух масштабах данных TPC-H исследованы восемь модифицированных шаблонов с новыми параметрами в тестовой части. '
        'Четыре архитектуры обучены с пятью случайными инициализациями; сопоставлены исходный, перемешанный и отключённый графы, обычный DQN и классические методы. '
        'Реализованы событийная симуляция и проверка восьми предложений планировщиком PostgreSQL. '
        f'Результаты. Медианное ускорение ядра симуляции составило {ru(summary["solver_median_speedup"],2)} раза. '
        f'Проверка предложений уменьшила разрыв до эталона по награде на {ru(gap_test,1)}% в основной выборке и на {ru(gap_ood,1)}% при сдвиге нагрузки. '
        'В коротких последовательных трассах затраты подбора и перестройки индексов не окупились. '
        'Выводы. Гибридная проверка повышает качество конфигураций, однако общего преимущества биологической связности не установлено. '
        'Практическую полезность следует оценивать по полному времени работы; полученные данные образуют воспроизводимую основу дальнейшего исследования.')
    para(abstract_ru)
    para('Ключевые слова: коннектом; Drosophila; индексы; PostgreSQL; подкрепление; резервуар; симуляция; воспроизводимость.',indent=False)
    para('',indent=False)
    title_row('[Surname I.O.]¹',en_title)
    para('¹ [Full organization name, building, street, city, postal code, country]',indent=False)
    para('e-mail: [email address]',indent=False)
    para('Abstract',True,WD_ALIGN_PARAGRAPH.CENTER,False)
    abstract_en=(
        'Background. Automatic index selection must balance query performance, storage and tuning overhead. '
        'Open connectomes allow biological wiring to be tested as a state representation for an intelligent advisor. '
        'The problem is to distinguish the contribution of anatomical connectivity from the trainable readout and optimizer verification. '
        'Methods. The complete FlyWire v783 graph is used as a fixed leaky integrate-and-fire reservoir with a reinforcement-trained linear readout. '
        'Eight modified query templates are evaluated at two TPC-H scale factors using held-out SQL parameters. '
        'Four architectures are trained with five random initializations, including original, rewired and disconnected graphs and an ordinary DQN. '
        'Classical selectors provide additional baselines. Event-based simulation and PostgreSQL verification of eight proposals are implemented. '
        f'Results. The paired kernel benchmark yields a median speedup of {summary["solver_median_speedup"]:.2f}. '
        f'Proposal verification reduces optimizer-reward regret by {gap_test:.1f}% on the main test set and {gap_ood:.1f}% under distribution shift. '
        'On short sequential traces, selection and index-reconfiguration costs are not amortized. '
        'Conclusions. Hybrid verification improves configuration quality, but a general advantage of biological wiring is not established. '
        'Practical utility must be assessed using end-to-end time. The measurements and reproducibility artifacts support further investigation.')
    para(abstract_en)
    para('Keywords: connectome; Drosophila; indexing; PostgreSQL; reinforcement; reservoir; simulation; reproducibility.',indent=False)
    doc.add_page_break()

    heading('Введение / Introduction',True)
    para('Вторичные индексы ускоряют доступ к данным, но требуют хранения и обслуживания. Составные ключи и покрытие создают взаимодействия, поэтому полезность набора нельзя определить независимым ранжированием столбцов. Выбор конфигурации при ограниченном бюджете должен учитывать и затраты самого поиска.')
    para('Классические советчики согласуют поиск с оценками оптимизатора, как в инструментах для SQL Server и DB2 '+cite('chaudhuri','valentin')+'. Рекурсивные стратегии расширяют поиск многоколоночных индексов '+cite('schlosser')+'. Платформа Hyrise задаёт подход к сопоставлению реализаций при единых условиях '+cite('mirror')+'.')
    para('Обучение с подкреплением переносит часть затрат в подготовку модели. Сочетание генерации кандидатов с DQN исследовано Lan и соавторами '+cite('lan')+', выбор для множества нагрузок — в SWIRL '+cite('swirl')+', масштабирование — в AutoIndexer '+cite('wang')+'. Обучаемая оценка выгоды сокращает число обращений к оптимизатору '+cite('yu')+'. Однако быстрый вывод сети ещё не гарантирует малой полной цены настройки.')
    para('Реконструкция мозга взрослой Drosophila melanogaster предоставляет измеренный граф связей '+cite('dorkenwald')+'. Аннотация уточняет типы клеток '+cite('schlegel')+', классификация нейромедиаторов — упрощённый знак взаимодействий '+cite('eckstein')+'. При этом анатомия не задаёт соответствия между SQL, нейронными входами и изменением индексов.')
    para('Импульсные модели цепей мухи связывают топологию с динамикой '+cite('kakaria')+'. Модель Shiu использует полномозговую связность для сенсомоторного преобразования '+cite('shiu')+'. Её перенос к управлению базой изменяет входы и цель; преимущество биологической топологии требует проверки относительно контрольных графов.')
    para('Фиксированная сеть с обучаемым считыванием соответствует резервуарным вычислениям: liquid state machines и echo state networks '+cite('maass','jaeger')+'. Способы формирования резервуара рассмотрены в обзорах '+cite('lukosevicius','tanaka')+'. Здесь коннектом преобразует признаки; каждый контекст начинается со сброса состояния, поэтому длительная память не проверяется.')
    para('Базовая политика использует глубокое Q-обучение '+cite('mnih')+' в постановке RL '+cite('sutton')+' и библиотеку Stable-Baselines3 '+cite('raffin')+'. Ограничения действий, обсуждаемые в исследованиях маскирования '+cite('huang')+', здесь задаются общим каталогом допустимых конфигураций.')
    para('Результаты RL зависят от инициализации и оценки '+cite('henderson')+'; малое число запусков ограничивает достоверность выводов '+cite('agarwal')+'. Поэтому отдельно рассматриваются награда, физическое время SQL и полное время применения, включая отрицательные результаты.')

    heading('Основная часть / Main part',True)
    heading('Цель работы')
    para('Цель — оценить полную коннектомную модель Drosophila как резервуар выбора индексов PostgreSQL. Проверяются вклад исходной связности относительно перемешанного и отключённого графов, эффект проверки ограниченного списка оптимизатором и окупаемость подбора при смене нагрузки. Ускорение симулятора оценивается отдельно от качества политики.')
    heading('Материалы и методы исследования / Materials and methods')
    para('Данные нейронной связности взяты из опубликованного набора модели Shiu для FlyWire v783: 138 639 нейронов и 15 091 983 ненулевых направленных соединения. Здесь соединение означает агрегированную связь между парой нейронов, а не отдельный синаптический контакт. Сохранены индексы нейронов, соответствие FlyWire ID, направленность, знак и величина веса. Связи внутри мозга не изменяются обучением; адаптируется только выходной слой.')
    para('Использована модель leaky integrate-and-fire с экспоненциальным спадом синаптического воздействия. Такой уровень описания относится к стандартным приближениям вычислительной нейрофизиологии '+cite('gerstner')+'. Потенциал покоя и сброса равен −52 мВ, порог — −45 мВ; постоянные времени мембраны и синаптического воздействия составляют 20 и 5 мс. Вес одного контакта масштабируется на 0,275 мВ. Для нестимулируемых нейронов задаются рефрактерность 2,2 мс и задержка 1,8 мс; для внешне стимулируемых нейронов рефрактерность отключена, как в исходной процедуре активации.')
    para('Шаг равен 1 мс, подпороговая динамика интегрируется аналитически; задержка округляется до целого числа шагов, рефрактерность — вверх. Обновление отличается от исходного Brian2. Многокомпартментная морфология, рецепторная динамика и пластичность не моделируются: «коннектомная» означает источник структуры, а не полную биологическую точность.')
    para('Состояние содержит 13 нормированных чисел: восемь частот SQL, ширину временного интервала, скидку, ограничение количества, масштаб и условную долю записи. Абсолютная дата и строковые константы представлены неполно; универсальное кодирование SQL не заявляется.')
    para('Признаки управляют пуассоновской стимуляцией 2048 фиксированных случайных нейронов: базовая частота 15 Гц, коэффициент 450 Гц на единицу признака. Входы не соответствуют анатомическому сенсорному пути. Общие пуассоновские числа снижают шум сравнения, но не создают независимых повторений кодирования.')
    para('Каждый вход моделируется в течение 80 мс. Выход содержит групповые средние частот импульсов за весь интервал и групповые средние мембранных потенциалов в его конце: для 512 фиксированных групп получается 1024 признака. Центрирование, масштабирование и PCA до 32 компонент оцениваются только на обучающей части. Проекция PCA ограничивает размерность представления '+cite('jolliffe')+'. До и после PCA нормированные признаки ограничиваются диапазоном от −10 до 10. Q-голова является линейным слоем со смещением над итоговыми 32 признаками; из-за ограничений диапазона полное преобразование исходной активности не является глобально линейным.')
    para('Событийное вычисление в формате CSC суммирует только столбцы нейронов, выдавших импульс, вместо обхода всех ненулевых связей при матричном умножении. Оператор, веса и правила LIF сохранены. Использованы три заранее выбранных обучающих входа, по три парных повтора со случайным порядком двух способов.')
    para('Данные получены генератором TPC-H из DuckDB 1.4.2 при масштабах 0,1 и 0,3 и загружены в PostgreSQL 17.11: восемь отношений с первичными и внешними ключами. Число строк lineitem — 600 572 и 1 800 093, orders — 150 000 и 450 000, customer — 15 000 и 45 000. На масштаб приходится одна детерминированная реализация генератора.')
    para('Нагрузка состоит из модифицированных Q3, Q4, Q6, Q10, Q12, Q14, Q19 и Q22. Изменяются даты, интервалы, скидки, количества, сегменты рынка, способы доставки, марки и телефонные коды. Это исследование на производных нагрузках TPC-H, а не официальный тест Power или Throughput. Для каждого варианта сохранены полный SQL и контрольная сумма.')
    para('Сформированы четыре банка параметров train, два validation, четыре test и четыре OOD. Между частями отсутствует совпадение хешей текстов запросов. Обучающая выборка содержит 256 частотных контекстов, валидационная — 64, test и OOD — по 128. В каждом банке контексты различаются частотами, а стоимости одного SQL повторно используются. Такой дизайн проверяет перенос на новые параметры известных шаблонов, но не на неизвестную схему или ранее не встречавшийся тип запроса.')
    para('Частоты основной нагрузки генерируются распределением Дирихле с концентрацией 0,6. В OOD концентрация равна 0,12; распределение становится более неравномерным, интервалы предикатов расширяются. Условная доля записи изменяется с диапазона 0–0,25 до 0,35–0,65. Оба масштаба представлены при обучении. Доля записи участвует только в эвристическом штрафе: физическая динамическая проверка данного этапа выполняет чтение.')
    para('Каталог содержит 12 одиночных, составных и покрывающих B-tree индексов. Допускается не более трёх дополнительных индексов; первичные ключи сохраняются. Бюджет HypoPG составляет 48 МиБ на масштабе 0,1 и 144 МиБ на масштабе 0,3. Из 299 сочетаний, удовлетворяющих ограничению количества, 230 допустимы по оценке размера на обеих базах. Этот общий каталог образует пространство действий. При физическом создании фактический размер проверяется повторно.')
    para('Целевая награда получается вычитанием из единицы отношения взвешенной стоимости нагрузки с выбранными индексами к стоимости без дополнительных индексов. Дополнительно вычитается доля занятого бюджета, умноженная на сумму 0,02 и произведения 0,25 на условную долю записи. Таким образом, оптимизируются одновременно оценочная экономия и размер. Штраф записи не является измеренной моделью UPDATE, а условные единицы EXPLAIN не интерпретируются как секунды.')
    para('Один эпизод содержит выбор целой конфигурации и завершается выдачей награды. Это контекстный бандит — частный случай RL; последовательное обслуживание индексов при обучении не моделируется. DQN обучается с нулевым коэффициентом дисконтирования. Агент получает награду только выбранного действия. Полная таблица стоимостей заранее вычисляется для ускорения среды и получения эталона, но оптимальные действия не передаются сети как обучающая разметка.')
    para('Рассмотрены четыре архитектуры. Обычная MLP получает 13 исходных признаков и имеет два скрытых слоя по 64 нейрона. Исходный FlyWire, перемешанный граф и граф без связей используют одинаковую стимуляцию, группировку и процедуру считывания. При перемешивании переназначаются конечные вершины рёбер; исходные степени сохраняются до объединения повторяющихся пар, после которого число уникальных соединений может уменьшиться. Отключённый граф сохраняет входное кодирование и выходной тракт.')
    para('Каждая архитектура обучалась с пятью значениями seed: 11, 23, 47, 71 и 101, по 50 000 эпизодов. Совокупный итоговый бюджет составил один миллион эпизодов. Скорость обучения равна 0,001, размер мини-пакета — 128; используется Adam '+cite('kingma')+'. Буфер опыта ограничен 30 000 переходов, обучение начинается после 1500 шагов. Каждый четвёртый шаг выполняется одно обновление. Разведка снижается от 1 до 0,1 за первые 85% обучения. Контрольные точки сравниваются по средней награде validation; seed физического опыта также выбирается только по validation.')
    para('Гибридный метод сначала ранжирует конфигурации Q-функцией, затем проверяет восемь наборов с помощью HypoPG и EXPLAIN. В список обязательно входят исходное предложение и пустой набор. Выбирается конфигурация с наибольшей проверенной наградой. При точной оценке одной и той же функции такой выбор по построению не хуже исходного предложения; это свойство процедуры проверки, а не следствие биологической топологии. Основная длина списка зафиксирована равной восьми; четыре и шестнадцать используются для дополнительного анализа компромисса.')
    para('Контрольные методы включают жадное добавление, случайный выбор, один лучший по train набор и полный перебор. Случайный список с той же проверкой восьми конфигураций отделяет качество ранжирования от эффекта самого оптимизатора. Supabase Index Advisor 0.2.1 вызывается для каждого запроса; явный адаптер агрегирует рекомендации по частотам и приводит их к общему каталогу. Исходный советчик преимущественно рекомендует одиночные индексы, тогда как другим методам доступны также покрывающие структуры. Это различие учитывается при сопоставлении конечных систем.')
    para('Готовый метод Hyrise Drop зафиксирован commit 61f08074d1505ee14bfccee772ff1a539d7910b4. Правило удаления индекса сохранено; каталог, частоты и штрафы передаются адаптером. При превышении бюджета уменьшается допустимое число индексов. Промежуточные наборы могут содержать более трёх индексов. Результат относится к Hyrise Drop с адаптером.')
    para('Все измерения выполнены на Windows 10 x64, AMD Ryzen 7 5700X, с 16 логическими процессорами и примерно 32 ГиБ оперативной памяти. Нейронный расчёт выполняется на CPU. Использованы Python 3.13.3, PyTorch 2.9.1+cpu '+cite('paszke')+', Stable-Baselines3 2.9.2, NumPy 2.5.4 и SciPy 1.18.1 '+cite('harris','virtanen')+'. Для PostgreSQL отключены JIT и параллельные планы; shared_buffers равен 256 МиБ, work_mem — 32 МиБ. Данные и зависимости размещены на диске проекта.')
    para('Физический тест охватывает первые четыре контекста каждой части и масштаба — все четыре банка. Для каждой пары «банк — набор» создаются индексы, выполняются прогрев и три повтора. Порядок запросов и конфигураций рандомизирован. Измеряются Execution Time, Planning Time и клиентское время; итог смеси — взвешенная сумма медиан шаблонов. Повторное использование измерений не считается независимым прогоном смеси.')
    para('Последовательный тест включает две фиксированные трассы на каждом масштабе, по шесть окон и 12 запросов в окне. После третьего окна основная нагрузка сменяется OOD. Для всех методов совпадают конкретные запросы и порядок внутри одного сценария; порядок методов рандомизирован. В начале окна доступна его смесь, будущие окна скрыты. Нейронная активность рассчитывается заново, без кеша признаков. Измеряется полный цикл, включая подбор, DDL, проверку размера и выполнение SQL. Загрузка модели и одинаковый прогрев вынесены за пределы временных окон.')
    para('Вариант с инерцией включает текущую конфигурацию в список и штрафует смену на 0,02 в единицах награды. Веса в трассе не обновляются: проверяется последовательное применение офлайн-политики, а не обученная долгосрочная стратегия.')
    para('Основные показатели — относительная стоимость, итоговая награда, разрыв до максимальной награды в каталоге и полное время трассы. Для парных различий использован bootstrap '+cite('efron')+': 2000 пересэмплирований seeds и банков параметров. Смеси сначала усредняются внутри банка; один и тот же банк пересэмплируется совместно для двух масштабов. Масштабы остаются фиксированными стратами. Интервалы условны относительно этих данных и одного входного отображения. Физические времена представлены описательно: четырёх сценариев недостаточно для общей вероятностной оценки преимущества.')

    heading('Результаты исследования и их обсуждение / Results and discussion',True)
    para('Подготовлено 51 520 отдельных оценок EXPLAIN и 19 456 записей отложенных решений всех методов. Физическая часть содержит 2832 измерения запросов с настоящими индексами. Последовательная проверка включает 24 трассы методов, 144 окна и 1728 измеряемых выполнений SQL; прогревы в это число не входят. Сохранены также 20 итоговых моделей, история валидации и девять парных сравнений двух способов симуляции.')
    para(f'Событийное ядро ускорилось в медиане в {ru(summary["solver_median_speedup"],2)} раза. Различие выходных признаков равно нулю, статистика импульсов совпала во всех девяти парах. Измерено ядро при загруженном графе без импорта библиотек и чтения коннектома. Совпадение на выбранных входах не доказывает равенства всех траекторий с иной арифметикой или шагом.')

    methods=[('no_secondary','Без дополнительных'),('supabase_adapter','Supabase†'),('hyrise_drop_adapter','Hyrise Drop†'),('greedy','Жадный'),('dqn_mlp','MLP'),('dqn_mlp_hybrid8','MLP–V8'),('flywire','FW'),('flywire_hybrid8','FW–V8'),('shuffled','Перемешанный'),('disconnected','Без связей'),('random_hybrid8','Случайный–V8'),('optimizer_oracle','Эталон')]
    grouped=evaluation.groupby(['split','method'])[['cost_ratio','reward','regret']].mean()
    speeds=physical.groupby(['split','method']).speedup.median()
    def table(headers,rows,widths,ru_title,en_title):
        nonlocal table_count
        table_count+=1
        para(f'Таблица {table_count}',align=WD_ALIGN_PARAGRAPH.RIGHT,indent=False,keep=True)
        para(ru_title,align=WD_ALIGN_PARAGRAPH.CENTER,indent=False,keep=True)
        para(f'Table {table_count}',align=WD_ALIGN_PARAGRAPH.RIGHT,indent=False,keep=True)
        para(en_title,align=WD_ALIGN_PARAGRAPH.CENTER,indent=False,keep=True)
        t=doc.add_table(rows=1,cols=len(headers));t.style='Table Grid';t.autofit=False
        for col,width in zip(t.columns,widths):col.width=Mm(width)
        for i,value in enumerate(headers):t.rows[0].cells[i].text=value
        repeat=OxmlElement('w:tblHeader');t.rows[0]._tr.get_or_add_trPr().append(repeat)
        for row in rows:
            cells=t.add_row().cells
            for cell,value in zip(cells,row):cell.text=str(value)
        for ri,row in enumerate(t.rows):
            row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
            for ci,cell in enumerate(row.cells):
                cell.width=Mm(widths[ci])
                for p in cell.paragraphs:
                    p.paragraph_format.first_line_indent=Mm(0);p.paragraph_format.line_spacing=1
                    p.alignment=WD_ALIGN_PARAGRAPH.LEFT if ci==0 else WD_ALIGN_PARAGRAPH.CENTER
                    for run in p.runs:run.font.name='Times New Roman';run.font.size=Pt(12);run.bold=ri==0
        blocks.append({'kind':'table','number':table_count,'ru_title':ru_title,'en_title':en_title,'headers':headers,'rows':rows})
    rows=[]
    def physical_speed(split,method):
        value=speeds.get((split,method))
        return '—' if value is None or pd.isna(value) else ru(value,2)
    for method,label in methods:
        rows.append([label,ru(grouped.loc[('test',method),'cost_ratio'],4),ru(grouped.loc[('test',method),'reward'],4),ru(grouped.loc[('ood',method),'cost_ratio'],4),ru(grouped.loc[('ood',method),'reward'],4),physical_speed('test',method),physical_speed('ood',method)])
    table(['Метод','C test','R test','C OOD','R OOD','S test','S OOD'],rows,[39,21,21,21,21,21,21],'Качество конфигураций и ускорение запросов','Configuration quality and query speedup')
    para('Обозначения таблицы 1: C — относительная оценочная стоимость, R — награда, S — медиана физического ускорения запросов относительно отсутствия дополнительных индексов; FW — полный FlyWire, MLP — обычный DQN, V8 — проверка восьми предложений. C и R усреднены по всем отложенным контекстам и пяти seeds обучаемых методов; S получено на фиксированной физической подвыборке для seed, выбранного по validation. Знак † обозначает явно адаптированный готовый метод. Стоимость подбора и DDL в S не включена.')
    para('Прочерк означает отсутствие отдельного физического измерения эталона.')
    para(f'Исходный FW на test имеет среднюю награду {ru(test["flywire_reward"])} и разрыв до эталона {ru(test["flywire_regret"])}. После проверки восьми предложений награда возрастает до {ru(test["flywire_hybrid8_reward"])}, а разрыв уменьшается до {ru(test["flywire_hybrid8_regret"])}. Относительное уменьшение разрыва составляет {ru(gap_test,1)}%. Это показатель приближения к максимуму нашей награды в данном каталоге, а не процент ускорения запросов.')
    para(f'При сдвиге нагрузки исходный разрыв FW равен {ru(ood["flywire_regret"])}; после проверки он составляет {ru(ood["flywire_hybrid8_regret"])}. Его уменьшение достигает {ru(gap_ood,1)}%. Проверка полезна и при повышенной неравномерности частот, но жадный метод на OOD остаётся близок к эталону. Таким образом, преимущество гибрида над исходным агентом не следует переносить на все классические алгоритмы.')
    para('Случайный список с проверкой восьми наборов существенно слабее обучаемого ранжирования. На test его средняя награда равна 0,25782 против 0,36060 у FW–V8 и 0,36169 у MLP–V8. Следовательно, результат нельзя объяснить только включением оптимизатора: важно, какие конфигурации попадают в ограниченный список. При этом обычный DQN с той же проверкой на основной выборке немного сильнее полного мозга.')
    para('Эталон максимизирует награду со штрафом размера, поэтому не обязан иметь минимальное C. Supabase сопоставляется с учётом различия одиночных и покрывающих индексов; Hyrise обозначает исследуемый метод с адаптером.')
    selected_pairs=[('flywire_hybrid8','flywire','FW–V8 − FW'),('flywire_hybrid8','dqn_mlp_hybrid8','FW–V8 − MLP–V8'),('flywire','shuffled','FW − перемешанный'),('flywire','disconnected','FW − без связей')]
    ci_rows=[]
    for split in ['test','ood']:
        for method,reference,label in selected_pairs:
            row=paired[(paired['split']==split)&(paired.method==method)&(paired.reference==reference)].iloc[0]
            ci_rows.append([split.upper(),label,ru(row.mean_difference),f'{ru(row.ci95_low)} … {ru(row.ci95_high)}'])
    table(['Часть','Сопоставление','Разность R','95% интервал'],ci_rows,[20,67,25,53],'Парные различия награды и условные интервалы','Paired reward differences and conditional intervals')
    para('Первые два сопоставления каждой части были основными в плане анализа; графовые абляции имеют исследовательский характер. Для них не заявляется общий уровень значимости семейства сравнений. На основной выборке интервал разности FW–V8 и MLP–V8 расположен ниже нуля, на OOD — выше. Следовательно, преимущество зависит от распределения нагрузки. Интервалы разностей исходного FW с перемешанным и отключённым графами включают ноль в обеих частях; специфическая польза анатомической топологии в таком опыте не подтверждена.')
    def figure(name,ru_caption,en_caption):
        nonlocal figure_count
        figure_count+=1
        image_dir=WORK/'Рисунки';image_dir.mkdir(exist_ok=True)
        target=image_dir/f'figure_{figure_count}.png';shutil.copyfile(DATA/'figures'/name,target)
        doc.add_picture(str(target),width=Mm(163))
        picture_paragraph=doc.paragraphs[-1]
        picture_paragraph.alignment=WD_ALIGN_PARAGRAPH.CENTER
        picture_paragraph.paragraph_format.first_line_indent=Mm(0)
        picture_paragraph.paragraph_format.keep_with_next=True
        para(f'Рис. {figure_count}. {ru_caption}',align=WD_ALIGN_PARAGRAPH.CENTER,indent=False,keep=True)
        para(f'Fig. {figure_count}. {en_caption}',align=WD_ALIGN_PARAGRAPH.CENTER,indent=False)
        blocks.append({'kind':'figure','number':figure_count,'file':str(target.relative_to(WORK)),'ru_caption':ru_caption,'en_caption':en_caption})
    figure('journal_hybrid.png','Разрыв до эталона при разном числе проверок; FW — FlyWire, MLP — обычный DQN','Optimizer regret versus verification budget; FW denotes FlyWire and MLP denotes ordinary DQN')
    para('Список из шестнадцати конфигураций дополнительно уменьшает разрыв ценой обращений к планировщику. Ноль на рис. 1 означает политику без проверки. Компромисс зависит от задержки и горизонта использования индексов; масштабируемость на тысячи кандидатов не проверена.')
    para('Физическое ускорение запросов и оценочная награда не совпадают. Например, в test FW и его гибрид имеют медианы S около 2,37 и 2,28 соответственно, хотя гибрид лучше по целевой награде. Это возможно из-за несовершенства модели стоимости, штрафа размера и малой фиксированной подвыборки. В OOD соответствующие медианы близки к 1,41 и 1,43. Без включения времени настройки эти показатели характеризуют только исполнение уже проиндексированных запросов.')
    dyn=dynamic.groupby(['scale','method'])[['total_wall_seconds','decision_seconds','ddl_seconds','changed']].mean()
    labels=[('no_secondary','Без дополнительных'),('greedy','Жадный'),('dqn_mlp_hybrid8','MLP–V8'),('flywire','FW'),('flywire_hybrid8','FW–V8'),('flywire_hybrid8_sticky','FW–V8, порог')]
    drows=[]
    for scale in [.1,.3]:
        for method,label in labels:
            r=dyn.loc[(scale,method)]
            drows.append([ru(scale,1),label,ru(r.total_wall_seconds,3),ru(r.decision_seconds,3),ru(r.ddl_seconds,3)])
    table(['SF','Метод','Полное, с','Подбор, с','DDL, с'],drows,[15,66,28,28,28],'Полная цена последовательной трассы: среднее двух сценариев','End-to-end trace cost: mean across two scenarios')
    para('Строка таблицы 3 относится к шести окнам и 72 запросам. Полное время включает подбор, DDL, исполнение и сопутствующие операции. Сценарии одинаковы для всех методов на масштабе. SQL выполняются с EXPLAIN ANALYZE; его накладные расходы присутствуют у всех вариантов.')
    para('При масштабе 0,1 FW–V8 требует 6,690 с против 6,994 с у FW, 6,015 с у MLP–V8 и 4,782 с без дополнительных индексов. При масштабе 0,3 — соответственно 22,845; 24,864; 22,626 и 17,129 с. Гибрид улучшает время исходного FW, но настройка коротких трасс не окупается относительно базового режима. Двух сценариев на масштаб недостаточно для общего статистического вывода.')
    figure('journal_dynamic.png','Полная цена трасс: 1 — без дополнительных индексов; 2 — жадный метод; 3 — MLP–V8; 4 — FW; 5 — FW–V8; 6 — FW–V8 с порогом смены','Trace cost: 1 — no secondary indexes; 2 — greedy; 3 — MLP–V8; 4 — FW; 5 — FW–V8; 6 — FW–V8 with a switching threshold')
    para('Основную часть дополнительных затрат формирует DDL. Вариант с фиксированным порогом смены не дал устойчивого выигрыша и сохранён в результатах. Событийное ускорение уменьшает цену нейронного расчёта, но не устраняет стоимость построения индексов. Практическая точка окупаемости требует отдельного измерения на более длинных окнах; умножение полученного ускорения SQL на произвольное число будущих запросов не заменяет такой проверки.')
    para('Сходное качество после проверки достигается при разных представлениях состояния. Поэтому вклад оптимизатора, ранжирования и анатомии различается: опыт подтверждает работоспособность коннектома как резервуара и пользу проверки, но не общее превосходство над нейросетевыми и классическими решениями.')
    para('Внешняя применимость ограничена одной схемой и одним генератором на масштаб, фиксированным отображением входов и общими пуассоновскими числами. Новыми являются параметры известных шаблонов; полные SQL, новые схемы и неизвестные масштабы не исследованы. Представление состояния не кодирует часть существенных предикатов. Кроме того, обучение и проверка используют оценки одного оптимизатора, а эталон ограничен конечным каталогом. Для обобщения нужны дополнительные базы, входные отображения и независимые испытания.')
    para('Физические трассы являются короткими и read-only. Штраф записи в награде остаётся эвристикой; вывод о выгоде при фиксируемых INSERT, UPDATE или DELETE из этих данных не следует. Не исследованы конкурирующие клиенты, холодный кеш и задержки записи WAL при COMMIT. В начале окна политика знает его смесь запросов: перенос на непрерывный поток с оценкой только по прошлым наблюдениям требует отдельной постановки.')
    para('Синапсы фиксированы; дофаминовая пластичность, анатомические сенсоры и долговременная память не исследованы. Обучение выхода не означает обучения всего мозга. Следующий этап должен варьировать входное отображение и пластичность с сохранением графовых контролей и сравнением с обычной рекуррентной сетью.')
    para('Электронное приложение протокола f00c8d82d09b9d66 содержит SQL и хеши, параметры банков, частоты, стоимости конфигураций, решения всех инициализаций, физические времена, версии библиотек и хеши исходников. Числа статьи получены из этих таблиц. Передача приложения со статьёй необходима для независимой проверки агрегации и репликации.')

    heading('Заключение / Conclusions',True)
    para('Полная коннектомная LIF-модель Drosophila использована как резервуар выбора индексов PostgreSQL. Исследована проверка предложений линейного выхода оптимизатором. Получена воспроизводимая оценка качества конфигураций и полной цены их выбора.')
    para(f'Событийная реализация ускорила ядро симуляции в медиане в {ru(summary["solver_median_speedup"],2)} раза на выбранных входах при совпадении измеренных признаков. Проверка восьми предложений уменьшила средний разрыв до эталона по награде с {ru(test["flywire_regret"])} до {ru(test["flywire_hybrid8_regret"])} в основной выборке и с {ru(ood["flywire_regret"])} до {ru(ood["flywire_hybrid8_regret"])} при сдвиге нагрузки. Эти результаты характеризуют конкретную целевую функцию и конечный каталог, а не универсальное ускорение СУБД.')
    para('В коротких трассах подбор и DDL не окупились. Преимущество биологической связности над графовыми контролями не подтверждено; сравнение с MLP зависит от нагрузки. Дальнейшая проверка требует длинных горизонтов, измерения записи и улучшения представления состояния.')

    body_paragraphs=[p.text for p in doc.paragraphs]
    body_citations={int(n) for group in re.findall(r'\[([\d,\s]+)\]','\n'.join(body_paragraphs)) for n in re.findall(r'\d+',group)}
    heading('Список литературы')
    for i,entry in enumerate(refs,1):para(f'{i}. {gost(entry)}',indent=False)
    heading('References')
    for i,entry in enumerate(refs,1):para(f'{i}. {chicago(entry)}',indent=False)
    heading('Данные автора (на русском языке)')
    para('[Фамилия, имя, отчество полностью]; [учёная степень, учёное звание]; [должность]; [полное название организации]; [город, страна].',indent=False)
    heading('Author information (in English)')
    para('[Full name]; [academic degree and rank]; [position]; [full organization name]; [city, country].',indent=False)
    # Page numbers are fields, allowing Word to recalculate them after author edits.
    footer=section.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
    footer.paragraph_format.first_line_indent=Mm(0)
    field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)
    doc.core_properties.title=ru_title
    doc.core_properties.subject='Статья по требованиям журнала «Научный результат. Информационные технологии»'
    doc.core_properties.author=''
    doc.core_properties.keywords='Drosophila; PostgreSQL; connectome; reinforcement learning; index selection'
    doc.save(OUTPUT)
    reopened=Document(OUTPUT)
    text='\n'.join([p.text for p in reopened.paragraphs]+[cell.text for t in reopened.tables for row in t.rows for cell in row.cells])
    audit={
        'article':OUTPUT.name,'characters_with_spaces':len(text),'length_ok':20000<=len(text)<=40000,
        'abstract_ru_characters':len(abstract_ru),'abstract_en_characters':len(abstract_en),
        'abstracts_ok':min(len(abstract_ru),len(abstract_en))>=1000,
        'references':len(refs),'all_references_cited':used==set(numbers),
        'citation_numbers_valid':body_citations.issubset(set(range(1,len(refs)+1))),
        'citation_coverage_complete':body_citations==set(range(1,len(refs)+1)),
        'tables':table_count,'figures':figure_count,
        'a4_portrait':True,'font':'Times New Roman','font_pt':12,'line_spacing':1,
        'first_line_indent_mm':10,'margins_mm':{'left':30,'right':15,'top':32.5,'bottom':20},
        'format_source':'Actual legacy Word template; message differs on indentation',
        'display_equations':0,'input_template_changed':False,
        'research_protocol':'f00c8d82d09b9d66','author_metadata_missing':True,
        'remaining_fields':['УДК','ФИО / full names','организация и полный адрес / affiliation and full address','e-mail','учёная степень, звание и должность / degree, rank and position'],
        'sha256':hashlib.sha256(OUTPUT.read_bytes()).hexdigest(),
    }
    (WORK/'Проверка_статьи.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    (WORK/'article_content.json').write_text(json.dumps({'title_ru':ru_title,'title_en':en_title,'abstract_ru':abstract_ru,'abstract_en':abstract_en,'blocks':blocks,'references':[dict(zip(('key','authors','title','venue','url'),r)) for r in refs]},ensure_ascii=False,indent=2),encoding='utf-8')
    _authors(ru_title,en_title)
    note=(
        'СТАТЬЯ FLYINDEX\n\n'
        f'Основной файл: {OUTPUT.name}\nОбъём с пробелами: {len(text)} знаков.\n'
        f'Аннотации: {len(abstract_ru)} / {len(abstract_en)} знаков; источников: {len(refs)}.\n'
        'Оформление взято из реального Word-шаблона: A4, Times New Roman 12, одинарный интервал, абзац 1 см, поля слева 3 см, справа 1,5 см, сверху 3,25 см, снизу 2 см.\n'
        'В сообщении указан отступ 1,25 мм; он расходится с текстом и прямым форматированием Word-примера. Для статьи выбран пример Word.\n'
        'Сохранены двуязычные заглавные блоки, аннотации, подписи таблиц и рисунков, Список литературы и References. Все 30 источников цитируются в тексте.\n'
        'Математические зависимости изложены словами; объекты формул не использованы.\n\n'
        'Заполнить перед передачей в редакцию: УДК, авторов, организацию, адрес, e-mail, степень, звание и должность. Отдельная форма автора прилагается. При наличии гранта добавить действительные сведения о финансировании.\n'
        'Данные не пересчитывались и не подгонялись. Статья опирается на исследование V2; его локальный пакет находится в artifacts/research_v2_bundle.zip. Электронное приложение следует передать вместе со статьёй или разместить в выбранном авторами репозитории.\n'
    )
    (WORK/'Прочитать_перед_отправкой.txt').write_text(note,encoding='utf-8')
    _package()
    print(json.dumps(audit,ensure_ascii=False,indent=2))
    if not all(audit[k] for k in ('length_ok','abstracts_ok','all_references_cited','citation_numbers_valid','citation_coverage_complete')):
        raise SystemExit('Article validation needs correction')

def _authors(ru_title,en_title):
    doc=Document();doc.styles['Normal'].font.name='Times New Roman';doc.styles['Normal'].font.size=Pt(12)
    s=doc.sections[0];s.page_width=Mm(210);s.page_height=Mm(297)
    p=doc.add_paragraph();p.add_run('Данные автора / Author details').bold=True
    fields=[
        ('ФИО полностью / Full name',''),('Организация, подразделение / Organization, department',''),
        ('Должность / Position',''),('Учёная степень и звание / Academic degree and rank',''),
        ('Полный почтовый адрес с индексом / Full postal address',''),('Рабочий телефон / Work phone',''),
        ('Мобильный телефон / Mobile phone',''),('E-mail',''),('Skype (при наличии / if applicable)',''),
        ('Серия журнала / Publishing series','Научный результат. Информационные технологии / Research Result. Information Technologies'),
        ('Направление журнала / Journal section','Искусственный интеллект и принятие решений / Artificial intelligence and decision making [уточнить]'),
        ('Название статьи / Russian title',ru_title),('English title',en_title),
        ('Финансирование (при наличии) / Funding, if applicable',''),
    ]
    t=doc.add_table(rows=0,cols=2);t.style='Table Grid'
    for label,value in fields:
        cells=t.add_row().cells;cells[0].text=label;cells[1].text=value or '________________________________'
    doc.save(WORK/'Данные_автора_FlyIndex.docx')

def _package():
    targets=[OUTPUT,WORK/'Данные_автора_FlyIndex.docx',WORK/'Проверка_статьи.json',WORK/'Прочитать_перед_отправкой.txt',WORK/'article_content.json']
    package=WORK/'Статья_FlyIndex_материалы.zip'
    with zipfile.ZipFile(package,'w',zipfile.ZIP_DEFLATED) as archive:
        for p in targets:archive.write(p,p.name)
        for p in sorted((WORK/'Рисунки').glob('*.png')):archive.write(p,'figures/'+p.name)
        for name in ['summary.json','paired_comparisons.csv','summary_by_scale.csv','dynamic_totals.csv','solver_benchmark.csv','manifest.json']:
            archive.write(DATA/name,'research_tables/'+name)
        archive.write(Path(__file__),'build_journal_article.py')

if __name__=='__main__':
    build()
