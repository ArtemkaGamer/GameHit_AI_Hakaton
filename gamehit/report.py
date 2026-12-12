import io
from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, PageBreak
from .schema import COLUMNS

FONT_PATHS = (
    '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
    '/System/Library/Fonts/Supplemental/Arial.ttf',
    'C:/Windows/Fonts/arial.ttf',
    '/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf',
)
FONT = 'GameHitText'


def report_styles():
    if FONT not in pdfmetrics.getRegisteredFontNames():
        path = next((p for p in FONT_PATHS if Path(p).exists()), None)
        if path is None:
            raise RuntimeError('Для PDF требуется системный шрифт Arial или DejaVu Sans.')
        pdfmetrics.registerFont(TTFont(FONT, path))
    body = ParagraphStyle('body', fontName=FONT, fontSize=9.5, leading=13, textColor=colors.HexColor('#263144'))
    heading = ParagraphStyle('heading', parent=body, fontSize=17, leading=22, spaceBefore=13, spaceAfter=8, textColor=colors.HexColor('#182039'))
    big = ParagraphStyle('big', parent=heading, fontSize=34, leading=42, textColor=colors.HexColor('#5349ad'))
    return body, heading, big


def paragraph(text, style):
    return Paragraph(escape(str(text)), style)


def table(rows, widths, style):
    result = Table([[paragraph(x, style) for x in row] for row in rows], colWidths=widths, repeatRows=1, hAlign='LEFT')
    result.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e8eaf5')),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f6f7fa')]),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
    ]))
    return result


def build_pdf(story, title):
    out = io.BytesIO()
    document = SimpleDocTemplate(out, pagesize=A4, rightMargin=42, leftMargin=42, topMargin=36, bottomMargin=48, title=title)

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor('#d6d9e3'))
        canvas.line(42, 34, A4[0] - 42, 34)
        canvas.setFillColor(colors.HexColor('#5c6577'))
        canvas.setFont(FONT, 8)
        canvas.drawString(42, 21, 'GameHit AI / Publisher Intelligence')
        canvas.drawRightString(A4[0] - 42, 21, str(doc.page))
        canvas.restoreState()

    document.build(story, onFirstPage=footer, onLaterPages=footer)
    return out.getvalue()


def field_value(key, value):
    if value is None:
        return 'Неизвестно'
    if key == 'indie':
        return 'Инди' if value else 'Неинди'
    if key in ('multi', 'early', 'controller'):
        return 'Да' if value else 'Нет'
    return str(value)


def make_report(game, data):
    body, head, big = report_styles()
    p = lambda text: paragraph(text, body)
    h = lambda text: paragraph(text, head)
    story = [h('GameHit AI / Аналитический отчёт'), h(game.name or 'Без названия'), paragraph(f"{data['probability']:.1%}", big), p(f"Оценка вероятности хита. Полнота анкеты: {data['completeness']}%. Историческая доля хитов в группе: {data['reference_hit_rate']:.1%}."), h('Характеристики')]
    values = game.model_dump()
    story.append(table([['Параметр', 'Значение']] + [[COLUMNS[key], field_value(key, value)] for key, value in values.items() if key != 'name'], [310, 196], body))
    story += [PageBreak(), h('Рекомендации и сценарии')]
    if data['scenarios']:
        story.append(table([['Изменение', 'Разница прогноза']] + [[r['label'], f"{r['delta'] * 100:+.2f} п.п."] for r in data['scenarios']], [310, 196], body))
    else:
        story.append(p('Недостаточно известных характеристик для сравнения сценариев.'))
    story.append(h('Чувствительность прогноза'))
    if data['impact']:
        story.append(table([['Характеристика', 'Разница при наличии признака']] + [[r['label'], f"{r['delta'] * 100:+.2f} п.п."] for r in data['impact'][:6]], [310, 196], body))
    else:
        story.append(p('Нет известных необязательных характеристик.'))
    story += [h('Ограничения'), p('Расчёт на основе обучающей выборки Steam. Скрытие признака и изменение сценариев не доказывают причинность. Вероятность не является гарантией продаж или прибыли. Полнота анкеты не является мерой уверенности.')]
    story.extend(p(w) for w in data['warnings'])
    return build_pdf(story, 'GameHit AI — аналитический отчёт')


def make_portfolio_report(rows):
    body, head, big = report_styles()
    rows = sorted(rows, key=lambda row: row.probability, reverse=True)
    count = len(rows)
    mean = sum(r.probability for r in rows) / count
    high = sum(r.probability >= .65 for r in rows)
    story = [paragraph('GameHit AI / Портфель проектов', head), paragraph(f'{count} игр', big), paragraph(f'Средняя оценка: {mean:.1%}. Высокий потенциал (от 65%): {high} проектов. Рейтинг построен по переданным результатам анализа, не по фактическим продажам.', body), paragraph('Рейтинг', head)]
    story.append(table([['№', 'Проект', 'ID', 'Вероятность']] + [[str(i), row.name, row.id, f'{row.probability:.1%}'] for i, row in enumerate(rows, 1)], [35, 255, 135, 81], body))
    story.append(paragraph('Вероятность хита — оценка модели, а не гарантия коммерческого результата.', body))
    return build_pdf(story, 'GameHit AI — отчёт портфеля')
