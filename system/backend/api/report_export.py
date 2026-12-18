"""Dependency-free OOXML export of a persisted, validated regional report."""
from io import BytesIO
from zipfile import ZipFile,ZIP_DEFLATED
from xml.sax.saxutils import escape

def paragraph(text,style=None):
    text=''.join(c for c in str(text) if ord(c)>=32 or c in '\t\n\r')
    properties=f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ''
    return '<w:p>'+properties+'<w:r><w:t xml:space="preserve">'+escape(str(text))+'</w:t></w:r></w:p>'

def export_docx(report):
    if not isinstance(report,dict) or not report.get('title') or not report.get('region') or len(report.get('sections',[]))!=3:
        raise ValueError('The report is incomplete and cannot be exported.')
    content=[paragraph(report['title'],'Title')]
    content.extend(paragraph(f'{label}：{value}') for label,value in [
        ('Region',report.get('region','Unavailable')),('Observation time',report.get('observation_time_label','Unavailable')+' (Beijing time)'),
        ('Recognition status',report.get('status_label','Unavailable')),
        ('Rainfall class',report.get('rainfall_class_label') or report.get('rainfall_class') or 'Unclassified')])
    if report.get('requested_time') and report['requested_time']!=report.get('observation_time'):
        content.append(paragraph('Requested time: '+report['requested_time'].replace('T',' ')+' (Beijing time)'))
    for i,section in enumerate(report['sections']):
        content.append(paragraph(section['title'],'Heading1'))
        content.append(paragraph(section['text']))
        if i==0:
            metrics=report.get('metrics',[])
            if metrics:
                rows=[]
                for metric in metrics:
                    cells=[metric['label'],str(metric['value'])+metric.get('unit','')]
                    rows.append('<w:tr>'+''.join('<w:tc><w:tcPr><w:tcW w:w="4500" w:type="dxa"/></w:tcPr>'+paragraph(c)+'</w:tc>' for c in cells)+'</w:tr>')
                borders=''.join(f'<w:{side} w:val="single" w:sz="4" w:color="D8E1E8"/>' for side in ('top','left','bottom','right','insideH','insideV'))
                content.append('<w:tbl><w:tblPr><w:tblW w:w="0" w:type="auto"/><w:tblBorders>'+borders+'</w:tblBorders></w:tblPr><w:tblGrid><w:gridCol w:w="4500"/><w:gridCol w:w="4500"/></w:tblGrid>'+''.join(rows)+'</w:tbl>')
            if report.get('evidence'):content.append(paragraph(report['evidence']))
    method = 'The interpretation uses a fallback template.' if report.get('generation',{}).get('fallback') else 'The interpretation passed the observation consistency checks.'
    content.append(paragraph('Exported from the stored recognition record. '+method))
    document='<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'+''.join(content)+'<w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1134" w:right="1134" w:bottom="1134" w:left="1134"/></w:sectPr></w:body></w:document>'
    styles='''<?xml version="1.0" encoding="UTF-8"?><w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:eastAsia="Microsoft YaHei"/><w:sz w:val="22"/><w:color w:val="000000"/></w:rPr></w:rPrDefault><w:pPrDefault><w:pPr><w:spacing w:after="100" w:line="310" w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults><w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/></w:style><w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/><w:pPr><w:spacing w:before="0" w:after="260"/><w:keepNext/></w:pPr><w:rPr><w:b/><w:sz w:val="38"/></w:rPr></w:style><w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:pPr><w:keepNext/><w:spacing w:before="200" w:after="120"/></w:pPr><w:rPr><w:b/><w:sz w:val="26"/></w:rPr></w:style></w:styles>'''
    types='''<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/><Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/></Types>'''
    root_rels='''<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>'''
    doc_rels='''<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/></Relationships>'''
    output=BytesIO()
    with ZipFile(output,'w',ZIP_DEFLATED) as archive:
        for name,value in [('[Content_Types].xml',types),('_rels/.rels',root_rels),('word/document.xml',document),('word/styles.xml',styles),('word/_rels/document.xml.rels',doc_rels)]:
            archive.writestr(name,value.encode('utf-8'))
    return output.getvalue()
