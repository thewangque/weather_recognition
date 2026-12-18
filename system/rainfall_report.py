"""Paper section 2.4: deterministic observation evidence and three-part reports."""
from datetime import datetime
import math

STATUS_LABELS={
    'classified':'Rainfall classified','no_rain_detected':'No valid echoes above the threshold',
    'insufficient_echo':'Insufficient valid echoes','insufficient_city_pixels':'Too few region pixels',
    'insufficient_coverage':'Insufficient region coverage in tiles','outside_training_grid':'Outside the model grid',
}

def number(value,minimum=None,maximum=None):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
        return None
    if minimum is not None and value<minimum or maximum is not None and value>maximum:
        return None
    return value

def observation_record(result):
    """Only explicit, bounded, non-path metadata is sent to the language model."""
    temporal=result.get('temporal_selection') or {}
    observed=temporal.get('matched_time')
    if observed is not None:
        if not isinstance(observed,str):
            raise ValueError('Invalid observation timestamp.')
        try:
            datetime.fromisoformat(observed)
        except ValueError as exc:
            raise ValueError('Invalid observation timestamp.') from exc
    stats=result.get('statistics') or {}
    statistics={key:number(stats.get(key),0,1 if key.endswith('ratio') else None)
                for key in ('city_pixels','echo_pixels','echo_ratio','mean_dbz','max_dbz')}
    statistics['classified_city_fraction']=number(result.get('classified_city_fraction'),0,1)
    statistics['training_grid_city_fraction']=number(result.get('training_grid_city_fraction'),0,1)
    statistics['classified_tiles']=number(result.get('classified_tiles'),0)
    statistics['tile_count']=len(result['tiles']) if isinstance(result.get('tiles'),list) else None
    spatial=result.get('observation_record') or {}
    spatial={k:spatial[k] for k in ('image_size','city_bbox','grid_extent','tile_size','stride',
              'tile_row_range','tile_col_range','sample_tile_positions') if k in spatial}
    return dict(observed_at=observed,requested_at=temporal.get('requested_time'),
                timezone='Asia/Shanghai',time_known=observed is not None,
                frame_times=temporal.get('frame_times',[]),
                frame_interval_seconds=temporal.get('frame_interval_seconds',[]),
                selection_rule=temporal.get('selection_rule'),
                input_mode=result.get('input_mode','unknown'),
                statistics=statistics,spatial=spatial,
                detection_threshold_dbz=(result.get('preprocessing') or {}).get('mask_threshold_dbz',15))

def format_time(value):
    return value.replace('T',' ') if value else 'No observation time supplied with the upload'

def evidence_metrics(observation):
    stats=observation['statistics']
    metrics=[]
    for key,label in [('echo_ratio','Valid echo coverage'),('classified_city_fraction','Classified city coverage')]:
        if stats[key] is not None:
            metrics.append(dict(key=key,label=label,value=round(stats[key]*100,1),unit='%'))
    for key,label in [('classified_tiles','Classified tiles'),('tile_count','Candidate city tiles')]:
        if stats[key] is not None:
            metrics.append(dict(key=key,label=label,value=int(stats[key]),unit=''))
    for key,label in [('mean_dbz','Mean valid reflectivity'),('max_dbz','Maximum valid reflectivity')]:
        if stats[key] is not None:
            metrics.append(dict(key=key,label=label,value=round(stats[key],1),unit='dBZ'))
    return metrics

def coverage_note(facts):
    observation=facts['observation']
    time=observation['observed_at']
    parts=[f'This report covers the radar observation at {format_time(time)} Beijing time. ' if time else
           'The upload has no verified observation time. It cannot describe current conditions. ']
    parts.append(f"The result applies to the valid part of {facts['city']} in the image. Conditions can vary across the city. ")
    coverage=observation['statistics']['classified_city_fraction']
    if facts['status']=='classified':
        if coverage is not None:
            parts.append(f'Classified tiles cover about {coverage:.1%} of valid city pixels. The remainder is unclassified. ')
        else:
            parts.append('City coverage was not quantified. ')
    if facts['status']=='no_rain_detected':
        parts.append(f"No valid echoes reached {observation['detection_threshold_dbz']:g} dBZ. Weaker precipitation may still be present. The dry status is separate from the five rainfall classes. ")
    mode=observation['input_mode']
    if mode.startswith('single_image'):
        parts.append('A single image was repeated across the three input channels. ')
    elif mode=='temporal_three_frames':
        parts.append('Classification used three observed frames at the same location. ')
    parts.append('Template registration is approximate near city boundaries. Reflectivity and rainfall classes do not give accumulated rainfall or future conditions.')
    return ''.join(parts)

def compose_report(facts,explanation,advice,source,warnings):
    observation=facts['observation']
    metrics=evidence_metrics(observation)
    evidence='. '.join(f"{m['label']}: {m['value']}{m['unit']}" for m in metrics)
    if evidence:
        evidence+='. Area ratios use valid city pixels. Reflectivity statistics use echoes above the threshold.'
    else:
        evidence='The record contains no verified coverage or echo statistics.'
    scope=coverage_note(facts)
    sections=[dict(id='interpretation',title='Rainfall interpretation',text=explanation),
              dict(id='advice',title='Practical advice',text=advice),
              dict(id='scope',title='Scope',text=scope)]
    report=dict(version='paper_2_4_v1',title=f"Regional rainfall report for {facts['city']}",region=facts['city'],
                observation_time=observation['observed_at'],observation_time_label=format_time(observation['observed_at']),
                requested_time=observation['requested_at'],timezone='Asia/Shanghai',
                rainfall_class=facts['rainfall_class'],rainfall_class_label=facts.get('rainfall_class_label'),recognition_status=facts['status'],
                status_label=STATUS_LABELS[facts['status']],observation=observation,
                evidence=evidence,metrics=metrics,sections=sections,
                generation=dict(source=source,validated=not warnings,fallback=source=='template_fallback'))
    answer=(f"{report['title']}\nRegion: {report['region']}\nObservation time: {report['observation_time_label']} (Beijing time)\n"
            +f"Recognition status: {report['status_label']}\n\nRainfall interpretation\n{explanation}\n{evidence}\n\nPractical advice\n{advice}\n\nScope\n{scope}")
    return dict(answer=answer,answer_source=source,warnings=warnings,summary=explanation,
                advice=advice,scope_note=scope,report=report)
