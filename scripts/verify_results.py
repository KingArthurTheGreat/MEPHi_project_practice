"""Recalculate saved synthetic audit results without model calls or overwriting them."""
import argparse
import json
from pathlib import Path
from label_audit.evaluation import evaluate_ranking, load_gold
from label_audit.models import load_taxonomy, parse_csv, records_hash

ROOT = Path(__file__).resolve().parents[1]

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, default=ROOT/'runtime/results-verification.json')
    args = p.parse_args()
    report = json.loads((ROOT/'results/gigachat/report.json').read_text())
    saved = json.loads((ROOT/'results/gigachat/metrics.json').read_text())
    taxonomy = load_taxonomy(ROOT/'data/taxonomy.json')
    records = parse_csv((ROOT/'data/new_requests.csv').read_text(encoding='utf-8-sig'),taxonomy)
    if report['taxonomy'] != taxonomy or report['data_sha256'] != records_hash(records):
        raise ValueError('Input or taxonomy mismatch')
    gold = load_gold(ROOT/'evaluation/new_requests_gold.json')
    actions = {r['id']:r['decision'] for r in report['findings']}
    if set(actions) != set(gold) or len(actions) != len(records):
        raise ValueError('Incomplete results')
    order = report['queue']['selected_ids'] + report['queue']['remaining_ids']
    order += sorted(set(actions)-set(order))
    if len(order)!=len(set(order)): raise ValueError('Duplicate queue ID')
    metrics = evaluate_ranking(order,gold,actions,k=20)
    metrics['strict_correct'] = sum(d['action']==gold[r]['expected_action'] and (d['action']=='review' or d['proposed_label'] in gold[r]['acceptable_labels']) for r,d in actions.items())
    if metrics != saved['metrics']: raise ValueError('Recalculated metrics differ from saved metrics')
    errors = []
    for r in report['findings']:
        d=r['decision']; g=gold[r['id']]
        if d['action']=='change' and not g['needs_review'] and r['label'] in g['acceptable_labels']:
            errors.append({'id':r['id'],'text':r['text'],'original':r['label'],'proposed':d['proposed_label']})
    result={'status':'pass','dataset_origin':'synthetic','metrics':metrics,'usage':report['usage'],
        'elapsed_seconds':report['elapsed_seconds'],'false_changes':errors,
        'tokens_per_100':(report['usage']['input_tokens']+report['usage']['output_tokens'])*100/len(records),
        'cost_rub':None,'cost_reason':'Account plan and billing not supplied',
        'quality_claim':'Saved synthetic run only; no human double annotation or closed real test'}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(f'PASS: {len(records)} rows, {metrics["strict_correct"]} strict, {metrics["errors_found_at_k"]}/20 errors')

if __name__=='__main__': main()
