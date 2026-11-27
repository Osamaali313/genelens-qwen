"""OPTIONAL DSPy prompt-space optimization, NOT direct Unsloth weight optimization.
Requires a running local OpenAI-compatible endpoint hosting your Qwen model.
Example with Ollama: `ollama serve` and `ollama create genelens-qwen -f Modelfile`.
Usage:
  pip install -U dspy-ai pandas scikit-learn
  python scripts/dspy_prompt_optimization.py
Env: MODEL_NAME, OPENAI_BASE_URL (default http://localhost:11434/v1).
Never select prompts on the test split.
"""
import os, json
from pathlib import Path
import pandas as pd
import dspy
from sklearn.metrics import balanced_accuracy_score, f1_score
BASE = Path(__file__).resolve().parents[1]
TRAIN = BASE/'data'/'gue_prom_core_all'/'train.csv'
DEV = BASE/'data'/'gue_prom_core_all'/'dev.csv'
assert TRAIN.exists() and DEV.exists(), 'Download the GUE dataset first.'
NAME = os.getenv('MODEL_NAME','genelens-qwen')
BASE_URL = os.getenv('OPENAI_BASE_URL','http://localhost:11434/v1')
lm = dspy.LM('openai/'+NAME, api_base=BASE_URL, api_key='ollama', max_tokens=32, temperature=0.0)
dspy.configure(lm=lm)
class ClassifyPromoter(dspy.Signature):
    """Classify a DNA sequence by core-promoter label. Output exactly 0 or 1; these are benchmark labels, not clinical conclusions."""
    sequence: str = dspy.InputField()
    label: str = dspy.OutputField(desc='Exactly one digit: 0 or 1')
program = dspy.Predict(ClassifyPromoter)
def clean_label(value):
    v = str(value).strip()
    if v in ('0','1'): return int(v)
    import re
    m = re.search(r'(?<!\d)[01](?!\d)',v)
    return int(m.group()) if m else None

def metric(example,pred,trace=None):
    return int(clean_label(getattr(pred,'label','')) == int(example.label))
train = pd.read_csv(TRAIN).dropna(subset=['sequence','label']).sample(frac=1,random_state=3407).head(60)
val = pd.read_csv(DEV).dropna(subset=['sequence','label']).sample(frac=1,random_state=3407).head(40)
trainset = [dspy.Example(sequence=r.sequence,label=str(int(r.label))).with_inputs('sequence') for r in train.itertuples()]
valset = [dspy.Example(sequence=r.sequence,label=str(int(r.label))).with_inputs('sequence') for r in val.itertuples()]

def run_eval(module, examples):
    predictions=[]; labels=[]
    for e in examples:
        p=module(sequence=e.sequence)
        predictions.append(clean_label(p.label)); labels.append(int(e.label))
    valid=[i for i,p in enumerate(predictions) if p is not None]
    return {'total':len(labels),'parse_rate':len(valid)/max(len(labels),1),'balanced_accuracy': balanced_accuracy_score([labels[i] for i in valid],[predictions[i] for i in valid]) if valid else None,
            'macro_f1':f1_score([labels[i] for i in valid],[predictions[i] for i in valid],average='macro',zero_division=0) if valid else None}
base=run_eval(program,valset)
optimizer=dspy.BootstrapFewShot(metric=metric,max_bootstrapped_demos=3,max_labeled_demos=4,max_rounds=1)
compiled=optimizer.compile(student=program,trainset=trainset)
tuned=run_eval(compiled,valset)
output=BASE/'outputs'; output.mkdir(exist_ok=True)
compiled.save(str(output/'dspy_promoter_prompt.json'))
(output/'dspy_prompt_results.json').write_text(json.dumps({'unoptimized':base,'optimized':tuned},indent=2))
print(json.dumps({'unoptimized':base,'optimized':tuned},indent=2))
