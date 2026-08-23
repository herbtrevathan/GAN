from pathlib import Path
import json, sys
R=Path(__file__).resolve().parents[1]
required=['README.md','experiment.py','PHASES.md','CHANGELOG.md','results/result.json','results/environment.json','results/baseline-vs-optimized.png','results/customer-report.html','docs/ARCHITECTURE.md','docs/DATA.md','docs/OPTIMIZATION.md','docs/PRODUCTION-NOTES.md']
missing=[x for x in required if not (R/x).exists()]
if missing: print('FAIL missing:',*missing,sep='\n- '); sys.exit(1)
data=json.loads((R/'results/result.json').read_text())
assert 'baseline' in data and 'optimized' in data and 'optimization_decision' in data
print('PASS: repository evidence bundle is complete')
