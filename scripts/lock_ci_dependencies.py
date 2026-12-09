"""Copy installed direct dependency versions; omit Windows-only transitives."""
from importlib.metadata import version,PackageNotFoundError
from pathlib import Path

PACKAGES=['requests','python-dotenv','pandas','numpy','scikit-learn','statsmodels','tensorflow','keras','hopsworks[python]','langgraph','groq','matplotlib','seaborn','shap','scipy','joblib','pyarrow','pyyaml','tzdata']

def main():
    lines=[];missing=[]
    for spec in PACKAGES:
        name=spec.split('[')[0]
        try:lines.append(f'{spec}=={version(name)}')
        except PackageNotFoundError:missing.append(name)
    if missing:
        print('Missing packages: '+', '.join(missing));return 1
    path=Path(__file__).resolve().parents[1]/'requirements-ci.txt'
    path.write_text('# Direct dependencies locked from local environment; Linux resolver checks transitives.\n'+'\n'.join(lines)+'\n',encoding='utf-8')
    print('Saved requirements-ci.txt. Verify installation in Linux CI.');return 0

if __name__=='__main__':raise SystemExit(main())
